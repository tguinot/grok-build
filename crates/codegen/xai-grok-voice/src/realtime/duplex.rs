use std::io::{Read, Seek, Write};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

use super::*;
use crate::{SharedVoiceAuth, VoiceConfig, audio, websocket};

const RATE: u32 = 24_000;
const FRAME_BYTES: usize = RATE as usize * 2 / 10; // 100 ms of mono PCM16
const MIC_TIMEOUT: Duration = Duration::from_secs(12);
const EVENT_TIMEOUT: Duration = Duration::from_secs(60);

pub struct LiveSession {
    config: VoiceConfig,
    auth: SharedVoiceAuth,
    ws: websocket::Socket,
    history: Vec<Value>,
    audio_at: Option<usize>,
    // Retain the original only for this turn in case the shell compacts history between tool rounds.
    recording: tempfile::SpooledTempFile,
    caption_delivered: bool,
}

async fn send<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    event: Value,
) -> Result<()> {
    timeout(
        EVENT_TIMEOUT,
        ws.send(Message::Text(event.to_string().into())),
    )
    .await??;
    Ok(())
}

enum Frame {
    Event(Value),
    Audio(Vec<u8>),
}

fn parse_event(text: &str) -> Result<Value> {
    let event: Value = serde_json::from_str(text)?;
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if !kind.ends_with(".delta") && !kind.ends_with(".updated") && kind != "ping" {
        tracing::debug!(target: LOG_TARGET, event = kind, "realtime server event");
    }
    if kind == "error" {
        tracing::warn!(target: LOG_TARGET, code = event.pointer("/error/code").and_then(|value| value.as_str()), "realtime API error");
        bail!(
            "voice API: {}",
            event
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("request failed")
        );
    }
    Ok(event)
}

async fn next<S: AsyncRead + AsyncWrite + Unpin>(ws: &mut WebSocketStream<S>) -> Result<Frame> {
    loop {
        match timeout(EVENT_TIMEOUT, ws.next())
            .await?
            .context("voice connection closed")??
        {
            Message::Text(text) => return Ok(Frame::Event(parse_event(&text)?)),
            Message::Binary(data) => return Ok(Frame::Audio(data.to_vec())),
            Message::Close(_) => bail!("voice connection closed"),
            _ => continue,
        }
    }
}

// Manual protocol commit keeps response generation behind the shell's prompt
// hooks. Detect the pause locally so responding does not require a keypress.
#[derive(Default)]
struct SpeechEndpoint {
    voiced: usize,
    quiet: usize,
    speech_rms: u32,
    peak: u16,
}

impl SpeechEndpoint {
    fn confirm_speech(&mut self) {
        // The recognizer can hear a soft voice below the local onset threshold.
        self.voiced = self.voiced.max(RATE as usize / 8);
        self.quiet = 0;
    }

    fn observe(&mut self, pcm: &[u8]) -> bool {
        let count = pcm.len() / 2;
        if count == 0 {
            return false;
        }
        let mut energy = 0u64;
        for pair in pcm.chunks_exact(2) {
            let [lo, hi] = pair else { unreachable!() };
            let sample = i16::from_le_bytes([*lo, *hi]).unsigned_abs();
            self.peak = self.peak.max(sample);
            energy += u64::from(sample).pow(2);
        }
        let rms = (energy / count as u64).isqrt() as u32;
        // A fan or open laptop speakers can keep room noise above the fixed onset
        // threshold. Once speech is established, accept a pause relative to its level.
        let threshold = if self.voiced >= RATE as usize / 8 {
            (self.speech_rms / 5).clamp(260, 1200)
        } else {
            260
        };
        if rms > threshold {
            self.speech_rms = self.speech_rms.max(rms);
            self.voiced += count;
            self.quiet = 0;
        } else {
            self.quiet += count;
            if self.quiet >= RATE as usize && self.voiced < RATE as usize / 8 {
                self.voiced = 0;
                self.speech_rms = 0;
            }
        }
        self.voiced >= RATE as usize / 8 && self.quiet >= RATE as usize
    }
}

async fn open(config: &VoiceConfig, auth: &SharedVoiceAuth) -> Result<websocket::Socket> {
    let url = config.realtime_url()?;
    tracing::info!(target: LOG_TARGET, model = %config.live_model, "connecting realtime socket");
    let bearer = crate::auth::require_bearer(auth)
        .await
        .context("resolve voice login")?;
    let mut ws = websocket::connect(&url, config, &bearer)
        .await
        .context("connect realtime socket")?;
    configure(&mut ws, config).await?;
    Ok(ws)
}

async fn configure<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    config: &VoiceConfig,
) -> Result<()> {
    let format = json!({"type":"audio/pcm","rate":RATE});
    let mut input = json!({"format":format, "transport":"binary"});
    if config.live_input_transcription {
        input["transcription"] = json!({"model":"grok-transcribe"});
    }
    send(
        ws,
        json!({"type":"session.update","session":{
            "voice":config.live_voice, "turn_detection":null,
            "audio":{
                "input":input,
                "output":{"format":format,"transport":"binary"}
            }
        }}),
    )
    .await?;
    timeout(EVENT_TIMEOUT, async {
        loop {
            if let Frame::Event(event) = next(ws).await?
                && event.get("type").and_then(Value::as_str) == Some("session.updated")
            {
                tracing::info!(target: LOG_TARGET,
                    transcription_model = event.pointer("/session/audio/input/transcription/model")
                        .or_else(|| event.pointer("/session/input_audio_transcription/model")).and_then(|value| value.as_str()),
                    "realtime session configured");
                return Ok::<_, anyhow::Error>(());
            }
        }
    })
    .await.context("waiting for session.updated")?
}

struct MicrophoneAudio {
    recording: tempfile::SpooledTempFile,
    has_signal: bool,
    bytes: usize,
    pending: Vec<u8>,
}
impl MicrophoneAudio {
    fn new() -> Self {
        Self {
            recording: tempfile::spooled_tempfile(1024 * 1024),
            has_signal: false,
            bytes: 0,
            pending: Vec::new(),
        }
    }

    async fn append<S: AsyncRead + AsyncWrite + Unpin>(
        &mut self,
        ws: &mut WebSocketStream<S>,
        pcm: &[u8],
    ) -> Result<()> {
        self.recording.write_all(pcm)?;
        if !self.has_signal {
            self.has_signal = pcm.iter().any(|&b| b != 0);
        }
        self.bytes += pcm.len();
        self.pending.extend_from_slice(pcm);
        while self.pending.len() >= FRAME_BYTES {
            let frame: Vec<_> = self.pending.drain(..FRAME_BYTES).collect();
            timeout(EVENT_TIMEOUT, ws.send(Message::Binary(frame.into())))
                .await
                .context("sending microphone audio")??;
        }
        Ok(())
    }
}

async fn stream_microphone<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    rx: &mut mpsc::Receiver<Vec<u8>>,
    finish: &mut oneshot::Receiver<()>,
) -> Result<MicrophoneAudio> {
    let mut audio = MicrophoneAudio::new();
    let start = tokio::time::Instant::now();
    let mut last_chunk = start;
    let interval = Duration::from_secs(3);
    let mut report = tokio::time::interval_at(start + interval, interval);
    report.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut endpoint = SpeechEndpoint::default();
    let mut saw_partial = false;
    loop {
        tokio::select! {
            biased;
            done = &mut *finish => {
                done.context("recording cancelled")?;
                tracing::info!(target: LOG_TARGET, reason = "manual", pcm_bytes = audio.bytes, peak = endpoint.peak, "microphone stopped");
                break
            }
            _ = report.tick() => {
                tracing::info!(target: LOG_TARGET, pcm_bytes = audio.bytes, peak = endpoint.peak,
                    voiced_ms = endpoint.voiced * 1000 / RATE as usize, quiet_ms = endpoint.quiet * 1000 / RATE as usize, "microphone levels");
                if last_chunk.elapsed() >= MIC_TIMEOUT {
                    tracing::warn!(target: LOG_TARGET, "microphone callbacks stalled");
                    bail!("no audio frames from the microphone for 12 seconds; check the input device");
                }
                if start.elapsed() >= MIC_TIMEOUT && endpoint.peak == 0 {
                    tracing::warn!(target: LOG_TARGET, "microphone callbacks contain only silence");
                    bail!("microphone supplied only silence for 12 seconds; check terminal microphone access and the selected input device");
                }
            }
            incoming = ws.next() => match incoming {
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => (),
                Some(Ok(Message::Text(text))) => {
                    let event = parse_event(&text)?;
                    if !saw_partial
                        && event.get("type").and_then(Value::as_str) == Some("conversation.item.input_audio_transcription.updated")
                        && event.get("transcript").and_then(Value::as_str).is_some_and(|text| !text.trim().is_empty())
                    {
                        saw_partial = true;
                        endpoint.confirm_speech();
                        tracing::info!(target: LOG_TARGET, "server began transcribing microphone audio");
                    }
                }
                Some(Err(error)) => return Err(error).context("receiving events while recording"),
                _ => bail!("voice connection closed while recording"),
            },
            chunk = rx.recv() => {
                let chunk = chunk.context("microphone disconnected")?;
                last_chunk = tokio::time::Instant::now();
                let finished = endpoint.observe(&chunk);
                if audio.bytes == 0 && !chunk.is_empty() {
                    tracing::info!(target: LOG_TARGET, bytes = chunk.len(), peak = endpoint.peak, "first microphone callback");
                }
                audio.append(ws, &chunk).await?;
                if finished {
                    tracing::info!(target: LOG_TARGET, reason = "speech_pause", pcm_bytes = audio.bytes, peak = endpoint.peak, "microphone stopped");
                    break;
                }
            }
        }
    }
    Ok(audio)
}

async fn finish_microphone<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    rx: &mut mpsc::Receiver<Vec<u8>>,
    mut audio: MicrophoneAudio,
) -> Result<tempfile::SpooledTempFile> {
    rx.close();
    while let Ok(chunk) = rx.try_recv() {
        audio.append(ws, &chunk).await?;
    }
    ensure!(audio.bytes > 0, "no microphone audio captured");
    ensure!(
        audio.has_signal,
        "microphone supplied only silence; check the selected input device"
    );
    if !audio.pending.is_empty() {
        timeout(
            EVENT_TIMEOUT,
            ws.send(Message::Binary(audio.pending.into())),
        )
        .await
        .context("sending final microphone frame")??;
    }
    tracing::info!(target: LOG_TARGET, pcm_bytes = audio.bytes, "audio ready for shell turn");
    Ok(audio.recording)
}

fn final_input_transcript(event: &Value) -> Option<&str> {
    match event.get("type").and_then(Value::as_str) {
        Some("conversation.item.input_audio_transcription.completed")
            if event.get("status").and_then(Value::as_str) != Some("in_progress") =>
        {
            event
                .get("transcript")?
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        }
        // The service can also return the final transcript on the committed user item.
        Some("conversation.item.added")
            if event.pointer("/item/status").and_then(Value::as_str) == Some("completed")
                && event.pointer("/item/role").and_then(Value::as_str) == Some("user") =>
        {
            event
                .pointer("/item/content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("input_audio"))
                .filter_map(|part| part.get("transcript").and_then(Value::as_str))
                .map(str::trim)
                .find(|text| !text.is_empty())
        }
        _ => None,
    }
}

impl LiveSession {
    pub async fn record(
        config: VoiceConfig,
        auth: SharedVoiceAuth,
        mut finish: oneshot::Receiver<()>,
        mut progress: impl FnMut(CapturePhase),
    ) -> Result<Self> {
        let mut ws = open(&config, &auth).await?;
        ensure!(
            finish.try_recv() == Err(oneshot::error::TryRecvError::Empty),
            "recording ended before the microphone was ready"
        );
        let (tx, mut rx) = mpsc::channel(64);
        let capture =
            tokio::task::spawn_blocking(move || audio::spawn_pcm_capture(RATE, tx)).await??;
        tracing::info!(target: LOG_TARGET, rate = RATE, frame_bytes = FRAME_BYTES, "microphone ready");
        progress(CapturePhase::Listening);
        let audio = stream_microphone(&mut ws, &mut rx, &mut finish).await?;
        drop(capture);
        progress(CapturePhase::Sending);
        let recording = finish_microphone(&mut ws, &mut rx, audio).await?;
        Ok(Self {
            config,
            auth,
            ws,
            history: Vec::new(),
            audio_at: None,
            recording,
            caption_delivered: false,
        })
    }

    pub async fn sample(&mut self, input: SampleInput) -> Result<SampleOutput> {
        let first = self.audio_at.is_none() && self.history.is_empty();
        let reset = !input.history.starts_with(&self.history)
            || (!first && self.audio_at != input.audio_at);
        if reset {
            self.ws = open(&self.config, &self.auth).await?;
            self.history.clear();
            self.recording.rewind()?;
            let mut buf = vec![0; FRAME_BYTES];
            loop {
                let n = self.recording.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                timeout(
                    EVENT_TIMEOUT,
                    self.ws.send(Message::Binary(buf[..n].to_vec().into())),
                )
                .await??;
            }
        }
        // Compaction can replace the original user item with a summary. Keep its
        // surviving context and put the original audio after it on the fresh socket.
        let commit_at = (first || reset).then_some(input.audio_at.unwrap_or(input.history.len()));
        let mut output = exchange(&mut self.ws, &input, self.history.len(), commit_at).await?;
        if self.caption_delivered {
            output.input_transcript = None;
        } else {
            self.caption_delivered = output.input_transcript.is_some();
        }
        self.audio_at = input.audio_at;
        let mut history = input.history;
        if !output.text.is_empty() {
            history.push(message("assistant", &output.text));
        }
        history.extend(
            output
                .calls
                .iter()
                .map(|c| function_call(&c.call_id, &c.name, &c.arguments)),
        );
        self.history = history;
        Ok(output)
    }
}

async fn exchange<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    input: &SampleInput,
    prefix: usize,
    commit_at: Option<usize>,
) -> Result<SampleOutput> {
    send(
        ws,
        json!({"type":"session.update","session":{
            "instructions":input.instructions, "tools":input.tools
        }}),
    )
    .await?;
    // PCM is buffered on this socket with server VAD disabled. Committing here puts
    // the audio in its exact history position, after the shell has admitted the turn.
    ensure!(
        commit_at.is_none_or(|i| i >= prefix && i <= input.history.len()),
        "invalid audio position"
    );
    for idx in prefix..=input.history.len() {
        if commit_at == Some(idx) {
            send(ws, json!({"type":"input_audio_buffer.commit"})).await?;
            tracing::info!(target: LOG_TARGET, "input audio committed");
        }
        if let Some(item) = input.history.get(idx) {
            send(ws, json!({"type":"conversation.item.create", "item":item})).await?;
        }
    }
    let mut speaker = None;
    let mut output_bytes = 0usize;
    send(ws, json!({"type":"response.create"})).await?;
    tracing::info!(target: LOG_TARGET, tools = input.tools.len(), history_added = input.history.len() - prefix, "response requested");
    let mut output = SampleOutput::default();
    loop {
        match next(ws).await? {
            Frame::Audio(pcm) => {
                if speaker.is_none() {
                    tracing::info!(target: LOG_TARGET, "first response audio received; opening speaker");
                }
                output_bytes += pcm.len();
                let player = match &mut speaker {
                    Some(player) => player,
                    None => speaker.insert(audio::Speaker::open(RATE)?),
                };
                timeout(EVENT_TIMEOUT, player.write(&pcm)).await??;
            }
            Frame::Event(event) => {
                if collect(&mut output, event)? {
                    break;
                }
            }
        }
    }
    ensure!(
        output_bytes > 0 || !output.text.is_empty() || !output.calls.is_empty(),
        "empty voice response"
    );
    if let Some(player) = speaker {
        timeout(EVENT_TIMEOUT, player.finish()).await??;
    }
    tracing::info!(target: LOG_TARGET, output_bytes, text_bytes = output.text.len(), calls = output.calls.len(), "response completed; playback drained");
    Ok(output)
}

fn collect(output: &mut SampleOutput, event: Value) -> Result<bool> {
    if let Some(text) = final_input_transcript(&event) {
        output.input_transcript = Some(text.to_owned());
        return Ok(false);
    }
    match event.get("type").and_then(Value::as_str) {
        Some(
            "response.output_audio_transcript.delta"
            | "response.audio_transcript.delta"
            | "response.output_text.delta"
            | "response.text.delta",
        ) => {
            output.text.push_str(
                event
                    .get("delta")
                    .and_then(Value::as_str)
                    .context("missing voice transcript delta")?,
            );
        }
        Some("response.function_call_arguments.done") => {
            let call: FunctionCall = serde_json::from_value(event)?;
            ensure!(
                !call.call_id.is_empty() && !call.name.is_empty(),
                "invalid voice function call"
            );
            ensure!(
                !output.calls.iter().any(|c| c.call_id == call.call_id),
                "duplicate voice function call ID"
            );
            output.calls.push(call);
        }
        Some("response.done") => {
            let response = event.get("response").context("missing voice response")?;
            ensure!(
                response.get("status").and_then(Value::as_str) == Some("completed"),
                "voice response ended with status {}",
                response
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
            );
            output.usage = response
                .get("usage")
                .filter(|v| !v.is_null())
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?;
            return Ok(true);
        }
        _ => (),
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::tungstenite::protocol::Role;

    #[test]
    fn silence_only_and_pauses_within_speech_do_not_commit() {
        let mut endpoint = SpeechEndpoint::default();
        let second = vec![0; RATE as usize * 2];
        let speech = 900i16.to_le_bytes().repeat(RATE as usize / 4);
        assert!(!endpoint.observe(&second));
        assert!(!endpoint.observe(&speech));
        assert!(!endpoint.observe(&second[..1000]));
        assert!(!endpoint.observe(&speech));
        assert!(endpoint.observe(&second));
    }

    #[test]
    fn pause_after_speech_is_recognized_with_room_noise() {
        let mut endpoint = SpeechEndpoint::default();
        let speech = 3200i16.to_le_bytes().repeat(RATE as usize / 2);
        let background = 400i16.to_le_bytes().repeat(RATE as usize);
        assert!(!endpoint.observe(&speech));
        assert!(endpoint.observe(&background));
    }

    #[test]
    fn recognized_quiet_speech_can_end_on_a_pause() {
        let mut endpoint = SpeechEndpoint::default();
        let quiet = 150i16.to_le_bytes().repeat(RATE as usize);
        assert!(!endpoint.observe(&quiet));
        endpoint.confirm_speech();
        assert!(endpoint.observe(&quiet));
    }

    #[test]
    fn finalized_user_audio_can_supply_the_transcript() {
        let event = json!({"type":"conversation.item.added", "item":{"role":"user","status":"completed",
            "content":[{"type":"input_audio", "transcript":" hello "}] }});
        assert_eq!(final_input_transcript(&event), Some("hello"));
        assert!(final_input_transcript(&json!({"type":"conversation.item.input_audio_transcription.updated", "transcript":"partial"})).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn silent_microphone_fails_with_device_guidance() {
        let (a, _peer) = tokio::io::duplex(8192);
        let mut client = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let (mic, mut rx) = mpsc::channel(4);
        let (_finish, mut stop) = oneshot::channel();
        let producer = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                if mic.send(vec![0; 96]).await.is_err() {
                    break;
                }
            }
        });
        let err = stream_microphone(&mut client, &mut rx, &mut stop)
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("only silence"));
        producer.abort();
    }

    #[tokio::test]
    async fn shell_can_generate_from_audio_without_any_input_caption() {
        let (a, b) = tokio::io::duplex(8192);
        let mut client = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let (mic, mut rx) = mpsc::channel(16);
        let (finish, mut stop) = oneshot::channel();
        let pcm = vec![0x22; 5120];
        for chunk in pcm.chunks(512) {
            mic.send(chunk.to_vec()).await.unwrap();
        }
        let peer = tokio::spawn(async move {
            let Frame::Event(update) = next(&mut server).await.unwrap() else {
                panic!("expected session.update");
            };
            assert!(
                update
                    .pointer("/session/audio/input/transcription")
                    .is_none()
            );
            assert_eq!(
                update.pointer("/session/turn_detection"),
                Some(&Value::Null)
            );
            send(&mut server, json!({"type":"session.updated"}))
                .await
                .unwrap();
            let Frame::Audio(frame) = next(&mut server).await.unwrap() else {
                panic!("expected PCM")
            };
            assert_eq!(frame.len(), FRAME_BYTES);
            finish.send(()).unwrap();
            let Frame::Audio(tail) = next(&mut server).await.unwrap() else {
                panic!("expected final partial PCM frame")
            };
            assert_eq!([frame, tail].concat(), pcm);
            for expected in [
                "session.update",
                "input_audio_buffer.commit",
                "response.create",
            ] {
                let Frame::Event(event) = next(&mut server).await.unwrap() else {
                    panic!("expected {expected}")
                };
                assert_eq!(event["type"], expected);
            }
            send(
                &mut server,
                json!({"type":"conversation.item.input_audio_transcription.failed"}),
            )
            .await
            .unwrap();
            send(
                &mut server,
                json!({"type":"response.output_audio_transcript.delta","delta":"I heard you."}),
            )
            .await
            .unwrap();
            send(
                &mut server,
                json!({"type":"response.done","response":{"status":"completed"}}),
            )
            .await
            .unwrap();
        });
        configure(&mut client, &VoiceConfig::default())
            .await
            .unwrap();
        let audio = stream_microphone(&mut client, &mut rx, &mut stop)
            .await
            .unwrap();
        let mut recording = finish_microphone(&mut client, &mut rx, audio)
            .await
            .unwrap();
        recording.rewind().unwrap();
        let mut saved = Vec::new();
        recording.read_to_end(&mut saved).unwrap();
        assert_eq!(saved, vec![0x22; 5120]);
        let input = SampleInput {
            instructions: String::new(),
            tools: vec![],
            history: vec![],
            audio_at: Some(0),
        };
        let result = exchange(&mut client, &input, 0, input.audio_at)
            .await
            .unwrap();
        assert_eq!(result.text, "I heard you.");
        assert!(result.input_transcript.is_none());
        drop(client);
        peer.await.unwrap();
    }

    #[tokio::test]
    async fn manual_finish_rejects_a_silent_buffer_even_before_the_watchdog() {
        let (a, _b) = tokio::io::duplex(8192);
        let mut client = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let (mic, mut rx) = mpsc::channel(1);
        mic.send(vec![0; FRAME_BYTES]).await.unwrap();
        let error = finish_microphone(&mut client, &mut rx, MicrophoneAudio::new())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("only silence"));
    }

    #[tokio::test]
    async fn streaming_input_captions_can_be_requested() {
        let (a, b) = tokio::io::duplex(8192);
        let mut client = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let peer = tokio::spawn(async move {
            let Frame::Event(update) = next(&mut server).await.unwrap() else {
                panic!("expected configuration")
            };
            assert_eq!(
                update
                    .pointer("/session/audio/input/transcription/model")
                    .unwrap(),
                "grok-transcribe"
            );
            send(&mut server, json!({"type":"session.updated"}))
                .await
                .unwrap();
        });
        configure(
            &mut client,
            &VoiceConfig {
                live_input_transcription: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        peer.await.unwrap();
    }

    #[test]
    fn interrupted_response_never_returns_buffered_calls() {
        let mut output = SampleOutput::default();
        assert!(
            !collect(
                &mut output,
                json!({"type":"response.function_call_arguments.done",
            "call_id":"call-1","name":"read_file","arguments":"{}"})
            )
            .unwrap()
        );
        assert!(
            collect(
                &mut output,
                json!({"type":"response.done","response":{"status":"cancelled"}})
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn realtime_function_batch_round_trip() {
        let (a, b) = tokio::io::duplex(8192);
        let mut client = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let peer = tokio::spawn(async move {
            let mut requests = vec![];
            for round in 0..2 {
                let mut events = Vec::new();
                loop {
                    let Frame::Event(event) = next(&mut server).await.unwrap() else {
                        panic!("expected event")
                    };
                    let generate = event["type"] == "response.create";
                    events.push(event);
                    if generate {
                        break;
                    }
                }
                requests.push(events);
                if round == 0 {
                    for call_id in ["a", "b"] {
                        send(
                            &mut server,
                            json!({"type":"response.function_call_arguments.done",
                            "call_id":call_id,"name":"read_file","arguments":"{}"}),
                        )
                        .await
                        .unwrap();
                    }
                } else {
                    send(&mut server,json!({"type":"response.output_audio_transcript.delta","delta":"Both read."})).await.unwrap();
                }
                send(
                    &mut server,
                    json!({"type":"response.done","response":{"status":"completed"}}),
                )
                .await
                .unwrap();
            }
            requests
        });
        let mut input = SampleInput {
            instructions: "agent prompt".into(),
            tools: vec![
                json!({"type":"function","name":"read_file","parameters":{"type":"object"}}),
            ],
            history: vec![message("user", "earlier")],
            audio_at: Some(1),
        };
        let output = exchange(&mut client, &input, 0, input.audio_at)
            .await
            .unwrap();
        assert_eq!(output.calls.len(), 2);
        for call in output.calls {
            input
                .history
                .push(function_call(&call.call_id, &call.name, &call.arguments));
        }
        let prefix = input.history.len();
        for id in ["a", "b"] {
            input.history.push(
                json!({"type":"function_call_output","call_id":id,"output":format!("result {id}")}),
            );
        }
        assert_eq!(
            exchange(&mut client, &input, prefix, None)
                .await
                .unwrap()
                .text,
            "Both read."
        );
        let requests = peer.await.unwrap();
        let [first, second] = requests.as_slice() else {
            panic!("expected two rounds")
        };
        let [update, before_audio, commit, generate] = first.as_slice() else {
            panic!("unexpected first round")
        };
        assert_eq!(update["session"]["tools"], json!(input.tools));
        assert_eq!(before_audio["item"], message("user", "earlier"));
        assert_eq!(commit["type"], "input_audio_buffer.commit");
        assert_eq!(generate["type"], "response.create");
        let [_, a, b, _] = second.as_slice() else {
            panic!("expected only the new tool outputs")
        };
        assert_eq!(a["item"]["call_id"], "a");
        assert_eq!(b["item"]["output"], "result b");
    }
}
