//! Capture until the user pauses or submits, including while the next socket connects.

use std::io::Write;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

use super::protocol::{parse_event, send_pcm};
use super::{BYTES_PER_MS, FRAME_BYTES, LOG_TARGET, RATE, RecordedAudio};

const MIC_TIMEOUT: Duration = Duration::from_secs(12);
const MIN_SPEECH_SAMPLES: usize = RATE as usize / 8;
const END_SILENCE_SAMPLES: usize = RATE as usize;

// Manual protocol commit keeps response generation behind the shell's prompt
// hooks. Detect the pause locally so responding does not require a keypress.
#[derive(Default)]
struct SpeechEndpoint {
    voiced: usize,
    quiet: usize,
    speech_rms: u32,
    awaiting_fresh_speech: bool,
    peak: u16,
}

impl SpeechEndpoint {
    fn confirm_speech(&mut self) {
        // The recognizer can hear a soft voice below the local onset threshold.
        self.voiced = self.voiced.max(MIN_SPEECH_SAMPLES);
        self.quiet = 0;
    }

    fn observe(&mut self, pcm: &[u8]) -> bool {
        let count = pcm.len() / 2;
        if count == 0 {
            return false;
        }
        let mut energy = 0u64;
        for &pair in pcm.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(pair).unsigned_abs();
            self.peak = self.peak.max(sample);
            energy += u64::from(sample).pow(2);
        }
        let rms = (energy / count as u64).isqrt() as u32;
        // A fan or open laptop speakers can keep room noise above the fixed onset
        // threshold. Once speech is established, accept a pause relative to its level.
        let threshold = if self.voiced >= MIN_SPEECH_SAMPLES {
            (self.speech_rms / 5).clamp(260, 1200)
        } else {
            260
        };
        if rms > threshold {
            self.awaiting_fresh_speech = false;
            self.speech_rms = self.speech_rms.max(rms);
            self.voiced += count;
            self.quiet = 0;
        } else {
            self.quiet += count;
            if self.quiet >= END_SILENCE_SAMPLES && self.voiced < MIN_SPEECH_SAMPLES {
                self.voiced = 0;
                self.speech_rms = 0;
            }
        }
        self.voiced >= MIN_SPEECH_SAMPLES && self.quiet >= END_SILENCE_SAMPLES
    }
}

pub(super) struct MicrophoneAudio {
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
            send_pcm(ws, frame).await?;
        }
        Ok(())
    }
}

pub(super) async fn stream_microphone<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    rx: &mut mpsc::Receiver<Vec<u8>>,
    finish: &mut oneshot::Receiver<()>,
) -> Result<MicrophoneAudio> {
    stream_remaining(
        ws,
        rx,
        finish,
        MicrophoneAudio::new(),
        SpeechEndpoint::default(),
    )
    .await
}

async fn stream_remaining<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    rx: &mut mpsc::Receiver<Vec<u8>>,
    finish: &mut oneshot::Receiver<()>,
    mut audio: MicrophoneAudio,
    mut endpoint: SpeechEndpoint,
) -> Result<MicrophoneAudio> {
    let start = tokio::time::Instant::now();
    let mut last_chunk = start;
    let interval = Duration::from_secs(3);
    let mut report = tokio::time::interval_at(start + interval, interval);
    report.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut saw_partial = false;
    loop {
        tokio::select! {
            biased;
            done = &mut *finish => {
                done.context("recording cancelled")?;
                for chunk in captured_tail(rx) {
                    audio.append(ws, &chunk).await?;
                }
                tracing::info!(target: LOG_TARGET, reason = "manual", pcm_bytes = audio.bytes, peak = endpoint.peak, "microphone stopped");
                break
            }
            _ = report.tick() => {
                tracing::debug!(target: LOG_TARGET, pcm_bytes = audio.bytes, peak = endpoint.peak,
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
                    if !saw_partial && !endpoint.awaiting_fresh_speech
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

// F8 and the mic callbacks have independent channels. Consume only the callbacks
// already waiting when the keypress is handled; the device stays open for the reply.
fn captured_tail(rx: &mut mpsc::Receiver<Vec<u8>>) -> impl Iterator<Item = Vec<u8>> + '_ {
    (0..rx.len()).map_while(|_| rx.try_recv().ok())
}

pub(super) async fn flush_microphone<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    audio: MicrophoneAudio,
) -> Result<tempfile::SpooledTempFile> {
    ensure!(audio.bytes > 0, "no microphone audio captured");
    ensure!(
        audio.has_signal,
        "microphone supplied only silence; check the selected input device"
    );
    if !audio.pending.is_empty() {
        send_pcm(ws, audio.pending).await?;
    }
    tracing::info!(target: LOG_TARGET, pcm_bytes = audio.bytes, "audio ready for shell turn");
    Ok(audio.recording)
}

pub(super) async fn capture_next<S: AsyncRead + AsyncWrite + Unpin>(
    connect: impl std::future::Future<Output = Result<WebSocketStream<S>>>,
    rx: &mut mpsc::Receiver<Vec<u8>>,
    mut seed: Vec<u8>,
    confirmed: bool,
    finish: &mut oneshot::Receiver<()>,
) -> Result<(WebSocketStream<S>, RecordedAudio)> {
    // The tail of ordinary playback can still produce a partial caption. Wait
    // for mic activity after that tail before a caption can establish new speech.
    let mut endpoint = SpeechEndpoint {
        awaiting_fresh_speech: !confirmed && seed.iter().any(|&byte| byte != 0),
        ..Default::default()
    };
    if confirmed {
        endpoint.observe(&seed);
        endpoint.confirm_speech();
    }
    let mut ended = false;
    let mut ws = {
        let connect = timeout(Duration::from_secs(15), connect);
        tokio::pin!(connect);
        loop {
            tokio::select! {
                biased;
                connected = &mut connect => break connected.context("connecting next voice turn")??,
                result = &mut *finish, if !ended => {
                    result.context("recording cancelled")?;
                    for chunk in captured_tail(rx) {
                        seed.extend(chunk);
                    }
                    ended = true;
                }
                chunk = rx.recv(), if !ended => {
                    let chunk = chunk.context("microphone disconnected")?;
                    ended = endpoint.observe(&chunk);
                    seed.extend(chunk);
                }
            }
        }
    };
    tracing::info!(target: LOG_TARGET, buffered_ms = seed.len() / BYTES_PER_MS, interrupted = confirmed,
        utterance_ended = ended, "next voice input ready");
    if ended {
        ensure!(
            seed.iter().any(|&b| b != 0),
            "microphone supplied only silence; check the selected input device"
        );
        return Ok((ws, RecordedAudio::Clip(seed)));
    }
    let mut audio = MicrophoneAudio::new();
    audio.append(&mut ws, &seed).await?;
    let audio = stream_remaining(&mut ws, rx, finish, audio, endpoint).await?;
    let recording = flush_microphone(&mut ws, audio).await?;
    Ok((ws, RecordedAudio::Streamed(recording)))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
