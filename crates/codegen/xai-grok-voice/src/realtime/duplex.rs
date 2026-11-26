//! One socket holds the admitted spoken prompt and its subsequent tool rounds.

mod capture;
mod playback;
mod protocol;
mod response;
#[cfg(test)]
mod tests;

use std::io::{Read, Seek};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio_util::task::AbortOnDropHandle;

use super::{CapturePhase, LOG_TARGET, SampleInput, SampleOutput, function_call, message};
use crate::{SharedVoiceAuth, VoiceConfig, audio, websocket};
use capture::{capture_next, flush_microphone, stream_microphone};
use protocol::{ClipNotAccepted, Submission, open, send_pcm};
use response::ResponseOutcome;

const RATE: u32 = 24_000;
const BYTES_PER_MS: usize = RATE as usize * size_of::<i16>() / 1000;
const FRAME_MS: usize = 100;
const FRAME_BYTES: usize = BYTES_PER_MS * FRAME_MS;
const EVENT_TIMEOUT: Duration = Duration::from_secs(60);

struct Microphone {
    _device: audio::CaptureHandle,
    rx: mpsc::Receiver<Vec<u8>>,
}

/// The microphone is already capturing the next utterance while the shell closes the previous turn.
pub struct PendingRecording {
    finish: oneshot::Sender<()>,
    task: AbortOnDropHandle<Result<LiveSession>>,
}

impl PendingRecording {
    /// Wait for the end of speech or a manual submission. Dropping this handle stops capture.
    pub async fn finish(self, finish: oneshot::Receiver<()>) -> Result<LiveSession> {
        let Self {
            finish: stop,
            mut task,
        } = self;
        tokio::select! {
            result = &mut task => result?,
            result = finish => {
                result.context("recording cancelled")?;
                let _ = stop.send(());
                task.await?
            }
        }
    }
}

// Audio captured before a new socket is ready is already a complete user item.
// Ordinary speech streams to the socket and is committed after shell admission.
enum RecordedAudio {
    Streamed(tempfile::SpooledTempFile),
    Clip(Vec<u8>),
}

impl RecordedAudio {
    fn submission(&self) -> Submission<'_> {
        match self {
            Self::Streamed(_) => Submission::Buffered,
            Self::Clip(pcm) => Submission::Clip(pcm),
        }
    }

    async fn restore_stream(&mut self, ws: &mut websocket::Socket) -> Result<()> {
        if let Self::Streamed(recording) = self {
            recording.rewind()?;
            let mut frame = vec![0; FRAME_BYTES];
            loop {
                let count = recording.read(&mut frame)?;
                if count == 0 {
                    break;
                }
                send_pcm(ws, frame[..count].to_vec()).await?;
            }
        }
        Ok(())
    }
}

/// Carries native audio and incremental history across the tool rounds of one spoken prompt.
pub struct LiveSession {
    mic: Option<Microphone>,
    interrupted: Option<PendingRecording>,
    mic_tail: Vec<u8>,
    config: VoiceConfig,
    auth: SharedVoiceAuth,
    ws: websocket::Socket,
    history: Vec<Value>,
    audio_at: Option<usize>,
    // Retain the original in case the shell compacts history between tool rounds.
    recording: RecordedAudio,
    caption: protocol::InputCaption,
    caption_delivered: bool,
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
        progress(CapturePhase::Sending);
        let recording = flush_microphone(&mut ws, audio).await?;
        Ok(Self::from_recording(
            config,
            auth,
            ws,
            RecordedAudio::Streamed(recording),
            Microphone {
                _device: capture,
                rx,
            },
        ))
    }

    fn from_recording(
        config: VoiceConfig,
        auth: SharedVoiceAuth,
        ws: websocket::Socket,
        recording: RecordedAudio,
        mic: Microphone,
    ) -> Self {
        Self {
            mic: Some(mic),
            interrupted: None,
            mic_tail: Vec::new(),
            config,
            auth,
            ws,
            history: Vec::new(),
            audio_at: None,
            recording,
            caption: protocol::InputCaption::default(),
            caption_delivered: false,
        }
    }

    pub fn take_interruption(&mut self) -> Option<PendingRecording> {
        self.interrupted.take()
    }

    pub fn continue_listening(&mut self) -> Option<PendingRecording> {
        let seed = std::mem::take(&mut self.mic_tail);
        self.next_recording(seed, false)
    }

    fn next_recording(&mut self, seed: Vec<u8>, confirmed: bool) -> Option<PendingRecording> {
        let mic = self.mic.take()?;
        let (finish, stop) = oneshot::channel();
        let task = tokio::spawn(Self::record_next(
            self.config.clone(),
            self.auth.clone(),
            mic,
            seed,
            confirmed,
            stop,
        ));
        Some(PendingRecording {
            finish,
            task: AbortOnDropHandle::new(task),
        })
    }

    /// Open the next turn while the interrupted shell turn is unwinding. Keep
    /// consuming mic callbacks during the handshake so it cannot clip the onset.
    async fn record_next(
        config: VoiceConfig,
        auth: SharedVoiceAuth,
        mut mic: Microphone,
        seed: Vec<u8>,
        confirmed: bool,
        mut finish: oneshot::Receiver<()>,
    ) -> Result<Self> {
        let (ws, recording) = capture_next(
            open(&config, &auth),
            &mut mic.rx,
            seed,
            confirmed,
            &mut finish,
        )
        .await?;
        Ok(Self::from_recording(config, auth, ws, recording, mic))
    }

    pub async fn sample(&mut self, input: SampleInput) -> Result<SampleOutput> {
        let first = self.audio_at.is_none() && self.history.is_empty();
        let reset = !input.history.starts_with(&self.history)
            || (!first && self.audio_at != input.audio_at);
        if reset {
            self.ws = open(&self.config, &self.auth).await?;
            self.history.clear();
            self.recording.restore_stream(&mut self.ws).await?;
        }
        // Compaction can replace the original user item with a summary. Keep its
        // surviving context and put the original audio after it on the fresh socket.
        let commit_at = (first || reset).then_some(input.audio_at.unwrap_or(input.history.len()));
        let mic = self
            .mic
            .as_mut()
            .context("voice turn already interrupted")?;
        // Input may have accumulated while the shell ran a tool or awaited approval.
        for _ in 0..mic.rx.len() {
            let _ = mic.rx.try_recv();
        }
        let submission = commit_at.map(|pos| (pos, self.recording.submission()));
        let request = protocol::request_response(
            &mut self.ws,
            &input,
            self.history.len(),
            submission,
            &mut self.caption,
        )
        .await;
        if let Err(error) = request {
            let Some((pos, Submission::Clip(pcm))) = submission else {
                return Err(error);
            };
            if !error.is::<ClipNotAccepted>() {
                return Err(error);
            }
            // A gateway can reject inline audio. Only retry before response.create,
            // so model inference and tool execution cannot be repeated.
            tracing::warn!(target: LOG_TARGET, pcm_ms = pcm.len() / BYTES_PER_MS,
                "replaying unacknowledged audio on a fresh socket");
            self.ws = open(&self.config, &self.auth).await?;
            let mut pace = tokio::time::interval(Duration::from_millis(FRAME_MS as u64));
            pace.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            for frame in pcm.chunks(FRAME_BYTES) {
                pace.tick().await;
                send_pcm(&mut self.ws, frame.to_vec()).await?;
            }
            protocol::request_response(
                &mut self.ws,
                &input,
                0,
                Some((pos, Submission::Buffered)),
                &mut self.caption,
            )
            .await?;
        }
        let mut output =
            match response::play_response(&mut self.ws, &mut mic.rx, &mut self.caption).await? {
                ResponseOutcome::Complete(output, tail) => {
                    self.mic_tail = tail;
                    output
                }
                ResponseOutcome::Interrupted { seed, response } => {
                    // Capture the new utterance immediately, including during truncation of the old one.
                    self.interrupted = self.next_recording(seed, true);
                    response::stop_response(&mut self.ws, response, &mut self.caption).await
                }
            };
        if !self.caption_delivered {
            output.input_transcript = self.caption.text.take();
            self.caption_delivered = output.input_transcript.is_some();
        }
        if output.interrupted {
            return Ok(output);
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
