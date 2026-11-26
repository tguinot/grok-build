//! Drive speaker playback, microphone input, and the server concurrently until
//! the response is fully heard or xAI detects another utterance.

use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

use super::playback::{AudioItem, AudioPacket, Playback, PlaybackInput, audio_item, play};
use super::protocol::{Frame, InputCaption, next, send, send_pcm};
use super::{BYTES_PER_MS, EVENT_TIMEOUT, LOG_TARGET, SampleOutput};
use crate::realtime::FunctionCall;

const MAX_QUEUED_BYTES: usize = 32 * 1024 * 1024;

pub(super) enum ResponseOutcome {
    Complete(SampleOutput, Vec<u8>),
    Interrupted {
        seed: Vec<u8>,
        response: InterruptedResponse,
    },
}

/// Snapshot the device cursor at speech onset, before connecting the next turn.
pub(super) struct InterruptedResponse {
    pub(super) response_id: Option<String>,
    pub(super) generating: bool,
    pub(super) audio_item: Option<AudioItem>,
    pub(super) played_ms: u64,
}

pub(super) async fn stop_response<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    response: InterruptedResponse,
    caption: &mut InputCaption,
) -> SampleOutput {
    let mut output = SampleOutput {
        interrupted: true,
        ..Default::default()
    };
    let played_ms = response.played_ms;
    tracing::info!(target: LOG_TARGET, played_ms, generating = response.generating, "user interrupted live response");
    let cleanup = async {
        if response.generating {
            let mut cancel = json!({"type":"response.cancel"});
            if let Some(id) = response.response_id {
                cancel["response_id"] = id.into();
            }
            send(ws, cancel).await?;
            tracing::debug!(target: LOG_TARGET, "response.cancel sent");
        }
        if let Some((id, index)) = response.audio_item {
            send(
                ws,
                json!({
                    "type": "conversation.item.truncate",
                    "item_id": id,
                    "content_index": index,
                    "audio_end_ms": played_ms
                }),
            )
            .await?;
            tracing::debug!(target: LOG_TARGET, played_ms, "conversation.item.truncate sent");
            // Only xAI's truncated caption is safe to keep. Discard buffered calls,
            // old audio, and full-length transcript deltas even if they arrive late.
            loop {
                let frame = ws.next().await.context("voice socket closed")??;
                let Message::Text(raw) = frame else { continue };
                let event: Value = serde_json::from_str(&raw)?;
                caption.observe_after_interrupt(&event);
                if event["type"] == "conversation.item.truncated"
                    && event["item_id"] == id
                    && event["content_index"].as_u64() == Some(index)
                {
                    output.text = event["transcript"].as_str().unwrap_or_default().to_owned();
                    tracing::debug!(target: LOG_TARGET, caption_bytes = output.text.len(), "truncation confirmed");
                    break;
                }
            }
        }
        Ok::<(), anyhow::Error>(())
    };
    if !matches!(
        timeout(Duration::from_millis(500), cleanup).await,
        Ok(Ok(()))
    ) {
        tracing::debug!(target: LOG_TARGET, "interrupted socket closed without truncation confirmation");
    }
    // The next utterance already has its own socket. Release the old response
    // even if xAI could not acknowledge truncation before the cleanup deadline.
    let _ = timeout(Duration::from_millis(100), ws.close(None)).await;
    output
}

pub(super) async fn play_response<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    mic: &mut mpsc::Receiver<Vec<u8>>,
    caption: &mut InputCaption,
) -> Result<ResponseOutcome> {
    let playback = Mutex::new(Playback::default());
    let (speaker, queue) = mpsc::unbounded_channel();
    receive_response(ws, mic, caption, &playback, speaker, play(queue, &playback)).await
}

#[derive(Default, PartialEq, Eq)]
enum Generation {
    #[default]
    InProgress,
    Complete,
    Cancelled,
}

#[derive(Default)]
struct Reply {
    id: Option<String>,
    generation: Generation,
    item: Option<AudioItem>,
    output: SampleOutput,
}

impl Reply {
    fn observe(&mut self, event: Value, waiting_for_onset: bool) -> Result<()> {
        // The model can finish long before the speaker. Late deltas and calls from
        // this or another response must never be added to the completed sample.
        let response_id = event["response_id"]
            .as_str()
            .or_else(|| event.pointer("/response/id")?.as_str());
        if let Some(id) = response_id {
            if self.id.as_deref().is_some_and(|active| active != id) {
                return Ok(());
            }
            if self.id.is_none() {
                self.id = Some(id.to_owned());
            }
        }
        if waiting_for_onset
            && event["type"] == "response.done"
            && event["response"]["status"] == "cancelled"
        {
            // Some servers send cancellation before the VAD event.
            self.generation = Generation::Cancelled;
        } else {
            if let Some(item) = audio_item(&event) {
                self.item = Some(item);
            }
            if collect(&mut self.output, event)? {
                self.generation = Generation::Complete;
            }
        }
        Ok(())
    }

    fn interrupt(self, playback: &Playback) -> InterruptedResponse {
        InterruptedResponse {
            response_id: self.id,
            generating: self.generation == Generation::InProgress,
            audio_item: playback.audio_item.clone(),
            played_ms: playback.played_ms(),
        }
    }
}

// Read the socket during both device writes and the final speaker drain.
// Returning on speech_started drops the playout future and its speaker helper.
pub(super) async fn receive_response<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    mic: &mut mpsc::Receiver<Vec<u8>>,
    caption: &mut InputCaption,
    playback: &Mutex<Playback>,
    speaker: mpsc::UnboundedSender<AudioPacket>,
    playout: impl std::future::Future<Output = Result<()>>,
) -> Result<ResponseOutcome> {
    let mut speaker = Some(speaker);
    tokio::pin!(playout);
    let mut reply = Reply::default();
    let mut output_bytes = 0usize;
    let mut input = PlaybackInput::default();
    let mut drained = false;
    let mut deadline = tokio::time::Instant::now() + EVENT_TIMEOUT;
    loop {
        tokio::select! {
            result = &mut playout, if !drained => {
                result?;
                drained = true;
                if let Some(pcm) = input.capture(&[], playback, true)? {
                    send_pcm(ws, pcm).await?;
                }
                // Clear uncommitted mic audio before the socket can be reused for tools.
                // The ack orders any final speech_started ahead of returning to the shell.
                send(ws, json!({"type":"session.update","session":{"turn_detection":null}})).await?;
                send(ws, json!({"type":"input_audio_buffer.clear"})).await?;
                deadline = tokio::time::Instant::now() + EVENT_TIMEOUT;
            }
            chunk = mic.recv(), if !drained => {
                let chunk = chunk.context("microphone disconnected during live response")?;
                if let Some(pcm) = input.capture(&chunk, playback, false)? {
                    send_pcm(ws, pcm).await?;
                }
            }
            incoming = next(ws) => {
                let frame = incoming.context("waiting for realtime response event")?;
                if matches!(&frame, Frame::Event(event) if event["type"] == "ping") {
                    continue;
                }
                if reply.generation == Generation::InProgress {
                    deadline = tokio::time::Instant::now() + EVENT_TIMEOUT;
                }
                match frame {
                    Frame::Audio(pcm) => {
                        let Some(tx) = &speaker else { continue };
                        if pcm.is_empty() || reply.generation != Generation::InProgress {
                            continue;
                        }
                        if output_bytes == 0 {
                            // The shell has admitted the prompt. Listen for interruptions only during playback.
                            let vad = json!({
                                "type": "server_vad",
                                "threshold": 0.5,
                                "prefix_padding_ms": 300,
                                "silence_duration_ms": 400
                            });
                            send(ws, json!({"type":"session.update","session":{"turn_detection":vad}})).await?;
                            tracing::debug!(target: LOG_TARGET, "enabled server VAD for playback");
                        }
                        output_bytes += pcm.len();
                        let submitted = playback.lock().unwrap().submitted_bytes;
                        ensure!(output_bytes.saturating_sub(submitted) <= MAX_QUEUED_BYTES, "realtime audio exceeded the playback buffer");
                        tx.send(AudioPacket { item: reply.item.clone(), pcm })
                            .map_err(|_| anyhow::anyhow!("speaker stopped during live response"))?;
                    }
                    Frame::Event(event) => match event["type"].as_str() {
                        Some("input_audio_buffer.speech_started") if input.bytes > 0 => {
                            let start_ms = event["audio_start_ms"].as_u64();
                            input.capture(&[], playback, true)?;
                            let seed = input.interrupted(start_ms);
                            let response = reply.interrupt(&playback.lock().unwrap());
                            tracing::info!(target: LOG_TARGET, start_ms, buffered_ms = seed.len() / BYTES_PER_MS,
                                played_ms = response.played_ms, "server detected speech during playback");
                            return Ok(ResponseOutcome::Interrupted { seed, response });
                        }
                        Some("input_audio_buffer.cleared") if drained => break,
                        Some(kind) if kind.starts_with("response.") && reply.generation == Generation::InProgress => {
                            reply.observe(event, input.bytes > 0)?;
                            match reply.generation {
                                Generation::InProgress => {}
                                Generation::Cancelled => deadline = tokio::time::Instant::now() + Duration::from_secs(2),
                                Generation::Complete if output_bytes == 0 => break,
                                Generation::Complete => { speaker.take(); }
                            }
                        }
                        _ => caption.observe(&event),
                    },
                }
            }
            _ = tokio::time::sleep_until(deadline), if speaker.is_some() || drained => {
                if reply.generation == Generation::Cancelled {
                    bail!("voice response cancelled without a speech-start event");
                }
                bail!("timed out waiting for realtime response event");
            }
        }
    }
    let output = reply.output;
    ensure!(
        output_bytes > 0 || !output.text.is_empty() || !output.calls.is_empty(),
        "empty voice response"
    );
    tracing::info!(target: LOG_TARGET, output_bytes, text_bytes = output.text.len(),
        calls = output.calls.len(), mic_ms = input.bytes / BYTES_PER_MS, "response completed; playback drained");
    // A word can straddle the transition to the next recording.
    Ok(ResponseOutcome::Complete(
        output,
        input.tail(300 * BYTES_PER_MS),
    ))
}

pub(super) fn collect(output: &mut SampleOutput, event: Value) -> Result<bool> {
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
