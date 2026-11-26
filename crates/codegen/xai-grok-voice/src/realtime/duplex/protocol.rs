//! Realtime wire events, session setup, and shell-ordered conversation items.

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::time::timeout;
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

use super::{BYTES_PER_MS, EVENT_TIMEOUT, LOG_TARGET, RATE, SampleInput};
use crate::{SharedVoiceAuth, VoiceConfig, websocket};

#[derive(Clone, Copy)]
pub(super) enum Submission<'a> {
    Buffered,
    Clip(&'a [u8]),
}

pub(super) async fn send<S: AsyncRead + AsyncWrite + Unpin>(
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

pub(super) async fn send_pcm<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    pcm: Vec<u8>,
) -> Result<()> {
    timeout(EVENT_TIMEOUT, ws.send(Message::Binary(pcm.into())))
        .await
        .context("sending microphone audio")??;
    Ok(())
}

pub(super) enum Frame {
    Event(Value),
    Audio(Vec<u8>),
}

pub(super) fn parse_event(text: &str) -> Result<Value> {
    let event: Value = serde_json::from_str(text)?;
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if !kind.ends_with(".delta") && !kind.ends_with(".updated") && kind != "ping" {
        tracing::debug!(target: LOG_TARGET, event = kind, "realtime server event");
    }
    if kind == "error" {
        let code = event.pointer("/error/code").and_then(Value::as_str);
        tracing::warn!(target: LOG_TARGET, code, "realtime API error");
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

pub(super) async fn next<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
) -> Result<Frame> {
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

pub(super) async fn open(
    config: &VoiceConfig,
    auth: &SharedVoiceAuth,
) -> Result<websocket::Socket> {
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

pub(super) async fn configure<S: AsyncRead + AsyncWrite + Unpin>(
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
        json!({
            "type": "session.update",
            "session": {
                "voice": config.live_voice,
                "turn_detection": null,
                "audio": {
                    "input": input,
                    "output": { "format": format, "transport": "binary" }
                }
            }
        }),
    )
    .await?;
    timeout(EVENT_TIMEOUT, async {
        loop {
            if let Frame::Event(event) = next(ws).await?
                && event.get("type").and_then(Value::as_str) == Some("session.updated")
            {
                let transcription_model = event.pointer("/session/audio/input/transcription/model")
                    .or_else(|| event.pointer("/session/input_audio_transcription/model"))
                    .and_then(Value::as_str);
                tracing::debug!(target: LOG_TARGET, transcription_model, "realtime session configured");
                return Ok::<_, anyhow::Error>(());
            }
        }
    })
    .await.context("waiting for session.updated")?
}

pub(super) fn final_input_transcript(event: &Value) -> Option<&str> {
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
        Some("conversation.item.added" | "conversation.item.created")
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

/// The socket contains one admitted audio prompt. A VAD-triggered user item can
/// arrive on the same socket while its interrupted response is being truncated.
#[derive(Default)]
pub(super) struct InputCaption {
    item_id: Option<String>,
    pub(super) text: Option<String>,
}

impl InputCaption {
    fn event_item(event: &Value) -> Option<&str> {
        event["item_id"]
            .as_str()
            .or_else(|| event.pointer("/item/id")?.as_str())
    }

    pub(super) fn observe(&mut self, event: &Value) {
        let item = Self::event_item(event);
        if event["type"] == "input_audio_buffer.committed" && self.item_id.is_none() {
            self.item_id = item.map(str::to_owned);
        }
        if let Some(text) = final_input_transcript(event)
            && self
                .item_id
                .as_deref()
                .zip(item)
                .is_none_or(|(expected, actual)| expected == actual)
        {
            if self.item_id.is_none() {
                self.item_id = item.map(str::to_owned);
            }
            self.text = Some(text.to_owned());
        }
    }

    pub(super) fn observe_after_interrupt(&mut self, event: &Value) {
        if self
            .item_id
            .as_deref()
            .is_some_and(|id| Self::event_item(event) == Some(id))
        {
            self.observe(event);
        }
    }
}

// This socket represents exactly one spoken prompt across its tool rounds.
const CLIP_ITEM_ID: &str = "grok_spoken_input";

#[derive(Debug, thiserror::Error)]
#[error("realtime service did not accept the recorded audio item")]
pub(super) struct ClipNotAccepted;

async fn add_clip<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    pcm: &[u8],
) -> Result<Option<String>> {
    send(
        ws,
        json!({
            "type": "conversation.item.create",
            "item": {
                "id": CLIP_ITEM_ID,
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_audio", "audio": STANDARD.encode(pcm) }]
            }
        }),
    )
    .await?;
    tracing::info!(target: LOG_TARGET, pcm_ms = pcm.len() / BYTES_PER_MS, "completed voice input sent as a conversation item");
    timeout(Duration::from_secs(3), async {
        loop {
            if let Frame::Event(event) = next(ws).await?
                && matches!(event["type"].as_str(), Some("conversation.item.added" | "conversation.item.created"))
                && event.pointer("/item/id").and_then(Value::as_str) == Some(CLIP_ITEM_ID) {
                let has_audio = event["item"]["content"].as_array().is_some_and(|parts| {
                    parts.iter().any(|part| matches!(part["type"].as_str(), Some("input_audio" | "audio")))
                });
                let caption = final_input_transcript(&event).map(str::to_owned);
                tracing::info!(target: LOG_TARGET, has_audio, captioned = caption.is_some(), "completed voice input acknowledged");
                ensure!(has_audio, "realtime service did not retain the recorded audio content");
                return Ok(caption);
            }
        }
    }).await.context("waiting for recorded user item")?
}

pub(super) async fn request_response<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    input: &SampleInput,
    prefix: usize,
    audio: Option<(usize, Submission<'_>)>,
    caption: &mut InputCaption,
) -> Result<()> {
    // PCM is buffered on this socket with server VAD disabled. Committing here puts
    // the audio in its exact history position, after the shell has admitted the turn.
    ensure!(
        prefix <= input.history.len()
            && audio.is_none_or(|(i, _)| (prefix..=input.history.len()).contains(&i)),
        "invalid audio position"
    );
    send(
        ws,
        json!({
            "type": "session.update",
            "session": { "instructions": input.instructions, "tools": input.tools }
        }),
    )
    .await?;
    for idx in prefix..=input.history.len() {
        if let Some((pos, mode)) = audio
            && idx == pos
        {
            *caption = InputCaption::default();
            match mode {
                Submission::Buffered => {
                    send(ws, json!({"type":"input_audio_buffer.commit"})).await?;
                    tracing::info!(target: LOG_TARGET, "input audio commit sent");
                }
                Submission::Clip(pcm) => {
                    caption.text = add_clip(ws, pcm).await.context(ClipNotAccepted)?;
                    caption.item_id = Some(CLIP_ITEM_ID.to_owned());
                }
            }
        }
        if let Some(item) = input.history.get(idx) {
            send(ws, json!({"type":"conversation.item.create", "item":item})).await?;
        }
    }
    send(ws, json!({"type":"response.create"})).await?;
    tracing::info!(target: LOG_TARGET, tools = input.tools.len(), history_added = input.history.len() - prefix, "response requested");
    Ok(())
}
