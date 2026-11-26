//! Keep socket events and microphone input moving while the device plays a reply.
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::time::timeout;

use super::{BYTES_PER_MS, EVENT_TIMEOUT, RATE};
use crate::audio;

pub(super) type AudioItem = (String, u64);

pub(super) struct AudioPacket {
    pub item: Option<AudioItem>,
    pub pcm: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Playback {
    pub audio_item: Option<AudioItem>,
    pub submitted_bytes: usize,
    reference: VecDeque<i16>,
    item_bytes: usize,
    queued_until: Option<Instant>,
}

impl Playback {
    pub fn submitted(&mut self, item: &Option<AudioItem>, pcm: &[u8]) {
        let bytes = pcm.len();
        self.reference.extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
        // After stalled capture, stale render samples would put AEC behind the speaker.
        let stale = self.reference.len().saturating_sub(RATE as usize / 2);
        self.reference.drain(..stale);
        let now = Instant::now();
        let duration = Duration::from_secs_f64(bytes as f64 / (RATE * 2) as f64);
        self.queued_until = Some(self.queued_until.unwrap_or(now).max(now) + duration);
        if self.audio_item != *item {
            self.audio_item.clone_from(item);
            self.item_bytes = 0;
        }
        self.item_bytes += bytes;
        self.submitted_bytes += bytes;
    }

    pub fn played_ms(&self) -> u64 {
        let duration = Duration::from_secs_f64(self.item_bytes as f64 / (RATE * 2) as f64);
        duration.saturating_sub(self.queued()).as_millis() as u64
    }

    fn queued(&self) -> Duration {
        self.queued_until.map_or(Duration::ZERO, |end| {
            end.saturating_duration_since(Instant::now())
        })
    }
}

pub(super) fn audio_item(event: &Value) -> Option<AudioItem> {
    match event["type"].as_str()? {
        "response.content_part.added"
            if matches!(
                event["part"]["type"].as_str(),
                Some("audio" | "output_audio")
            ) =>
        {
            Some((
                event["item_id"].as_str()?.to_owned(),
                event["content_index"].as_u64().unwrap_or(0),
            ))
        }
        "response.output_item.added"
            if event["item"]["role"] == "assistant" && event["item"]["type"] == "message" =>
        {
            Some((event["item"]["id"].as_str()?.to_owned(), 0))
        }
        _ => None,
    }
}

pub(super) async fn play(
    mut queue: mpsc::UnboundedReceiver<AudioPacket>,
    playback: &Mutex<Playback>,
) -> Result<()> {
    let mut speaker = None;
    while let Some(packet) = queue.recv().await {
        let player = match &mut speaker {
            Some(player) => player,
            None => speaker.insert(audio::Speaker::open(RATE)?),
        };
        for chunk in packet.pcm.chunks(20 * BYTES_PER_MS) {
            // A player pipe can buffer seconds. Pace writes to keep the truncation
            // point close to what was heard, even when the model is far ahead.
            let ahead = playback
                .lock()
                .unwrap()
                .queued()
                .saturating_sub(Duration::from_millis(80));
            if !ahead.is_zero() {
                tokio::time::sleep(ahead).await;
            }
            timeout(EVENT_TIMEOUT, player.write(chunk))
                .await
                .context("waiting for speaker write")??;
            playback.lock().unwrap().submitted(&packet.item, chunk);
        }
    }
    if let Some(player) = speaker {
        timeout(EVENT_TIMEOUT, player.finish())
            .await
            .context("waiting for speaker drain")??;
    }
    Ok(())
}

// AEC3 consumes one 10 ms block of speaker reference for every block of mic
// audio. Clock both from capture callbacks: websocket audio can arrive several
// seconds before the user actually hears it.
const BLOCK: usize = RATE as usize / 100;

struct EchoFilter {
    processor: sonora::AudioProcessing,
    pending: Vec<u8>,
}

impl Default for EchoFilter {
    fn default() -> Self {
        let format = sonora::StreamConfig::new(RATE, 1);
        let processor = sonora::AudioProcessing::builder()
            .config(sonora::Config {
                echo_canceller: Some(Default::default()),
                ..Default::default()
            })
            .capture_config(format)
            .render_config(format)
            .build();
        Self {
            processor,
            pending: Vec::new(),
        }
    }
}

impl EchoFilter {
    fn capture(&mut self, pcm: &[u8], playback: &Mutex<Playback>, flush: bool) -> Result<Vec<u8>> {
        self.pending.extend_from_slice(pcm);
        let bytes = self.pending.len();
        let blocks = if flush {
            bytes.div_ceil(BLOCK * 2)
        } else {
            bytes / (BLOCK * 2)
        };
        if blocks == 0 {
            return Ok(Vec::new());
        }
        self.pending.resize(bytes.max(blocks * BLOCK * 2), 0);
        let mut clean = Vec::with_capacity(blocks * BLOCK * 2);
        for block in self.pending[..blocks * BLOCK * 2].chunks_exact(BLOCK * 2) {
            let mic = std::array::from_fn::<_, BLOCK, _>(|i| {
                i16::from_le_bytes([block[2 * i], block[2 * i + 1]])
            });
            let (render, delay_ms) = {
                let mut state = playback.lock().unwrap();
                let queued_reference =
                    Duration::from_secs_f64(state.reference.len() as f64 / RATE as f64);
                let lead = state.queued().saturating_sub(queued_reference);
                // The oldest reference sample is due at 'lead'. A full microphone
                // block adds 10 ms of capture buffering. AEC3 estimates device delay.
                let delay_ms = (lead.as_millis() + 10).min(500) as i32;
                let render = std::array::from_fn::<_, BLOCK, _>(|_| {
                    state.reference.pop_front().unwrap_or(0)
                });
                (render, delay_ms)
            };
            let mut processed = [0i16; BLOCK];
            self.processor.set_stream_delay_ms(delay_ms)?;
            self.processor.process_render_i16(&render, &mut processed)?;
            self.processor.process_capture_i16(&mic, &mut processed)?;
            clean.extend(processed.into_iter().flat_map(i16::to_le_bytes));
        }
        self.pending.drain(..blocks * BLOCK * 2);
        clean.truncate(bytes);
        Ok(clean)
    }
}

// The server can announce speech several mic callbacks after the first syllable.
// Retain recent microphone audio so the next admitted shell turn includes it.
#[derive(Default)]
pub(super) struct PlaybackInput {
    echo: EchoFilter,
    raw_peak: u16,
    recent: VecDeque<u8>,
    pending: Vec<u8>,
    pub bytes: usize,
    peak: u16,
}

impl PlaybackInput {
    /// Return an echo-cancelled frame for server VAD once the speaker has started.
    pub fn capture(
        &mut self,
        pcm: &[u8],
        playback: &Mutex<Playback>,
        flush: bool,
    ) -> Result<Option<Vec<u8>>> {
        if playback.lock().unwrap().submitted_bytes == 0 {
            return Ok(None);
        }
        let before = self.bytes;
        let clean = self.echo.capture(pcm, playback, flush)?;
        self.push(&clean);
        if tracing::enabled!(target: super::LOG_TARGET, tracing::Level::DEBUG) {
            self.raw_peak = self.raw_peak.max(peak(pcm));
            self.peak = self.peak.max(peak(&clean));
            if self.bytes > 0
                && (before == 0
                    || before / (1000 * BYTES_PER_MS) != self.bytes / (1000 * BYTES_PER_MS))
            {
                tracing::debug!(target: super::LOG_TARGET, mic_ms = self.bytes / BYTES_PER_MS,
                    mic_peak = self.raw_peak, cleaned_peak = self.peak, played_ms = playback.lock().unwrap().played_ms(),
                    "streaming microphone during playback");
                self.raw_peak = 0;
                self.peak = 0;
            }
        }
        Ok(self.packet(flush))
    }

    fn push(&mut self, pcm: &[u8]) {
        self.recent.extend(pcm);
        self.recent
            .drain(..self.recent.len().saturating_sub(2000 * BYTES_PER_MS));
        self.pending.extend_from_slice(pcm);
        self.bytes += pcm.len();
    }

    fn packet(&mut self, flush: bool) -> Option<Vec<u8>> {
        if self.pending.is_empty() || (!flush && self.pending.len() < 40 * BYTES_PER_MS) {
            return None;
        }
        Some(std::mem::take(&mut self.pending))
    }

    pub fn interrupted(self, start_ms: Option<u64>) -> Vec<u8> {
        // Keep the lead-in to the detected onset too: for a one-word
        // interruption its initial consonant can precede the server timestamp.
        let start = start_ms.and_then(|ms| usize::try_from(ms).ok()?.checked_mul(BYTES_PER_MS));
        let keep = start
            .filter(|&pos| pos <= self.bytes)
            .map_or(2000 * BYTES_PER_MS, |pos| {
                (self.bytes - pos).saturating_add(1000 * BYTES_PER_MS)
            });
        self.tail(keep)
    }

    pub fn tail(mut self, bytes: usize) -> Vec<u8> {
        self.recent.drain(..self.recent.len().saturating_sub(bytes));
        self.recent.into()
    }
}

fn peak(pcm: &[u8]) -> u16 {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| i16::from_le_bytes(pair).unsigned_abs())
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retain_the_start_of_speech_and_pending_microphone_audio() {
        let pcm: Vec<u8> = (0..(RATE * 3) as usize)
            .flat_map(|i| (i as i16).to_le_bytes())
            .collect();
        for (offset, keep_ms) in [
            (Some(2130), 1870),
            (None, 2000),
            (Some(9000), 2000),
            (Some(0), 2000),
        ] {
            let mut window = PlaybackInput::default();
            for chunk in pcm.chunks(480) {
                window.push(chunk);
                let _ = window.packet(false);
            }
            assert_eq!(
                window.interrupted(offset),
                pcm[pcm.len() - keep_ms * BYTES_PER_MS..]
            );
        }
    }

    #[test]
    fn echo_cancellation_preserves_double_talk_in_the_next_turn_buffer() {
        // A speaker reaches the microphone through two delayed reflections. Add
        // an independent near-end source halfway through while playback continues.
        let count = RATE as usize * 4;
        let mut rng = 0x1234_5678u32;
        let render: Vec<i16> = (0..count)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((rng >> 17) as i16 - 16384) / 2
            })
            .collect();
        let state = Mutex::new(Playback::default());
        let mut filter = EchoFilter::default();
        let mut echo_energy = 0.0;
        let mut clean_echo_energy = 0.0;
        let mut clean_double_talk = 0.0;
        let mut near_energy = 0.0;
        for (n, reference) in render.chunks_exact(BLOCK).enumerate() {
            let pcm = |v: &[i16]| v.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>();
            {
                let mut device = state.lock().unwrap();
                // Each block is rendered at its simulated 10 ms device deadline.
                device.queued_until = None;
                device.submitted(&None, &pcm(reference));
            }
            let mut mic = [0i16; BLOCK];
            for (i, s) in mic.iter_mut().enumerate() {
                let t = n * BLOCK + i;
                let delayed = |lag| t.checked_sub(lag).map_or(0, |k| render[k]);
                let echo = delayed(3 * BLOCK + 17) / 3 + delayed(6 * BLOCK) / 8;
                let near = if n >= 300 {
                    (5000.0 * (t as f64 * 0.071 + 0.65 * (t as f64 * 0.013).sin()).sin()) as i16
                } else {
                    0
                };
                *s = echo + near;
                if (200..300).contains(&n) {
                    echo_energy += f64::from(echo).powi(2);
                }
                if n >= 320 {
                    near_energy += f64::from(near).powi(2);
                }
            }
            let clean = filter.capture(&pcm(&mic), &state, false).unwrap();
            let power: f64 = clean
                .chunks_exact(2)
                .map(|s| f64::from(i16::from_le_bytes([s[0], s[1]])).powi(2))
                .sum();
            if (200..300).contains(&n) {
                clean_echo_energy += power;
            }
            if n >= 320 {
                clean_double_talk += power;
            }
        }
        assert!(
            clean_echo_energy < echo_energy * 0.1,
            "echo power ratio {}",
            clean_echo_energy / echo_energy
        );
        assert!(
            clean_double_talk > near_energy * 0.1,
            "near-end power ratio {}",
            clean_double_talk / near_energy
        );
    }

    #[test]
    fn the_played_item_advances_only_when_submitted_to_the_device() {
        let mut state = Playback::default();
        let first = Some(("first".into(), 0));
        state.submitted(&first, &[0; 4800]);
        let next = audio_item(&serde_json::json!({"type":"response.content_part.added",
            "item_id":"second","content_index":1,"part":{"type":"output_audio"}}));
        assert_eq!(state.audio_item, first);
        state.submitted(&next, &[0; 960]);
        assert_eq!(state.audio_item, Some(("second".into(), 1)));
        assert!(state.played_ms() <= 20);
        assert_eq!(state.submitted_bytes, 5760);
    }
}
