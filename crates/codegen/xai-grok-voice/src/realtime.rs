//! A realtime socket belongs to one spoken prompt, including all its tool rounds.
//! Only PCM and model protocol live here. The shell supplies the conversation and tools.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Filter the pager and shell trace files to this target to follow a single live turn.
pub const LOG_TARGET: &str = "grok_live";

#[derive(Clone, Copy, Debug)]
pub enum CapturePhase {
    Listening,
    Sending,
}

#[derive(Serialize, Deserialize)]
pub struct SampleInput {
    pub instructions: String,
    pub tools: Vec<Value>,
    pub history: Vec<Value>,
    /// Insertion index of the spoken prompt in the shell-provided history.
    pub audio_at: Option<usize>,
}

#[derive(Default, Serialize, Deserialize)]
pub struct SampleOutput {
    /// Optional caption for history. Response generation never waits for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_transcript: Option<String>,
    /// On interruption, text contains only the confirmed, audible prefix.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
    pub text: String,
    pub calls: Vec<FunctionCall>,
    pub usage: Option<Usage>,
}

#[derive(Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Serialize, Deserialize)]
pub struct FunctionCall {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

pub fn message(role: &str, text: &str) -> Value {
    let kind = if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    };
    json!({"type":"message","role":role,"content":[{"type":kind,"text":text}]})
}

pub fn function_call(id: &str, name: &str, arguments: &str) -> Value {
    json!({"type":"function_call","call_id":id,"name":name,"arguments":arguments})
}

#[cfg(feature = "audio")]
mod duplex;
#[cfg(feature = "audio")]
pub use duplex::{LiveSession, PendingRecording};

#[cfg(not(feature = "audio"))]
pub struct PendingRecording;
#[cfg(not(feature = "audio"))]
impl PendingRecording {
    pub async fn finish(
        self,
        _: tokio::sync::oneshot::Receiver<()>,
    ) -> anyhow::Result<LiveSession> {
        anyhow::bail!("audio support is unavailable in this build")
    }
}

// The pager also builds without audio on CI.
#[cfg(not(feature = "audio"))]
pub struct LiveSession;
#[cfg(not(feature = "audio"))]
impl LiveSession {
    pub fn take_interruption(&mut self) -> Option<PendingRecording> {
        None
    }
    pub fn continue_listening(&mut self) -> Option<PendingRecording> {
        None
    }
    pub async fn record(
        _: crate::VoiceConfig,
        _: crate::SharedVoiceAuth,
        _: tokio::sync::oneshot::Receiver<()>,
        _: impl FnMut(CapturePhase),
    ) -> anyhow::Result<Self> {
        anyhow::bail!("audio support is unavailable in this build")
    }
    pub async fn sample(&mut self, _: SampleInput) -> anyhow::Result<SampleOutput> {
        anyhow::bail!("audio support is unavailable in this build")
    }
}
