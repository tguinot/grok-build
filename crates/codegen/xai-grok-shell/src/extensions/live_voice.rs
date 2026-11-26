//! The reverse request samples one response on the initiating pager's realtime
//! connection. Tool execution and prompt history stay in the usual shell turn.
use agent_client_protocol as acp;
use serde::{Deserialize, Serialize};
use xai_grok_voice::realtime::SampleInput;

pub const SAMPLE_METHOD: &str = "x.ai/live_voice/sample";
pub const CAPTION_META: &str = "x.ai/live_voice/caption";
pub use xai_grok_sampling_types::conversation::VOICE_MESSAGE_LABEL as VOICE_LABEL;
const META: &str = "x.ai/live_voice";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceTurn {
    pub id: String,
    pub model: String,
}

impl VoiceTurn {
    pub fn prompt(&self) -> acp::ContentBlock {
        // Audio is already streaming on the originating pager's authenticated socket.
        let meta = serde_json::json!({(META):self});
        acp::ContentBlock::ResourceLink(
            acp::ResourceLink::new(VOICE_LABEL, self.uri())
                .mime_type("audio/pcm")
                .meta(meta.as_object().cloned()),
        )
    }

    fn uri(&self) -> String {
        format!("grok-live://turn/{}", self.id)
    }

    pub fn from_prompt(blocks: &[acp::ContentBlock]) -> Option<Self> {
        let [acp::ContentBlock::ResourceLink(link)] = blocks else {
            return None;
        };
        let turn: Self = serde_json::from_value(link.meta.as_ref()?.get(META)?.clone()).ok()?;
        (link.uri == turn.uri() && !turn.id.is_empty() && !turn.model.is_empty()).then_some(turn)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SampleRequest {
    pub session_id: String,
    pub turn: VoiceTurn,
    pub input: SampleInput,
}
