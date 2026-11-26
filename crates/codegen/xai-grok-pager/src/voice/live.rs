//! Own the local devices and socket. A sample request can only use the
//! connection that originated its session and prompt.
use crate::app::actions::TaskResult;
use crate::app::agent::AgentId;
use crate::app::app_view::AppView;
use agent_client_protocol as acp;
use std::sync::Arc;
use tokio::sync::{Mutex, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use xai_grok_shell::extensions::live_voice::{SampleRequest, VoiceTurn};
use xai_grok_voice::realtime::{CapturePhase, LOG_TARGET, PendingRecording};
use xai_grok_voice::{SharedVoiceAuth, VoiceConfig, realtime::LiveSession};

pub struct LiveTurn {
    pub agent: AgentId,
    pub session: acp::SessionId,
    pub turn: VoiceTurn,
    pub prompt_id: Option<String>,
    pub finish: Option<oneshot::Sender<()>>,
    pub listening: bool,
    cancel: CancellationToken,
    socket: Arc<Mutex<Option<LiveSession>>>,
}

impl Drop for LiveTurn {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

pub struct Recording {
    pending: Option<PendingRecording>,
    pub(crate) id: String,
    config: VoiceConfig,
    auth: SharedVoiceAuth,
    finish: oneshot::Receiver<()>,
    cancel: CancellationToken,
    socket: Arc<Mutex<Option<LiveSession>>>,
}

impl std::fmt::Debug for Recording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recording")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl LiveTurn {
    pub(crate) fn next_recording(&self, reason: acp::StopReason) -> Option<PendingRecording> {
        let mut socket = self.socket.try_lock().ok()?;
        let session = socket.as_mut()?;
        match reason {
            acp::StopReason::Cancelled => session.take_interruption(),
            acp::StopReason::EndTurn => session.continue_listening(),
            _ => None,
        }
    }

    pub(crate) fn new(
        agent: AgentId,
        session: acp::SessionId,
        config: VoiceConfig,
        auth: SharedVoiceAuth,
        pending: Option<PendingRecording>,
    ) -> (Self, Recording) {
        let (finish_tx, finish) = oneshot::channel();
        let turn = VoiceTurn {
            id: uuid::Uuid::new_v4().to_string(),
            model: config.live_model.clone(),
        };
        let cancel = CancellationToken::new();
        let socket = Arc::new(Mutex::new(None));
        let recording = Recording {
            pending,
            id: turn.id.clone(),
            config,
            auth,
            finish,
            cancel: cancel.clone(),
            socket: socket.clone(),
        };
        (
            Self {
                agent,
                session,
                turn,
                prompt_id: None,
                finish: Some(finish_tx),
                listening: false,
                cancel,
                socket,
            },
            recording,
        )
    }
}

impl Recording {
    pub async fn run(self, mut progress: impl FnMut(CapturePhase)) -> TaskResult {
        let span = tracing::info_span!(target: LOG_TARGET, "record", turn = %self.id);
        let result: Result<(), String> = tokio::select! {
            biased;
            _ = self.cancel.cancelled() => {
                tracing::info!(target: LOG_TARGET, turn = %self.id, "capture cancelled");
                Err("recording cancelled".into())
            },
            result = async {
                if let Some(pending) = self.pending {
                    progress(CapturePhase::Listening);
                    pending.finish(self.finish).await
                } else {
                    LiveSession::record(self.config, self.auth, self.finish, progress).await
                }
            }.instrument(span) => match result {
                Ok(session) => { *self.socket.lock().await = Some(session); Ok(()) }
                Err(err) => Err(format!("{err:#}")),
            }
        };
        if let Err(error) = &result {
            tracing::warn!(target: LOG_TARGET, turn = %self.id, reason = diagnostic_error(error), "capture did not produce a prompt");
        }
        TaskResult::LiveRecorded {
            id: self.id,
            result,
        }
    }
}

pub(crate) fn sample(mut ext: xai_acp_lib::AcpArgs<acp::ExtRequest>, app: &AppView) -> bool {
    let request = serde_json::from_str::<SampleRequest>(ext.request.params.get());
    let Ok(request) = request else {
        tracing::warn!(target: LOG_TARGET, "invalid live sample request");
        let _ = ext.response_tx.send(Err(acp::Error::invalid_params()));
        return false;
    };
    let Some(live) = app.live_voice.as_ref().filter(|live| {
        live.turn.id == request.turn.id
            && live.turn.model == request.turn.model
            && live.session.0.as_ref() == request.session_id.as_str()
            && live.prompt_id.is_some()
    }) else {
        tracing::warn!(target: LOG_TARGET, turn = %request.turn.id, "sample rejected because the live turn is no longer active");
        let _ = ext.response_tx.send(Err(
            acp::Error::invalid_params().data("live voice turn is no longer active")
        ));
        return false;
    };
    let socket = live.socket.clone();
    let cancel = live.cancel.clone();
    let span = tracing::info_span!(target: LOG_TARGET, "sample", turn = %live.turn.id);
    tokio::spawn(async move {
        tracing::info!(target: LOG_TARGET, "pager received shell sample request");
        let result = tokio::select! {
            biased;
            _ = ext.response_tx.closed() => return,
            _ = cancel.cancelled() => Err(anyhow::anyhow!("live voice stopped")),
            result = async {
                let mut guard = socket.try_lock().map_err(|_| anyhow::anyhow!("concurrent voice sample"))?;
                let session = guard.as_mut().ok_or_else(|| anyhow::anyhow!("voice socket closed"))?;
                let output = session.sample(request.input).await?;

                Ok(acp::ExtResponse::new(serde_json::value::to_raw_value(&output)?.into()))
            } => result,
        };
        if let Err(error) = &result {
            tracing::warn!(target: LOG_TARGET, reason = diagnostic_error(&format!("{error:#}")), "sample failed; returning error to shell");
        }
        let _ = ext
            .response_tx
            .send(result.map_err(|e| acp::Error::internal_error().data(format!("{e:#}"))));
    }.instrument(span));
    false
}

// Server error messages can quote the rejected conversation item. parse_event
// already logs the API error code, which suffices for the voice trace.
fn diagnostic_error(error: &str) -> &str {
    error
        .split_once("voice API:")
        .map_or(error, |_| "realtime API error")
}
