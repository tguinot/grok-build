use agent_client_protocol::StopReason;
use xai_grok_voice::realtime::PendingRecording;

use super::queue::dispatch_drain_queue;
use crate::app::actions::Effect;
use crate::app::agent::AgentId;
use crate::app::app_view::AppView;
use crate::voice::live::LiveTurn;

pub(super) fn toggle(app: &mut AppView) -> Vec<Effect> {
    if let Some(live) = app.live_voice.take() {
        app.show_toast("Live voice off");
        if live.prompt_id.is_some()
            && app.active_view.agent_id() == Some(live.agent)
            && app
                .agents
                .get(&live.agent)
                .is_some_and(|agent| agent.session.current_prompt_id == live.prompt_id)
        {
            return super::turn::dispatch_cancel_turn(app);
        }
        return vec![];
    }
    start(app)
}

pub(super) fn finish_recording(app: &mut AppView) -> Vec<Effect> {
    if let Some(live) = &mut app.live_voice
        && let Some(finish) = live.finish.take()
    {
        let _ = finish.send(());
        live.listening = false;
        app.show_toast("Sending voice message…");
    }
    vec![]
}

pub(super) fn start(app: &mut AppView) -> Vec<Effect> {
    start_recording(app, None)
}

/// Remove the matching turn before the prompt handler clears its cancellation state.
pub(super) fn take_completed(
    app: &mut AppView,
    agent_id: AgentId,
    prompt_id: Option<&str>,
) -> Option<LiveTurn> {
    let id = prompt_id?;
    let live = app
        .live_voice
        .take_if(|live| live.agent == agent_id && live.prompt_id.as_deref() == Some(id))?;
    let agent = app.agents.get(&agent_id)?;
    if agent.session.state.is_cancelling() || agent.is_rewound_prompt(id) {
        return None;
    }
    Some(live)
}

pub(super) fn resume(app: &mut AppView, live: LiveTurn, reason: StopReason) -> Vec<Effect> {
    if app.active_view.agent_id() != Some(live.agent)
        || app
            .agents
            .get(&live.agent)
            .and_then(|agent| agent.session.session_id.as_ref())
            != Some(&live.session)
    {
        return vec![];
    }
    let pending = live.next_recording(reason);
    match reason {
        StopReason::EndTurn => start_recording(app, pending),
        StopReason::Cancelled if pending.is_some() => start_recording(app, pending),
        _ => vec![],
    }
}

fn start_recording(app: &mut AppView, pending: Option<PendingRecording>) -> Vec<Effect> {
    if super::ctx::refuse_withheld(app, xai_grok_config::Capability::Voice)
        || !app.voice_can_start_pipeline()
    {
        return vec![];
    }
    if app.is_voice_tier_restricted() {
        return super::voice::open_voice_tier_upsell(app);
    }
    let Some(id) = app.active_view.agent_id() else {
        return vec![];
    };
    let Some(agent) = app.agents.get(&id) else {
        return vec![];
    };
    let Some(session) = agent.session.session_id.clone() else {
        app.show_toast("Start a session before using live voice.");
        return vec![];
    };
    if agent.session.state.is_busy()
        || !agent.session.pending_prompts.is_empty()
        || !agent.shared_queue.is_empty()
    {
        app.show_toast("Finish the current turn before starting live voice.");
        return vec![];
    }
    let Some(auth) = app.voice_auth.clone() else {
        app.show_toast("Sign in to start live voice.");
        return vec![];
    };
    app.voice_reset();
    let listening = pending.is_some();
    let (turn, recording) = LiveTurn::new(id, session, app.voice_config.clone(), auth, pending);
    tracing::info!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %turn.turn.id, "starting live turn");
    app.show_toast(if listening {
        "Listening…"
    } else {
        "Connecting live voice…"
    });
    app.live_voice = Some(turn);
    vec![Effect::RecordLive(recording)]
}

pub(super) fn recorded(app: &mut AppView, id: String, result: Result<(), String>) -> Vec<Effect> {
    let Some(live) = app.live_voice.as_mut().filter(|live| live.turn.id == id) else {
        tracing::debug!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %id, "discarded result from a previous recording");
        return vec![];
    };
    live.listening = false;
    live.finish.take();
    if let Err(error) = result {
        if let Some(agent) = app.agents.get_mut(&live.agent) {
            agent
                .scrollback
                .push_block(crate::scrollback::block::RenderBlock::system(format!(
                    "Live voice stopped: {error}"
                )));
        }
        app.live_voice = None;
        return vec![];
    }
    let Some(agent) = app.agents.get_mut(&live.agent) else {
        app.live_voice = None;
        return vec![];
    };
    if app.active_view.agent_id() != Some(live.agent)
        || agent.session.session_id.as_ref() != Some(&live.session)
        || agent.session.state.is_busy()
        || !agent.session.pending_prompts.is_empty()
        || !agent.shared_queue.is_empty()
    {
        app.live_voice = None;
        tracing::warn!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %id, "recording discarded because the session changed or became busy");
        app.show_toast("Session changed while recording. Voice request discarded.");
        return vec![];
    }
    agent.release_hook_block_hold();
    let row_id = agent
        .session
        .enqueue_prompt(xai_grok_shell::extensions::live_voice::VOICE_LABEL.to_owned());
    if let Some(row) = agent.session.pending_prompts.back_mut() {
        row.wire_blocks = Some(vec![live.turn.prompt()]);
    }
    let agent_id = live.agent;
    let effects = dispatch_drain_queue(app);
    if let Some(prompt_id) = effects.iter().find_map(|e| match e {
        Effect::SendPromptBlocks { prompt_id, .. } => Some(prompt_id.clone()),
        _ => None,
    }) {
        if let Some(live) = &mut app.live_voice {
            tracing::info!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %id, %prompt_id, "spoken prompt dispatched");
            live.prompt_id = Some(prompt_id);
        }
    } else {
        if let Some(agent) = app.agents.get_mut(&agent_id) {
            agent.session.pending_prompts.retain(|row| row.id != row_id);
        }
        app.live_voice = None;
        tracing::warn!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %id, "prompt queue could not start the voice turn");
        app.show_toast("Session could not start a voice turn.");
    }
    effects
}
