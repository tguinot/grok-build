use super::*;
use crate::app::dispatch::live;
use xai_grok_voice::StaticVoiceAuth;

fn listening_app() -> (AppView, String) {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let session = app.agents[&id].session.session_id.clone().unwrap();
    let (live, _) = crate::voice::live::LiveTurn::new(
        id,
        session,
        app.voice_config.clone(),
        StaticVoiceAuth::shared("test").unwrap(),
        None,
    );
    let recording_id = live.turn.id.clone();
    app.live_voice = Some(live);
    (app, recording_id)
}

#[test]
fn recorded_speech_enters_the_normal_prompt_queue_with_its_turn_id() {
    let (mut app, id) = listening_app();
    let effects = live::recorded(&mut app, id.clone(), Ok(()));
    let [
        Effect::SendPromptBlocks {
            prompt_id, blocks, ..
        },
    ] = effects.as_slice()
    else {
        panic!("expected a regular prompt, got {effects:?}");
    };
    let [acp::ContentBlock::ResourceLink(audio)] = blocks.as_slice() else {
        panic!("expected a reference to the recorded audio")
    };
    assert_eq!(audio.uri, format!("grok-live://turn/{id}"));
    assert_eq!(audio.meta.as_ref().unwrap()["x.ai/live_voice"]["id"], id);
    assert_eq!(
        app.live_voice.as_ref().unwrap().prompt_id.as_ref(),
        Some(prompt_id)
    );
}

#[test]
fn stale_capture_cannot_submit_to_a_new_recording_or_session() {
    let (mut app, id) = listening_app();
    assert!(live::recorded(&mut app, "old".into(), Ok(())).is_empty());
    assert_eq!(app.live_voice.as_ref().unwrap().turn.id, id);
    app.active_view = ActiveView::Welcome;
    assert!(live::recorded(&mut app, id, Ok(())).is_empty());
    assert!(app.live_voice.is_none());
    assert!(app.agents[&AgentId(0)].session.pending_prompts.is_empty());
}

#[test]
fn live_voice_caption_updates_the_original_row() {
    use crate::scrollback::block::RenderBlock;
    use xai_grok_shell::extensions::live_voice::{CAPTION_META, VOICE_LABEL};
    let (mut app, id) = listening_app();
    let effects = live::recorded(&mut app, id, Ok(()));
    let [Effect::SendPromptBlocks { blocks, .. }] = effects.as_slice() else {
        panic!("expected audio prompt")
    };
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    for (block, meta) in [
        (blocks[0].clone(), serde_json::json!({"promptIndex": 7})),
        (
            acp::ContentBlock::Text(acp::TextContent::new("What changed?")),
            serde_json::json!({"promptIndex": 7, (CAPTION_META): true}),
        ),
    ] {
        agent.session.handle_update(
            acp::SessionUpdate::UserMessageChunk(
                acp::ContentChunk::new(block).meta(meta.as_object().cloned()),
            ),
            &Default::default(),
            &mut agent.scrollback,
        );
    }
    let texts: Vec<_> = agent
        .scrollback
        .entries_mut()
        .filter_map(|entry| {
            if let RenderBlock::UserPrompt(b) = &entry.block {
                Some(b.text.clone())
            } else {
                None
            }
        })
        .collect();
    assert!(!texts.iter().any(|t| t == VOICE_LABEL));
    assert_eq!(
        texts
            .iter()
            .filter(|t| t.as_str() == "What changed?")
            .count(),
        1
    );
}

#[test]
fn explicit_cancellation_without_new_speech_does_not_restart_live() {
    let (mut app, _) = listening_app();
    app.voice_mode_enabled = true;
    app.voice_auth = Some(StaticVoiceAuth::shared("test").unwrap());
    let turn = app.live_voice.take().unwrap();
    let effects = live::resume(&mut app, turn, acp::StopReason::Cancelled);
    assert!(effects.is_empty());
    assert!(app.live_voice.is_none());
}

#[test]
fn an_explicit_cancel_wins_over_a_simultaneous_spoken_interruption() {
    for rewind in [false, true] {
        let (mut app, id) = listening_app();
        live::recorded(&mut app, id, Ok(()));
        let agent_id = AgentId(0);
        let prompt = app.live_voice.as_ref().unwrap().prompt_id.clone().unwrap();
        app.cancel_rewind_enabled = rewind;
        let effects = super::super::turn::do_cancel_turn(
            &mut app,
            true,
            crate::app::cancel_latency::CancelOrigin::UserGesture,
        );
        assert!(
            effects
                .iter()
                .any(|effect| matches!(effect, Effect::CancelTurn { .. }))
        );
        assert!(live::take_completed(&mut app, agent_id, Some(&prompt)).is_none());
        assert!(app.live_voice.is_none());
    }
}
