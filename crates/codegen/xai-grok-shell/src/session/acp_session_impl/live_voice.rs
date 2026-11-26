use super::*;
use crate::extensions::live_voice::{SAMPLE_METHOD, SampleRequest, VoiceTurn};
use xai_grok_sampling_types::conversation::{
    AssistantItem, ContentPart, StopReason, TokenUsage, ToolCall, extra_tool_entries,
};
use xai_grok_voice::realtime::{SampleInput, SampleOutput, function_call, message};

fn input(request: &ConversationRequest, audio_id: &str) -> SampleInput {
    let mut tools = extra_tool_entries(&request.hosted_tools);
    for spec in request.client_function_tools() {
        tools.push(serde_json::json!({
            "type": "function",
            "name": spec.name,
            "parameters": spec.parameters,
            "description": spec.description.as_deref().unwrap_or_default(),
        }));
    }
    let mut history = Vec::new();
    let mut instructions = Vec::new();
    let mut audio_at = None;
    for item in &request.items {
        match item {
            ConversationItem::System(s) if s.synthetic_reason.is_primary() => {
                instructions.push(s.content.as_ref())
            }
            ConversationItem::System(s) => history.push(message("system", &s.content)),
            ConversationItem::User(user) => {
                if user.live_audio_id.as_deref() == Some(audio_id) {
                    // Keep any shell framing, such as an interruption reminder. Only the final
                    // part is the history caption for the native audio on the pager's socket.
                    if let Some((_, context)) = user.content.split_last() {
                        for part in context {
                            if let ContentPart::Text { text } = part
                                && !text.is_empty()
                            {
                                history.push(message("user", text));
                            }
                        }
                    }
                    audio_at = Some(history.len());
                    continue;
                }
                let mut text = item.text_content();
                if user
                    .content
                    .iter()
                    .any(|part| matches!(part, ContentPart::Image { .. }))
                {
                    text.push_str("\n[Image attached in the text session]");
                }
                history.push(message("user", &text));
            }
            ConversationItem::Assistant(a) => {
                if !a.content.is_empty() {
                    history.push(message("assistant", &a.content));
                }
                history.extend(
                    a.tool_calls
                        .iter()
                        .map(|c| function_call(&c.id, &c.name, &c.arguments)),
                );
            }
            ConversationItem::ToolResult(r) => {
                let mut output = r.content.to_string();
                if !r.images.is_empty() {
                    output.push_str("\n[Image returned to the text session]");
                }
                history.push(serde_json::json!({"type":"function_call_output","call_id":r.tool_call_id,"output":output}));
            }
            ConversationItem::BackendToolCall(b) => {
                history.push(message("assistant", &b.text_summary()))
            }
            ConversationItem::Reasoning(_) => {}
        }
    }
    SampleInput {
        history,
        audio_at,
        instructions: instructions.join("\n\n"),
        tools,
    }
}

impl SessionActor {
    pub(super) async fn sample_live_voice(
        &self,
        turn: &VoiceTurn,
        prompt_index: usize,
        request: &ConversationRequest,
    ) -> Result<SamplerTurnOutcome, acp::Error> {
        use acp::Client as _;
        let started = std::time::Instant::now();
        let params = SampleRequest {
            session_id: self.session_id_string(),
            turn: turn.clone(),
            input: input(request, &turn.id),
        };
        let raw = serde_json::value::to_raw_value(&params)
            .map_err(|e| acp::Error::internal_error().data(e.to_string()))?;
        self.turn_phases.record_sampling_request();
        let _phase = self.turn_phases.begin_sampling();
        tracing::info!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %turn.id, tool_count = params.input.tools.len(), "shell requesting voice sample");
        let reply = self
            .notifications
            .gateway
            .ext_method(acp::ExtRequest::new(SAMPLE_METHOD, raw.into()))
            .await?;
        let output: SampleOutput = serde_json::from_str(reply.0.get())
            .map_err(|e| acp::Error::internal_error().data(e.to_string()))?;
        tracing::info!(target: xai_grok_voice::realtime::LOG_TARGET, turn = %turn.id, calls = output.calls.len(), "shell received voice sample");
        if let Some(caption) = output.input_transcript.filter(|s| !s.trim().is_empty()) {
            self.chat_state_handle
                .set_voice_caption(turn.id.clone(), caption.clone());
            let meta = serde_json::json!({
                "promptIndex": prompt_index, crate::extensions::live_voice::CAPTION_META: true,
            });
            self.send_update(
                acp::SessionUpdate::UserMessageChunk(
                    acp::ContentChunk::new(acp::ContentBlock::Text(acp::TextContent::new(caption)))
                        .meta(meta.as_object().cloned()),
                ),
                None,
            )
            .await;
        }
        if output.interrupted {
            if !output.text.is_empty() {
                // Only the text confirmed by the service's truncation acknowledgement.
                let item =
                    ConversationItem::assistant_with_model(output.text.clone(), turn.model.clone());
                self.record_assistant_response(item, false).await;
                self.send_update(
                    acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                        acp::ContentBlock::Text(acp::TextContent::new(output.text)),
                    )),
                    None,
                )
                .await;
            }
            return Ok(SamplerTurnOutcome::VoiceInterrupted);
        }
        let stop = if output.calls.is_empty() {
            StopReason::Stop
        } else {
            StopReason::ToolCalls
        };
        let assistant = AssistantItem {
            model_id: Some(turn.model.clone()),
            model_fingerprint: None,
            reasoning_effort: None,
            content: output.text.into(),
            tool_calls: output
                .calls
                .into_iter()
                .map(|c| ToolCall {
                    id: c.call_id.into(),
                    name: c.name,
                    arguments: c.arguments.into(),
                })
                .collect(),
        };
        let response = ConversationResponse {
            items: vec![ConversationItem::Assistant(assistant)],
            stop_reason: Some(stop),
            usage: output.usage.map(|u| TokenUsage {
                prompt_tokens: u.input_tokens,
                completion_tokens: u.output_tokens,
                total_tokens: u.total_tokens,
                ..Default::default()
            }),
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: vec![],
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        Ok(SamplerTurnOutcome::Response(
            Box::new(response),
            Box::new(xai_grok_sampler::InferenceLatencyStats {
                attempts: 1,
                time_to_last_byte_ms: started.elapsed().as_millis() as u64,
                ..Default::default()
            }),
        ))
    }
}
