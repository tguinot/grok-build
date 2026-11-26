use std::sync::Mutex;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::SinkExt;
use serde_json::json;
use tokio::io::DuplexStream;
use tokio::time::timeout;
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

use super::playback::{AudioPacket, Playback};
use super::protocol::{
    Frame, InputCaption, configure, final_input_transcript, next, request_response, send,
};
use super::response::{
    InterruptedResponse, collect, play_response, receive_response, stop_response,
};
use super::*;
use tokio_tungstenite::tungstenite::protocol::Role;

type TestSocket = WebSocketStream<DuplexStream>;

async fn sockets(capacity: usize) -> (TestSocket, TestSocket) {
    let (client, server) = tokio::io::duplex(capacity);
    tokio::join!(
        TestSocket::from_raw_socket(client, Role::Client, None),
        TestSocket::from_raw_socket(server, Role::Server, None),
    )
}

async fn expect_event(ws: &mut TestSocket, kind: &str) -> Value {
    let Frame::Event(event) = next(ws).await.unwrap() else {
        panic!("expected {kind}, received audio")
    };
    assert_eq!(event["type"], kind);
    event
}

async fn text_sample(
    ws: &mut TestSocket,
    input: &SampleInput,
    prefix: usize,
    commit: Option<usize>,
) -> SampleOutput {
    let (_mic, mut rx) = mpsc::channel(1);
    let mut caption = InputCaption::default();
    request_response(
        ws,
        input,
        prefix,
        commit.map(|i| (i, Submission::Buffered)),
        &mut caption,
    )
    .await
    .unwrap();
    match play_response(ws, &mut rx, &mut caption).await.unwrap() {
        ResponseOutcome::Complete(mut output, _) => {
            output.input_transcript = caption.text;
            output
        }
        ResponseOutcome::Interrupted { .. } => panic!("unexpected interruption"),
    }
}

#[test]
fn finalized_user_audio_can_supply_the_transcript() {
    let event = json!({"type":"conversation.item.added", "item":{"role":"user","status":"completed",
        "content":[{"type":"input_audio", "transcript":" hello "}] }});
    assert_eq!(final_input_transcript(&event), Some("hello"));
    assert!(final_input_transcript(&json!({"type":"conversation.item.input_audio_transcription.updated", "transcript":"partial"})).is_none());
}

#[tokio::test(start_paused = true)]
async fn silent_microphone_fails_with_device_guidance() {
    let (mut client, _peer) = sockets(8192).await;
    let (mic, mut rx) = mpsc::channel(4);
    let (_finish, mut stop) = oneshot::channel();
    let producer = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if mic.send(vec![0; 96]).await.is_err() {
                break;
            }
        }
    });
    let err = stream_microphone(&mut client, &mut rx, &mut stop)
        .await
        .err()
        .unwrap();
    assert!(err.to_string().contains("only silence"));
    producer.abort();
}

#[tokio::test]
async fn shell_can_generate_from_audio_without_any_input_caption() {
    let (mut client, mut server) = sockets(8192).await;
    let (mic, mut rx) = mpsc::channel(16);
    let (finish, mut stop) = oneshot::channel();
    let pcm = vec![0x22; 5120];
    for chunk in pcm.chunks(512) {
        mic.send(chunk.to_vec()).await.unwrap();
    }
    let peer = tokio::spawn(async move {
        let update = expect_event(&mut server, "session.update").await;
        assert!(
            update
                .pointer("/session/audio/input/transcription")
                .is_none()
        );
        assert_eq!(
            update.pointer("/session/turn_detection"),
            Some(&Value::Null)
        );
        send(&mut server, json!({"type":"session.updated"}))
            .await
            .unwrap();
        let Frame::Audio(frame) = next(&mut server).await.unwrap() else {
            panic!("expected PCM")
        };
        assert_eq!(frame.len(), FRAME_BYTES);
        finish.send(()).unwrap();
        let Frame::Audio(tail) = next(&mut server).await.unwrap() else {
            panic!("expected final partial PCM frame")
        };
        assert_eq!([frame, tail].concat(), pcm);
        for expected in [
            "session.update",
            "input_audio_buffer.commit",
            "response.create",
        ] {
            expect_event(&mut server, expected).await;
        }
        send(
            &mut server,
            json!({"type":"conversation.item.input_audio_transcription.failed"}),
        )
        .await
        .unwrap();
        send(
            &mut server,
            json!({"type":"response.output_audio_transcript.delta","delta":"I heard you."}),
        )
        .await
        .unwrap();
        send(
            &mut server,
            json!({"type":"response.done","response":{"status":"completed"}}),
        )
        .await
        .unwrap();
    });
    configure(&mut client, &VoiceConfig::default())
        .await
        .unwrap();
    let audio = stream_microphone(&mut client, &mut rx, &mut stop)
        .await
        .unwrap();
    let mut recording = flush_microphone(&mut client, audio).await.unwrap();
    recording.rewind().unwrap();
    let mut saved = Vec::new();
    recording.read_to_end(&mut saved).unwrap();
    assert_eq!(saved, vec![0x22; 5120]);
    let input = SampleInput {
        instructions: String::new(),
        tools: vec![],
        history: vec![],
        audio_at: Some(0),
    };
    let result = text_sample(&mut client, &input, 0, input.audio_at).await;
    assert_eq!(result.text, "I heard you.");
    assert!(result.input_transcript.is_none());
    drop(client);
    peer.await.unwrap();
}

#[tokio::test]
async fn manual_finish_rejects_a_silent_buffer_even_before_the_watchdog() {
    let (mut client, _peer) = sockets(8192).await;
    let (mic, mut rx) = mpsc::channel(1);
    mic.send(vec![0; FRAME_BYTES]).await.unwrap();
    let (finish, mut stop) = oneshot::channel();
    finish.send(()).unwrap();
    let audio = stream_microphone(&mut client, &mut rx, &mut stop)
        .await
        .unwrap();
    let error = flush_microphone(&mut client, audio).await.unwrap_err();
    assert!(error.to_string().contains("only silence"));
}

#[tokio::test]
async fn streaming_input_captions_can_be_requested() {
    let (mut client, mut server) = sockets(8192).await;
    let peer = tokio::spawn(async move {
        let update = expect_event(&mut server, "session.update").await;
        assert_eq!(
            update
                .pointer("/session/audio/input/transcription/model")
                .unwrap(),
            "grok-transcribe"
        );
        send(&mut server, json!({"type":"session.updated"}))
            .await
            .unwrap();
    });
    configure(
        &mut client,
        &VoiceConfig {
            live_input_transcription: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    peer.await.unwrap();
}

#[tokio::test]
async fn a_caption_from_the_previous_playback_tail_cannot_start_a_turn() {
    let (a, b) = tokio::io::duplex(128 * 1024);
    let connect = async { Ok(WebSocketStream::from_raw_socket(a, Role::Client, None).await) };
    let mut server = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
    let (mic, mut rx) = mpsc::channel(2);
    let (_finish, mut stop) = oneshot::channel();
    let seed = 900i16.to_le_bytes().repeat(FRAME_BYTES / 2);
    let peer = async {
        assert!(matches!(next(&mut server).await.unwrap(), Frame::Audio(_)));
        send(&mut server, json!({"type":"conversation.item.input_audio_transcription.updated","transcript":"previous reply"})).await.unwrap();
        mic.send(vec![0; RATE as usize * 2]).await.unwrap();
        for _ in 0..1000 / FRAME_MS {
            assert!(matches!(next(&mut server).await.unwrap(), Frame::Audio(_)));
        }
        let fresh = 1500i16.to_le_bytes().repeat(RATE as usize / 4);
        mic.send(fresh.clone()).await.unwrap();
        mic.send(vec![0; RATE as usize * 2]).await.unwrap();
        fresh
    };
    let (recording, fresh) =
        tokio::join!(capture_next(connect, &mut rx, seed, false, &mut stop), peer);
    let (_, RecordedAudio::Streamed(mut recording)) = recording.unwrap() else {
        panic!("expected streamed audio")
    };
    recording.rewind().unwrap();
    let mut pcm = Vec::new();
    recording.read_to_end(&mut pcm).unwrap();
    let start = FRAME_BYTES + RATE as usize * 2;
    assert_eq!(pcm.get(start..start + fresh.len()), Some(fresh.as_slice()));
}

#[tokio::test]
async fn manual_finish_keeps_queued_speech_on_either_side_of_connection() {
    for already_connected in [false, true] {
        let (socket, _peer) = tokio::io::duplex(8192);
        let connect = async {
            if !already_connected {
                tokio::task::yield_now().await;
            }
            Ok(WebSocketStream::from_raw_socket(socket, Role::Client, None).await)
        };
        let (mic, mut rx) = mpsc::channel(2);
        mic.send(vec![3, 4]).await.unwrap();
        mic.send(vec![5, 6]).await.unwrap();
        let (finish, mut stop) = oneshot::channel();
        finish.send(()).unwrap();
        let (_, recording) = capture_next(connect, &mut rx, vec![1, 2], true, &mut stop)
            .await
            .unwrap();
        let pcm = match recording {
            RecordedAudio::Clip(pcm) => {
                assert!(!already_connected);
                pcm
            }
            RecordedAudio::Streamed(mut file) => {
                assert!(already_connected);
                file.rewind().unwrap();
                let mut pcm = Vec::new();
                file.read_to_end(&mut pcm).unwrap();
                pcm
            }
        };
        assert_eq!(pcm, [1, 2, 3, 4, 5, 6]);
    }
}

#[tokio::test]
async fn a_whole_interruption_can_finish_while_its_new_socket_is_connecting() {
    let (a, b) = tokio::io::duplex(128 * 1024);
    let mut server = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
    let (connected, handshake) = oneshot::channel::<()>();
    let connect = async {
        handshake.await?;
        Ok(WebSocketStream::from_raw_socket(a, Role::Client, None).await)
    };
    let (mic, mut rx) = mpsc::channel(1);
    let (_finish, mut finish) = oneshot::channel();
    let first = 1400i16.to_le_bytes().repeat(1536);
    let middle = 2300i16.to_le_bytes().repeat(3000);
    let pause = vec![0; RATE as usize * 2];
    let expected = [first.as_slice(), &middle, &pause].concat();
    let user = async {
        mic.send(middle).await.unwrap();
        mic.send(pause).await.unwrap();
        // A one-frame channel ensures the pause was consumed before connect.
        mic.send(vec![77; 50]).await.unwrap();
        connected.send(()).unwrap();
    };
    let (recorded, ()) = tokio::join!(
        capture_next(connect, &mut rx, first, true, &mut finish),
        user
    );
    let (mut client, recorded) = recorded.unwrap();
    let RecordedAudio::Clip(clip) = recorded else {
        panic!("turn ended before connect")
    };
    assert_eq!(clip, expected);
    // The recorded speech is submitted only once the shell requests generation.
    assert!(
        timeout(Duration::from_millis(5), next(&mut server))
            .await
            .is_err()
    );
    let peer = async {
        expect_event(&mut server, "session.update").await;
        let history = expect_event(&mut server, "conversation.item.create").await;
        assert_eq!(history["item"]["role"], "assistant");
        let submit = expect_event(&mut server, "conversation.item.create").await;
        assert_eq!(submit["item"]["role"], "user");
        assert_eq!(submit["item"]["content"][0]["type"], "input_audio");
        assert_eq!(
            STANDARD
                .decode(submit["item"]["content"][0]["audio"].as_str().unwrap())
                .unwrap(),
            expected
        );
        // Acknowledgements for history or an unrelated user item do not admit the clip.
        send(
            &mut server,
            json!({"type":"conversation.item.added","item":history["item"]}),
        )
        .await
        .unwrap();
        assert!(
            timeout(Duration::from_millis(5), next(&mut server))
                .await
                .is_err()
        );
        send(
            &mut server,
            json!({"type":"conversation.item.added","item":submit["item"]}),
        )
        .await
        .unwrap();
        expect_event(&mut server, "response.create").await;
        send(
            &mut server,
            json!({"type":"response.output_audio_transcript.delta","delta":"Done."}),
        )
        .await
        .unwrap();
        send(
            &mut server,
            json!({"type":"response.done","response":{"status":"completed"}}),
        )
        .await
        .unwrap();
    };
    let input = SampleInput {
        instructions: "agent".into(),
        tools: vec![],
        history: vec![message("assistant", "Earlier reply")],
        audio_at: Some(1),
    };
    let (_tx, mut listen) = mpsc::channel(1);
    let sample = async {
        let mut caption = InputCaption::default();
        request_response(
            &mut client,
            &input,
            0,
            Some((1, Submission::Clip(&clip))),
            &mut caption,
        )
        .await
        .unwrap();
        play_response(&mut client, &mut listen, &mut caption)
            .await
            .unwrap()
    };
    let (result, ()) = tokio::join!(sample, peer);
    assert!(matches!(result, ResponseOutcome::Complete(output, _) if output.text == "Done."));
    assert_eq!(rx.try_recv().unwrap(), vec![77; 50]);
}

#[tokio::test]
async fn rejected_recorded_audio_does_not_start_generation() {
    let (mut client, mut server) = sockets(8192).await;
    let req = SampleInput {
        instructions: String::new(),
        tools: vec![],
        history: vec![],
        audio_at: Some(0),
    };
    let peer = async {
        let _ = next(&mut server).await.unwrap();
        let clip = expect_event(&mut server, "conversation.item.create").await;
        send(&mut server,json!({"type":"conversation.item.added","item":{"id":clip["item"]["id"],"role":"user","content":[]}})).await.unwrap();
        assert!(
            timeout(Duration::from_millis(10), next(&mut server))
                .await
                .is_err()
        );
    };
    let mut caption = InputCaption::default();
    let (result, ()) = tokio::join!(
        request_response(
            &mut client,
            &req,
            0,
            Some((0, Submission::Clip(&[1, 2]))),
            &mut caption
        ),
        peer
    );
    assert!(result.err().unwrap().is::<ClipNotAccepted>());
}

#[tokio::test]
async fn only_server_speech_interrupts_even_when_playback_is_blocked() {
    // Exercise both orderings around response.done: xAI may have finished
    // generating while the speaker still has seconds of sound to play.
    for status in [None, Some("completed"), Some("cancelled")] {
        let (mut client, mut server) = sockets(32 * 1024).await;
        let state = Mutex::new(Playback::default());
        let (tx, mut queue) = mpsc::unbounded_channel::<AudioPacket>();
        let (mic, mut rx) = mpsc::channel(1);
        let (ready, playing) = oneshot::channel();
        let (device, stopped) = oneshot::channel::<()>();
        let speaker = async {
            let _device = device;
            let packet = queue.recv().await.unwrap();
            state.lock().unwrap().submitted(&packet.item, &packet.pcm);
            ready.send(()).unwrap();
            std::future::pending().await
        };
        let onset = vec![93; 2304];
        let peer = async {
            // Previous utterance tail while awaiting a reply. The first
            // message the client sends must still be the VAD configuration.
            mic.send(vec![121; 4800]).await.unwrap();
            drop(mic.reserve().await.unwrap());
            send(
                &mut server,
                json!({"type":"input_audio_buffer.speech_started"}),
            )
            .await
            .unwrap();
            send(&mut server, json!({"type":"response.output_item.added","item":{"type":"message","role":"assistant","id":"item"}})).await.unwrap();
            server
                .send(Message::Binary(vec![0; 960].into()))
                .await
                .unwrap();
            let enable = expect_event(&mut server, "session.update").await;
            assert_eq!(
                enable["session"]["turn_detection"],
                json!({"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":400})
            );
            playing.await.unwrap();
            // A tool call from this response must not reach the shell if interrupted.
            send(&mut server, json!({"type":"response.function_call_arguments.done","call_id":"discard","name":"read_file","arguments":"{}"})).await.unwrap();
            mic.send(onset.clone()).await.unwrap();
            let Frame::Audio(sent) = next(&mut server).await.unwrap() else {
                panic!("expected interrupting speech")
            };
            assert_eq!(sent.len(), 1920);
            if let Some(status) = status {
                send(
                    &mut server,
                    json!({"type":"response.done","response":{"status":status}}),
                )
                .await
                .unwrap();
            }
            send(
                &mut server,
                json!({"type":"input_audio_buffer.speech_started","audio_start_ms":0}),
            )
            .await
            .unwrap();
            assert!(stopped.await.is_err());
            sent
        };
        let mut caption = InputCaption::default();
        let run = receive_response(&mut client, &mut rx, &mut caption, &state, tx, speaker);
        let (result, sent) = timeout(Duration::from_secs(3), async { tokio::join!(run, peer) })
            .await
            .unwrap();
        assert!(
            matches!(result.unwrap(), ResponseOutcome::Interrupted { seed, .. } if seed.len() == onset.len() && seed.starts_with(&sent))
        );
        assert_eq!(state.into_inner().unwrap().audio_item.unwrap().0, "item");
    }
}

#[tokio::test]
async fn speaker_audio_in_the_microphone_cannot_cancel_without_a_server_onset() {
    for late_speech in [false, true] {
        let (mut client, mut server) = sockets(32 * 1024).await;
        let state = Mutex::new(Playback::default());
        let (tx, mut queue) = mpsc::unbounded_channel::<AudioPacket>();
        let (mic, mut rx) = mpsc::channel(1);
        let (ready, playing) = oneshot::channel();
        let (release, drain) = oneshot::channel();
        let speaker = async {
            let packet = queue.recv().await.unwrap();
            state.lock().unwrap().submitted(&packet.item, &packet.pcm);
            ready.send(()).unwrap();
            assert!(queue.recv().await.is_none());
            drain.await.unwrap();
            Ok(())
        };
        let echo = 1781i16.to_le_bytes().repeat(4800);
        let peer = async {
            server
                .send(Message::Binary(echo.clone().into()))
                .await
                .unwrap();
            assert!(matches!(next(&mut server).await.unwrap(), Frame::Event(_)));
            send(
                &mut server,
                json!({"type":"response.output_audio_transcript.delta","delta":"Friday."}),
            )
            .await
            .unwrap();
            send(
                &mut server,
                json!({"type":"response.done","response":{"status":"completed"}}),
            )
            .await
            .unwrap();
            // The server may still send events while the speaker drains. They belong
            // to a different generation and must not reach the shell.
            for event in [
                json!({"type":"response.created","response":{"id":"stale"}}),
                json!({"type":"response.output_audio_transcript.delta","delta":"stale"}),
                json!({"type":"response.function_call_arguments.done","call_id":"stale","name":"read_file","arguments":"{}"}),
            ] {
                send(&mut server, event).await.unwrap();
            }
            playing.await.unwrap();
            mic.send(echo.clone()).await.unwrap();
            let Frame::Audio(sent) = next(&mut server).await.unwrap() else {
                panic!("expected mic audio during drain")
            };
            assert_eq!(sent.len(), echo.len());
            release.send(()).unwrap();
            let disable = expect_event(&mut server, "session.update").await;
            assert_eq!(disable["session"].get("turn_detection"), Some(&Value::Null));
            expect_event(&mut server, "input_audio_buffer.clear").await;
            if late_speech {
                send(
                    &mut server,
                    json!({"type":"input_audio_buffer.speech_started"}),
                )
                .await
                .unwrap();
            }
            send(&mut server, json!({"type":"input_audio_buffer.cleared"}))
                .await
                .unwrap();
            sent
        };
        let mut caption = InputCaption::default();
        let run = receive_response(&mut client, &mut rx, &mut caption, &state, tx, speaker);
        let (result, sent) = timeout(Duration::from_secs(3), async { tokio::join!(run, peer) })
            .await
            .unwrap();
        match result.unwrap() {
            ResponseOutcome::Complete(output, _) => {
                assert!(!late_speech);
                assert_eq!(output.text, "Friday.");
                assert!(output.calls.is_empty());
            }
            ResponseOutcome::Interrupted { seed, .. } => {
                assert!(late_speech);
                assert_eq!(seed, sent);
            }
        }
    }
}

#[tokio::test]
async fn barge_in_truncates_playout_and_discards_late_audio_and_tool_calls() {
    // An active response needs cancellation. Locally buffered audio still needs
    // truncation if the service has already completed the response.
    for done in [false, true] {
        let (mut client, mut server) = sockets(8192).await;
        let response = InterruptedResponse {
            response_id: Some("r".into()),
            generating: !done,
            audio_item: Some(("assistant".into(), 1)),
            played_ms: 17,
        };
        let mut caption = InputCaption::default();
        caption.observe(&json!({"type":"input_audio_buffer.committed","item_id":"original"}));
        let peer = async {
            if !done {
                let cancel = expect_event(&mut server, "response.cancel").await;
                assert_eq!(cancel, json!({"type":"response.cancel","response_id":"r"}));
            }
            let truncate = expect_event(&mut server, "conversation.item.truncate").await;
            assert_eq!(truncate["item_id"], "assistant");
            assert_eq!(truncate["content_index"], 1);
            assert_eq!(truncate["audio_end_ms"], 17);
            server
                .send(Message::Binary(vec![0; 100].into()))
                .await
                .unwrap();
            for event in [
                json!({"type":"response.output_audio_transcript.delta","delta":"never played"}),
                json!({"type":"response.function_call_arguments.done","call_id":"stale","name":"todo_write","arguments":"{}"}),
                json!({"type":"conversation.item.input_audio_transcription.completed","item_id":"original","transcript":"first prompt"}),
                json!({"type":"conversation.item.input_audio_transcription.completed","item_id":"interrupting","transcript":"next prompt"}),
                json!({"type":"conversation.item.truncated","item_id":"wrong","content_index":1,"transcript":"wrong"}),
                json!({"type":"conversation.item.truncated","item_id":"assistant","content_index":1,"transcript":"the heard prefix"}),
            ] {
                send(&mut server, event).await.unwrap();
            }
        };
        let (output, ()) = tokio::join!(stop_response(&mut client, response, &mut caption), peer);
        assert!(output.interrupted);
        assert!(output.calls.is_empty());
        assert_eq!(output.text, "the heard prefix");
        assert_eq!(caption.text.as_deref(), Some("first prompt"));
    }
}

#[test]
fn interrupted_response_never_returns_buffered_calls() {
    let mut output = SampleOutput::default();
    assert!(
        !collect(
            &mut output,
            json!({"type":"response.function_call_arguments.done",
        "call_id":"call-1","name":"read_file","arguments":"{}"})
        )
        .unwrap()
    );
    assert!(
        collect(
            &mut output,
            json!({"type":"response.done","response":{"status":"cancelled"}})
        )
        .is_err()
    );
}

#[tokio::test]
async fn realtime_function_batch_round_trip() {
    let (mut client, mut server) = sockets(8192).await;
    let peer = tokio::spawn(async move {
        let mut requests = vec![];
        for round in 0..2 {
            let mut events = Vec::new();
            loop {
                let Frame::Event(event) = next(&mut server).await.unwrap() else {
                    panic!("expected event")
                };
                let generate = event["type"] == "response.create";
                events.push(event);
                if generate {
                    break;
                }
            }
            requests.push(events);
            if round == 0 {
                for call_id in ["a", "b"] {
                    send(
                        &mut server,
                        json!({"type":"response.function_call_arguments.done",
                        "call_id":call_id,"name":"read_file","arguments":"{}"}),
                    )
                    .await
                    .unwrap();
                }
            } else {
                send(
                    &mut server,
                    json!({"type":"response.output_audio_transcript.delta","delta":"Both read."}),
                )
                .await
                .unwrap();
            }
            send(
                &mut server,
                json!({"type":"response.done","response":{"status":"completed"}}),
            )
            .await
            .unwrap();
        }
        requests
    });
    let mut input = SampleInput {
        instructions: "agent prompt".into(),
        tools: vec![json!({"type":"function","name":"read_file","parameters":{"type":"object"}})],
        history: vec![message("user", "earlier")],
        audio_at: Some(1),
    };
    let output = text_sample(&mut client, &input, 0, input.audio_at).await;
    assert_eq!(output.calls.len(), 2);
    for call in output.calls {
        input
            .history
            .push(function_call(&call.call_id, &call.name, &call.arguments));
    }
    let prefix = input.history.len();
    for id in ["a", "b"] {
        input.history.push(
            json!({"type":"function_call_output","call_id":id,"output":format!("result {id}")}),
        );
    }
    assert_eq!(
        text_sample(&mut client, &input, prefix, None).await.text,
        "Both read."
    );
    let requests = peer.await.unwrap();
    let [first, second] = requests.as_slice() else {
        panic!("expected two rounds")
    };
    let [update, before_audio, commit, generate] = first.as_slice() else {
        panic!("unexpected first round")
    };
    assert_eq!(update["session"]["tools"], json!(input.tools));
    assert_eq!(before_audio["item"], message("user", "earlier"));
    assert_eq!(commit["type"], "input_audio_buffer.commit");
    assert_eq!(generate["type"], "response.create");
    let [_, a, b, _] = second.as_slice() else {
        panic!("expected only the new tool outputs")
    };
    assert_eq!(a["item"]["call_id"], "a");
    assert_eq!(b["item"]["output"], "result b");
}
