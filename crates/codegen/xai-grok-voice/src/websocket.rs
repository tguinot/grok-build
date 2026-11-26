use crate::{VoiceConfig, VoiceError};
use std::time::Duration;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::handshake::client::Request as WsRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use url::Url;
pub(crate) type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;
pub(crate) async fn connect(
    url: &Url,
    config: &VoiceConfig,
    bearer: &str,
) -> Result<Socket, VoiceError> {
    let request = handshake_request(url, config, bearer)?;
    // The default connector never sees the shared trust config.
    let connector = tokio_tungstenite::Connector::Rustls(xai_grok_extra_ca::rustls_client_config());
    let disable_nagle = false;
    let (ws, _) = tokio::time::timeout(
        Duration::from_secs(15),
        tokio_tungstenite::connect_async_tls_with_config(
            request,
            None,
            disable_nagle,
            Some(connector),
        ),
    )
    .await
    .map_err(|_| VoiceError::WebSocket("connect timed out".into()))?
    .map_err(|e| VoiceError::WebSocket(format!("connect: {e}")))?;

    Ok(ws)
}

fn handshake_request(
    url: &Url,
    config: &VoiceConfig,
    bearer: &str,
) -> Result<WsRequest, VoiceError> {
    let mut request = url
        .as_str()
        .into_client_request()
        .map_err(|e| VoiceError::WebSocket(format!("request: {e}")))?;
    request.headers_mut().insert(
        "Authorization",
        format!("Bearer {bearer}")
            .parse()
            .map_err(|e| VoiceError::WebSocket(format!("auth header: {e}")))?,
    );

    // These headers identify the client so the backend can attribute and meter voice usage, mirroring the sampler and
    // imagine request paths. Billing itself follows the `Authorization` bearer (per-user for OAuth, BYOK key owner
    // otherwise); these only enrich attribution. A skip is never fatal: the connection is fully authorized without them
    insert_optional_header(
        &mut request,
        "x-grok-client-identifier",
        &config.client_identifier,
    );
    insert_optional_header(&mut request, "User-Agent", &config.user_agent);
    Ok(request)
}

/// Insert `name: value` into the handshake request, unless `value` is empty (header omitted) or invalid (skipped with a debug log).
/// A missing identity header never fails the connection; the bearer alone fully authorizes the request.
/// These headers only enrich server-side attribution.
fn insert_optional_header(request: &mut WsRequest, name: &'static str, value: &str) {
    if value.is_empty() {
        return;
    }
    match HeaderValue::from_str(value) {
        Ok(header_value) => {
            request.headers_mut().insert(name, header_value);
        }
        Err(e) => {
            tracing::debug!(
                header = name,
                "skipping voice STT header (invalid value): {e}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn realtime_uses_the_session_bearer_and_client_identity() {
        let cfg = VoiceConfig {
            api_base: "https://proxy.example/xai/v1".into(),
            live_model: "test+voice".into(),
            client_identifier: "grok-build".into(),
            ..Default::default()
        };
        let request = handshake_request(&cfg.realtime_url().unwrap(), &cfg, "login-token").unwrap();
        assert_eq!(
            request.uri().to_string(),
            "wss://proxy.example/xai/v1/realtime?model=test%2Bvoice"
        );
        assert_eq!(request.headers()["authorization"], "Bearer login-token");
        assert_eq!(request.headers()["x-grok-client-identifier"], "grok-build");
        assert!(
            VoiceConfig {
                api_base: "ws://localhost".into(),
                ..cfg
            }
            .realtime_url()
            .is_err()
        );
    }

    #[test]
    fn optional_header_inserted_when_present_skipped_when_empty() {
        let mut req = "wss://api.x.ai/v1/stt".into_client_request().unwrap();
        insert_optional_header(&mut req, "x-grok-client-identifier", "grok-shell");
        insert_optional_header(&mut req, "User-Agent", "");
        assert_eq!(
            req.headers().get("x-grok-client-identifier").unwrap(),
            "grok-shell"
        );
        assert!(
            req.headers().get("user-agent").is_none(),
            "empty value must omit the header entirely"
        );
    }

    #[test]
    fn optional_header_skips_invalid_value_without_panic() {
        let mut req = "wss://api.x.ai/v1/stt".into_client_request().unwrap();
        // A control char is not a valid header value; it must be dropped silently, never panic or fail the (already-authorized) handshake
        insert_optional_header(&mut req, "User-Agent", "bad\nvalue");
        assert!(
            req.headers().get("user-agent").is_none(),
            "invalid value must omit the header, not panic"
        );
    }
}
