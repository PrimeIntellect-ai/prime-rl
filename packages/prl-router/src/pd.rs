//! Request rewrites of a disaggregated (NIXL) turn: prefill computes the prompt's
//! KV and one token, decode pulls that KV and generates. Only the top level of
//! the request is parsed; every other value (e.g. `token_ids`) is copied as raw
//! JSON.

use std::collections::BTreeMap;

use serde_json::value::RawValue;
use serde_json::{Map, Value};

pub const GENERATE_PATH: &str = "/inference/v1/generate";
pub const PD_PATHS: [&str; 3] = ["/v1/chat/completions", "/v1/completions", GENERATE_PATH];

const NIXL_PREFILL_PARAMS: &str = r#"{"do_remote_decode":true,"do_remote_prefill":false,"remote_engine_id":null,"remote_block_ids":null,"remote_host":null,"remote_port":null}"#;

pub type Fields<'a> = BTreeMap<String, &'a RawValue>;

pub fn parse(body: &[u8]) -> serde_json::Result<Fields<'_>> {
    serde_json::from_slice(body)
}

fn raw(value: &Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).unwrap()
}

/// Cap `max_tokens` at 1 and `min_tokens` with it.
fn cap_tokens(params: &mut Map<String, Value>, keys: &[&str]) {
    for key in keys {
        if *key == "max_tokens" || params.contains_key(*key) {
            params.insert(key.to_string(), Value::from(1));
        }
    }
    if params
        .get("min_tokens")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 1)
    {
        params.insert("min_tokens".into(), Value::from(1));
    }
}

/// The prefill request: one generated token, not streamed, and the NIXL params
/// that make prefill keep the KV for a remote decode.
pub fn prefill_body(fields: &Fields, path: &str) -> serde_json::Result<Vec<u8>> {
    let mut owned: Vec<(&str, Box<RawValue>)> = vec![
        ("stream", raw(&Value::Bool(false))),
        (
            "kv_transfer_params",
            RawValue::from_string(NIXL_PREFILL_PARAMS.into())?,
        ),
    ];
    let mut top = Map::new();
    if path == GENERATE_PATH {
        let mut sampling: Map<String, Value> = match fields.get("sampling_params") {
            Some(v) => serde_json::from_str(v.get())?,
            None => Map::new(),
        };
        cap_tokens(&mut sampling, &["max_tokens"]);
        owned.push(("sampling_params", raw(&Value::Object(sampling))));
    } else {
        for key in ["max_completion_tokens", "min_tokens"] {
            if let Some(v) = fields.get(key) {
                top.insert(key.to_string(), serde_json::from_str(v.get())?);
            }
        }
        cap_tokens(&mut top, &["max_tokens", "max_completion_tokens"]);
        for (key, value) in &top {
            owned.push((key.as_str(), raw(value)));
        }
    }
    let mut out: BTreeMap<&str, &RawValue> = fields
        .iter()
        .filter(|(key, _)| key.as_str() != "stream_options")
        .map(|(key, value)| (key.as_str(), *value))
        .collect();
    for (key, value) in &owned {
        out.insert(key, value);
    }
    serde_json::to_vec(&out)
}

/// The decode request: the client's request plus the `kv_transfer_params` that
/// prefill returned.
pub fn decode_body(
    fields: &Fields,
    kv_transfer_params: Option<&RawValue>,
) -> serde_json::Result<Vec<u8>> {
    let mut out: BTreeMap<&str, &RawValue> = fields
        .iter()
        .map(|(key, value)| (key.as_str(), *value))
        .collect();
    if let Some(params) = kv_transfer_params {
        out.insert("kv_transfer_params", params);
    }
    serde_json::to_vec(&out)
}

#[derive(serde::Deserialize)]
pub struct PrefillResponse<'a> {
    #[serde(borrow, default)]
    pub kv_transfer_params: Option<&'a RawValue>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(bytes: &[u8]) -> Value {
        serde_json::from_slice(bytes).unwrap()
    }

    #[test]
    fn generate_prefill_caps_sampling_params() {
        let body = br#"{"model":"m","token_ids":[1,2,3],"stream":true,"sampling_params":{"max_tokens":64,"min_tokens":8,"temperature":1.0}}"#;
        let fields = parse(body).unwrap();
        let prefill = json(&prefill_body(&fields, GENERATE_PATH).unwrap());
        assert_eq!(prefill["sampling_params"]["max_tokens"], 1);
        assert_eq!(prefill["sampling_params"]["min_tokens"], 1);
        assert_eq!(prefill["sampling_params"]["temperature"], 1.0);
        assert_eq!(prefill["token_ids"], serde_json::json!([1, 2, 3]));
        assert_eq!(prefill["stream"], false);
        assert_eq!(prefill["kv_transfer_params"]["do_remote_decode"], true);
        assert!(prefill.get("max_tokens").is_none());
    }

    #[test]
    fn chat_prefill_caps_top_level_tokens() {
        let body = br#"{"messages":[],"max_completion_tokens":512,"stream":true,"stream_options":{"include_usage":true}}"#;
        let fields = parse(body).unwrap();
        let prefill = json(&prefill_body(&fields, "/v1/chat/completions").unwrap());
        assert_eq!(prefill["max_tokens"], 1);
        assert_eq!(prefill["max_completion_tokens"], 1);
        assert!(prefill.get("stream_options").is_none());
    }

    #[test]
    fn decode_carries_prefill_kv_params() {
        let body = br#"{"token_ids":[1],"stream":true}"#;
        let fields = parse(body).unwrap();
        let response: PrefillResponse = serde_json::from_slice(
            br#"{"choices":[],"kv_transfer_params":{"remote_engine_id":"e"}}"#,
        )
        .unwrap();
        let decode = json(&decode_body(&fields, response.kv_transfer_params).unwrap());
        assert_eq!(decode["kv_transfer_params"]["remote_engine_id"], "e");
        assert_eq!(decode["stream"], true);
    }
}
