//! Request rewrites of a disaggregated (NIXL) turn: prefill computes the prompt's
//! KV and one token, decode pulls that KV and generates. Only the top level of
//! the request is parsed; every other value (e.g. `token_ids`) is copied as raw
//! JSON. Prefill also returns the prompt's routed experts, which decode does not
//! compute, and [`merge_response`] adds them to decode's response.

use std::collections::BTreeMap;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::value::RawValue;
use serde_json::{json, Map, Value};

pub const GENERATE_PATH: &str = "/inference/v1/generate";
pub const PD_PATHS: [&str; 3] = ["/v1/chat/completions", "/v1/completions", GENERATE_PATH];

const NIXL_PREFILL_PARAMS: &str = r#"{"do_remote_decode":true,"do_remote_prefill":false,"remote_engine_id":null,"remote_block_ids":null,"remote_host":null,"remote_port":null}"#;

pub type Fields<'a> = BTreeMap<String, &'a RawValue>;

pub fn parse(body: &[u8]) -> serde_json::Result<Fields<'_>> {
    serde_json::from_slice(body)
}

fn is_set(value: Option<&RawValue>) -> bool {
    value.is_some_and(|v| v.get() != "null")
}

/// Whether the request must run whole on a decode engine instead of prefill then decode:
/// - It asks for prompt logprobs, at the top level or in `sampling_params`. vLLM computes them only by
///   running the prompt itself (it ignores transferred KV for such a request), so P/D gains nothing.
/// - It has several prompts (a `/v1/completions` batch) or several samples (`n` > 1). Prefill returns
///   one `kv_transfer_params`, and decode would apply it to every prompt or sample.
pub fn runs_whole_on_decode(fields: &Fields) -> bool {
    #[derive(serde::Deserialize)]
    struct Sampling<'a> {
        #[serde(borrow, default)]
        prompt_logprobs: Option<&'a RawValue>,
        #[serde(default)]
        n: Option<u64>,
    }
    let sampling = fields
        .get("sampling_params")
        .and_then(|v| serde_json::from_str::<Sampling>(v.get()).ok());
    let n = |value: Option<u64>| value.is_some_and(|n| n > 1);
    is_set(fields.get("prompt_logprobs").copied())
        || sampling
            .as_ref()
            .is_some_and(|s| is_set(s.prompt_logprobs) || n(s.n))
        || n(fields.get("n").and_then(|v| v.get().parse().ok()))
        || fields.get("prompt").is_some_and(|v| is_batch(v.get()))
}

/// A completions `prompt` that holds several prompts: a list of strings or of token lists. A list of token ids
/// is one prompt.
fn is_batch(prompt: &str) -> bool {
    match serde_json::from_str::<Vec<&RawValue>>(prompt) {
        Ok(items) => {
            items.len() > 1
                && !items[0]
                    .get()
                    .starts_with(|c: char| c == '-' || c.is_ascii_digit())
        }
        Err(_) => false,
    }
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
/// that make prefill keep the KV for a remote decode. `decode_handle` makes
/// prefill first read the session's previous turn from decode (see `handles`).
pub fn prefill_body(
    fields: &Fields,
    path: &str,
    decode_handle: Option<&Value>,
) -> serde_json::Result<Vec<u8>> {
    let kv_transfer_params = match decode_handle {
        Some(handle) => raw(handle),
        None => RawValue::from_string(NIXL_PREFILL_PARAMS.into())?,
    };
    let mut owned: Vec<(&str, Box<RawValue>)> = vec![
        ("stream", raw(&Value::Bool(false))),
        ("kv_transfer_params", kv_transfer_params),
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
/// prefill returned. With routed experts, decode returns rows from
/// `routed_experts_start` on (vLLM's `routed_experts_prompt_start`, vllm-project/vllm#62056),
/// where prefill's rows end, so it uses the transferred KV instead of recomputing the prompt.
pub fn decode_body(
    fields: &Fields,
    kv_transfer_params: Option<&RawValue>,
    routed_experts_start: Option<usize>,
) -> serde_json::Result<Vec<u8>> {
    let mut out: BTreeMap<&str, &RawValue> = fields
        .iter()
        .map(|(key, value)| (key.as_str(), *value))
        .collect();
    if let Some(params) = kv_transfer_params {
        out.insert("kv_transfer_params", params);
    }
    let sampling_params;
    if let (Some(start), Some(params)) = (routed_experts_start, fields.get("sampling_params")) {
        let mut params: Map<String, Value> = serde_json::from_str(params.get())?;
        params.insert("routed_experts_prompt_start".into(), json!(start));
        sampling_params = raw(&Value::Object(params));
        out.insert("sampling_params", &sampling_params);
    }
    serde_json::to_vec(&out)
}

#[derive(serde::Deserialize)]
pub struct PrefillResponse<'a> {
    #[serde(borrow, default)]
    pub kv_transfer_params: Option<&'a RawValue>,
    #[serde(borrow, default)]
    choices: Vec<PrefillChoice<'a>>,
}

#[derive(serde::Deserialize)]
struct PrefillChoice<'a> {
    #[serde(borrow, default)]
    routed_experts: Option<&'a RawValue>,
}

impl PrefillResponse<'_> {
    pub fn routed_experts(&self) -> Option<&RawValue> {
        self.choices
            .first()?
            .routed_experts
            .filter(|v| v.get() != "null")
    }
}

/// Routed experts of a span of positions: `shape` is `[rows, layers, topk]`,
/// `data` the rows as base64 bytes, `start` the position of the first row.
struct RoutedExperts {
    start: usize,
    rows: usize,
    layers: usize,
    topk: usize,
    dtype: String,
    data: Vec<u8>,
}

impl RoutedExperts {
    fn parse(value: &Value, name: &str) -> Result<Self, String> {
        let field = |key: &str| value.get(key).ok_or_else(|| format!("{name} has no {key}"));
        let dims: Vec<usize> = serde_json::from_value(field("shape")?.clone())
            .map_err(|e| format!("{name} shape: {e}"))?;
        let [rows, layers, topk] = dims[..] else {
            return Err(format!("{name} shape must have 3 dims, not {dims:?}"));
        };
        let dtype = field("dtype")?.as_str().unwrap_or_default().to_owned();
        let itemsize = match dtype.as_str() {
            "uint8" => 1,
            "uint16" => 2,
            _ => return Err(format!("{name} has unsupported dtype {dtype:?}")),
        };
        let data = STANDARD
            .decode(field("data")?.as_str().unwrap_or_default())
            .map_err(|e| format!("{name} data: {e}"))?;
        if data.len() != rows * layers * topk * itemsize {
            return Err(format!(
                "{name} has {} bytes for shape {dims:?}",
                data.len()
            ));
        }
        let start = field("start")?
            .as_u64()
            .ok_or_else(|| format!("{name} start"))? as usize;
        Ok(Self {
            start,
            rows,
            layers,
            topk,
            dtype,
            data,
        })
    }

    fn end(&self) -> usize {
        self.start + self.rows
    }

    /// Prefill's rows followed by decode's rows from where prefill's end. Rows of a
    /// decode engine that starts earlier overlap prefill's rows and are dropped.
    fn join(self, decode: Self) -> Result<Value, String> {
        if (self.layers, self.topk, &self.dtype) != (decode.layers, decode.topk, &decode.dtype) {
            return Err("prefill and decode routed_experts differ in layers, topk or dtype".into());
        }
        if decode.start > self.end() {
            return Err(format!(
                "decode routed_experts start at row {}, after prefill's rows end at {}",
                decode.start,
                self.end()
            ));
        }
        let skip = (self.end() - decode.start).min(decode.rows);
        let mut data = self.data;
        data.extend_from_slice(&decode.data[skip * decode.data.len() / decode.rows.max(1)..]);
        Ok(json!({
            "data": STANDARD.encode(&data),
            "shape": [self.rows + decode.rows - skip, self.layers, self.topk],
            "dtype": self.dtype,
            "start": self.start,
        }))
    }
}

/// Where decode's routed experts should start: the end of prefill's rows. Reads only their start and shape.
pub fn routed_experts_end(prefill: &PrefillResponse) -> Result<Option<usize>, String> {
    #[derive(serde::Deserialize)]
    struct Span {
        start: usize,
        shape: Vec<usize>,
    }
    let Some(raw) = prefill.routed_experts() else {
        return Ok(None);
    };
    let span: Span =
        serde_json::from_str(raw.get()).map_err(|e| format!("prefill routed_experts: {e}"))?;
    match span.shape.first() {
        Some(rows) if span.shape.len() == 3 => Ok(Some(span.start + rows)),
        _ => Err(format!(
            "prefill routed_experts shape must have 3 dims, not {:?}",
            span.shape
        )),
    }
}

/// Put prefill's routed-experts rows before each decode choice's own.
pub fn merge_response(prefill: &PrefillResponse, decode: &mut Value) -> Result<(), String> {
    let Some(raw) = prefill.routed_experts() else {
        return Ok(());
    };
    let prefill_rows: Value = serde_json::from_str(raw.get()).map_err(|e| e.to_string())?;
    let choices = decode
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .ok_or("decode response has no choices")?;
    for choice in choices {
        let rows = choice
            .get("routed_experts")
            .filter(|v| !v.is_null())
            .ok_or("decode choice has no routed_experts")?;
        let rows = RoutedExperts::parse(rows, "decode routed_experts")?;
        choice["routed_experts"] =
            RoutedExperts::parse(&prefill_rows, "prefill routed_experts")?.join(rows)?;
    }
    Ok(())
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
        let prefill = json(&prefill_body(&fields, GENERATE_PATH, None).unwrap());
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
        let prefill = json(&prefill_body(&fields, "/v1/chat/completions", None).unwrap());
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
        let decode = json(&decode_body(&fields, response.kv_transfer_params, None).unwrap());
        assert_eq!(decode["kv_transfer_params"]["remote_engine_id"], "e");
        assert_eq!(decode["stream"], true);
    }

    fn experts(start: usize, rows: &[[u8; 2]]) -> Value {
        let data: Vec<u8> = rows.iter().flatten().copied().collect();
        json!({"data": STANDARD.encode(data), "shape": [rows.len(), 1, 2], "dtype": "uint8", "start": start})
    }

    #[test]
    fn prefill_reads_the_decode_handle() {
        let fields = parse(br#"{"token_ids":[1,2],"sampling_params":{"max_tokens":8}}"#).unwrap();
        let handle = json!({"do_remote_decode": true, "remote_block_ids": [1]});
        let prefill = json(&prefill_body(&fields, GENERATE_PATH, Some(&handle)).unwrap());
        assert_eq!(prefill["kv_transfer_params"], handle);
    }

    #[test]
    fn decode_starts_routed_experts_where_prefill_ends() {
        let body = br#"{"token_ids":[1,2,3],"sampling_params":{"max_tokens":8}}"#;
        let fields = parse(body).unwrap();
        let prefill_json =
            json!({"choices": [{"routed_experts": experts(0, &[[1, 2], [3, 4]])}]}).to_string();
        let prefill: PrefillResponse = serde_json::from_str(&prefill_json).unwrap();
        let end = routed_experts_end(&prefill).unwrap();
        assert_eq!(end, Some(2));
        let decode = json(&decode_body(&fields, None, end).unwrap());
        assert_eq!(decode["sampling_params"]["routed_experts_prompt_start"], 2);
        assert_eq!(decode["sampling_params"]["max_tokens"], 8);
    }

    #[test]
    fn prompt_logprobs_batches_and_samples_run_whole_on_decode() {
        let whole = |body: &[u8]| runs_whole_on_decode(&parse(body).unwrap());
        assert!(whole(br#"{"sampling_params":{"prompt_logprobs":1}}"#));
        assert!(whole(br#"{"prompt_logprobs":0}"#));
        assert!(!whole(
            br#"{"sampling_params":{"prompt_logprobs":null},"prompt_logprobs":null}"#
        ));
        assert!(!whole(br#"{"sampling_params":{"max_tokens":4}}"#));
        assert!(whole(br#"{"prompt":["a","b"]}"#));
        assert!(whole(br#"{"prompt":[[1,2],[3]]}"#));
        assert!(!whole(br#"{"prompt":[1,2,3]}"#));
        assert!(!whole(br#"{"prompt":["a"]}"#));
        assert!(!whole(br#"{"prompt":"a"}"#));
        assert!(whole(br#"{"n":2}"#));
        assert!(whole(br#"{"sampling_params":{"n":4}}"#));
        assert!(!whole(br#"{"n":1,"sampling_params":{"n":1}}"#));
    }

    #[test]
    fn merge_joins_routed_experts() {
        let prefill_json = json!({
            "choices": [{"routed_experts": experts(0, &[[1, 2], [3, 4]])}],
        })
        .to_string();
        let prefill: PrefillResponse = serde_json::from_str(&prefill_json).unwrap();
        // An older decode engine returns rows from 1 on: the overlapping row is dropped.
        let mut decode =
            json!({"choices": [{"routed_experts": experts(1, &[[9, 9], [5, 6], [7, 8]])}]});
        merge_response(&prefill, &mut decode).unwrap();
        assert_eq!(
            decode["choices"][0]["routed_experts"],
            experts(0, &[[1, 2], [3, 4], [5, 6], [7, 8]])
        );
        // A gap between prefill's and decode's rows cannot be filled.
        let mut gap = json!({"choices": [{"routed_experts": experts(3, &[[7, 8]])}]});
        assert!(merge_response(&prefill, &mut gap).is_err());
        let mut missing = json!({"choices": [{}]});
        assert!(merge_response(&prefill, &mut missing).is_err());
    }
}
