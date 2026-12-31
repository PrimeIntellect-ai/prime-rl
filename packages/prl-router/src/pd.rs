//! Request rewrites of a disaggregated (NIXL) turn: prefill computes the prompt's
//! KV and one token, decode pulls that KV and generates. Only the top level of
//! the request is parsed; every other value (e.g. `token_ids`) is copied as raw
//! JSON. Prefill also returns the prompt's routed experts, which decode does not
//! compute, and [`merge_response`] adds them to decode's response.

use std::borrow::Cow;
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

/// The JSON object of `fields`, in a buffer of its size: a growing one would end up twice as large as a long prompt.
fn to_json(fields: &BTreeMap<&str, &RawValue>) -> serde_json::Result<Vec<u8>> {
    let size: usize = fields
        .iter()
        .map(|(key, value)| key.len() + value.get().len() + 8)
        .sum();
    let mut out = Vec::with_capacity(size + 2);
    serde_json::to_writer(&mut out, fields)?;
    Ok(out)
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
            Some(v) if v.get() != "null" => serde_json::from_str(v.get())?,
            _ => Map::new(),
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
    to_json(&out)
}

/// The decode request: the client's request plus the `kv_transfer_params` that
/// prefill returned. With routed experts, decode returns rows from
/// `routed_experts_start` on (vLLM's `routed_experts_prompt_start`, vllm-project/vllm#62056),
/// where prefill's rows end, so it uses the transferred KV instead of recomputing the prompt.
pub fn decode_body(
    fields: &Fields,
    path: &str,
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
    let routed_start;
    if let Some(start) = routed_experts_start {
        if path == GENERATE_PATH {
            let mut params: Map<String, Value> = match fields.get("sampling_params") {
                Some(v) if v.get() != "null" => serde_json::from_str(v.get())?,
                _ => Map::new(),
            };
            params.insert("routed_experts_prompt_start".into(), json!(start));
            routed_start = raw(&Value::Object(params));
            out.insert("sampling_params", &routed_start);
        } else {
            routed_start = raw(&json!(start));
            out.insert("routed_experts_prompt_start", &routed_start);
        }
    }
    to_json(&out)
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
    pub fn routed_experts(&self) -> Result<Option<RoutedExperts<'_>>, String> {
        let raw = self.choices.first().and_then(|c| c.routed_experts);
        raw.filter(|v| v.get() != "null")
            .map(|raw| RoutedExperts::parse(raw, "prefill"))
            .transpose()
    }
}

/// What the router reads of decode's response. The rest reaches the client as decode wrote it.
#[derive(serde::Deserialize)]
pub struct DecodeResponse<'a> {
    #[serde(borrow, default)]
    pub kv_transfer_params: Option<&'a RawValue>,
    #[serde(borrow, default)]
    pub choices: Vec<DecodeChoice<'a>>,
}

#[derive(serde::Deserialize)]
pub struct DecodeChoice<'a> {
    #[serde(borrow, default)]
    pub token_ids: Option<&'a RawValue>,
    #[serde(borrow, default)]
    routed_experts: Option<&'a RawValue>,
}

/// Routed experts of a span of positions: `shape` is `[rows, layers, topk]`,
/// `data` the rows in base64, `start` the position of the first row.
#[derive(serde::Deserialize)]
pub struct RoutedExperts<'a> {
    #[serde(borrow)]
    data: Cow<'a, str>,
    shape: [usize; 3],
    #[serde(borrow)]
    dtype: Cow<'a, str>,
    start: usize,
}

impl<'a> RoutedExperts<'a> {
    fn parse(raw: &'a RawValue, role: &str) -> Result<Self, String> {
        let rows: Self =
            serde_json::from_str(raw.get()).map_err(|e| format!("{role} routed_experts: {e}"))?;
        let itemsize = match &*rows.dtype {
            "uint8" => 1,
            "uint16" => 2,
            dtype => {
                return Err(format!(
                    "{role} routed_experts has unsupported dtype {dtype:?}"
                ))
            }
        };
        let expected = rows
            .shape
            .iter()
            .try_fold(itemsize, |bytes: usize, dim| bytes.checked_mul(*dim));
        if !rows.data.len().is_multiple_of(4) || expected != Some(rows.bytes()) {
            return Err(format!(
                "{role} routed_experts has {} bytes for shape {:?}",
                rows.bytes(),
                rows.shape
            ));
        }
        Ok(rows)
    }

    /// Length of the rows once decoded.
    fn bytes(&self) -> usize {
        let padding = self.data.bytes().rev().take_while(|b| *b == b'=').count();
        (self.data.len() / 4 * 3).saturating_sub(padding)
    }

    /// The position after the last row: where decode's routed experts should start.
    pub fn end(&self) -> usize {
        self.start + self.shape[0]
    }

    /// Write these rows followed by decode's rows from where these end. Rows of a decode engine
    /// that starts earlier overlap these and are dropped.
    fn write_joined(&self, decode: &Self, out: &mut Vec<u8>) -> Result<(), String> {
        let [rows, layers, topk] = self.shape;
        if (&self.shape[1..], &self.dtype) != (&decode.shape[1..], &decode.dtype) {
            return Err("prefill and decode routed_experts differ in layers, topk or dtype".into());
        }
        if decode.start > self.end() {
            return Err(format!(
                "decode routed_experts start at row {}, after prefill's rows end at {}",
                decode.start,
                self.end()
            ));
        }
        let decode_rows = decode.shape[0];
        let skip = (self.end() - decode.start).min(decode_rows);
        // The client looks for `data` as the first key.
        out.extend_from_slice(b"{\"data\":\"");
        if skip == 0 && self.bytes().is_multiple_of(3) {
            // Base64 encodes three bytes at a time, so the two strings join without decoding megabytes.
            out.extend_from_slice(self.data.as_bytes());
            out.extend_from_slice(decode.data.as_bytes());
        } else {
            let decoded = |rows: &Self| {
                STANDARD
                    .decode(rows.data.as_bytes())
                    .map_err(|e| format!("routed_experts data: {e}"))
            };
            let (mut data, tail) = (decoded(self)?, decoded(decode)?);
            data.extend_from_slice(&tail[skip * tail.len() / decode_rows.max(1)..]);
            out.extend_from_slice(STANDARD.encode(&data).as_bytes());
        }
        let rest = format!(
            "\",\"shape\":[{},{layers},{topk}],\"dtype\":\"{}\",\"start\":{}}}",
            rows + decode_rows - skip,
            self.dtype,
            self.start
        );
        out.extend_from_slice(rest.as_bytes());
        Ok(())
    }
}

/// Decode's response `body` with prefill's routed-experts rows put before each choice's own. `decode` is
/// `body`, parsed.
pub fn merge_response(
    prefill: &RoutedExperts,
    body: &[u8],
    decode: &DecodeResponse,
) -> Result<Vec<u8>, String> {
    if decode.choices.is_empty() {
        return Err("decode response has no choices".into());
    }
    let mut out = Vec::with_capacity(body.len() + prefill.data.len() * decode.choices.len() + 256);
    let mut copied = 0;
    for choice in &decode.choices {
        let raw = choice
            .routed_experts
            .filter(|v| v.get() != "null")
            .ok_or("decode choice has no routed_experts")?;
        // `raw` borrows from `body`, so its address gives its position.
        let at = raw.get().as_ptr() as usize - body.as_ptr() as usize;
        out.extend_from_slice(&body[copied..at]);
        prefill.write_joined(&RoutedExperts::parse(raw, "decode")?, &mut out)?;
        copied = at + raw.get().len();
    }
    out.extend_from_slice(&body[copied..]);
    Ok(out)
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
        let decode =
            json(&decode_body(&fields, GENERATE_PATH, response.kv_transfer_params, None).unwrap());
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
        let end = prefill.routed_experts().unwrap().map(|rows| rows.end());
        assert_eq!(end, Some(2));
        let decode = json(&decode_body(&fields, GENERATE_PATH, None, end).unwrap());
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
        let rows = prefill.routed_experts().unwrap().unwrap();
        let merge = |decode: Value| {
            let body = decode.to_string();
            let parsed: DecodeResponse = serde_json::from_str(&body).unwrap();
            merge_response(&rows, body.as_bytes(), &parsed).map(|merged| json(&merged))
        };
        // An older decode engine returns rows from 1 on: the overlapping row is dropped.
        let overlap = json!({"id": "r", "choices": [{"index": 0, "routed_experts": experts(1, &[[9, 9], [5, 6], [7, 8]]), "token_ids": [7]}]});
        let joined = experts(0, &[[1, 2], [3, 4], [5, 6], [7, 8]]);
        assert_eq!(
            merge(overlap).unwrap(),
            json!({"id": "r", "choices": [{"index": 0, "routed_experts": joined, "token_ids": [7]}]})
        );
        // A gap between prefill's and decode's rows cannot be filled.
        assert!(merge(json!({"choices": [{"routed_experts": experts(3, &[[7, 8]])}]})).is_err());
        assert!(merge(json!({"choices": [{}]})).is_err());
        let mut short = experts(2, &[[5, 6]]);
        short["shape"] = json!([2, 1, 2]);
        assert!(merge(json!({"choices": [{"routed_experts": short}]})).is_err());
    }

    #[test]
    fn rows_join_for_every_base64_alignment() {
        let row = |i: usize| [i as u8, 255 - i as u8];
        for split in 0..7 {
            let (head, tail): (Vec<_>, Vec<_>) =
                ((0..split).map(row).collect(), (split..7).map(row).collect());
            let prefill_json =
                json!({"choices": [{"routed_experts": experts(0, &head)}]}).to_string();
            let prefill: PrefillResponse = serde_json::from_str(&prefill_json).unwrap();
            let body = json!({"choices": [{"routed_experts": experts(split, &tail)}]}).to_string();
            let parsed: DecodeResponse = serde_json::from_str(&body).unwrap();
            let rows = prefill.routed_experts().unwrap().unwrap();
            let merged = merge_response(&rows, body.as_bytes(), &parsed).unwrap();
            let all: Vec<_> = (0..7).map(row).collect();
            assert_eq!(
                json(&merged)["choices"][0]["routed_experts"],
                experts(0, &all)
            );
        }
    }
}
