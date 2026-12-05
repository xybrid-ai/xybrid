//! JSON-Schema → GBNF grammar conversion for constrained LLM decoding.
//!
//! The local llama.cpp backend can constrain token sampling to a
//! [GBNF](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
//! grammar via `llama_sampler_init_grammar`. That guarantees the model can only
//! emit text the grammar accepts — the foundation for reliable on-device data
//! extraction and structured output from small models, which otherwise drift
//! off valid JSON.
//!
//! llama.cpp ships a C++ `json_schema_to_grammar`, but it lives in the `common`
//! library which this build does not link, so the conversion is done here in
//! Rust against a deliberate **subset** of JSON Schema:
//!
//! - `type`: `object`, `array`, `string`, `integer`, `number`, `boolean`,
//!   `null` — or an array of those (e.g. `["string", "null"]` for nullable)
//! - `object`: `properties` (all emitted, in schema order — see below), nested
//!   objects
//! - `array`: `items`
//! - `enum`: scalar variants (string / number / boolean / null)
//!
//! Advanced constructs (`$ref`, `oneOf`/`anyOf`/`allOf`, `pattern`, numeric or
//! length bounds, tuple-form arrays) are intentionally unsupported — they would
//! require linking llama.cpp's `common`. See `.context/gbnf-design.md`.
//!
//! The rule shapes follow llama.cpp's own converter: JSON may carry a little
//! bounded whitespace between tokens, as models write it, and string values
//! reject raw control characters, as JSON requires.
//!
//! # Property order
//!
//! Objects are emitted with their properties in the order the schema lists
//! them, and the model must write them in that order. A model writes fields in
//! the order the schema suggests, so this matters for output quality.
//! [`json_schema_str_to_gbnf`] reads that order straight from the schema text.
//! [`json_schema_to_gbnf`] takes a parsed [`serde_json::Value`], whose objects
//! keep their keys in serde_json's map order — alphabetical unless serde_json's
//! `preserve_order` feature is enabled — so pass the schema as text to keep the
//! order it was written in.
//!
//! # Examples
//!
//! ```
//! use serde_json::json;
//! use xybrid_core::runtime_adapter::grammar::json_schema_to_gbnf;
//!
//! let gbnf = json_schema_to_gbnf(&json!({
//!     "type": "object",
//!     "properties": { "name": { "type": "string" }, "age": { "type": "integer" } }
//! }))
//! .unwrap();
//! assert!(gbnf.starts_with("root ::="));
//! ```

use std::collections::hash_map::{Entry, HashMap};
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Number, Value};

/// Error raised when a JSON schema cannot be converted to a GBNF grammar.
#[derive(Debug, thiserror::Error)]
pub enum GrammarError {
    /// The schema uses a construct this converter does not implement (e.g.
    /// `$ref`, `oneOf`, an unknown `type`).
    #[error("unsupported JSON schema construct: {0}")]
    Unsupported(String),

    /// The schema is structurally invalid (e.g. not an object, missing
    /// `items` on an array).
    #[error("invalid JSON schema: {0}")]
    Invalid(String),
}

/// Shared terminal rules appended to every generated grammar.
///
/// **Whitespace.** Object and array rules put `space` wherever JSON allows
/// whitespace: after `{`, `[` and `,`, around `:`, and before `}` and `]`.
/// Models write JSON with spaces — Gemma's tokenizer, for one, writes
/// `"key": "value"` as `":` followed by a separate ` "` token — so a grammar
/// that forbids all whitespace bans the very token the model wants next. Greedy
/// decoding then picks among tokens the model gives almost no probability, and
/// the values fill with junk such as `{"day":": ","task":": "}`.
///
/// `space` is **bounded**: at most two newlines and twenty spaces or tabs per
/// slot, as in llama.cpp's own converter. An unbounded `[ \t\n]*` let a greedy
/// model emit whitespace until `max_tokens` (#310); with a bound, the model has
/// to move on to the next structural token.
///
/// **Strings.** `char` rejects raw control characters (`\x00`–`\x1F`, `\x7F`),
/// which JSON only allows escaped.
///
/// Unused terminals are harmless to llama.cpp's grammar parser.
const TERMINALS: &str = r#"space ::= | " " | "\n"{1,2} [ \t]{0,20}
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
integer ::= "-"? ( "0" | [1-9] [0-9]* )
number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
boolean ::= "true" | "false"
null ::= "null"
"#;

/// Convert a JSON Schema (subset) into a GBNF grammar string suitable for
/// `GenerationConfig::with_grammar` / `llama_sampler_init_grammar`.
///
/// The returned grammar's entry rule is named `root`. Object properties follow
/// `schema`'s map order; use [`json_schema_str_to_gbnf`] to keep the order the
/// schema was written in (see the module docs).
///
/// # Errors
///
/// Returns [`GrammarError::Invalid`] if `schema` is structurally malformed, or
/// [`GrammarError::Unsupported`] if it uses a construct outside the supported
/// subset (see the module docs).
pub fn json_schema_to_gbnf(schema: &Value) -> Result<String, GrammarError> {
    convert_schema(&Node::from(schema))
}

/// Convert a JSON Schema provided as a JSON string.
///
/// Object properties keep the order they are written in `schema_json`. This is
/// the entry point the FFI bindings use, where the schema crosses the language
/// boundary as text rather than a parsed value.
///
/// # Errors
///
/// Returns [`GrammarError::Invalid`] if `schema_json` is not valid JSON, plus
/// everything [`json_schema_to_gbnf`] returns.
pub fn json_schema_str_to_gbnf(schema_json: &str) -> Result<String, GrammarError> {
    let schema: Node = serde_json::from_str(schema_json)
        .map_err(|e| GrammarError::Invalid(format!("schema is not valid JSON: {e}")))?;
    convert_schema(&schema)
}

fn convert_schema(schema: &Node) -> Result<String, GrammarError> {
    let mut builder = GrammarBuilder::default();
    let root = builder.convert(schema)?;
    Ok(builder.finish(&root))
}

/// A parsed JSON value whose objects keep their entries in document order.
///
/// `serde_json::Value` sorts object keys unless serde_json's `preserve_order`
/// feature is on, and that feature is workspace-wide (Cargo unifies it), so
/// enabling it would reorder JSON maps everywhere. Property order only matters
/// here, so the schema text is parsed into this type instead.
#[derive(Debug, Clone, PartialEq)]
enum Node {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Node>),
    /// Entries in document order. A repeated key replaces the earlier value in
    /// place, as serde_json does with `preserve_order`.
    Object(Vec<(String, Node)>),
}

impl From<&Value> for Node {
    fn from(value: &Value) -> Self {
        match value {
            Value::Null => Node::Null,
            Value::Bool(b) => Node::Bool(*b),
            Value::Number(n) => Node::Number(n.clone()),
            Value::String(s) => Node::String(s.clone()),
            Value::Array(items) => Node::Array(items.iter().map(Node::from).collect()),
            Value::Object(map) => Node::Object(
                map.iter()
                    .map(|(key, value)| (key.clone(), Node::from(value)))
                    .collect(),
            ),
        }
    }
}

impl<'de> Deserialize<'de> for Node {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NodeVisitor)
    }
}

struct NodeVisitor;

impl<'de> Visitor<'de> for NodeVisitor {
    type Value = Node;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Node, E> {
        Ok(Node::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Node, E> {
        Ok(Node::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Node, E> {
        Ok(Node::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Node, E> {
        Number::from_f64(v)
            .map(Node::Number)
            .ok_or_else(|| E::custom("number is not finite"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Node, E> {
        Ok(Node::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Node, E> {
        Ok(Node::String(v))
    }

    fn visit_unit<E>(self) -> Result<Node, E> {
        Ok(Node::Null)
    }

    fn visit_none<E>(self) -> Result<Node, E> {
        Ok(Node::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Node, D::Error> {
        Node::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Node, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Node::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Node, A::Error> {
        let capacity = map.size_hint().unwrap_or(0);
        let mut entries: Vec<(String, Node)> = Vec::with_capacity(capacity);
        // Each key's index in `entries`, so finding a repeated key stays
        // constant-time however wide the object is.
        let mut positions: HashMap<String, usize> = HashMap::with_capacity(capacity);
        while let Some((key, value)) = map.next_entry::<String, Node>()? {
            match positions.entry(key) {
                Entry::Occupied(position) => entries[*position.get()].1 = value,
                Entry::Vacant(position) => {
                    entries.push((position.key().clone(), value));
                    position.insert(entries.len() - 1);
                }
            }
        }
        Ok(Node::Object(entries))
    }
}

/// The value of `key` in a schema object's entries.
fn field<'a>(entries: &'a [(String, Node)], key: &str) -> Option<&'a Node> {
    entries
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// Accumulates generated rules and hands out unique rule names.
#[derive(Default)]
struct GrammarBuilder {
    rules: Vec<(String, String)>,
    counter: usize,
}

impl GrammarBuilder {
    /// Register a rule body and return its generated name.
    fn add_rule(&mut self, body: String) -> String {
        let name = format!("rule{}", self.counter);
        self.counter += 1;
        self.rules.push((name.clone(), body));
        name
    }

    /// Convert one schema node, returning the GBNF rule/terminal name that
    /// matches it.
    fn convert(&mut self, schema: &Node) -> Result<String, GrammarError> {
        let Node::Object(obj) = schema else {
            return Err(GrammarError::Invalid(
                "schema node must be an object".to_string(),
            ));
        };

        // `enum` short-circuits `type` — match any of the literal variants.
        if let Some(variants) = field(obj, "enum") {
            let Node::Array(variants) = variants else {
                return Err(GrammarError::Invalid("`enum` must be an array".to_string()));
            };
            return self.convert_enum(variants);
        }

        match field(obj, "type") {
            Some(Node::String(ty)) => self.convert_type(ty, obj),
            // Array-valued `type` (e.g. `["string", "null"]` for a nullable
            // field) becomes an alternation over the listed types.
            Some(Node::Array(types)) => {
                if types.is_empty() {
                    return Err(GrammarError::Invalid(
                        "`type` array must list at least one type".to_string(),
                    ));
                }
                let alts = types
                    .iter()
                    .map(|t| {
                        let Node::String(ty) = t else {
                            return Err(GrammarError::Invalid(
                                "`type` array entries must be strings".to_string(),
                            ));
                        };
                        self.convert_type(ty, obj)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if alts.len() == 1 {
                    return Ok(alts.into_iter().next().expect("len checked == 1"));
                }
                Ok(self.add_rule(alts.join(" | ")))
            }
            Some(_) => Err(GrammarError::Invalid(
                "`type` must be a string or an array of strings".to_string(),
            )),
            None => Err(GrammarError::Unsupported(
                "schema without `type` or `enum`".to_string(),
            )),
        }
    }

    /// Convert a single named `type` against its schema node.
    fn convert_type(&mut self, ty: &str, obj: &[(String, Node)]) -> Result<String, GrammarError> {
        match ty {
            "string" => Ok("string".to_string()),
            "integer" => Ok("integer".to_string()),
            "number" => Ok("number".to_string()),
            "boolean" => Ok("boolean".to_string()),
            "null" => Ok("null".to_string()),
            "object" => self.convert_object(obj),
            "array" => self.convert_array(obj),
            other => Err(GrammarError::Unsupported(format!("type `{other}`"))),
        }
    }

    fn convert_enum(&mut self, variants: &[Node]) -> Result<String, GrammarError> {
        if variants.is_empty() {
            return Err(GrammarError::Invalid(
                "`enum` must list at least one variant".to_string(),
            ));
        }
        let alts = variants
            .iter()
            .map(json_literal)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.add_rule(alts.join(" | ")))
    }

    /// `"{" space KEY space ":" space VALUE ( "," space … )* space "}"`, with
    /// the properties in the schema's order.
    fn convert_object(&mut self, obj: &[(String, Node)]) -> Result<String, GrammarError> {
        let props = match field(obj, "properties") {
            Some(Node::Object(props)) => props,
            Some(_) => {
                return Err(GrammarError::Invalid(
                    "`properties` must be an object".to_string(),
                ))
            }
            // No declared properties → match an empty JSON object.
            None => return Ok(self.add_rule("\"{\" space \"}\"".to_string())),
        };
        if props.is_empty() {
            return Ok(self.add_rule("\"{\" space \"}\"".to_string()));
        }

        let mut parts = vec!["\"{\" space".to_string()];
        for (i, (key, subschema)) in props.iter().enumerate() {
            let value_rule = self.convert(subschema)?;
            if i > 0 {
                parts.push("\",\" space".to_string());
            }
            parts.push(format!(
                "{} space \":\" space {value_rule}",
                gbnf_json_key(key)
            ));
        }
        parts.push("space \"}\"".to_string());
        Ok(self.add_rule(parts.join(" ")))
    }

    /// `"[" space ( ITEM ( "," space ITEM )* )? space "]"`.
    fn convert_array(&mut self, obj: &[(String, Node)]) -> Result<String, GrammarError> {
        let items = field(obj, "items")
            .ok_or_else(|| GrammarError::Unsupported("array without `items`".to_string()))?;
        let item_rule = self.convert(items)?;
        Ok(self.add_rule(format!(
            "\"[\" space ( {item_rule} ( \",\" space {item_rule} )* )? space \"]\""
        )))
    }

    /// Emit the full grammar text with `root` first, then generated rules, then
    /// the shared terminals.
    fn finish(&self, root: &str) -> String {
        let mut out = format!("root ::= {root}\n");
        for (name, body) in &self.rules {
            out.push_str(&format!("{name} ::= {body}\n"));
        }
        out.push_str(TERMINALS);
        out
    }
}

/// GBNF literal matching the JSON-quoted form of an object key, e.g.
/// `merchant` → `"\"merchant\""`.
///
/// The key is JSON-encoded first (quotes + JSON escapes, including `\u00XX`
/// for control characters) so the grammar matches the *escaped* form the model
/// must emit — never raw control characters, which would be invalid JSON.
/// That JSON text is then escaped once more for the GBNF literal syntax.
fn gbnf_json_key(key: &str) -> String {
    let json = serde_json::to_string(key).expect("serializing a &str to JSON string cannot fail");
    let mut out = String::with_capacity(json.len() + 8);
    out.push('"');
    for ch in json.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// GBNF literal matching a single scalar `enum` variant in its JSON form.
fn json_literal(v: &Node) -> Result<String, GrammarError> {
    match v {
        Node::String(s) => Ok(gbnf_json_key(s)),
        Node::Number(n) => Ok(format!("\"{n}\"")),
        Node::Bool(b) => Ok(format!("\"{b}\"")),
        Node::Null => Ok("\"null\"".to_string()),
        _ => Err(GrammarError::Unsupported(
            "enum variants must be scalars (string / number / boolean / null)".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn object_emits_root_keys_and_terminals() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": {
                "merchant": { "type": "string" },
                "total": { "type": "number" }
            }
        }))
        .unwrap();

        assert!(gbnf.starts_with("root ::="));
        assert!(gbnf.contains("\\\"merchant\\\""));
        assert!(gbnf.contains("\\\"total\\\""));
        // Shared terminals are always present.
        assert!(gbnf.contains("string ::="));
        assert!(gbnf.contains("number ::="));
        // Whitespace is allowed between tokens, as models write it, but only
        // a bounded amount: an unbounded rule let a greedy model emit newlines
        // until `max_tokens` (#310).
        assert!(gbnf.contains("space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"));
        assert!(!gbnf.contains("ws ::="));
        assert!(!gbnf.contains("[ \\t\\n]*"));
        assert!(!gbnf.contains("\" \"*"));
    }

    #[test]
    fn nested_object_and_array() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "name": { "type": "string" } }
                    }
                }
            }
        }))
        .unwrap();

        // Array produces the bracketed repetition shape.
        assert!(gbnf.contains("\"[\""));
        assert!(gbnf.contains("\\\"name\\\""));
    }

    #[test]
    fn string_enum_becomes_alternation() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": {
                "status": { "enum": ["open", "closed"] }
            }
        }))
        .unwrap();

        assert!(gbnf.contains("\\\"open\\\""));
        assert!(gbnf.contains("\\\"closed\\\""));
        assert!(gbnf.contains(" | "));
    }

    #[test]
    fn top_level_scalar_root() {
        let gbnf = json_schema_to_gbnf(&json!({ "type": "string" })).unwrap();
        assert!(gbnf.starts_with("root ::= string"));
    }

    #[test]
    fn unknown_type_is_unsupported() {
        let err = json_schema_to_gbnf(&json!({ "type": "tuple" })).unwrap_err();
        assert!(matches!(err, GrammarError::Unsupported(_)));
    }

    #[test]
    fn array_without_items_is_unsupported() {
        let err = json_schema_to_gbnf(&json!({ "type": "array" })).unwrap_err();
        assert!(matches!(err, GrammarError::Unsupported(_)));
    }

    #[test]
    fn non_object_schema_is_invalid() {
        let err = json_schema_to_gbnf(&json!("nope")).unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
    }

    #[test]
    fn str_variant_parses_then_converts() {
        let gbnf =
            json_schema_str_to_gbnf(r#"{"type":"object","properties":{"x":{"type":"string"}}}"#)
                .unwrap();
        assert!(gbnf.starts_with("root ::="));

        let err = json_schema_str_to_gbnf("not json {").unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
    }

    #[test]
    fn nullable_type_array_becomes_alternation() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": {
                "nickname": { "type": ["string", "null"] }
            }
        }))
        .unwrap();
        assert!(gbnf.contains("string | null"));
    }

    #[test]
    fn empty_or_non_string_type_array_is_invalid() {
        let err = json_schema_to_gbnf(&json!({ "type": [] })).unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
        let err = json_schema_to_gbnf(&json!({ "type": [42] })).unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
    }

    #[test]
    fn non_object_properties_is_invalid() {
        let err = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": true
        }))
        .unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
    }

    #[test]
    fn control_chars_in_keys_match_json_escaped_form() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": {
                "a\nb": { "type": "string" }
            }
        }))
        .unwrap();
        // The grammar must match the JSON-escaped key (`a\nb` with a
        // backslash-n), never a raw newline, which would be invalid JSON.
        assert!(gbnf.contains("a\\\\nb"));
        assert!(!gbnf.contains("a\nb"));
    }

    #[test]
    fn string_terminal_accepts_unicode_escapes() {
        let gbnf = json_schema_to_gbnf(&json!({ "type": "string" })).unwrap();
        assert!(gbnf.contains("[0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]"));
    }

    /// The body of the rule that `root` points at.
    fn root_rule(gbnf: &str) -> &str {
        let name = gbnf
            .lines()
            .next()
            .and_then(|line| line.strip_prefix("root ::= "))
            .expect("the grammar starts with root");
        let prefix = format!("{name} ::= ");
        gbnf.lines()
            .find_map(|line| line.strip_prefix(prefix.as_str()))
            .unwrap_or_else(|| panic!("{name} is defined in {gbnf}"))
    }

    /// Byte offset of the GBNF literal for JSON key `key` in `text`.
    fn key_at(text: &str, key: &str) -> usize {
        text.find(&format!(r#""\"{key}\"""#))
            .unwrap_or_else(|| panic!("key {key} is emitted in {text}"))
    }

    #[test]
    fn object_allows_whitespace_where_models_write_it() {
        let gbnf = json_schema_to_gbnf(&json!({
            "type": "object",
            "properties": { "day": { "type": "string" }, "task": { "type": "string" } }
        }))
        .unwrap();

        // Gemma writes `"day": "Friday"` as `":` + ` "`: the space after the
        // colon must be allowed, or the model's only likely token is banned.
        assert_eq!(
            root_rule(&gbnf),
            r#""{" space "\"day\"" space ":" space string "," space "\"task\"" space ":" space string space "}""#
        );
    }

    #[test]
    fn string_schema_keeps_the_declared_property_order() {
        let gbnf = json_schema_str_to_gbnf(
            r#"{"type":"object","properties":{"task":{"type":"string"},"day":{"type":"string"}}}"#,
        )
        .unwrap();

        let root = root_rule(&gbnf);
        assert!(key_at(root, "task") < key_at(root, "day"), "{root}");
    }

    #[test]
    fn nested_string_schema_keeps_order_at_every_level() {
        let gbnf = json_schema_str_to_gbnf(
            r#"{"type":"object","properties":{
                "z":{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"string"}}},
                "y":{"type":"array","items":{"type":"object","properties":{"d":{"type":"integer"},"c":{"type":"integer"}}}}
            }}"#,
        )
        .unwrap();

        let root = root_rule(&gbnf);
        assert!(key_at(root, "z") < key_at(root, "y"), "{root}");
        let rule_with = |key: &str| {
            gbnf.lines()
                .find(|line| line.contains(&format!(r#""\"{key}\"""#)))
                .unwrap_or_else(|| panic!("a rule names {key}: {gbnf}"))
        };
        let z = rule_with("b");
        assert!(key_at(z, "b") < key_at(z, "a"), "{z}");
        let y_item = rule_with("d");
        assert!(key_at(y_item, "d") < key_at(y_item, "c"), "{y_item}");
    }

    #[test]
    fn value_schema_keeps_its_map_order() {
        // A parsed `Value` has already lost the order it was written in; its
        // map order (alphabetical without serde_json's `preserve_order`) is
        // what the grammar follows.
        let schema = json!({
            "type": "object",
            "properties": { "task": { "type": "string" }, "day": { "type": "string" } }
        });
        let keys: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let gbnf = json_schema_to_gbnf(&schema).unwrap();
        let root = root_rule(&gbnf);
        assert!(key_at(root, keys[0]) < key_at(root, keys[1]), "{root}");
    }

    #[test]
    fn repeated_key_keeps_its_first_position_and_last_value() {
        let gbnf = json_schema_str_to_gbnf(
            r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"},"a":{"type":"integer"}}}"#,
        )
        .unwrap();
        assert_eq!(
            root_rule(&gbnf),
            r#""{" space "\"a\"" space ":" space integer "," space "\"b\"" space ":" space string space "}""#
        );
    }

    #[test]
    fn wide_string_schema_keeps_order_and_replaces_repeated_keys() {
        // Declared in descending order, so neither alphabetical nor numeric
        // sorting could produce it; `p0` is repeated last with a new type.
        const WIDTH: usize = 2_000;
        let mut props: Vec<String> = (0..WIDTH)
            .rev()
            .map(|i| format!(r#""p{i}":{{"type":"string"}}"#))
            .collect();
        props.push(r#""p0":{"type":"integer"}"#.to_string());
        let schema = format!(
            r#"{{"type":"object","properties":{{{}}}}}"#,
            props.join(",")
        );

        let gbnf = json_schema_str_to_gbnf(&schema).unwrap();
        let root = root_rule(&gbnf);
        let positions: Vec<usize> = (0..WIDTH)
            .rev()
            .map(|i| key_at(root, &format!("p{i}")))
            .collect();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(root.matches(r#""\"p0\"""#).count(), 1);
        assert!(root.ends_with(r#""\"p0\"" space ":" space integer space "}""#));
    }

    #[test]
    fn empty_object_and_array_allow_inner_whitespace() {
        let gbnf = json_schema_to_gbnf(&json!({ "type": "object" })).unwrap();
        assert_eq!(root_rule(&gbnf), r#""{" space "}""#);

        let gbnf = json_schema_to_gbnf(&json!({ "type": "array", "items": { "type": "integer" } }))
            .unwrap();
        assert_eq!(
            root_rule(&gbnf),
            r#""[" space ( integer ( "," space integer )* )? space "]""#
        );
    }

    #[test]
    fn string_rejects_raw_control_characters() {
        let gbnf = json_schema_to_gbnf(&json!({ "type": "string" })).unwrap();
        assert!(gbnf.contains(r#"string ::= "\"" char* "\"""#));
        assert!(gbnf.contains(r#"char ::= [^"\\\x7F\x00-\x1F] | "\\" ["\\/bfnrt] | "\\u" "#));
    }

    #[test]
    fn string_schema_enum_and_numbers_convert() {
        let gbnf = json_schema_str_to_gbnf(
            r#"{"type":"object","properties":{"n":{"enum":[1, 2.5, -3, true, null, "x"]}}}"#,
        )
        .unwrap();
        assert!(gbnf.contains(r#"rule0 ::= "1" | "2.5" | "-3" | "true" | "null" | "\"x\"""#));
    }

    #[test]
    fn string_schema_errors_match_the_value_path() {
        let err = json_schema_str_to_gbnf(r#"{"type":"object","properties":[]}"#).unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
        let err = json_schema_str_to_gbnf(r#"{"enum":[{"a":1}]}"#).unwrap_err();
        assert!(matches!(err, GrammarError::Unsupported(_)));
        let err = json_schema_str_to_gbnf(r#""nope""#).unwrap_err();
        assert!(matches!(err, GrammarError::Invalid(_)));
    }
}
