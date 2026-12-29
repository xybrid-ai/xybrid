//! What a GGUF file is, judged by its name: a language model, a companion that
//! only assists one, or one part of a split model.
//!
//! Hugging Face repositories mix all three. Selecting what to download,
//! generating metadata and trusting a cached copy share these rules so they
//! agree on which file is the model.

/// Name fragments used only by companion files: vision projectors and
/// separate speculative-decoding drafters.
const COMPANION_FRAGMENTS: &[&str] = &["mmproj", "drafter", "dspark", "dflash"];

/// File-name prefix of a separate multi-token-prediction head.
///
/// Only a prefix counts. MTP layers can also be built into a full model, which
/// may then carry "MTP" elsewhere in its name.
const MTP_HEAD_PREFIX: &str = "mtp-";

/// Whether `filename` (a repo-relative path) assists a model instead of being one.
pub(crate) fn is_gguf_companion(filename: &str) -> bool {
    let filename = filename.to_ascii_lowercase();
    let basename = filename.rsplit('/').next().unwrap_or(&filename);
    basename.starts_with(MTP_HEAD_PREFIX)
        || COMPANION_FRAGMENTS
            .iter()
            .any(|fragment| filename.contains(fragment))
}

/// One part of a split GGUF, named `<prefix>-00001-of-00003.gguf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GgufPart<'a> {
    prefix: &'a str,
    count: u32,
}

impl<'a> GgufPart<'a> {
    /// Returns `None` when `filename` does not follow llama.cpp's split naming.
    fn parse(filename: &'a str) -> Option<Self> {
        let (rest, count) = split_number(filename.strip_suffix(".gguf")?)?;
        let (prefix, index) = split_number(rest.strip_suffix("-of")?)?;
        (!prefix.is_empty() && (1..=count).contains(&index)).then_some(Self { prefix, count })
    }

    fn names(self) -> impl Iterator<Item = String> + 'a {
        (1..=self.count)
            .map(move |index| format!("{}-{index:05}-of-{:05}.gguf", self.prefix, self.count))
    }
}

/// Splits a trailing `-NNNNN` off `text`.
fn split_number(text: &str) -> Option<(&str, u32)> {
    let (rest, digits) = text.rsplit_once('-')?;
    if digits.len() != 5 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some((rest, digits.parse().ok()?))
}

/// Every file that makes up the model `filename` belongs to, first part first.
///
/// A model that is not split is its own single file.
pub(crate) fn gguf_model_parts(filename: &str) -> Vec<String> {
    match GgufPart::parse(filename) {
        Some(part) => part.names().collect(),
        None => vec![filename.to_string()],
    }
}

/// The parts of `filename`'s model for which `is_present` is false.
pub(crate) fn missing_gguf_parts(filename: &str, is_present: impl Fn(&str) -> bool) -> Vec<String> {
    gguf_model_parts(filename)
        .into_iter()
        .filter(|part| !is_present(part))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companions_are_recognized_by_file_name() {
        for companion in [
            "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "mmproj-F16.gguf",
            "Bonsai-27B-dspark-Q4_1.gguf",
        ] {
            assert!(is_gguf_companion(companion), "{companion}");
        }
    }

    #[test]
    fn a_model_with_built_in_mtp_is_not_a_companion() {
        for model in [
            "Qwen4-35B-A3B-MTP-Q4_K_M.gguf",
            "Qwen4-35B-A3B-mtp-Q4_K_M-00001-of-00002.gguf",
            "MTP/Qwen4-35B-A3B-Q4_K_M.gguf",
            "Qwen4-MTP-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf",
        ] {
            assert!(!is_gguf_companion(model), "{model}");
        }
    }

    #[test]
    fn any_part_names_the_whole_split_model() {
        assert_eq!(
            gguf_model_parts("Q8_0/model-Q8_0-00002-of-00003.gguf"),
            [
                "Q8_0/model-Q8_0-00001-of-00003.gguf",
                "Q8_0/model-Q8_0-00002-of-00003.gguf",
                "Q8_0/model-Q8_0-00003-of-00003.gguf",
            ]
        );
    }

    #[test]
    fn names_outside_the_split_convention_are_single_files() {
        for name in [
            "model-Q4_K_M.gguf",
            "model-1-of-2.gguf",
            "model-00003-of-00002.gguf",
            "model-00000-of-00002.gguf",
            "model-+0001-of-00002.gguf",
            "-00001-of-00002.gguf",
            "00001-of-00002.gguf",
        ] {
            assert_eq!(gguf_model_parts(name), [name]);
        }
    }
}
