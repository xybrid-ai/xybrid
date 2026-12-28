//! Reads `native-build.json` and resolves it for one build.
//!
//! The definition is the reviewed record of how xybrid builds llama.cpp:
//! the static archives each feature links, in link order, which of them
//! upstream installs and which this crate stages, the CMake options every
//! build sets, the system libraries upstream links, and the published
//! platform matrix. `build.rs` includes this module; the crate's
//! `tests/native_build.rs` includes it too and checks every published
//! profile against `tests/native-build-profiles.json`, which
//! `tools/scripts/native_build.py` generates from the same rules.
//!
//! Resolution is a filter over the definition, in its order:
//!
//! - **cmake**: every option for the OS, a feature option `ON` when its
//!   feature is enabled and `OFF` otherwise;
//! - **archives**: those whose required features are all enabled, named by
//!   the platform's toolchain (`unix`, `msvc` or `mingw`);
//! - **system libraries**: those whose OS and features match.
//!
//! The strict validation (unknown keys, unknown features, duplicates) lives
//! in `native_build.py`, which CI runs; this reader only rejects what would
//! make a build wrong.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

/// The schema this reader understands.
pub const SCHEMA: u32 = 1;

/// The definition file, next to `build.rs` so it ships in the crate.
pub const FILE: &str = "native-build.json";

/// The parsed definition.
#[derive(Debug, Deserialize)]
pub struct Definition {
    pub schema: u32,
    pub features: BTreeMap<String, String>,
    pub cmake: Vec<CMakeOption>,
    pub archives: Vec<Archive>,
    pub system_libraries: Vec<SystemLibrary>,
    pub feature_sets: BTreeMap<String, FeatureSet>,
    #[serde(default)]
    pub implied_features: BTreeMap<String, Vec<String>>,
    pub archive_names: BTreeMap<String, Naming>,
    pub platforms: BTreeMap<String, Platform>,
}

/// One CMake option: a constant, or `ON`/`OFF` with a feature.
#[derive(Debug, Deserialize)]
pub struct CMakeOption {
    pub name: String,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub feature: Option<String>,
    #[serde(default)]
    pub os: Option<Vec<String>>,
}

/// Whether upstream installs an archive or this crate stages it.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Install {
    Upstream,
    Stage,
}

/// One static archive.
#[derive(Debug, Deserialize)]
pub struct Archive {
    pub name: String,
    #[serde(default)]
    pub requires: Vec<String>,
    /// Part of the shared ggml that whisper.cpp and transcribe.cpp link.
    #[serde(default)]
    pub ggml: bool,
    /// Where it lands, relative to llama.cpp's CMake build directory.
    pub build_dir: String,
    pub install: Install,
    /// The file stem upstream builds when that differs from `name`, for an
    /// archive no CMake target of the tree produces.
    #[serde(default)]
    pub imported: Option<String>,
}

/// One system library or framework.
#[derive(Debug, Deserialize)]
pub struct SystemLibrary {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub framework: Option<String>,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    pub os: Option<Vec<String>>,
}

/// A named set of features: what Cargo's `vision` feature and
/// `XYBRID_LLAMA_CPP_VULKAN` select.
#[derive(Debug, Deserialize)]
pub struct FeatureSet {
    pub features: Vec<String>,
    #[serde(default)]
    pub os: Option<Vec<String>>,
}

/// File name patterns for one toolchain; `{name}` is the archive's name.
#[derive(Debug, Deserialize)]
pub struct Naming {
    pub default: String,
    /// The pattern for archives inside ggml's directory scope, where it
    /// differs (MinGW drops the `lib` prefix there).
    #[serde(default)]
    pub ggml: Option<String>,
}

/// A target triple the definition knows. Cargo reads only its naming rule:
/// the OS comes from `CARGO_CFG_TARGET_OS`, and `native_build.py` checks the
/// two agree for every listed triple.
#[derive(Debug, Deserialize)]
pub struct Platform {
    #[serde(default = "unix_naming")]
    pub archive_names: String,
}

fn unix_naming() -> String {
    "unix".to_string()
}

/// One archive of a resolved profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedArchive {
    /// The name consumers link (`cargo:rustc-link-lib=static=<name>`).
    pub name: String,
    /// Its file name under the toolchain's naming rule.
    pub file: String,
    /// The file the build tree holds, which differs for an imported archive.
    pub build_file: String,
    pub build_dir: String,
    pub staged: bool,
    pub ggml: bool,
}

/// A system library as `cargo:rustc-link-lib` takes it: `dylib=m`,
/// `framework=Metal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkLibrary {
    pub kind: &'static str,
    pub name: String,
}

impl LinkLibrary {
    pub fn directive(&self) -> String {
        format!("{}={}", self.kind, self.name)
    }
}

/// The definition resolved for one OS and set of features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub cmake: Vec<(String, String)>,
    pub archives: Vec<ResolvedArchive>,
    pub system_libraries: Vec<LinkLibrary>,
}

impl Profile {
    /// The archive file names, in link order.
    pub fn files(&self) -> Vec<String> {
        self.archives
            .iter()
            .map(|archive| archive.file.clone())
            .collect()
    }

    /// The archives this crate copies out of the build tree.
    pub fn staged(&self) -> impl Iterator<Item = &ResolvedArchive> {
        self.archives.iter().filter(|archive| archive.staged)
    }
}

fn enabled(requires: &[String], features: &BTreeSet<String>) -> bool {
    requires.iter().all(|feature| features.contains(feature))
}

fn applies(os: &Option<Vec<String>>, target_os: &str) -> bool {
    os.as_ref()
        .is_none_or(|oses| oses.iter().any(|os| os == target_os))
}

impl Definition {
    /// Parse a definition, rejecting a schema this reader does not know and
    /// references to features or naming rules it does not define.
    pub fn parse(text: &str) -> Result<Self, String> {
        let definition: Definition =
            serde_json::from_str(text).map_err(|error| format!("{FILE}: {error}"))?;
        if definition.schema != SCHEMA {
            return Err(format!(
                "{FILE}: schema {} is not the schema {SCHEMA} this build script reads",
                definition.schema
            ));
        }
        let unknown = definition
            .cmake
            .iter()
            .filter_map(|option| option.feature.as_ref())
            .chain(definition.archives.iter().flat_map(|a| &a.requires))
            .chain(definition.system_libraries.iter().flat_map(|l| &l.requires))
            .chain(definition.feature_sets.values().flat_map(|s| &s.features))
            .chain(definition.implied_features.values().flatten())
            .find(|feature| !definition.features.contains_key(*feature));
        if let Some(unknown) = unknown {
            return Err(format!("{FILE}: unknown feature `{unknown}`"));
        }
        for option in &definition.cmake {
            if option.value.is_some() == option.feature.is_some() {
                return Err(format!(
                    "{FILE}: option {} needs exactly one of value and feature",
                    option.name
                ));
            }
        }
        for library in &definition.system_libraries {
            if library.name.is_some() == library.framework.is_some() {
                return Err(format!(
                    "{FILE}: a system library needs exactly one of name and framework"
                ));
            }
        }
        if !definition.archive_names.contains_key("unix") {
            return Err(format!("{FILE}: no `unix` archive naming rule"));
        }
        for (target, platform) in &definition.platforms {
            if !definition
                .archive_names
                .contains_key(&platform.archive_names)
            {
                return Err(format!(
                    "{FILE}: {target} names unknown archive naming `{}`",
                    platform.archive_names
                ));
            }
        }
        Ok(definition)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Self::parse(&text)
    }

    /// The naming rule for a target: the definition's entry for a listed
    /// triple, otherwise MSVC's or MinGW's rule by the target's ABI, and
    /// Unix's `lib*.a` for everything else or a rule the definition lacks.
    pub fn naming_for(&self, target: &str, target_os: &str, target_env: &str) -> String {
        if let Some(platform) = self.platforms.get(target) {
            return platform.archive_names.clone();
        }
        let derived = match (target_os, target_env) {
            (_, "msvc") => "msvc",
            ("windows", _) => "mingw",
            _ => "unix",
        };
        if self.archive_names.contains_key(derived) {
            derived
        } else {
            "unix"
        }
        .to_string()
    }

    /// A feature set's features plus those the OS implies (Metal and
    /// Accelerate on Apple). Errors when the set is unknown or the OS does
    /// not support it.
    pub fn feature_set_features(
        &self,
        target_os: &str,
        feature_set: &str,
    ) -> Result<BTreeSet<String>, String> {
        let set = self
            .feature_sets
            .get(feature_set)
            .ok_or_else(|| format!("{FILE}: no feature set `{feature_set}`"))?;
        if !applies(&set.os, target_os) {
            return Err(format!(
                "feature set `{feature_set}` is not supported on {target_os}"
            ));
        }
        let implied = self.implied_features.get(target_os).into_iter().flatten();
        Ok(set.features.iter().chain(implied).cloned().collect())
    }

    /// The file name of `archive` (or of an imported archive's build-tree
    /// stem) under a naming rule.
    fn file_name(&self, naming: &str, archive: &Archive, stem: &str) -> String {
        let rule = &self.archive_names[naming];
        let pattern = match (&rule.ggml, archive.ggml) {
            (Some(ggml), true) => ggml,
            _ => &rule.default,
        };
        pattern.replace("{name}", stem)
    }

    /// The definition resolved for one OS, set of features and naming rule.
    pub fn resolve(&self, target_os: &str, features: &BTreeSet<String>, naming: &str) -> Profile {
        let cmake = self
            .cmake
            .iter()
            .filter(|option| applies(&option.os, target_os))
            .map(|option| {
                let value = match (&option.value, &option.feature) {
                    (Some(value), _) => value.clone(),
                    (None, Some(feature)) if features.contains(feature) => "ON".to_string(),
                    _ => "OFF".to_string(),
                };
                (option.name.clone(), value)
            })
            .collect();
        let archives = self
            .archives
            .iter()
            .filter(|archive| enabled(&archive.requires, features))
            .map(|archive| ResolvedArchive {
                name: archive.name.clone(),
                file: self.file_name(naming, archive, &archive.name),
                build_file: self.file_name(
                    naming,
                    archive,
                    archive.imported.as_deref().unwrap_or(&archive.name),
                ),
                build_dir: archive.build_dir.clone(),
                staged: archive.install == Install::Stage,
                ggml: archive.ggml,
            })
            .collect();
        let system_libraries = self
            .system_libraries
            .iter()
            .filter(|library| {
                enabled(&library.requires, features) && applies(&library.os, target_os)
            })
            .map(|library| match (&library.name, &library.framework) {
                (_, Some(framework)) => LinkLibrary {
                    kind: "framework",
                    name: framework.clone(),
                },
                (name, None) => LinkLibrary {
                    kind: "dylib",
                    name: name.clone().unwrap_or_default(),
                },
            })
            .collect();
        Profile {
            cmake,
            archives,
            system_libraries,
        }
    }
}
