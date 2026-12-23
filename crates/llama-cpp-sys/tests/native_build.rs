//! The build script's reading of `native-build.json`.
//!
//! `native-build-profiles.json` holds every published slice's profile as
//! `tools/scripts/native_build.py` resolves it; the Python tests keep it
//! current. Resolving the same slices here proves Cargo builds, stages,
//! links and checks exactly what the publisher and the release check expect.

#[path = "../native_build.rs"]
mod native_build;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use native_build::{Definition, Profile};
use serde_json::{json, Value};

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn raw_definition() -> Value {
    let text = std::fs::read_to_string(manifest_dir().join(native_build::FILE))
        .expect("native-build.json is readable");
    serde_json::from_str(&text).expect("native-build.json is JSON")
}

/// `CARGO_CFG_TARGET_OS` and `CARGO_CFG_TARGET_ENV` of a published triple.
fn target_cfg(target: &str) -> (&'static str, &'static str) {
    let os = if target.contains("android") {
        "android"
    } else if target.contains("apple-ios") {
        "ios"
    } else if target.contains("apple-darwin") {
        "macos"
    } else if target.contains("windows") {
        "windows"
    } else {
        "linux"
    };
    let env = if target.ends_with("-msvc") {
        "msvc"
    } else if target.contains("-gnu") {
        "gnu"
    } else {
        ""
    };
    (os, env)
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("a JSON array")
        .iter()
        .map(|item| item.as_str().expect("a string").to_string())
        .collect()
}

/// What `DEP_LLAMA_GGML_LINK_LIBS` carries before the build script appends
/// the C++ runtime: the ggml archives, then upstream's system libraries.
fn ggml_link(profile: &Profile) -> Vec<String> {
    profile
        .archives
        .iter()
        .filter(|archive| archive.ggml)
        .map(|archive| format!("static={}", archive.name))
        .chain(
            profile
                .system_libraries
                .iter()
                .map(|library| library.directive()),
        )
        .collect()
}

fn resolve(definition: &Definition, target: &str, feature_set: &str) -> Profile {
    let (os, env) = target_cfg(target);
    let features = definition
        .feature_set_features(os, feature_set)
        .expect("a supported feature set");
    definition.resolve(os, &features, &definition.naming_for(target, os, env))
}

#[test]
fn every_published_profile_matches_the_publishers_resolution() {
    let definition = Definition::load(&manifest_dir().join(native_build::FILE))
        .expect("native-build.json parses");
    let text = std::fs::read_to_string(manifest_dir().join("tests/native-build-profiles.json"))
        .expect("the published profiles are readable");
    let profiles: Value = serde_json::from_str(&text).expect("the published profiles are JSON");
    let rows = profiles["profiles"].as_array().expect("a profile list");
    assert_eq!(rows.len(), 20, "ten targets, base and vision each");
    for row in rows {
        let target = row["target"].as_str().expect("a target");
        let feature_set = row["feature_set"].as_str().expect("a feature set");
        let (os, _) = target_cfg(target);
        let features = definition
            .feature_set_features(os, feature_set)
            .expect("a supported feature set");
        let expected: BTreeSet<String> = strings(&row["features"]).into_iter().collect();
        assert_eq!(features, expected, "{target} {feature_set} features");

        let profile = resolve(&definition, target, feature_set);
        assert_eq!(
            profile.files(),
            strings(&row["archives"]),
            "{target} {feature_set} archives"
        );
        let staged: Vec<String> = profile.staged().map(|a| a.file.clone()).collect();
        assert_eq!(
            staged,
            strings(&row["staged"]),
            "{target} {feature_set} staging"
        );
        assert_eq!(
            ggml_link(&profile),
            strings(&row["ggml_link"]),
            "{target} {feature_set} ggml link"
        );
        let cmake: BTreeMap<String, String> = profile.cmake.iter().cloned().collect();
        assert_eq!(cmake.len(), profile.cmake.len(), "an option set twice");
        let expected: BTreeMap<String, String> = row["cmake"]
            .as_object()
            .expect("a CMake option map")
            .iter()
            .map(|(name, value)| (name.clone(), value.as_str().expect("a value").to_string()))
            .collect();
        assert_eq!(cmake, expected, "{target} {feature_set} CMake options");
    }
}

#[test]
fn a_new_vision_archive_is_linked_staged_and_required_after_one_definition_edit() {
    let mut raw = raw_definition();
    raw["archives"]
        .as_array_mut()
        .expect("an archive list")
        .push(json!({
            "name": "vendor-synthetic",
            "requires": ["vision"],
            "build_dir": "vendor/synthetic",
            "install": "stage",
        }));
    let definition = Definition::parse(&raw.to_string()).expect("the edited definition parses");
    for (target, file) in [
        ("x86_64-pc-windows-msvc", "vendor-synthetic.lib"),
        ("aarch64-apple-ios", "libvendor-synthetic.a"),
        ("x86_64-unknown-linux-gnu", "libvendor-synthetic.a"),
    ] {
        let vision = resolve(&definition, target, "vision");
        let archive = vision
            .archives
            .iter()
            .find(|archive| archive.name == "vendor-synthetic")
            .expect("the vision profile links the new archive");
        assert!(archive.staged && !archive.ggml, "{target}");
        assert_eq!(archive.build_dir, "vendor/synthetic");
        assert_eq!(archive.build_file, file);
        assert!(
            vision.files().contains(&file.to_string()),
            "{target} slices require it"
        );
        let base = resolve(&definition, target, "base");
        assert!(base.archives.iter().all(|a| a.name != "vendor-synthetic"));
    }
}

#[test]
fn an_imported_archive_is_staged_from_its_build_file_under_its_link_name() {
    let mut raw = raw_definition();
    raw["archives"]
        .as_array_mut()
        .expect("an archive list")
        .push(json!({
            "name": "ggml-vulkan-shaderc-combined",
            "requires": ["vulkan"],
            "ggml": true,
            "imported": "shaderc_combined",
            "build_dir": "vk-shaderc/lib/Release",
            "install": "stage",
        }));
    let definition = Definition::parse(&raw.to_string()).expect("the edited definition parses");
    let profile = resolve(&definition, "x86_64-unknown-linux-gnu", "vulkan");
    let archive = profile.staged().next().expect("one staged archive");
    assert_eq!(archive.file, "libggml-vulkan-shaderc-combined.a");
    assert_eq!(archive.build_file, "libshaderc_combined.a");
    assert!(ggml_link(&profile).contains(&"static=ggml-vulkan-shaderc-combined".to_string()));
}

#[test]
fn vulkan_is_refused_off_linux_and_apple_implies_metal() {
    let definition = Definition::parse(&raw_definition().to_string()).expect("parses");
    assert!(definition.feature_set_features("macos", "vulkan").is_err());
    assert!(definition
        .feature_set_features("windows", "vision-vulkan")
        .is_err());
    let ios = definition
        .feature_set_features("ios", "base")
        .expect("base");
    assert!(ios.contains("metal") && ios.contains("accelerate"));
    // An unlisted Windows triple derives its naming from the ABI.
    assert_eq!(
        definition.naming_for("aarch64-pc-windows-msvc", "windows", "msvc"),
        "msvc"
    );
    assert_eq!(
        definition.naming_for("i686-pc-windows-gnu", "windows", "gnu"),
        "mingw"
    );
    assert_eq!(
        definition.naming_for("riscv64gc-unknown-linux-gnu", "linux", "gnu"),
        "unix"
    );
}

/// One change to a parsed definition.
type Edit = fn(&mut Value);

#[test]
fn malformed_definitions_are_refused() {
    let edits: [(&str, Edit); 4] = [
        ("schema", |raw| raw["schema"] = json!(2)),
        ("unknown feature", |raw| {
            raw["archives"][0]["requires"] = json!(["vison"]);
        }),
        ("exactly one of value and feature", |raw| {
            raw["cmake"][0]["feature"] = json!("vision");
        }),
        ("exactly one of name and framework", |raw| {
            raw["system_libraries"][0]["framework"] = json!("Foundation");
        }),
    ];
    for (message, edit) in edits {
        let mut raw = raw_definition();
        edit(&mut raw);
        let error = Definition::parse(&raw.to_string()).expect_err(message);
        assert!(error.contains(message), "{error}");
    }
}
