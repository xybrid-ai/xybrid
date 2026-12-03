## User

@Transcript of Hermes Model Smoke Test.md  it's merged

## Assistant

[50 messages elided]

The first run has started and resolved its version. While it runs: v0.21.0's npm publish failed because `ai.xybrid:xybrid-kotlin:0.21.0` never reached Maven Central. I'll wait for the Android and iOS jobs to finish.

[48 messages elided]

The iOS job is still running, so I'll wait for it before reporting.

[17 messages elided]

I ran the published-package smoke for the first time since the merge, against npm `latest` (0.20.0). **iOS passed and Android failed.** The Android failure is a real bug in the shipped SDK, not emulator flakiness, so the smoke caught exactly the kind of problem it exists for.

Run: https://github.com/xybrid-ai/xybrid/actions/runs/46323336218

**What broke on Android**

- The Expo 58 Release build runs R8, which removes Java code it thinks is unused. It removed `ai.xybrid.Native.boltffiFutureContinuationCallback(JB)V`.
- When `libxybrid_bolt.so` loads, its `JNI_OnLoad` looks that method up by name. The lookup fails, it returns `JNI_ERR`, and every SDK call fails (logcat shows `NoSuchMethodError` in `ai.xybrid.Native.<clinit>`).
- The cause is that nothing ships keep rules to stop R8:
  - `bindings/kotlin/build.gradle.kts:20` points at `consumer-rules.pro`, but that file doesn't exist.
  - The published `xybrid-kotlin-0.20.0.aar` has no `proguard.txt`.
  - `@xybrid/react-native` adds no rules of its own.
- So far this is only shown on the x86_64 emulator, but every Android ABI runs the same `JNI_OnLoad`. So any app with R8 on in Release, including plain Kotlin apps with `minifyEnabled true`, should get an SDK that can't load, on real phones too. Nothing caught it before because none of our test apps build with R8 on.

**The proposed fix**

1. Add `bindings/kotlin/consumer-rules.pro`. It keeps `ai.xybrid.Native` and its `native` methods, plus any classes the native code calls back by name.
2. Make sure the Bazel-built AAR ships those rules as `proguard.txt`.
3. Add a check that the AAR contains them, so the gap can't come back.

I haven't made this change. The weekly smoke runs tomorrow (Monday 05:00 UTC) and will fail again until a fixed release is out.

**v0.21.0 never reached Maven Central or npm**

The GitHub release for v0.21.0 exists, but `ai.xybrid:xybrid-kotlin:0.21.0` isn't on Maven Central. The npm publish job waited 30 minutes for it and then failed, so npm `latest` is still 0.20.0. The deployment probably needs releasing at central.sonatype.com, after which you can retry with `gh run rerun 45244376830 --failed`. Two notes on that:

- Releasing it is up to you; I haven't done it.
- 0.21.0 doesn't have the keep-rules fix either, so it will break Android Release builds the same way.

Do you want me to start the keep-rules fix on a new branch?

[5 messages elided]

## User

@Branch continued.md  yeah go

## Assistant

[251 messages elided]

I've built the keep-rules fix on `theGlenn/untitled-v1`, and a real R8 build shows it works. Nothing is committed yet.

**The fix**
- **New `bindings/kotlin/consumer-rules.pro`**, with two keep rules: one for `ai.xybrid.Native` (its `native` methods and `boltffiFutureContinuationCallback(long, byte)`), one for `BoltFfiErrorBufferException(byte[])`. Those are the only Java names `jni_glue.c` looks up by name.
- **Both AAR builds now ship it as `proguard.txt`:**
  - The Gradle build behind Maven already pointed at this file; it just never existed. I built that AAR locally and the packaged `proguard.txt` matches the file byte for byte.
  - I added the file to the Bazel AAR as well (`:aar_proguard` in `bindings/kotlin/BUILD.bazel`).

**How it can't come back**
- **Shrinking check in CI.** The Kotlin consumer-smoke app gets an R8-shrunk release build. The existing dlopen gate job in `build-android.yml` now builds it and runs a new script, `tools/scripts/verify_android_r8.py`. The script reads every name the glue looks up and fails if the shrunk APK lost any of them. It also fails on any lookup it doesn't recognise, so a regenerated glue can't slip past it. This step runs before the emulator starts, so it fails in minutes.
- **Artifact check.** `verify_zzz_android.py aar` now fails unless the AAR's `proguard.txt` matches `consumer-rules.pro` exactly. That covers the release-prep AARs and the exact AAR uploaded to Maven Central in release-publish. Every AAR it checks is built fresh from source, so already-published artifacts aren't affected.

**Proof from a real R8 build here**
- With the rules: the check passes, and all 200 names survive (2 classes, 2 methods, 196 natives).
- Same build with `proguard.txt` removed from the AAR: the check fails with `Native.boltffiFutureContinuationCallback(JB)V is missing` and `BoltFfiErrorBufferException` removed. That's the same failure the Expo app hit.

**Checks**
- All 1,046 tooling tests pass, including 14 new ones for the R8 script.
- The workflow index check passes and actionlint is clean.
- The Bazel `aar_proguard` target builds.
- I added a CHANGELOG entry and Kotlin README notes, including a workaround for anyone already on 0.21.0 or earlier: copy the two rules into the app's `proguard-rules.pro`.

**Not verified yet**
- The new CI step hasn't run in GitHub Actions.
- I didn't run the app on a device or emulator; the proof is the build check above. The published-package smoke will confirm the runtime once a release with this fix ships.
- The weekly smoke will keep failing until then.

`vendor/llama-cpp` shows as modified, but it's only the submodule checkout, so I've left it out. To make room I deleted `target/debug/incremental` (8.8 GB of Rust build cache), so the next Rust build will be slower.

Do you want me to commit and open the PR?

[2 messages elided]

## User

Pull and commit

## Assistant

[16 messages elided]

I committed the keep-rules fix as `58dfa418` on `theGlenn/untitled-v1` and rebased it onto the latest master, which had 4 new commits. The rebase was clean and nothing is pushed yet.

The commit has 14 files. I left out `vendor/llama-cpp`: it still shows as modified, but that's only the submodule checkout, not part of this change.

After the rebase I re-ran the affected checks:
- The 122 tests for the R8 check, the AAR gate, the CI gate and the AAR notices all pass.
- The workflow index check passes.

I didn't re-run the full 1,046-test tooling suite or the local R8 build after the rebase. None of the new master commits touch the files this change edits.

Should I push and open the PR?

[2 messages elided]

## User

yes

## Assistant

[14 messages elided]

I pushed the branch and opened the PR: https://github.com/xybrid-ai/xybrid/pull/870

The description explains how the published-package smoke found the bug, what the fix and the two new checks do, and how I verified it with real R8 builds locally. It also lists what isn't verified yet:
- The new CI step hasn't run in GitHub Actions; this PR's checks will be its first run.
- Nothing has run on a device yet. The published-package smoke will confirm that once a release with this fix ships.

The "1 uncommitted change" warning from `gh` is the `vendor/llama-cpp` submodule pointer. I left it out on purpose because it isn't part of this change.

[2 messages elided]

## User

Alright pull the latest main

## Assistant

[27 messages elided]

I merged the latest master into `theGlenn/untitled-v1`. That brought in 3 commits, including the v0.22.0 release, with no conflicts.

The merge did put my CHANGELOG entry inside the released `[0.22.0]` section, as a second "Fixed" heading. v0.22.0 shipped without the keep rules, so I moved the entry back under `[Unreleased]`. I also changed the workaround note in the CHANGELOG and Kotlin README from "0.21.0 and earlier" to "0.22.0 and earlier". That fix is a separate commit, `dcfd0e55`.

After the merge, all 1,052 tooling tests pass, and the workflow index and version-sync checks pass.

v0.22.0 is now the version the install instructions point to, so anyone installing it today with R8 on will hit this bug.

Both commits are local only, so PR #870 doesn't have them yet. Should I push?

[2 messages elided]