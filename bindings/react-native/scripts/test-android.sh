#!/usr/bin/env bash
# Runs android/.../XybridCodec.kt against the real bolt Kotlin records on a
# plain JVM — no Android SDK, emulator or Rust build. The Kotlin module as a
# whole is compiled by the Android example build (build-react-native.yml).
#
# Needs `kotlinc` and `java` on PATH. Usage: scripts/test-android.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KOTLIN_SDK="$HERE/../kotlin/src/main/kotlin/ai/xybrid"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# XybridBolt.kt's Flow helpers need kotlinx-coroutines on the classpath.
COROUTINES="$WORK/kotlinx-coroutines-core-jvm.jar"
COROUTINES_VERSION=1.7.3
COROUTINES_ARTIFACT="org/jetbrains/kotlinx/kotlinx-coroutines-core-jvm/$COROUTINES_VERSION/kotlinx-coroutines-core-jvm-$COROUTINES_VERSION.jar"
# Match the Kotlin coroutines pin and mirror used by Bazel.
COROUTINES_SHA256=1ab3acc38f3e7355c4f9d1ec62107a46fa73c899f3070d055e5d4373dfe67e12

if command -v sha256sum >/dev/null 2>&1; then
  CHECK_SHA256=(sha256sum --check --status)
else
  CHECK_SHA256=(shasum -a 256 --check --status)
fi

fetch_coroutines() {
  local repository
  for repository in https://maven-central.storage-download.googleapis.com/maven2 \
                    https://repo.maven.apache.org/maven2; do
    echo "Downloading Kotlin coroutines from $repository"
    if ! curl -fsSL --retry 2 --retry-max-time 30 --connect-timeout 10 --max-time 20 \
      -o "$COROUTINES" "$repository/$COROUTINES_ARTIFACT"; then
      continue
    fi
    if printf '%s  %s\n' "$COROUTINES_SHA256" "$COROUTINES" | "${CHECK_SHA256[@]}"; then
      return 0
    fi
    echo "Kotlin coroutines checksum mismatch from $repository" >&2
  done
  echo "Could not download verified Kotlin coroutines $COROUTINES_VERSION" >&2
  return 1
}

fetch_coroutines

kotlinc -nowarn -cp "$COROUTINES" -include-runtime -d "$WORK/codec-tests.jar" \
  "$KOTLIN_SDK/XybridBolt.kt" \
  "$HERE/android/src/main/java/ai/xybrid/reactnative/XybridCodec.kt" \
  "$HERE/tests/kotlin/android/util/Base64.kt" \
  "$HERE/tests/kotlin/CodecTest.kt"
java -cp "$WORK/codec-tests.jar:$COROUTINES" CodecTestKt
