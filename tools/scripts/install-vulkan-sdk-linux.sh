#!/usr/bin/env bash
# Install the x86_64 LunarG SDK for the shared setup-vulkan-sdk action.
# Usage: bash install-vulkan-sdk-linux.sh VERSION SHA256 DIRECTORY [URL]
set -euo pipefail

version=${1:?Vulkan SDK version is required}
expected_sha=${2:?Linux archive SHA-256 is required}
directory=${3:?SDK directory is required}
url=${4:-https://sdk.lunarg.com/sdk/download/$version/linux/vulkansdk-linux-x86_64-$version.tar.xz}

if [[ ! "$version" =~ ^[0-9]+(\.[0-9]+){3}$ || ! "$expected_sha" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Invalid Vulkan SDK version or SHA-256" >&2
  exit 1
fi

mkdir -p "$directory"
directory=$(cd "$directory" && pwd)
archive="$directory/vulkansdk-$version.tar.xz"
sdk="$directory/$version/x86_64"
trap 'rm -f "$archive.part"' EXIT

verify_archive() {
  printf '%s  %s\n' "$expected_sha" "$1" | sha256sum --check --status
}

if ! verify_archive "$archive" 2>/dev/null; then
  echo "Downloading Vulkan SDK $version (up to 3 attempts, 5 minutes total)"
  # Recover HTTP, connection and interrupted-transfer errors. A slow/stalled
  # body times out after 30s, and each attempt is capped at 90s. A later
  # attempt resumes what the earlier ones received (LunarG serves byte
  # ranges), so a CDN too slow for 366 MB in 90s still finishes across
  # attempts; on 2026-12-16 attempts got 150-210 MB each and all three
  # restarted from zero. A server that ignores the range (curl exit 33)
  # restarts from zero rather than appending. The deadline bounds attempts
  # and backoff, leaving time for apt and extraction.
  rm -f "$archive.part"
  deadline=$((SECONDS + 300))
  downloaded=false
  for attempt in 1 2 3; do
    remaining=$((deadline - SECONDS))
    if (( remaining <= 0 )); then
      break
    fi
    status=0
    timeout --kill-after=5 "$remaining" curl --fail --location --silent --show-error \
      --connect-timeout 15 --max-time 90 --speed-limit 1024 --speed-time 30 \
      --continue-at - --output "$archive.part" "$url" || status=$?
    if (( status == 0 )); then
      downloaded=true
      break
    fi
    echo "Vulkan SDK download attempt $attempt of 3 failed (curl exit $status)" >&2
    if (( status == 33 )); then
      rm -f "$archive.part"
    fi
    # A timed-out attempt can stop on the last byte; a resume would then ask
    # for a range past the end, so check what is already there first.
    if verify_archive "$archive.part" 2>/dev/null; then
      downloaded=true
      break
    fi
    if (( attempt < 3 )); then
      sleep 5
    fi
  done
  if [[ "$downloaded" != true ]]; then
    echo "Vulkan SDK download failed after 3 attempts" >&2
    exit 1
  fi
  if ! verify_archive "$archive.part"; then
    echo "Vulkan SDK archive SHA-256 mismatch" >&2
    exit 1
  fi
  mv "$archive.part" "$archive"
else
  echo "Using verified Vulkan SDK $version archive from cache"
fi

# Only the prebuilt x86_64 tree is needed; exclude SDK sources and examples.
# Always extract the verified archive so a previous interrupted install heals.
timeout --kill-after=5 90 tar -xJf "$archive" -C "$directory" "$version/x86_64"

# LunarG moved the loader into VulkanLoader/lib in SDK 1.4.350.0. Keep the
# top-level lib paths used by FindVulkan and llama-cpp-sys/build.rs working.
if [[ -f "$sdk/lib/VulkanLoader/lib/libvulkan.so.1" ]]; then
  ln -sfn VulkanLoader/lib/libvulkan.so.1 "$sdk/lib/libvulkan.so.1"
  ln -sfn libvulkan.so.1 "$sdk/lib/libvulkan.so"
fi

for file in bin/glslc include/vulkan/vulkan_core.h include/vk_video/vulkan_video_codecs_common.h include/spirv/unified1/spirv.hpp lib/libvulkan.so; do
  if [[ ! -f "$sdk/$file" ]]; then
    echo "Incomplete Vulkan SDK: missing $sdk/$file" >&2
    exit 1
  fi
done
if [[ ! -x "$sdk/bin/glslc" ]]; then
  echo "Vulkan SDK glslc is not executable" >&2
  exit 1
fi

# Match the upstream action's Linux environment, including the relocated loader.
{
  printf 'VULKAN_SDK=%s\n' "$sdk"
  printf 'VULKAN_VERSION=%s\n' "$version"
  printf 'VK_LAYER_PATH=%s/share/vulkan/explicit_layer.d\n' "$sdk"
  printf 'LD_LIBRARY_PATH=%s/lib/VulkanLoader/lib:%s/lib%s\n' "$sdk" "$sdk" "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
} >> "${GITHUB_ENV:?GITHUB_ENV is required}"
printf '%s/bin\n' "$sdk" >> "${GITHUB_PATH:?GITHUB_PATH is required}"
echo "Installed Vulkan SDK $version at $sdk"
