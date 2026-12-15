#!/usr/bin/env bash
set -euo pipefail

# Xybrid Integration Test Model Downloader
# Supports two download sources:
#   - registry: Downloads from xybrid registry (registry.xybrid.dev)
#   - url: Downloads directly from URLs (GitHub, HuggingFace, etc.)
# "derived" entries are not published anywhere: they are regenerated from
# pinned inputs by tools/conformance/prepare.sh, which this script delegates to.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/fixtures/models"
PREPARE="$SCRIPT_DIR/../tools/conformance/prepare.sh"
MANIFEST="$MODELS_DIR/models.json"
REGISTRY_API="https://registry.xybrid.dev"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check for required tools
check_dependencies() {
    if ! command -v curl &> /dev/null; then
        echo -e "${RED}Error: curl is required but not installed${NC}"
        exit 1
    fi
    if ! command -v jq &> /dev/null; then
        echo -e "${RED}Error: jq is required but not installed${NC}"
        echo "Install with: brew install jq (macOS) or apt install jq (Linux)"
        exit 1
    fi
}

# List available models from manifest
list_models() {
    echo "Available models:"
    echo ""
    echo -e "${BLUE}Registry models (via xybrid registry):${NC}"
    jq -r '.models | to_entries[] | select(.value.source == "registry") | "  \(.key) (\(.value.size_mb)MB) - \(.value.description)"' "$MANIFEST"
    echo ""
    echo -e "${BLUE}Direct URL models:${NC}"
    jq -r '.models | to_entries[] | select(.value.source == "url") | "  \(.key) (\(.value.size_mb)MB) - \(.value.description)"' "$MANIFEST"
    echo ""
    echo -e "${BLUE}Derived models (regenerated from pinned inputs by tools/conformance/prepare.sh):${NC}"
    jq -r '.models | to_entries[] | select(.value.source == "derived") | "  \(.key) (\(.value.size_mb)MB) - \(.value.description)"' "$MANIFEST"
    echo ""
    echo "Usage: $0 [model-name|--all|--list|--check]"
}

# Check which models are present
check_models() {
    echo "Checking models..."
    echo ""

    local models
    models=$(jq -r '.models | keys[]' "$MANIFEST")
    local missing=0
    local present=0

    for model in $models; do
        local model_dir="$MODELS_DIR/$model"
        local source
        source=$(jq -r ".models[\"$model\"].source" "$MANIFEST")

        # Derived models are present when every declared output is; others
        # when model.onnx or model_metadata.json is.
        local staged=false
        local output
        if [ "$source" = "derived" ]; then
            staged=true
            while IFS= read -r output; do
                [ -f "$model_dir/$output" ] || staged=false
            done < <(jq -r ".models[\"$model\"].files[].output" "$MANIFEST")
        elif [ -d "$model_dir" ] && { [ -f "$model_dir/model_metadata.json" ] || [ -f "$model_dir/model.onnx" ]; }; then
            staged=true
        fi
        if $staged; then
            echo -e "  ${GREEN}✓${NC} $model [$source]"
            present=$((present + 1))
        else
            echo -e "  ${RED}✗${NC} $model [$source] (missing)"
            missing=$((missing + 1))
        fi
    done

    echo ""
    if [ $missing -eq 0 ]; then
        echo -e "${GREEN}All $present models present!${NC}"
    else
        echo -e "${YELLOW}$missing model(s) missing, $present present. Run '$0 --all' to download; derived models need '$0 <model>'.${NC}"
    fi
}

# Validate that a downloaded file is not an error page
validate_file() {
    local file="$1"
    local min_size="${2:-100}"

    if [ ! -f "$file" ]; then
        return 1
    fi

    local size
    size=$(wc -c < "$file" | tr -d ' ')

    if [ "$size" -lt "$min_size" ]; then
        # Check if it's an error message
        if grep -qi "invalid\|error\|not found\|404\|unauthorized" "$file" 2>/dev/null; then
            return 1
        fi
    fi
    return 0
}

# Portable SHA-256 for registry passthrough files. Linux images provide
# sha256sum; macOS provides shasum.
sha256_file() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | cut -d' ' -f1
    else
        echo "No SHA-256 tool found (need sha256sum or shasum)" >&2
        return 1
    fi
}

# Trim surrounding whitespace.
trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

# Trim surrounding whitespace and lowercase, like the SDK's env parsing.
trim_lower() {
    trim "$1" | tr '[:upper:]' '[:lower:]'
}

# Same rule as the SDK (crates/xybrid-sdk/src/telemetry_optout.rs).
telemetry_opted_out() {
    case "$(trim_lower "${XYBRID_TELEMETRY_OPTOUT-}")" in
        1|true|yes) return 0 ;;
    esac
    return 1
}

# Same rule as the SDK (crates/xybrid-sdk/src/ci.rs): XYBRID_CI=1/true or
# 0/false decides; otherwise CI marks a CI run unless empty, 0 or false.
is_ci() {
    case "$(trim_lower "${XYBRID_CI-}")" in
        1|true) return 0 ;;
        0|false) return 1 ;;
    esac
    case "$(trim_lower "${CI-}")" in
        ""|0|false) return 1 ;;
    esac
    return 0
}

# A traffic token is sent only when it is 1 to 4096 characters, all from
# [A-Za-z0-9._-]. The class is spelled out: a range such as A-Z can match other
# characters in some locales.
valid_traffic_token() {
    local token="$1"
    [ -n "$token" ] || return 1
    case "$token" in
        *[!ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-]*) return 1 ;;
    esac
    [ "${#token}" -le 4096 ]
}

# Print the traffic token, by the SDK's rule
# (crates/xybrid-sdk/src/traffic_token.rs): XYBRID_TRAFFIC_TOKEN when it is set
# and not blank, else the first line of ~/.config/xybrid/traffic-token, with
# surrounding whitespace trimmed. A variable that is set wins even when it is
# malformed. Prints nothing unless the token is well formed. Only builtins see
# the value, so it never reaches a process list.
traffic_token() {
    local token
    local file="${HOME-}/.config/xybrid/traffic-token"
    token="$(trim "${XYBRID_TRAFFIC_TOKEN-}")"
    if [ -z "$token" ] && [ -n "${HOME-}" ] && [ -f "$file" ] && [ -r "$file" ]; then
        IFS= read -r token < "$file" || true
        token="$(trim "$token")"
    fi
    if valid_traffic_token "$token"; then
        printf '%s' "$token"
    fi
}

# Header lines for the registry's resolve request, one per line, for
# `curl -H @-`. The registry counts resolves in its usage analytics:
# `binding=fixtures` (plus `ci=1` under CI) marks this as a test-model download
# so the analytics leave it out. The traffic token (XYBRID_TRAFFIC_TOKEN, or
# else ~/.config/xybrid/traffic-token) is for Xybrid's own machines and CI; it
# only labels the request and changes nothing else. These go to the registry
# only, never to the hosts the files download from. XYBRID_TELEMETRY_OPTOUT=1
# sends neither and reads no token.
registry_request_headers() {
    telemetry_opted_out && return 0
    local client="binding=fixtures"
    if is_ci; then
        client="$client; ci=1"
    fi
    printf 'X-Xybrid-Client: %s\n' "$client"
    local token
    token="$(traffic_token)"
    if [ -n "$token" ]; then
        printf 'X-Xybrid-Traffic-Token: %s\n' "$token"
    fi
}

# GET a registry URL into a file and print the HTTP status code. The headers
# reach curl on stdin, so the token never appears in a process list, and
# xtrace is paused so it never reaches a log either.
registry_get() {
    local url="$1"
    local output="$2"
    local xtrace=false
    case $- in
        *x*) xtrace=true; { set +x; } 2>/dev/null ;;
    esac
    local status=0
    registry_request_headers | curl -s -H @- -w "%{http_code}" -o "$output" "$url" 2>/dev/null || status=$?
    if $xtrace; then set -x; fi
    return "$status"
}

# Detect current platform
detect_platform() {
    local os
    local arch
    os=$(uname -s | tr '[:upper:]' '[:lower:]')
    arch=$(uname -m)

    case "$os" in
        darwin)
            case "$arch" in
                arm64) echo "macos-arm64" ;;
                x86_64) echo "macos-x64" ;;
                *) echo "macos" ;;
            esac
            ;;
        linux)
            case "$arch" in
                aarch64) echo "linux-arm64" ;;
                x86_64) echo "linux-x64" ;;
                *) echo "linux" ;;
            esac
            ;;
        *)
            echo "universal"
            ;;
    esac
}

# Download model from xybrid registry
download_from_registry() {
    local model_name="$1"
    local model_dir="$MODELS_DIR/$model_name"
    local platform
    platform=$(detect_platform)

    echo -e "${YELLOW}Downloading $model_name from xybrid registry...${NC}"
    echo "  Platform: $platform"

    # Resolve model from registry
    local resolve_url="$REGISTRY_API/v1/models/$model_name/resolve?platform=$platform"
    local resolve_response
    local http_code
    local temp_file
    temp_file=$(mktemp)

    # Capture both response body and HTTP status code
    http_code=$(registry_get "$resolve_url" "$temp_file")
    resolve_response=$(cat "$temp_file")
    rm -f "$temp_file"

    if [ "$http_code" != "200" ]; then
        echo -e "${RED}✗ Failed to resolve $model_name from registry${NC}"
        echo "  HTTP Status: $http_code"
        case "$http_code" in
            000)
                echo "  Error: Could not connect to registry (network error or DNS failure)"
                ;;
            404)
                echo "  Error: Model '$model_name' not found in registry"
                ;;
            401|403)
                echo "  Error: Unauthorized - check authentication"
                ;;
            500|502|503)
                echo "  Error: Registry server error"
                ;;
            *)
                echo "  Error: Unexpected status code"
                ;;
        esac
        if [ -n "$resolve_response" ]; then
            # Try to extract error message from JSON response
            local error_msg
            error_msg=$(echo "$resolve_response" | jq -r '.error // .message // empty' 2>/dev/null)
            if [ -n "$error_msg" ]; then
                echo "  Message: $error_msg"
            else
                echo "  Response: $resolve_response"
            fi
        fi
        echo "  URL: $resolve_url"
        return 1
    fi

    # Extract download URL from response
    local download_url
    local file_name
    local size_bytes
    local passthrough
    local expected_sha256
    download_url=$(echo "$resolve_response" | jq -r '.resolved.download_url // empty')
    file_name=$(echo "$resolve_response" | jq -r '.resolved.file // empty')
    size_bytes=$(echo "$resolve_response" | jq -r '.resolved.size_bytes // 0')
    passthrough=$(echo "$resolve_response" | jq -r '.resolved.passthrough // false')
    expected_sha256=$(echo "$resolve_response" | jq -r '.resolved.sha256 // empty')

    if [ -z "$download_url" ]; then
        echo -e "${RED}✗ No download URL found for $model_name${NC}"
        echo "  Response: $resolve_response"
        return 1
    fi
    if [ -z "$file_name" ] || [ "$(basename "$file_name")" != "$file_name" ]; then
        echo -e "${RED}✗ Registry returned an invalid file name: $file_name${NC}"
        return 1
    fi

    local size_mb=$((size_bytes / 1024 / 1024))
    echo "  File: $file_name (~${size_mb}MB)"

    mkdir -p "$model_dir"

    # Download the bundle or raw passthrough model.
    local bundle_file="$model_dir/$file_name"
    echo "  Downloading..."

    if curl -L -# -f -o "$bundle_file" "$download_url"; then
        if [ "$passthrough" = "true" ]; then
            if ! validate_file "$bundle_file" "$size_bytes"; then
                echo -e "${RED}✗ Downloaded passthrough file is invalid${NC}"
                rm -rf "$model_dir"
                return 1
            fi

            local actual_size
            actual_size=$(wc -c < "$bundle_file" | tr -d ' ')
            if [ "$size_bytes" -gt 0 ] && [ "$actual_size" -ne "$size_bytes" ]; then
                echo -e "${RED}✗ Size mismatch for $file_name${NC}"
                echo "  Expected: $size_bytes bytes"
                echo "  Actual:   $actual_size bytes"
                rm -rf "$model_dir"
                return 1
            fi

            if [ -n "$expected_sha256" ]; then
                local actual_sha256
                actual_sha256=$(sha256_file "$bundle_file") || {
                    rm -rf "$model_dir"
                    return 1
                }
                if [ "$actual_sha256" != "$expected_sha256" ]; then
                    echo -e "${RED}✗ SHA-256 mismatch for $file_name${NC}"
                    echo "  Expected: $expected_sha256"
                    echo "  Actual:   $actual_sha256"
                    rm -rf "$model_dir"
                    return 1
                fi
            fi

            if ! echo "$resolve_response" | jq -e '.resolved.model_metadata | type == "object"' >/dev/null; then
                echo -e "${RED}✗ Passthrough response is missing model metadata${NC}"
                rm -rf "$model_dir"
                return 1
            fi
            echo "$resolve_response" | jq '.resolved.model_metadata' > "$model_dir/model_metadata.json"
            chmod -R u+rw "$model_dir" 2>/dev/null || true
            echo -e "${GREEN}✓ $model_name downloaded successfully${NC}"
            return 0
        fi

        echo "  Extracting bundle..."

        # Detect archive type by magic bytes
        local magic
        magic=$(xxd -l 4 -p "$bundle_file" 2>/dev/null)

        local extract_success=false

        case "$magic" in
            28b52ffd)
                # Zstandard compressed tar archive
                if command -v zstd &> /dev/null; then
                    if zstd -d "$bundle_file" -o "$model_dir/bundle.tar" 2>/dev/null && \
                       tar -xf "$model_dir/bundle.tar" -C "$model_dir" 2>/dev/null; then
                        rm -f "$model_dir/bundle.tar"
                        extract_success=true
                    fi
                else
                    echo -e "${RED}✗ zstd not installed. Install with: brew install zstd${NC}"
                    rm -rf "$model_dir"
                    return 1
                fi
                ;;
            504b0304)
                # ZIP archive
                if unzip -q -o "$bundle_file" -d "$model_dir" 2>/dev/null; then
                    extract_success=true
                fi
                ;;
            1f8b08*)
                # Gzip compressed tar archive
                if tar -xzf "$bundle_file" -C "$model_dir" 2>/dev/null; then
                    extract_success=true
                fi
                ;;
            *)
                echo -e "${RED}✗ Unknown archive format (magic: $magic)${NC}"
                rm -rf "$model_dir"
                return 1
                ;;
        esac

        rm -f "$bundle_file"

        if $extract_success; then
            # Fix permissions (some archives have restrictive permissions)
            chmod -R u+rw "$model_dir" 2>/dev/null || true

            # Verify extraction
            if [ -f "$model_dir/model_metadata.json" ] || [ -f "$model_dir/model.onnx" ]; then
                echo -e "${GREEN}✓ $model_name downloaded successfully${NC}"
                return 0
            else
                echo -e "${RED}✗ Bundle extracted but missing expected files${NC}"
                ls -la "$model_dir"
                return 1
            fi
        else
            echo -e "${RED}✗ Failed to extract bundle${NC}"
            rm -rf "$model_dir"
            return 1
        fi
    else
        echo -e "${RED}✗ Failed to download bundle${NC}"
        rm -rf "$model_dir"
        return 1
    fi
}

# Download model from direct URLs
download_from_url() {
    local model_name="$1"
    local model_dir="$MODELS_DIR/$model_name"

    echo -e "${YELLOW}Downloading $model_name from direct URLs...${NC}"
    mkdir -p "$model_dir"

    local download_failed=false

    # Check if it's an archive download or file list
    local is_archive
    is_archive=$(jq -r ".models[\"$model_name\"].archive // false" "$MANIFEST")

    if [ "$is_archive" = "true" ]; then
        local archive_url
        local archive_strip
        archive_url=$(jq -r ".models[\"$model_name\"].archive_url" "$MANIFEST")
        archive_strip=$(jq -r ".models[\"$model_name\"].archive_strip // empty" "$MANIFEST")

        echo "  Downloading archive from $archive_url..."
        local archive_file="$model_dir/archive.tar.bz2"
        
        if curl -L -# -f -o "$archive_file" "$archive_url"; then
            echo "  Extracting..."
            if tar -xf "$archive_file" -C "$model_dir" 2>/dev/null; then
                rm -f "$archive_file"
                
                # If we need to strip a directory (mv subdir/* .)
                if [ -n "$archive_strip" ] && [ -d "$model_dir/$archive_strip" ]; then
                    mv "$model_dir/$archive_strip"/* "$model_dir/" 2>/dev/null
                    rmdir "$model_dir/$archive_strip" 2>/dev/null
                fi
                echo -e "  ${GREEN}✓${NC} Archive extracted"
            else
                echo -e "  ${RED}✗${NC} Extraction failed"
                rm -f "$archive_file"
                rm -rf "$model_dir"
                return 1
            fi
        else
            echo -e "  ${RED}✗${NC} Archive download failed"
            rm -f "$archive_file"
            rm -rf "$model_dir"
            return 1
        fi
    else
        # Download each file
        local files
        local primary_model_file
        local declared_model_sha256
        files=$(jq -c ".models[\"$model_name\"].files[]" "$MANIFEST")
        primary_model_file=$(jq -r ".models[\"$model_name\"].model_metadata.execution_template.model_file // empty" "$MANIFEST")
        declared_model_sha256=$(jq -r ".models[\"$model_name\"].model_metadata.metadata.sha256 // empty" "$MANIFEST")

        while IFS= read -r file_entry; do
            local url
            local output
            local expected_sha256
            url=$(echo "$file_entry" | jq -r '.url')
            output=$(echo "$file_entry" | jq -r '.output')
            expected_sha256=$(echo "$file_entry" | jq -r '.sha256 // empty')

            if [ "$output" = "$primary_model_file" ] && [ -n "$declared_model_sha256" ]; then
                if [ -z "$expected_sha256" ]; then
                    echo -e "  ${RED}✗${NC} $output (missing SHA-256)"
                    rm -rf "$model_dir"
                    return 1
                fi
                if [ "$expected_sha256" != "$declared_model_sha256" ]; then
                    echo -e "  ${RED}✗${NC} $output (SHA-256 declarations disagree)"
                    rm -rf "$model_dir"
                    return 1
                fi
            fi

            echo "  Downloading $output..."
            if curl -L -# -f -o "$model_dir/$output" "$url" 2>/dev/null; then
                if validate_file "$model_dir/$output"; then
                    if [ -n "$expected_sha256" ]; then
                        local actual_sha256
                        if ! actual_sha256=$(sha256_file "$model_dir/$output"); then
                            rm -rf "$model_dir"
                            return 1
                        elif [ "$actual_sha256" != "$expected_sha256" ]; then
                            echo -e "  ${RED}✗${NC} $output (SHA-256 mismatch)"
                            echo "    Expected: $expected_sha256"
                            echo "    Actual:   $actual_sha256"
                            rm -rf "$model_dir"
                            return 1
                        else
                            echo -e "  ${GREEN}✓${NC} $output"
                        fi
                    else
                        echo -e "  ${GREEN}✓${NC} $output"
                    fi
                else
                    echo -e "  ${RED}✗${NC} $output (invalid response)"
                    rm -f "$model_dir/$output"
                    download_failed=true
                fi
            else
                echo -e "  ${RED}✗${NC} $output (download failed)"
                download_failed=true
            fi
        done <<< "$files"
    fi

    if [ "$download_failed" = true ]; then
        echo -e "${RED}✗ $model_name download incomplete${NC}"
        rm -rf "$model_dir"
        return 1
    fi

    # Generate model_metadata.json if defined in manifest
    local has_metadata
    has_metadata=$(jq -r ".models[\"$model_name\"].model_metadata // empty" "$MANIFEST")

    if [ -n "$has_metadata" ]; then
        echo "  Generating model_metadata.json..."
        jq ".models[\"$model_name\"].model_metadata" "$MANIFEST" > "$model_dir/model_metadata.json"
        echo -e "  ${GREEN}✓${NC} model_metadata.json"
    fi

    # Check we have at least one model file (onnx, gguf, safetensors, etc.)
    local model_file_found=false
    for ext in onnx gguf safetensors bin; do
        if ls "$model_dir"/*."$ext" 1>/dev/null 2>&1; then
            model_file_found=true
            break
        fi
    done

    if $model_file_found; then
        echo -e "${GREEN}✓ $model_name downloaded successfully${NC}"
        return 0
    elif [ -f "$model_dir/model_metadata.json" ]; then
        # Some models might only have metadata + other files
        echo -e "${GREEN}✓ $model_name downloaded successfully (metadata only)${NC}"
        return 0
    else
        echo -e "${RED}✗ $model_name missing model file (no .onnx, .gguf, .safetensors, or .bin found)${NC}"
        ls -la "$model_dir" 2>/dev/null || true
        rm -rf "$model_dir"
        return 1
    fi
}

# Download a single model (auto-detect source)
download_model() {
    local model_name="$1"

    # Check if model exists in manifest
    local model_entry
    model_entry=$(jq -r ".models[\"$model_name\"] // empty" "$MANIFEST")

    if [ -z "$model_entry" ]; then
        echo -e "${RED}Unknown model: $model_name${NC}"
        echo "Run '$0 --list' to see available models"
        return 1
    fi

    # Get source type
    local source
    source=$(jq -r ".models[\"$model_name\"].source" "$MANIFEST")

    case "$source" in
        registry)
            download_from_registry "$model_name"
            ;;
        url)
            download_from_url "$model_name"
            ;;
        derived)
            "$PREPARE" "$model_name"
            ;;
        *)
            echo -e "${RED}Unknown source type: $source${NC}"
            return 1
            ;;
    esac
}

# Download all models
download_all() {
    echo "Downloading all models..."
    echo ""

    local models
    models=$(jq -r '.models | keys[]' "$MANIFEST")
    local failed=0
    local succeeded=0

    for model in $models; do
        # Regenerating a derived model needs the conformance toolchain (uv,
        # cmake, the llama.cpp submodule), so --all leaves it to an explicit
        # request by name.
        if [ "$(jq -r ".models[\"$model\"].source" "$MANIFEST")" = "derived" ]; then
            echo -e "${YELLOW}Skipping derived model $model; run '$0 $model' to regenerate it${NC}"
            echo ""
            continue
        fi
        if download_model "$model"; then
            succeeded=$((succeeded + 1))
        else
            failed=$((failed + 1))
        fi
        echo ""
    done

    echo "========================================"
    if [ $failed -eq 0 ]; then
        echo -e "${GREEN}All $succeeded models downloaded successfully!${NC}"
    else
        echo -e "${YELLOW}$succeeded succeeded, $failed failed${NC}"
        exit 1
    fi
}

# Sourced (tools/scripts/tests/test_download_sh.py): define the functions only.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then
    return 0
fi

# Main
check_dependencies

case "${1:-}" in
    --list|-l)
        list_models
        ;;
    --check|-c)
        check_models
        ;;
    --all|-a)
        download_all
        ;;
    --help|-h|"")
        echo "Xybrid Test Model Downloader"
        echo ""
        echo "Usage: $0 [OPTIONS] [model-name]"
        echo ""
        echo "Options:"
        echo "  --list, -l     List available models"
        echo "  --check, -c    Check which models are present"
        echo "  --all, -a      Download all models (derived models are skipped)"
        echo "  --help, -h     Show this help"
        echo ""
        echo "Download sources:"
        echo "  registry  - Downloads from xybrid registry (registry.xybrid.dev)"
        echo "  url       - Downloads directly from URLs"
        echo "  derived   - Regenerated from pinned inputs (tools/conformance/prepare.sh)"
        echo ""
        echo "Examples:"
        echo "  $0 --list           # List available models"
        echo "  $0 mnist            # Download MNIST model (direct URL)"
        echo "  $0 kitten-tts       # Download from registry"
        echo "  $0 --all            # Download all models"
        ;;
    *)
        download_model "$1"
        ;;
esac
