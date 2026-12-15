#!/usr/bin/env bash
# Run a Bazel command with the BuildBuddy config in $REMOTE, retry it when
# BuildBuddy fails, and as a last resort run it once more without $REMOTE.
#
# The XCFramework builds (build-apple.yml, build-react-native.yml) read and
# write BuildBuddy's action cache through --config=remote-cache, but every
# action executes on the Mac, so the cache is an optimization the build must
# not depend on.
#
# Bazel queries BuildBuddy's capabilities in the background when the command
# starts, and that call sometimes fails (a closed channel or a TLS handshake
# timeout). The failure is stored for the rest of the invocation, and the
# first action that uses the cache, after minutes of analysis, reports it:
# "Failed to query remote execution capabilities", exit 34. A new invocation
# queries again and reuses the server's analysis, so the command is retried
# in place first: up to three attempts with $REMOTE, 30 s apart. If BuildBuddy
# still fails on the third, the command runs once more without $REMOTE, which
# leaves BuildBuddy out entirely (no cache, no build-event upload), so a
# BuildBuddy outage costs a cold build instead of the lane.
#
# Exit statuses, from Bazel 9.1.1 (ExitCode.java, failure_details.proto):
#   34  REMOTE_ERROR: the cache or its capabilities query. Retried.
#   39  REMOTE_CACHE_EVICTED: blobs the build needs left the cache. Retried.
#   38, 45  build-event upload errors. Returned as is: BlazeRuntime.afterCommand
#       puts the build-event module's exit in place of any status that is not
#       an infrastructure failure, so a build error (exit 1) whose upload
#       failed too also exits 38 or 45. Retrying them would rerun broken
#       builds.
#   anything else  the build's own. Returned as is.
#
# Usage: REMOTE=--config=remote-cache bazel-remote-fallback.sh build --config=ios //bindings/apple:XybridFFI
# With $REMOTE empty (no BuildBuddy key: fork PRs, Dependabot), the command
# runs once, locally. $BAZEL names the binary (default bazelisk); the tests
# point it at a stub.
set -uo pipefail

BAZEL="${BAZEL:-bazelisk}"
ATTEMPTS=3
RETRY_DELAY=30
if [ "$#" -eq 0 ]; then
  echo "usage: $0 <bazel subcommand> [args...]" >&2
  exit 2
fi
subcommand="$1"
shift

if [ -z "${REMOTE:-}" ]; then
  exec "$BAZEL" "$subcommand" "$@"
fi

attempt=1
while :; do
  "$BAZEL" "$subcommand" "$REMOTE" "$@"
  status=$?
  case "$status" in
    34 | 39) ;;
    *) exit "$status" ;;
  esac
  [ "$attempt" -lt "$ATTEMPTS" ] || break
  attempt=$((attempt + 1))
  echo "::warning::Bazel exited $status, a BuildBuddy cache error; retrying in $RETRY_DELAY s, attempt $attempt of $ATTEMPTS"
  sleep "$RETRY_DELAY"
done
echo "::warning::Bazel exited $status, a BuildBuddy cache error, on all $ATTEMPTS attempts; running '$BAZEL $subcommand' once more without $REMOTE"
exec "$BAZEL" "$subcommand" "$@"
