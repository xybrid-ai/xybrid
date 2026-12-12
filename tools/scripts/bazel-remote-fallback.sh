#!/usr/bin/env bash
# Run a Bazel command with the BuildBuddy config in $REMOTE, and once more
# without it when BuildBuddy itself fails.
#
# The XCFramework builds (build-apple.yml, build-react-native.yml) read and
# write BuildBuddy's action cache through --config=remote-cache, but every
# action executes on the Mac. A cache Bazel cannot reach still fails the
# build before any action runs ("Failed to query remote execution
# capabilities", exit 34), so a BuildBuddy outage failed both lanes. This
# keeps the cache an optimization: on a remote failure it warns and runs the
# same command again without $REMOTE, reusing whatever the first attempt
# built locally. Any other exit status is the build's own and is returned.
#
# Remote failures, as Bazel reports them:
#   34  remote error (the cache or its capabilities query)
#   38  transient Build Event Service upload error
#   39  blobs the build needs were evicted from the remote cache
#   45  persistent Build Event Service upload error
#
# Usage: REMOTE=--config=remote-cache bazel-remote-fallback.sh build --config=ios //bindings/apple:XybridFFI
# With $REMOTE empty (no BuildBuddy key: fork PRs, Dependabot), the command
# runs once, locally. $BAZEL names the binary (default bazelisk); the tests
# point it at a stub.
set -uo pipefail

BAZEL="${BAZEL:-bazelisk}"
if [ "$#" -eq 0 ]; then
  echo "usage: $0 <bazel subcommand> [args...]" >&2
  exit 2
fi
subcommand="$1"
shift

if [ -z "${REMOTE:-}" ]; then
  exec "$BAZEL" "$subcommand" "$@"
fi

"$BAZEL" "$subcommand" "$REMOTE" "$@"
status=$?
case "$status" in
  34 | 38 | 39 | 45) ;;
  *) exit "$status" ;;
esac
echo "::warning::BuildBuddy failed (Bazel exit $status); running '$BAZEL $subcommand' again without $REMOTE"
exec "$BAZEL" "$subcommand" "$@"
