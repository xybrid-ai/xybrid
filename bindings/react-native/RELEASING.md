# Releasing @xybrid/react-native

The npm package ships with every Xybrid release; there is no separate
React Native release. This page covers what the pipeline does for it and the
one-time setup it needs.

## What ships

| Piece | Where consumers get it |
|---|---|
| TypeScript facade, Codegen spec, iOS/Android shims | the npm tarball (~120 KiB) |
| Swift SDK sources (`Xybrid.swift`, `xybrid_bolt.swift`) | the npm tarball (`ios/XybridSwift/`, staged by `scripts/prepack.sh`) |
| iOS Rust core (`XybridFFI.xcframework`) | the GitHub Release asset `XybridFFI-v<version>.xcframework.zip`, downloaded at `pod install` and checked against `package.json` → `xybrid.iosXcframeworkSha256` |
| Android Kotlin SDK + native libraries | `ai.xybrid:xybrid-kotlin:<version>` in the Xybrid Maven repository (`https://maven.xybrid.dev/releases`; historical releases through 0.23.0 on Maven Central) |

All three are the same version: `just bump-version` rewrites the package
version and the Kotlin SDK pin (`tools/scripts/version-sync.sh`).

## Per release — automatic

1. **`release-prep.yml`** builds the XCFramework, then the *Patch checksums*
   job writes its SHA-256 into both `Package.swift` and
   `bindings/react-native/package.json` (`scripts/pin-ios-checksum.sh`) and
   pushes that to the release branch.
2. **`release-publish.yml`**, after the release PR merges:
   - `publish-release` checks the draft's zip against both pins at the merge
     commit and, on a mismatch, stops before the release or its tag goes
     public;
   - `verify-spm-checksum` downloads the now-public zip and checks both pins
     again (`pin-ios-checksum.sh --check`);
   - `maven-bundle`, `maven-sign`, `maven-preserve` and `publish-kotlin`
     stage, sign and preserve `xybrid-maven-v<version>.zip` on the GitHub
     Release, then upload the immutable Maven artifacts to Cloudflare R2 and
     merge stable metadata. `verify-kotlin-maven` verifies the complete
     publication through `https://maven.xybrid.dev/releases`, including
     checksums, signatures and Gradle resolution. Retries reuse the preserved
     bundle; signing credentials missing fail safely.
   - After `verify-kotlin-maven` succeeds, `publish-npm` tests the tagged
     package and checks its tarball. It re-verifies the complete Android
     dependency `ai.xybrid:xybrid-kotlin:<version>` through the public Maven
     repository, then runs `npm stage publish --provenance`. A maintainer
     approves the staged version on npmjs.com with 2FA. Versions with a
     prerelease suffix (`0.10.0-rc1`) go to the `next` dist-tag, others to
     `latest` after approval. Re-runs skip a version already live on npm.
   - After approving, run the published-package smoke against that version
     (`gh workflow run verify-react-native-published.yml -f version=<version>`;
     the job summary prints it). It installs the npm package into the Expo
     app in `consumer-smoke/` and runs FunctionGemma on an Android emulator and
     an iOS Simulator. It also runs weekly against `latest`.
   - After the first stable release following a prerelease, remove `next` (`npm dist-tag rm @xybrid/react-native next`) or move it to that stable version so it cannot keep installing the old prerelease.

If the Maven verification fails, inspect the `publish-kotlin` /
`verify-kotlin-maven` jobs and `docs/development/maven-distribution.md`. The
preserved `xybrid-maven-v<version>.zip` release asset is the source of truth
for recovery; never regenerate signatures once it exists. After the public
repository verifies, rerun the failed React Native job in the original release
run (`gh run rerun <run-id> --failed`), then approve the staged package on npm.
Historical Maven Central releases remain untouched; 0.23.0 is the last Kotlin
release there and 0.24.0 was not published. The currently available npm
package is release 0.20.0.

`publish-npm` is **off** until the repository variable `NPM_PUBLISH_ENABLED`
is `true`.

## One-time setup

1. **Own the `@xybrid` scope.** The package is `@xybrid/react-native`, so the
   `xybrid` organization must exist on npmjs.com (Add Organization, free for
   public packages) and the publishing account must be able to publish in it.
   The CocoaPods pod stays `react-native-xybrid` (pod names cannot contain
   `@` or `/`).
2. **Stage-only token.** Until trusted publishing is configured, save a
   stage-only granular token with write access to `@xybrid/react-native` as the
   repository secret `NPM_TOKEN`. Set `NPM_PUBLISH_ENABLED=true`. The first
   package version was published separately because npm cannot stage a package
   that does not exist yet.
3. **Trusted publishing (optional).** On npmjs.com → package → Settings →
   Trusted publishing, add GitHub Actions: repository `xybrid-ai/xybrid`,
   workflow `release-publish.yml`, with **stage-only** permission. Then delete
   the `NPM_TOKEN` secret. Every later staging request authenticates with a
   short-lived OIDC token and carries provenance.

For each release, review the staged version in npmjs.com's **Staged Packages**
tab and approve it with 2FA. The version and its `next` or `latest` tag become
public only after approval. Staging requires npm CLI >= 11.15.0 and Node.js >=
22.14.0; the release workflow installs npm 11 on Node 22.

If npm ever rejects the OIDC token of the merge (`pull_request`) run, use the
same pattern as pub.dev: stage from a `workflow_dispatch` of
`release-publish.yml` on the tag.

## Checking a release candidate by hand

```sh
cd bindings/react-native
npm ci && npm test && node scripts/check-pack.mjs
npm pack                                   # xybrid-react-native-<version>.tgz
# In a fresh app (Expo: npx create-expo-app, then a dev build):
npm install /path/to/xybrid-react-native-<version>.tgz
XYBRID_XCFRAMEWORK_PATH=/path/to/XybridFFI.xcframework.zip npx pod-install
```

Before the release is public, `pod install` cannot download the XCFramework,
so point `XYBRID_XCFRAMEWORK_PATH` at the draft release's zip or a local
Bazel build (`bazel build --config=ios //bindings/apple:XybridFFI`).
