# Releasing @xybrid/react-native

Xybrid prepares the React Native package with each release. Staging and
approval can lag the native SDKs. See [npm recovery](#retry-react-native-staging)
for the interrupted 0.25.1 publication.

## What ships

| Piece | Where consumers get it |
|---|---|
| TypeScript facade, Codegen spec, iOS/Android shims | the npm tarball (~120 KiB) |
| Swift SDK sources (`Xybrid.swift`, `xybrid_bolt.swift`) | the npm tarball (`ios/XybridSwift/`, staged by `scripts/prepack.sh`) |
| iOS Rust core (`XybridFFI.xcframework`) | the GitHub Release asset `XybridFFI-v<version>.xcframework.zip`, downloaded at `pod install` and checked against `package.json` → `xybrid.iosXcframeworkSha256` |
| Android Kotlin SDK + native libraries | `ai.xybrid:xybrid-kotlin:<version>` on Maven Central |

All three are the same version: `just bump-version` rewrites the package
version and the Kotlin SDK pin (`tools/scripts/version-sync.sh`).

## Per release — automatic

1. **`release-prep.yml`** builds the XCFramework, then the *Patch checksums*
   job writes its SHA-256 into both `Package.swift` and
   `bindings/react-native/package.json` (`scripts/pin-ios-checksum.sh`) and
   pushes that to the release branch. A separate simulator job applies the
   same pins, packs the SDK, installs that tarball in an Expo app and checks
   the notices, Phonon batch synthesis, streaming and cancellation. It also
   tests SwiftPM against the same zip. The draft includes
   `xybrid-react-native-<version>.tgz` and its `.sha256` file. Staging
   verifies the archive's SHA-256, version, XCFramework checksum and Gradle
   pin. It also packs the tagged sources in a temporary directory and compares
   every file's path, mode and contents. Only the original simulator-tested
   archive goes to npm.
2. **`release-publish.yml`**, after the release PR merges:
   - `publish-release` checks the draft's zip against both pins at the merge
     commit and, on a mismatch, stops before the release or its tag goes
     public;
   - `verify-spm-checksum` downloads the now-public zip and checks both pins
     again (`pin-ios-checksum.sh --check`);
   - `maven-bundle`, `maven-sign`, `maven-preserve` and `publish-kotlin`
     stage, sign and preserve `xybrid-maven-v<version>.zip` on the GitHub
     Release, then upload its signed files to Maven Central and wait until
     Central has published them; an upload Central rejects fails
     `publish-kotlin` with Central's reasons. `verify-kotlin-maven` waits for
     Maven Central to serve the version, then verifies it, including
     checksums, signatures and Gradle resolution. Retries reuse the preserved
     bundle and skip a version Central already has.
   - After `verify-kotlin-maven` succeeds, `publish-npm` tests the tagged
     package and checks its tarball. It re-verifies the Android dependency
     `ai.xybrid:xybrid-kotlin:<version>` on Maven Central, then runs
     `npm stage publish --provenance`. A maintainer
     approves the staged version on npmjs.com with 2FA. Versions with a
     prerelease suffix (`0.10.0-rc1`) go to the `next` dist-tag, others to
     `latest` after approval. Re-runs skip a version already live on npm.
   - After approving, run the published-package smoke against that version
     (`gh workflow run verify-react-native-published.yml -f version=<version>`;
     the job summary prints it). It installs the npm package into the Expo
     app in `consumer-smoke/` and runs FunctionGemma on an Android emulator and
     an iOS Simulator, including iOS speech for 0.24.0 and later. It also
     runs weekly against `latest`.
   - After the first stable release following a prerelease, remove `next` (`npm dist-tag rm @xybrid/react-native next`) or move it to that stable version so it cannot keep installing the old prerelease.

## Retry React Native staging

The [v0.25.1 staging job](https://github.com/xybrid-ai/xybrid/actions/runs/52392102360/job/162081455115)
verified Maven Central and signed the provenance statement. npm then
returned `E401` for the staging request. Signing provenance does not grant
permission to stage a package. Check [npm access](#npm-access) first. For
a failure in `publish-kotlin` or `verify-kotlin-maven`, follow the
[Maven distribution guide](../../docs/development/maven-distribution.md).
Keep the signed Maven release asset intact.

Check npm's **Staged Packages** for this version before retrying. If a
copy is awaiting approval, review that copy. Otherwise, once the recovery
workflow is on `master`, run the following while v0.25.1 is the latest
public stable release.

```sh
gh workflow run release-publish.yml --ref master -f tag=v0.25.1 -F react_native_only=true
```

This mode accepts only the latest published stable tag on master's history.
It requires `NPM_PUBLISH_ENABLED=true` and leaves other publishers off.
For tags through v0.25.1 it packs the tagged sources. Later releases must
supply the archive and SHA-256 saved by release preparation. SwiftPM and the
Expo app install the public XCFramework and must pass the simulator checks.
The staging job verifies the signed Kotlin bundle against the tag, matches
the artifacts on Central and resolves the AAR with Gradle. The same full
package comparison runs before staging. It skips a version already public
on npm.

A maintainer reviews the staged version and approves it on npmjs.com with
2FA. After approval, qualify the published version on both platforms.

```sh
gh workflow run verify-react-native-published.yml -f version=0.25.1
```

## npm access

The package must already exist in the `@xybrid` scope. Set the repository
variable `NPM_PUBLISH_ENABLED=true`. Both staging jobs use Node 22 and npm
11 with `id-token: write` for trusted publishing and provenance.

- **Trusted publishing** is preferred. In the npm settings for
  [@xybrid/react-native](https://www.npmjs.com/package/@xybrid/react-native),
  authorize GitHub Actions for repository `xybrid-ai/xybrid`, workflow file
  `release-publish.yml`, no environment, and **stage** permission. A package
  maintainer can inspect the current configuration with
  `npm trust list @xybrid/react-native`. For a package without a trusted
  publisher, the equivalent setup command is below.

  ```sh
  npm trust github @xybrid/react-native --repo xybrid-ai/xybrid \
    --file release-publish.yml --allow-stage-publish
  ```

- **Stage-only token** is the fallback. Use an unexpired granular token
  scoped to this package in the repository secret `NPM_REACT_NATIVE_TOKEN`.
  If absent, the workflow retains the shared `NPM_TOKEN` fallback used by
  older releases. Check the other npm publishers before changing that
  shared secret. Keep tokens out of logs and workflow inputs.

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
