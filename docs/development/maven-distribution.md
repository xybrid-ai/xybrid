# Android Maven distribution

Stable releases of the Android SDK `ai.xybrid:xybrid-kotlin` are published to
Maven Central. Apps need only `mavenCentral()`.

| Channel | Repository | State | Signing |
|---|---|---|---|
| Stable | Maven Central | Live, permanent, immutable | GPG required |
| Preview | `https://maven.xybrid.dev/previews` (Cloudflare R2) | **Not live**: nothing is provisioned | Unsigned, 30 days |

0.25.0 was built for a stable repository on the same R2 bucket
(`https://maven.xybrid.dev/releases`), which was never provisioned. `maven.py`
can still publish there as a fallback, but no workflow does, and nothing should
point users to it. There is no JitPack, no Worker and no dedicated Maven server.

Coordinates are unchanged: `ai.xybrid:xybrid-kotlin:<version>`.

## Publications and tooling

- `bindings/kotlin/build.gradle.kts` keeps the Vanniktech/Gradle Maven
  publishing setup and writes a standard Maven repository to
  `bindings/kotlin/build/maven-staging` with
  `./gradlew publishAllPublicationsToStagingRepository`. The AAR, POM, Gradle
  module metadata, sources, Javadoc, checksums and (for stable releases)
  signatures are generated there. Production version declarations and
  `publishToMavenLocal` are unchanged. Previews pass the validated
  `-PxybridPreviewVersion=<version>` Gradle property without editing committed
  manifests.
- `tools/scripts/maven.py` is the publisher:
  - `stage` generates/validates a local repository, signs stable artifacts and
    writes the signed publication manifest and preserved bundle;
  - `validate` checks coordinates, versions, allowlisted files, checksums,
    signatures and the manifest (traversal and symlinks are rejected);
  - `publish-central` validates a preserved bundle, uploads its signed files
    (without the bundle's own manifest, which Central rejects) through the
    [Central Portal API](https://central.sonatype.org/publish/publish-portal-api/)
    and waits until Central has published them. A version Central already has is
    skipped. A deployment that fails validation fails the command with Central's
    reasons;
  - `publish` writes to R2 (previews, and the unused stable fallback):
    `publish --dry-run` prints the exact conditional-write plan without
    credentials; `publish` uploads versioned objects with `If-None-Match: *`,
    skips identical retries, rejects conflicting bytes, merges stable
    `maven-metadata.xml` with `If-Match` and retries conflicts, publishes
    mutable metadata last and never deletes anything;
  - `verify` performs anonymous HTTPS downloads, checksum/signature/metadata
    checks and a real Gradle resolution through an isolated Gradle home. With
    `--central` it checks Maven Central, whose `maven-metadata.xml` is skipped
    because Central rebuilds it after the version resolves; `--wait-minutes`
    keeps retrying while files are missing or cannot be read, and `--bundle`
    requires the artifacts to be the ones in that preserved bundle. Central's CDN
    keeps a `404` for up to an hour, so `maven.py` adds a unique query to every
    request. Do the same when checking by hand (`curl -I "<url>?$RANDOM"`): a
    plain request made too early hides the file from later ones.
  The R2 client is the pinned `boto3` in
  `tools/scripts/maven-requirements.txt`.

### Stable release and durable recovery

`release-publish.yml` keeps the native gates (`build-android`'s signed/speech
AAR, `verify_zzz_android.py`, `release-prep`'s Gradle replay) and separates the
publication into jobs with different privileges:

1. `maven-bundle` (Gradle only, no signing/Central secrets) validates the release
   tag's `xybrid-android-<tag>.zip`, stages it, builds/gates the AAR, generates
   the unsigned Maven repository and uploads it as a workflow artifact. It
   hands the gated zip's SHA-256 to the signer.
2. `maven-sign` (GPG secrets only, environment `maven-signing`), only when the
   release has no preserved bundle, checks that the release zip is still the
   one `maven-bundle` gated, signs every versioned artifact and
   `maven-manifest.json` (which records that zip's digest), then creates
   `xybrid-maven-v<version>.zip` containing the versioned directory plus the
   signed manifest. Mutable repository metadata is deliberately outside the
   bundle. Missing signing credentials, or a signing key whose public key is
   not in `tools/scripts/maven-signing-keys.asc`, fail here before anything is
   signed.
3. `maven-preserve` (GitHub contents write only) attaches the bundle to the
   existing release with `gh release upload` and no `--clobber`; an existing
   asset is left untouched.
4. `publish-kotlin` (Central token only, environment `maven-publish`) downloads
   and validates the preserved bundle, uploads it to Maven Central and waits up
   to an hour for Central to publish it.
5. `verify-kotlin-maven` (no secrets) waits up to an hour for Maven Central to
   serve the version, then verifies the whole publication, including Gradle
   resolution, and that its artifacts are the ones in the preserved bundle. If
   they are not, someone published other files under this version: it cannot be
   replaced, so release a new one.
6. `publish-npm` runs only after `verify-kotlin-maven` and re-verifies the
   complete Android artifact before staging the React Native package.

**Recovery is always from the preserved bundle.** If
`xybrid-maven-v<version>.zip` exists on the GitHub release, later runs reuse it:
no artifacts are rebuilt and no signatures are regenerated. A version is
published whole or not at all: a deployment Central rejects leaves the version
free, so fix the cause and rerun `publish-kotlin`. If the job timed out, look at
the deployment it named on
[Sonatype](https://central.sonatype.com/publishing/deployments) first; rerun
once it is published or dropped. A missing, corrupt or mismatched bundle fails
safely: check the release asset's checksum/commit/source zip, restore the
preserved bundle from backup if available, or cut a new release.

**To upload a release by hand**, give Sonatype only the versioned files. It
rejects the preserved bundle as it is ("Bundle has content that does NOT have a
.pom file: ./"), because of the two manifest files at its top level:

```bash
gh release download v<version> -R xybrid-ai/xybrid -p xybrid-maven-v<version>.zip
unzip -q xybrid-maven-v<version>.zip 'ai/*'
zip -qrXD xybrid-kotlin-<version>-central.zip ai   # 50 files
```

**Which retry to use depends on whether the bundle is preserved yet.**
GitHub reruns jobs of an existing run only within 30 days of that run. A fresh
run is always possible; dispatch it from the release tag, which the Flutter
publication's OIDC token requires:
`gh workflow run release-publish.yml --ref v<version> --field tag=v<version>`.

- *Before* (`maven-bundle`, `maven-sign` or `maven-preserve` failed): the
  next job reads a workflow artifact the earlier job uploaded, kept for 3
  days. `gh run rerun <run-id> --failed` reruns only the failed jobs, so it
  works only while that artifact exists; after that, dispatch a fresh run,
  which stages and signs again from the release zip. A rerun of
  `maven-preserve` first checks the release again, so it reuses a bundle
  another run attached in the meantime.
- *After* (`publish-kotlin`, `verify-kotlin-maven` or `publish-npm` failed):
  every job reads the preserved bundle from the release and no workflow
  artifact, so `gh run rerun <run-id> --failed` works for the 30 days GitHub
  allows; after that, a fresh dispatch reuses the preserved bundle.

0.25.0 is the exception: its tag still publishes to R2, so neither a rerun nor
a dispatch can publish its Kotlin SDK or stage its React Native package. Upload
the Kotlin files by hand, as above. React Native waits for the next release.

**Signatures verify against committed keys.** `tools/scripts/maven-signing-keys.asc`
holds the public keys allowed to sign stable releases; `maven.py` verifies
against it by default. Every release job reads it from the release tag, except
`verify-kotlin-maven`, which reads it from the commit the workflow runs from.
No job needs the private key or an exported key to verify, so a recovery long
after the release, or after the signing key is rotated, still verifies the
preserved bundle. To rotate: send the new public key to a
[keyserver Central reads](https://central.sonatype.org/publish/requirements/gpg/)
(`gpg --keyserver keyserver.ubuntu.com --send-keys <fingerprint>`), or Central
rejects what it signs. Add it to the file in a reviewed pull request before the
first release it signs, and keep retired keys in it.

### Previews (not provisioned)

This workflow has never run: it needs the R2 setup below.

`release-maven-preview.yml` is manual dispatch only and restricted to protected
`master` in `xybrid-ai/xybrid`. It derives
`<workspace-version>-dev.<12-character commit sha>.<workflow run id>`, shares the
release Bazel speech AAR, `zzz-engine` staging, packaging and Gradle staging
machinery, and stores the staged repository as a run artifact so retries of the
same run reuse the exact bytes. Only the credential-bearing `publish-preview`
job (environment `maven-preview`) writes to `previews/`; it receives no GPG or
npm credentials and cannot modify GitHub releases. Previews are unsigned, use
exact versions and publish no shared `maven-metadata.xml`. The `verify-preview`
job verifies the public files and reports coordinates, commit, repository URL,
expected 30-day expiration and Gradle installation instructions in the run
summary.

## Infrastructure and GitHub configuration

Stable releases need only the `OSSRH_*` and `GPG_*` secrets and the first two
environments below. Everything about R2 is for previews and must be
provisioned, separately from the repository, before the first one:

- The R2 bucket `xybrid-maven`, a custom domain mapping `maven.xybrid.dev` to
  it, and public anonymous read access to both prefixes.
- Caching at the custom domain: long-lived immutable caching for stable
  versioned artifacts (`Cache-Control: public, max-age=31536000, immutable`,
  object metadata set by `maven.py`), revalidation/short TTL for mutable
  `maven-metadata.xml` (`public, max-age=0, must-revalidate`), and bounded
  caching for previews (`public, max-age=300`) so cached objects do not outlive
  the 30-day lifecycle deletion. Do not cache a `404` after a new publication.
- A lifecycle rule deleting objects under `previews/` after 30 days. Stable
  `releases/` objects are never expired.
- No authentication for consumers.

GitHub repository settings:

| Kind | Name | Purpose |
|---|---|---|
| Secret | `OSSRH_USERNAME` | Central Portal user token, name part |
| Secret | `OSSRH_PASSWORD` | Central Portal user token, password part |
| Secret | `R2_MAVEN_ACCESS_KEY_ID` | R2 S3-compatible access key |
| Secret | `R2_MAVEN_SECRET_ACCESS_KEY` | R2 S3-compatible secret |
| Secret | `GPG_PRIVATE_KEY` | Existing stable signing key (Vanniktech / `maven.py`) |
| Secret | `GPG_PASSPHRASE` | Existing signing key passphrase |
| Variable | `R2_MAVEN_ENDPOINT` | S3-compatible endpoint URL of the bucket |
| Variable | `R2_MAVEN_BUCKET` | `xybrid-maven` |
| Variable | `MAVEN_BASE_URL` | `https://maven.xybrid.dev` (base; channel path derived) |
| Environment | `maven-signing` | Restrict to maintainers; holds/uses signing secrets |
| Environment | `maven-publish` | Restrict publication to Maven Central |
| Environment | `maven-preview` | Restrict preview R2 publication |
| Environment | `zzz-engine` | Existing master-only speech engine environment for previews |
| Environment | `zzz-release` | Existing `release/v*` speech engine environment for releases |

The R2 credentials are **bucket-level write credentials shared by both
channels**. Prefix separation (`releases/` vs `previews/`), version validation
and immutability are enforced by `tools/scripts/maven.py`, not by IAM: a stolen
credential can write either prefix. Mitigate with protected environments and
required reviewers, short-lived/rotated tokens, restricting who can push
`release/v*`/run workflows, audit logging, and never passing R2 credentials to
Gradle/preview build jobs. A future hardening step would be separate
prefix-scoped tokens if R2 supports them for the account.

## Operator commands

```bash
# Generate the local repository after native staging
bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar
#   stage its jni/* into bindings/kotlin/libs/ (see bindings/kotlin/README.md)
(cd bindings/kotlin && ./gradlew publishAllPublicationsToStagingRepository)

# Validate an unsigned staging repository (stable --allow-unsigned only
# before signing; previews are unsigned by design)
python3 tools/scripts/maven.py validate --channel stable --version <version> \
  --repo bindings/kotlin/build/maven-staging --allow-unsigned

# Sign artifacts + manifest and build the preserved stable bundle
# (GPG_PRIVATE_KEY / GPG_PASSPHRASE in the environment)
python3 tools/scripts/maven.py stage --no-gradle --channel stable \
  --version <version> --staging-dir bindings/kotlin/build/maven-staging \
  --bundle-out xybrid-maven-v<version>.zip --commit <40-char-sha> \
  --source-zip dist/xybrid-android-v<version>.zip

# Publish a preserved bundle to Maven Central (a Central Portal user token in
# MAVEN_CENTRAL_USERNAME / MAVEN_CENTRAL_PASSWORD).
# Signatures verify against tools/scripts/maven-signing-keys.asc unless
# --public-key <signing-key.asc> (or GPG_PUBLIC_KEY) names another key.
python3 tools/scripts/maven.py publish-central --version <version> \
  --bundle xybrid-maven-v<version>.zip

# Trigger the first preview after provisioning and merge
gh workflow run release-maven-preview.yml --ref master

# Verify the resulting preview (prints coordinates/instructions in the summary)
python3 tools/scripts/maven.py verify \
  --channel preview --version <published-version>

# Verify a stable publication on Maven Central
python3 tools/scripts/maven.py verify --channel stable --version <version> --central
```

## Installation

### Android (Kotlin)

```kotlin
dependencies {
    implementation("ai.xybrid:xybrid-kotlin:<version>")
}
```

Maven Central has no 0.24.0. Maven Local development (`publishToMavenLocal`) is
preserved.

For a preview, add the filtered `https://maven.xybrid.dev/previews` repository
and pin one exact preview version. Previews expire after 30 days and are not
discoverable through shared metadata.

### React Native and Expo

The React Native library declares no project repositories: React Native's Gradle
plugin gives every project Maven Central. The Expo config plugin shipped in the
package (`@xybrid/react-native` / `@xybrid/react-native/plugin` in `app.json`)
sets `android.minSdkVersion=29`. It adds a repository only for a preview:

```json
{
  "expo": {
    "plugins": [
      ["@xybrid/react-native", { "preview": "<exact-preview-version>" }]
    ]
  }
}
```

With `preview`, the plugin also adds the filtered preview repository and writes
the `xybridKotlinPreview` Gradle property; it is idempotent across repeated
prebuilds. (The undocumented `includeStable: true` adds the stable fallback
repository the same way.) To place a repository, it follows the
repository mode of `android/settings.gradle`: with
`dependencyResolutionManagement` in `PREFER_SETTINGS` or
`FAIL_ON_PROJECT_REPOS` mode it injects into settings only; in
`PREFER_PROJECT` mode (Gradle's default) into settings and into
`allprojects`, because React Native's Gradle plugin gives every project its
own repositories, which hide the settings ones; without
`dependencyResolutionManagement`
into `android/build.gradle`'s `allprojects.repositories`. A finalized mod
checks the written scripts and repairs the placement when another plugin
changed the settings script after it. The plugin lexes the Groovy or Kotlin
script (comments, every string form and `${…}` templates are skipped) and
reads the plain `repositoriesMode` assignments in order, through
straight-line code and `if`/`else` branches. When the mode is set any other
way (a closure, loop, `when`, function, getter, alias or variable), or a
branch or early return can leave a different mode, it stops rather than guess; its `repositoriesMode`
option (`PREFER_PROJECT`, `PREFER_SETTINGS` or `FAIL_ON_PROJECT_REPOS`)
settles it, and is also the way to name a mode set outside `settings.gradle`
(an applied script or a settings plugin): the plugin cannot see such a mode
and gives no error, so with no `dependencyResolutionManagement` in
`settings.gradle` it adds the repository to the project only.
A script with a Groovy slashy string, a `/` where one could start, or a lone
carriage return is not read for certain: settings then needs the option, and
the repository goes into a block of the plugin's own at the end of the file.
Every edit is re-lexed, and one that would change how the original text reads
(including a closure parameter list the plugin cannot read for certain, or a
Groovy lambda or closure on the next line that would join the added block),
or one a `return` before it could skip (above the `dependencyResolutionManagement`
or `allprojects` block, or above a block added at the end of the script), is
refused (`repositories: false` then leaves the scripts to the host). A
`repositories` block that a `return` inside its enclosing block could skip
is left alone: the plugin puts a `repositories` block of its own first in that
block instead. Only markers that lex as comments are stripped.

For bare React Native, register the preview repository in
`android/settings.gradle` and pass `-PxybridKotlinPreview=<exact-preview-version>` (validated by the
library, production pin untouched) to test a preview. Use `PREFER_SETTINGS`:
React Native's own Gradle plugin adds project repositories during
configuration, which `FAIL_ON_PROJECT_REPOS` rejects unless the host/RN plugin's
settings configuration avoids them. See
`bindings/react-native/README.md`.

NPM staging in `release-publish.yml` waits for Maven Central to serve and verify
the matching Kotlin release.

Flutter's independent CargoKit distribution and third-party ONNX Runtime
dependency are unchanged, as are Swift, Rust and Unity distribution.

## Verification and tests

```bash
python3 -m unittest tools.scripts.tests.test_maven -v
XYBRID_MAVEN_INTEGRATION=1 python3 -m unittest tools.scripts.tests.test_maven_integration -v
(cd bindings/react-native && npm test)
(cd bindings/kotlin && ./gradlew testDebugUnitTest)
```

`test_maven.py` covers invalid inputs, prefix isolation, POM and module
coordinates, signature/checksum failures, untrusted signing keys, immutable
conflicts, interrupted uploads, concurrent metadata races, sidecar retries,
prerelease ordering and historical metadata preservation. A local stand-in for
the Central Portal API covers what is uploaded, rejected deployments, timeouts,
bad tokens and versions Central already has.
`test_maven_integration.py` serves both channels over localhost, compiles a
standalone Android application with isolated Gradle homes, inspects all three
native ABIs and proves a missing version fails exclusive resolution. It also
publishes the Gradle-generated publication of `bindings/kotlin` (stub native
libraries) through the stable signing, bundle and publication path and runs
the release verifier, including its Gradle resolution, against it.
`build-android.yml` runs both (`maven-repository-integration`).

## Troubleshooting

- **Dependency not found**: a new release resolves some time after Central
  reports it published; run Gradle with `--refresh-dependencies` once it does.
  For a preview, confirm the repository block has
  `content { includeGroup("ai.xybrid") }` and points at `/previews`.
- **Unexpected local version**: `mavenLocal()` and a Gradle cache entry can
  shadow the public repository. Remove `mavenLocal()` or bump the version when
  testing the published path.
- **Signature/checksum failure**: published bytes are immutable; report the
  version rather than overwriting it. Check a release again with
  `maven.py verify --channel stable --version <version> --central`.
- **Preview expired**: preview objects are intentionally deleted after 30 days;
  dispatch a new preview workflow run.
