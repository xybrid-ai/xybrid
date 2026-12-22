# Android Maven distribution (Cloudflare R2)

The Android SDK `ai.xybrid:xybrid-kotlin` is published from one Cloudflare R2
bucket, `xybrid-maven`, behind the custom domain `https://maven.xybrid.dev`.
There is no JitPack, no Worker, no database and no dedicated Maven server.

| Channel | Object prefix | Public URL | Retention | Signing |
|---|---|---|---|---|
| Stable | `releases/` | `https://maven.xybrid.dev/releases` | Permanent, immutable | GPG required |
| Preview | `previews/` | `https://maven.xybrid.dev/previews` | 30 days (lifecycle rule) | Unsigned |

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
- `tools/scripts/maven.py` is the single publisher for both channels:
  - `stage` generates/validates a local repository, signs stable artifacts and
    writes the signed publication manifest and preserved bundle;
  - `validate` checks coordinates, versions, allowlisted files, checksums,
    signatures and the manifest (traversal and symlinks are rejected);
  - `publish --dry-run` prints the exact conditional-write plan without
    credentials; `publish` uploads versioned objects with `If-None-Match: *`,
    skips identical retries, rejects conflicting bytes, merges stable
    `maven-metadata.xml` with `If-Match` and retries conflicts, publishes
    mutable metadata last and never deletes anything;
  - `verify` performs anonymous HTTPS downloads, checksum/signature/metadata
    checks and a real Gradle resolution through an isolated Gradle home.
  The R2 client is the pinned `boto3` in
  `tools/scripts/maven-requirements.txt`.

### Stable release and durable recovery

`release-publish.yml` keeps the native gates (`build-android`'s signed/speech
AAR, `verify_zzz_android.py`, `release-prep`'s Gradle replay) and separates the
publication into jobs with different privileges:

1. `maven-bundle` (Gradle only, no signing/R2 secrets) validates the release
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
4. `publish-kotlin` (R2 secrets only, environment `maven-publish`) downloads
   and validates the preserved bundle, plans a dry run, then uploads versioned
   objects and merges metadata last.
5. `verify-kotlin-maven` (no secrets) verifies the whole publication through
   the public HTTPS repository, including Gradle resolution.
6. `publish-npm` runs only after `verify-kotlin-maven` and re-verifies the
   complete Android artifact before staging the React Native package.

**Recovery is always from the preserved bundle.** If
`xybrid-maven-v<version>.zip` exists on the GitHub release, later runs reuse it:
no artifacts are rebuilt and no signatures are regenerated. Parts of an
interrupted upload are skipped byte-for-byte and missing objects are resumed;
conflicting bytes for an existing immutable path stop publication. A missing,
corrupt or mismatched bundle after partial publication fails safely: check the
release asset's checksum/commit/source zip, restore the preserved bundle from
backup if available, or cut a new release — never hand-edit or overwrite
published objects. Historical stable versions already in the bucket are
preserved when metadata is merged.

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

**Signatures verify against committed keys.** `tools/scripts/maven-signing-keys.asc`
holds the public keys allowed to sign stable releases; `maven.py` verifies
against it by default, and every release job reads it from the release tag.
No job needs the private key or an exported key to verify, so a recovery long
after the release, or after the signing key is rotated, still verifies the
preserved bundle. To rotate: add the new public key to the file in a reviewed
pull request before the first release it signs, and keep retired keys in it.

### Previews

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

These must exist outside the repository (provisioned separately):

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
| Secret | `R2_MAVEN_ACCESS_KEY_ID` | R2 S3-compatible access key |
| Secret | `R2_MAVEN_SECRET_ACCESS_KEY` | R2 S3-compatible secret |
| Secret | `GPG_PRIVATE_KEY` | Existing stable signing key (Vanniktech / `maven.py`) |
| Secret | `GPG_PASSPHRASE` | Existing signing key passphrase |
| Variable | `R2_MAVEN_ENDPOINT` | S3-compatible endpoint URL of the bucket |
| Variable | `R2_MAVEN_BUCKET` | `xybrid-maven` |
| Variable | `MAVEN_BASE_URL` | `https://maven.xybrid.dev` (base; channel path derived) |
| Environment | `maven-signing` | Restrict to maintainers; holds/uses signing secrets |
| Environment | `maven-publish` | Restrict production stable R2 publication |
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

# Publish a preserved bundle to R2 (needs R2_MAVEN_* variables/secrets).
# Signatures verify against tools/scripts/maven-signing-keys.asc unless
# --public-key <signing-key.asc> (or GPG_PUBLIC_KEY) names another key.
python3 tools/scripts/maven.py publish --channel stable --version <version> \
  --bundle xybrid-maven-v<version>.zip

# Trigger the first preview after provisioning and merge
gh workflow run release-maven-preview.yml --ref master

# Verify the resulting preview (prints coordinates/instructions in the summary)
python3 tools/scripts/maven.py verify \
  --channel preview --version <published-version>

# Verify a stable publication through the public repository
python3 tools/scripts/maven.py verify --channel stable --version <version>
```

## Installation

### Android (Kotlin)

```kotlin
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven {
            url = uri("https://maven.xybrid.dev/releases")
            content { includeGroup("ai.xybrid") }
        }
    }
}

dependencies {
    implementation("ai.xybrid:xybrid-kotlin:<version>")
}
```

Only `ai.xybrid` is resolved from Xybrid; unrelated dependencies stay on Google
and Maven Central. Historical Maven Central versions remain resolvable, but
release 0.24.0 was never published there: **0.23.0 is the last Kotlin release
available from Maven Central**, and releases after the cutover ship from the
Xybrid repository. Maven Local development (`publishToMavenLocal`) is preserved.

For a preview, add the filtered `https://maven.xybrid.dev/previews` repository
and pin one exact preview version. Previews expire after 30 days and are not
discoverable through shared metadata.

### React Native and Expo

The React Native library declares no project repositories. Hosts register the
filtered repository, or use the opt-in Expo config plugin shipped in the
package (`@xybrid/react-native` / `@xybrid/react-native/plugin` in `app.json`):

```json
{
  "expo": {
    "plugins": [
      ["@xybrid/react-native", { "preview": "<exact-preview-version>" }]
    ]
  }
}
```

The plugin sets `android.minSdkVersion=29`, adds the filtered stable and
(optionally) preview repositories, writes the `xybridKotlinPreview` Gradle
property, and is idempotent across repeated prebuilds. It follows the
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

For bare React Native, register the repository in `android/settings.gradle`
and pass `-PxybridKotlinPreview=<exact-preview-version>` (validated by the
library, production pin untouched) to test a preview. Use `PREFER_SETTINGS`:
React Native's own Gradle plugin adds project repositories during
configuration, which `FAIL_ON_PROJECT_REPOS` rejects unless the host/RN plugin's
settings configuration avoids them. See
`bindings/react-native/README.md`.

The current npm package is release **0.20.0**; 0.24.0 is not available on npm.
NPM staging in `release-publish.yml` waits for full Maven verification.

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
prerelease ordering and historical metadata preservation.
`test_maven_integration.py` serves both channels over localhost, compiles a
standalone Android application with isolated Gradle homes, inspects all three
native ABIs and proves a missing version fails exclusive resolution. It also
publishes the Gradle-generated publication of `bindings/kotlin` (stub native
libraries) through the stable signing, bundle and publication path and runs
the release verifier, including its Gradle resolution, against it.
`build-android.yml` runs both (`maven-repository-integration`).

## Troubleshooting

- **Dependency not found**: confirm the repository block has
  `content { includeGroup("ai.xybrid") }` and points at `/releases` (or
  `/previews` for an exact preview version); run Gradle with
  `--refresh-dependencies` after a publication.
- **Unexpected local version**: `mavenLocal()` and a Gradle cache entry can
  shadow the public repository. Remove `mavenLocal()` or bump the version when
  testing the published path.
- **Signature/checksum failure**: published bytes are immutable; report the
  version rather than overwriting it. Stable metadata can be re-verified with
  `maven.py verify`; never write conflicting bytes to an existing path.
- **Preview expired**: preview objects are intentionally deleted after 30 days;
  dispatch a new preview workflow run.
