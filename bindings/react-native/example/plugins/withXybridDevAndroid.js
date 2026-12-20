// Expo config plugin for building @xybrid/react-native from LOCAL repo source
// in this monorepo. Applied via app.json `plugins`.
//
// It composes the package's opt-in plugin (API 29, filtered Xybrid Maven
// repository, optional preview selection and idempotent prebuilds) with the
// local-development touch this example needs: mavenLocal() first, so the app
// links the Kotlin SDK published from working-tree source
// (`./gradlew publishToMavenLocal` in bindings/kotlin) instead of a release.
//
// A composite/project build can't be used here because bindings/kotlin pins
// Gradle 8.13 / Kotlin 1.9.22 while the Expo app uses Gradle 9.x / Kotlin 2.x
// — incompatible in one build. Publishing a local AAR keeps the kotlin module
// on its own toolchain.
//
// Dev flow:
//   bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar
//   (stage its jni/* into bindings/kotlin/libs/ — see bindings/kotlin/README.md)
//   (cd bindings/kotlin && ./gradlew publishToMavenLocal)
//   (cd bindings/react-native/example && npm install && npx expo run:android)
//
// Pass `{"preview": "<exact-preview-version>"}` in app.json to test a published
// Kotlin preview while keeping the local mavenLocal path for dev builds.
const { withProjectBuildGradle } = require('@expo/config-plugins');
const withXybridAndroid = require('@xybrid/react-native/plugin');

module.exports = function withXybridDevAndroid(config, options) {
  config = withXybridAndroid(config, options);
  return withProjectBuildGradle(config, (cfg) => {
    if (cfg.modResults.language !== 'groovy') return cfg;
    if (cfg.modResults.contents.includes('mavenLocal()')) return cfg;
    // Insert mavenLocal() as the first repository in allprojects so the
    // locally-published xybrid-kotlin AAR wins on identical versions.
    cfg.modResults.contents = cfg.modResults.contents.replace(
      /allprojects\s*\{\s*repositories\s*\{/,
      (m) => `${m}\n      mavenLocal()`,
    );
    return cfg;
  });
};
