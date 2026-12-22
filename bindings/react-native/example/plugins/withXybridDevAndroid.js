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
const fs = require('fs');
const path = require('path');
const { withFinalizedMod, withProjectBuildGradle } = require('@expo/config-plugins');
const withXybridAndroid = require('@xybrid/react-native/plugin');

const LOCAL_REPOSITORY = 'mavenLocal() // @xybrid/react-native example: working-tree SDK first';

// Puts the example's mavenLocal() first in allprojects.repositories, removing
// the line an earlier prebuild added so it never ends up behind the shared
// plugin's managed repositories. The block is found through comments and other
// declarations. When there is none, the file is left as it is, unless
// `required`: the finalized pass, after the shared plugin has added every block
// it will, stops rather than let the app build against a released SDK (the
// shared plugin removes a block it added, with this line in it, once it no
// longer manages repositories). Code that follows the brace on its line
// (`repositories { google() } }`) moves to the next line, out of the comment.
function putMavenLocalFirst(contents, required) {
  const without = contents.replace(/^[ \t]*mavenLocal\(\) \/\/ @xybrid\/react-native example[^\n]*\n/m, '');
  const open = withXybridAndroid.allprojectsRepositoriesOpen(without);
  if (open === -1) {
    if (!required) return contents;
    throw new Error(
      'withXybridDevAndroid: android/build.gradle has no allprojects { repositories { } } block for mavenLocal(), ' +
        'so the app would build against a released Xybrid SDK instead of the working-tree one. Add the block, ' +
        'or remove this plugin from app.json.',
    );
  }
  const head = without.slice(0, open + 1);
  const rest = without.slice(open + 1);
  // Lines keep the script's line ending (CRLF on a Windows checkout).
  const eol = without.includes('\r\n') ? '\r\n' : '\n';
  const line = /^[^\n]*/.exec(rest)[0];
  const blank = /^[ \t]*\r?$/.test(line);
  // Indent like the block's first line, or one level deeper than the line
  // that opens it when the block is empty or written on one line.
  const next = /\n([ \t]*)(\S)/.exec(rest);
  const indent = blank && next && next[2] !== '}'
    ? next[1]
    : `${/^[ \t]*/.exec(head.slice(head.lastIndexOf('\n') + 1))[0]}    `;
  return blank
    ? `${head}${eol}${indent}${LOCAL_REPOSITORY}${rest}`
    : `${head}${eol}${indent}${LOCAL_REPOSITORY}${eol}${indent}${rest.trimStart()}`;
}

module.exports = function withXybridDevAndroid(config, options) {
  // Expo runs the mods of one file last-registered first. Registering this
  // edit before the shared plugin makes it run after the shared plugin has
  // inserted its repositories, so mavenLocal() stays first and the
  // locally-published xybrid-kotlin AAR wins on identical versions.
  config = withProjectBuildGradle(config, (cfg) => {
    if (cfg.modResults.language !== 'groovy') return cfg;
    cfg.modResults.contents = putMavenLocalFirst(cfg.modResults.contents, false);
    return cfg;
  });
  // The shared plugin's finalized mod can add repositories after every file
  // mod has run; the same ordering puts mavenLocal() first again after it.
  config = withFinalizedMod(config, [
    'android',
    async (cfg) => {
      const root = cfg.modRequest && cfg.modRequest.platformProjectRoot;
      const file = root ? path.join(root, 'build.gradle') : null;
      if (file && fs.existsSync(file)) {
        const contents = fs.readFileSync(file, 'utf8');
        const reordered = putMavenLocalFirst(contents, true);
        if (reordered !== contents) fs.writeFileSync(file, reordered);
      }
      return cfg;
    },
  ]);
  return withXybridAndroid(config, options);
};
