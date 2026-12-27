// Expo config plugin for building @xybrid/react-native from LOCAL repo source
// in this monorepo. Applied via app.json `plugins`.
//
// It composes the package's opt-in plugin (API 29, optional preview selection
// with its filtered repository, and idempotent prebuilds) with the
// local-development touch this example needs: mavenLocal() first, so the app
// links the Kotlin SDK published from working-tree source
// (`./gradlew publishToMavenLocal` in bindings/kotlin) instead of a release.
// It goes first in allprojects.repositories, or in settings.gradle's
// dependencyResolutionManagement.repositories when settings owns the
// repositories (PREFER_SETTINGS, FAIL_ON_PROJECT_REPOS), where Gradle ignores
// project repositories.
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
const { withFinalizedMod, withProjectBuildGradle, withSettingsGradle } = require('@expo/config-plugins');
const withXybridAndroid = require('@xybrid/react-native/plugin');

const LOCAL_REPOSITORY = 'mavenLocal() // @xybrid/react-native example: working-tree SDK first';
const LOCAL_LINE = /^[ \t]*mavenLocal\(\) \/\/ @xybrid\/react-native example[^\n]*\n/gm;

const scriptLanguage = (file) => (file.endsWith('.kts') ? 'kt' : 'groovy');

// android/<name> or android/<name>.kts, or null.
function findScript(root, name) {
  for (const file of [name, `${name}.kts`]) {
    const candidate = path.join(root, file);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

// Removes the line an earlier prebuild added, where it is code: the same
// text in a comment or a string is the host's and stays.
function withoutLocalRepository(contents, language) {
  const code = new Set(
    withXybridAndroid
      .lexGradle(contents, language)
      .tokens.filter((token) => token.type === 'word' && token.value === 'mavenLocal')
      .map((token) => token.start),
  );
  return contents.replace(LOCAL_LINE, (line, offset) => (code.has(offset + line.indexOf('mavenLocal')) ? '' : line));
}

// Where Gradle takes this app's dependency repositories from: 'settings' when
// the settings script's dependencyResolutionManagement makes them settings
// only (PREFER_SETTINGS, FAIL_ON_PROJECT_REPOS), otherwise 'project'. A mode
// the plugin cannot settle throws the shared plugin's error, which asks for
// the repositoriesMode option.
function repositoriesScope(settings, options) {
  if (settings === null) return 'project';
  const { repositoriesMode } = withXybridAndroid.normalizeOptions(options);
  const mode = withXybridAndroid.settingsRepositoryMode(settings.contents, repositoriesMode, settings.language);
  return mode === 'settings' ? 'settings' : 'project';
}

// Where a Kotlin script's file annotations, package and imports end, or 0.
// Kotlin accepts them only before the first statement.
function kotlinHeaderEnd(tokens) {
  let end = 0;
  let depth = 0;
  let statementStart = true;
  for (const [index, token] of tokens.entries()) {
    if (depth === 0 && token.type === 'nl') {
      statementStart = true;
      continue;
    }
    if (depth === 0 && token.type === 'punct' && token.value === ';') {
      statementStart = true;
      if (end > 0) end = token.end;
      continue;
    }
    if (statementStart) {
      const next = tokens[index + 1];
      const header =
        (token.type === 'word' && !token.quoted && ['import', 'package'].includes(token.value)) ||
        (token.type === 'punct' && token.value === '@' && next && next.type === 'word' && next.value === 'file');
      if (!header) break;
      statementStart = false;
    }
    if (token.type === 'punct' && ['(', '['].includes(token.value)) depth += 1;
    if (token.type === 'punct' && [')', ']'].includes(token.value)) depth -= 1;
    end = token.end;
  }
  return end;
}

// Adds an allprojects repositories block that holds the example's line, right
// after the script's buildscript and plugins blocks (Gradle wants those first),
// else after a Kotlin script's imports, or at the top. Never at the end: React Native's root plugin, applied in this
// script, has :app evaluated on the spot, and :app adds Maven Central to every
// project, so a mavenLocal() further down would lose to a released SDK.
function addRepositoriesBlock(contents, language) {
  const lexed = withXybridAndroid.lexGradle(contents, language).tokens;
  const tokens = lexed.filter((token) => token.type !== 'nl');
  let depth = 0;
  let leading = false;
  let position = language === 'kt' ? kotlinHeaderEnd(lexed) : 0;
  tokens.forEach((token, index) => {
    if (token.type === 'string') return;
    if (token.value === '{') {
      if (depth === 0) leading = index > 0 && ['buildscript', 'plugins'].includes(tokens[index - 1].value);
      depth += 1;
    } else if (token.value === '}') {
      depth -= 1;
      if (depth === 0 && leading) position = token.end;
    }
  });
  const eol = contents.includes('\r\n') ? '\r\n' : '\n';
  const block = ['allprojects {', '    repositories {', `        ${LOCAL_REPOSITORY}`, '    }', '}'].join(eol);
  return position === 0
    ? `${block}${eol}${contents}`
    : `${contents.slice(0, position)}${eol}${block}${contents.slice(position) || eol}`;
}

// Puts the example's mavenLocal() first in the repositories block of `block`
// (allprojects in the build script, or dependencyResolutionManagement in the
// settings script when settings owns the repositories), removing the line an
// earlier prebuild added so it never ends up behind the shared plugin's
// managed repositories. The block is found through comments and other
// declarations, and the line goes after a closure parameter list
// (`repositories { r ->`). When there is no block, or the line cannot be
// added without changing how Gradle reads the script, the file is left as it
// is, unless `required`: the finalized pass, after the shared plugin has
// added every block it will (by default none), adds a missing allprojects
// block and otherwise stops rather than let the app build against a released
// SDK. Settings that owns the repositories but lists none stops it too: with
// mavenLocal() alone, nothing else would resolve. Code that follows the brace
// on its line (`repositories { google() } }`) moves to the next line, out of
// the comment.
function putMavenLocalFirst(contents, language, block, file, required) {
  const without = withoutLocalRepository(contents, language);
  const start = withXybridAndroid.repositoriesBody(without, block, language);
  if (start === -1 || start === null) {
    if (!required) return contents;
    if (start === -1 && block === 'allprojects') return addRepositoriesBlock(without, language);
    const reason =
      start === -1
        ? `has no ${block} { repositories { } } block for mavenLocal()`
        : `cannot take mavenLocal() first in ${block}.repositories without possibly changing how Gradle reads ` +
          'the script (it holds a Groovy slashy string, or code Gradle would join to the added line)';
    const remedy =
      start === -1
        ? 'Add mavenLocal() first in that block yourself, or remove this plugin from app.json.'
        : 'Use @xybrid/react-native/plugin in app.json instead of this plugin and add mavenLocal() first in that ' +
          'block yourself.';
    throw new Error(
      `withXybridDevAndroid: android/${file} ${reason}, so the app would build against a released Xybrid SDK ` +
        `instead of the working-tree one. ${remedy}`,
    );
  }
  const head = without.slice(0, start);
  const rest = without.slice(start);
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

// The settings script as { contents, language }, or null.
function readSettings(root) {
  const file = root ? findScript(root, 'settings.gradle') : null;
  return file ? { contents: fs.readFileSync(file, 'utf8'), language: scriptLanguage(file) } : null;
}

module.exports = function withXybridDevAndroid(config, options) {
  // Expo runs the mods of one file last-registered first. Registering these
  // edits before the shared plugin makes them run after the shared plugin has
  // inserted its repositories, so mavenLocal() stays first and the
  // locally-published xybrid-kotlin AAR wins on identical versions. The build
  // script's mod runs before the settings one (Expo runs files in the order a
  // mod for them was first registered), so it reads the settings from disk.
  config = withProjectBuildGradle(config, (cfg) => {
    const language = cfg.modResults.language === 'kt' ? 'kt' : 'groovy';
    const file = language === 'kt' ? 'build.gradle.kts' : 'build.gradle';
    const { contents } = cfg.modResults;
    const root = cfg.modRequest && cfg.modRequest.platformProjectRoot;
    cfg.modResults.contents =
      repositoriesScope(readSettings(root), options) === 'settings'
        ? withoutLocalRepository(contents, language)
        : putMavenLocalFirst(contents, language, 'allprojects', file, false);
    return cfg;
  });
  // When settings owns the repositories, Gradle ignores the project ones (and
  // FAIL_ON_PROJECT_REPOS rejects them), so mavenLocal() goes first in
  // dependencyResolutionManagement.repositories instead; otherwise a line an
  // earlier prebuild put there comes out.
  config = withSettingsGradle(config, (cfg) => {
    const language = cfg.modResults.language === 'kt' ? 'kt' : 'groovy';
    const file = language === 'kt' ? 'settings.gradle.kts' : 'settings.gradle';
    const { contents } = cfg.modResults;
    cfg.modResults.contents =
      repositoriesScope({ contents, language }, options) === 'settings'
        ? putMavenLocalFirst(contents, language, 'dependencyResolutionManagement', file, false)
        : withoutLocalRepository(contents, language);
    return cfg;
  });
  // The shared plugin's finalized mod can add repositories after every file
  // mod has run; the same ordering puts mavenLocal() first again after it,
  // in the script whose repositories Gradle uses, and takes it out of the
  // other.
  config = withFinalizedMod(config, [
    'android',
    async (cfg) => {
      const root = cfg.modRequest && cfg.modRequest.platformProjectRoot;
      if (!root) return cfg;
      const settingsFile = findScript(root, 'settings.gradle');
      const settings = readSettings(root);
      const scope = repositoriesScope(settings, options);
      if (settings !== null) {
        const edited =
          scope === 'settings'
            ? putMavenLocalFirst(
                settings.contents,
                settings.language,
                'dependencyResolutionManagement',
                path.basename(settingsFile),
                true,
              )
            : withoutLocalRepository(settings.contents, settings.language);
        if (edited !== settings.contents) fs.writeFileSync(settingsFile, edited);
      }
      const buildFile = findScript(root, 'build.gradle');
      if (buildFile !== null) {
        const build = fs.readFileSync(buildFile, 'utf8');
        const language = scriptLanguage(buildFile);
        const edited =
          scope === 'settings'
            ? withoutLocalRepository(build, language)
            : putMavenLocalFirst(build, language, 'allprojects', path.basename(buildFile), true);
        if (edited !== build) fs.writeFileSync(buildFile, edited);
      }
      return cfg;
    },
  ]);
  return withXybridAndroid(config, options);
};
