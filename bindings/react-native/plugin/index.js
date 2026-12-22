// Opt-in Expo config plugin for @xybrid/react-native on Android.
//
// It supplies the two host-level Android settings the React Native library
// itself deliberately does not declare:
//
//   * API 29 (Android 10) minimum via android.minSdkVersion;
//   * the filtered Xybrid Maven repository (stable, plus previews when a
//     preview is selected) so only ai.xybrid is resolved from it;
//   * an optional exact Kotlin preview version, written as the
//     `xybridKotlinPreview` Gradle property. The committed production pin is
//     never edited.
//
// It follows the host's repository mode. With dependencyResolutionManagement
// in PREFER_SETTINGS or FAIL_ON_PROJECT_REPOS mode, the repository goes into
// android/settings.gradle only. In PREFER_PROJECT mode (Gradle's default), a
// project that declares repositories ignores the settings ones, and React
// Native's Gradle plugin gives every project repositories, so it goes into
// settings and into build.gradle's allprojects repositories. Without
// dependencyResolutionManagement it goes into android/build.gradle's
// allprojects repositories. After every other mod has run, a finalized mod
// checks the written files and repairs the placement if a later mod changed
// the settings script's mode (Expo runs build.gradle mods before
// settings.gradle mods by default). The edits are wrapped in
// managed `//` comment markers (valid in Groovy and Kotlin DSL scripts), so
// repeated prebuilds are idempotent, and a managed block left in the file the
// plugin no longer targets is removed.
//
// The preview property is reconciled too: the plugin marks the
// `xybridKotlinPreview` line it writes, and removes that line again once the
// preview option is dropped, so an existing project returns to the stable pin.
// A value the host wrote itself (no marker) is left alone; if a preview option
// replaced one, the marker records it and dropping the option restores it.
//
// Note: React Native's own Gradle plugin can still add project repositories
// during configuration on some React Native versions; FAIL_ON_PROJECT_REPOS
// may therefore need the React Native plugin's own settings mode or a host
// workaround. See bindings/react-native/README.md.

const fs = require('fs');
const path = require('path');

function loadConfigPlugins() {
  try {
    return require('@expo/config-plugins');
  } catch (error) {
    // A monorepo `file:..` dependency is symlinked outside the app, so Node's
    // realpath lookup can miss the app's hoisted @expo/config-plugins. Resolve
    // it from the app working directory Expo prebuild runs in.
    const appRequire = require('module').createRequire(path.join(process.cwd(), 'package.json'));
    return appRequire('@expo/config-plugins');
  }
}

const { withFinalizedMod, withGradleProperties, withProjectBuildGradle, withSettingsGradle } = loadConfigPlugins();

const STABLE_REPOSITORY = 'https://maven.xybrid.dev/releases';
const PREVIEW_REPOSITORY = 'https://maven.xybrid.dev/previews';
const PREVIEW_PATTERN = /^[0-9]+\.[0-9]+\.[0-9]+-dev\.[0-9a-f]{12}\.[0-9]+$/;
const MIN_SDK = 29;
const MIN_SDK_PROPERTY = 'android.minSdkVersion';
const PREVIEW_PROPERTY = 'xybridKotlinPreview';
// gradle.properties comment (written as `# <text>`) that marks the preview
// line as the plugin's own.
const PREVIEW_OWNER_COMMENT = '@xybrid/react-native: Kotlin preview selected by the Expo plugin';
const BEGIN_MARKER = '// @xybrid/react-native repositories begin';
const END_MARKER = '// @xybrid/react-native repositories end';

function normalizeOptions(options) {
  const opts = options || {};
  let preview = opts.preview;
  if (preview === undefined) preview = opts.previewVersion;
  if (preview === undefined) preview = opts.xybridKotlinPreview;
  if (preview === undefined) preview = null;
  if (preview !== null && typeof preview !== 'string') {
    throw new Error('withXybridAndroid: preview must be an exact preview version string');
  }
  if (preview !== null && !PREVIEW_PATTERN.test(preview)) {
    throw new Error(
      'withXybridAndroid: preview must match <major>.<minor>.<patch>-dev.<12 lowercase hex commit>.<run-id>, ' +
        `got '${preview}'`,
    );
  }
  const requestedMinSdk = opts.minSdkVersion === undefined ? MIN_SDK : Number.parseInt(String(opts.minSdkVersion), 10);
  if (!Number.isInteger(requestedMinSdk)) {
    throw new Error('withXybridAndroid: minSdkVersion must be an integer');
  }
  const previewRepository = opts.includePreviewRepository === undefined ? preview !== null : Boolean(opts.includePreviewRepository);
  const repositoriesMode = opts.repositoriesMode === undefined ? null : opts.repositoriesMode;
  if (repositoriesMode !== null && !REPOSITORIES_MODES.has(repositoriesMode)) {
    throw new Error(
      `withXybridAndroid: repositoriesMode must be one of ${[...REPOSITORIES_MODES].join(', ')}, got '${repositoriesMode}'`,
    );
  }
  return {
    repositoriesMode,
    preview,
    minSdkVersion: Math.max(MIN_SDK, requestedMinSdk),
    repositories: opts.repositories !== false,
    includeStable: opts.includeStable !== false,
    includePreviewRepository: previewRepository,
  };
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Removes the managed block together with the line break in front of it, the
// exact inverse of insertAfterBrace for a brace that ends its line.
function stripManagedBlock(text) {
  const pattern = new RegExp(
    `(?:^|\\n)[ \\t]*${escapeRegExp(BEGIN_MARKER)}[^\\n]*\\n[\\s\\S]*?\\n[ \\t]*${escapeRegExp(END_MARKER)}[^\\n]*`,
  );
  return text.replace(pattern, '');
}

// Returns `text` with every line and block comment replaced by spaces (line
// breaks kept), so searches cannot match commented-out code and every index
// still points at the same character of the original text.
function maskComments(text) {
  let masked = '';
  let quote = null;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];
    if (quote) {
      masked += char;
      if (char === '\\' && index + 1 < text.length) {
        masked += next;
        index += 1;
      } else if (char === quote) {
        quote = null;
      }
      continue;
    }
    if (char === '/' && next === '/') {
      let end = text.indexOf('\n', index);
      if (end === -1) end = text.length;
      masked += ' '.repeat(end - index);
      index = end - 1;
      continue;
    }
    if (char === '/' && next === '*') {
      let end = text.indexOf('*/', index + 2);
      end = end === -1 ? text.length : end + 2;
      masked += text.slice(index, end).replace(/[^\n]/g, ' ');
      index = end - 1;
      continue;
    }
    if (char === '"' || char === "'") quote = char;
    masked += char;
  }
  return masked;
}

function mavenBlock(url, indent) {
  return [
    `${indent}maven {`,
    `${indent}    url = uri("${url}")`,
    `${indent}    content {`,
    `${indent}        includeGroup("ai.xybrid")`,
    `${indent}    }`,
    `${indent}}`,
  ].join('\n');
}

// `scope` is the comment-masked body of the repositories block the managed
// block goes into: a repository declared elsewhere in the file (buildscript,
// pluginManagement, a comment) does not serve this scope's dependencies.
function managedRepositoriesBlock(scope, options, indent) {
  const blocks = [];
  if (options.includeStable && !scope.includes(STABLE_REPOSITORY)) {
    blocks.push(mavenBlock(STABLE_REPOSITORY, indent));
  }
  if (options.includePreviewRepository && !scope.includes(PREVIEW_REPOSITORY)) {
    blocks.push(mavenBlock(PREVIEW_REPOSITORY, indent));
  }
  if (blocks.length === 0) return '';
  return [
    `${indent}${BEGIN_MARKER}`,
    ...blocks,
    `${indent}${END_MARKER}`,
  ].join('\n');
}

// Finds the brace matching the `{` at openIndex in comment-masked text,
// skipping string literals well enough for generated Gradle build scripts.
function findMatchingBrace(masked, openIndex) {
  let depth = 0;
  let quote = null;
  for (let index = openIndex; index < masked.length; index += 1) {
    const char = masked[index];
    if (quote) {
      if (char === '\\') {
        index += 1;
      } else if (char === quote) {
        quote = null;
      }
      continue;
    }
    if (char === '"' || char === "'") {
      quote = char;
      continue;
    }
    if (char === '{') depth += 1;
    if (char === '}') {
      depth -= 1;
      if (depth === 0) return index;
    }
  }
  return -1;
}

// Finds `name {` in the masked text between start and end and returns the
// indexes of its braces, or null.
function findBlock(masked, name, start = 0, end = masked.length) {
  const pattern = new RegExp(`\\b${name}\\s*\\{`, 'g');
  pattern.lastIndex = start;
  const match = pattern.exec(masked);
  if (!match || match.index >= end) return null;
  const open = match.index + match[0].length - 1;
  const close = findMatchingBrace(masked, open);
  if (close === -1 || close > end) return null;
  return { open, close };
}

function insertAfterBrace(text, openIndex, insertion, indent) {
  const rest = text.slice(openIndex + 1);
  if (/^[ \t]*(?:\r?\n|$)/.test(rest)) {
    return `${text.slice(0, openIndex + 1)}\n${insertion}${rest}`;
  }
  // Code follows the brace on its line (a one-line `repositories { google() }`):
  // move it to its own line so it never ends up after the end marker's
  // comment, indented like the block so later prebuilds produce the same text.
  return `${text.slice(0, openIndex + 1)}\n${insertion}\n${indent}${rest.replace(/^[ \t]*/, '')}`;
}

function blockIndent(text, open, close, fallback) {
  const indentMatch = /\n([ \t]*)[^\s]/.exec(text.slice(open + 1, close));
  return indentMatch ? indentMatch[1] : fallback;
}

// Like maskComments, and also blanks the contents of string literals (quotes
// kept), so a block name, brace or mode constant inside a string is never
// read as code. URL lookups use maskComments, since the URLs are strings.
function maskCode(text) {
  const masked = maskComments(text);
  let out = '';
  let quote = null;
  for (let index = 0; index < masked.length; index += 1) {
    const char = masked[index];
    if (quote) {
      if (char === '\\' && index + 1 < masked.length) {
        out += masked[index + 1] === '\n' ? ' \n' : '  ';
        index += 1;
      } else if (char === quote) {
        quote = null;
        out += char;
      } else {
        out += char === '\n' ? '\n' : ' ';
      }
      continue;
    }
    if (char === '"' || char === "'") quote = char;
    out += char;
  }
  return out;
}

// Adds the managed repositories inside the `{ ... }` block at outer: into its
// `repositories { }` when it has one, otherwise into a new one.
function injectIntoBlock(text, outer, options) {
  const repositories = findBlock(maskCode(text), 'repositories', outer.open + 1, outer.close);
  if (repositories) {
    const indent = blockIndent(text, repositories.open, repositories.close, '        ');
    const scope = maskComments(text).slice(repositories.open + 1, repositories.close);
    const managed = managedRepositoriesBlock(scope, options, indent);
    return managed ? insertAfterBrace(text, repositories.open, managed, indent) : text;
  }
  const indent = blockIndent(text, outer.open, outer.close, '    ');
  const managed = managedRepositoriesBlock('', options, `${indent}    `);
  if (!managed) return text;
  const block = `\n${indent}repositories {\n${managed}\n${indent}}\n`;
  return `${text.slice(0, outer.close)}${block}${text.slice(outer.close)}`;
}

// Each assignment's mode is the first mode constant after `repositoriesMode`,
// qualified or imported bare, on its line or across lines
// (`repositoriesMode.set(\n RepositoriesMode.X\n)`). Gradle applies the last.
const REPOSITORIES_MODE =
  /\brepositoriesMode\b[^;]*?\b(?:RepositoriesMode\s*\.\s*)?(PREFER_PROJECT|PREFER_SETTINGS|FAIL_ON_PROJECT_REPOS)\b/g;
const REPOSITORIES_MODES = new Set(['PREFER_PROJECT', 'PREFER_SETTINGS', 'FAIL_ON_PROJECT_REPOS']);
// Repository modes that make Gradle use only the settings repositories.
const SETTINGS_ONLY_MODES = new Set(['PREFER_SETTINGS', 'FAIL_ON_PROJECT_REPOS']);

function modeScope(mode) {
  return SETTINGS_ONLY_MODES.has(mode) ? 'settings' : 'project';
}

// Where the settings script puts project dependency repositories:
//   'none'     no dependencyResolutionManagement; projects declare their own;
//   'settings' PREFER_SETTINGS / FAIL_ON_PROJECT_REPOS: settings only;
//   'project'  PREFER_PROJECT (explicit or Gradle's default): settings, unless
//              a project declares repositories itself, which React Native's
//              Gradle plugin does for every project.
// `override`, the plugin's repositoriesMode option, replaces what the script
// says. Assignments inside nested blocks (`if (x) { ... } else { ... }`) that
// disagree cannot be resolved from the text, so they need that option.
function settingsRepositoryMode(contents, override = null) {
  const code = maskCode(contents);
  const block = findBlock(code, 'dependencyResolutionManagement');
  if (!block) return 'none';
  if (override !== null) return modeScope(override);
  const body = code.slice(block.open + 1, block.close);
  const assignments = [...body.matchAll(REPOSITORIES_MODE)].map((match) => {
    const before = body.slice(0, match.index);
    const depth = (before.match(/\{/g) || []).length - (before.match(/\}/g) || []).length;
    return { scope: modeScope(match[1]), nested: depth > 0 };
  });
  if (assignments.length === 0) return 'project';
  const scopes = new Set(assignments.map((assignment) => assignment.scope));
  if (scopes.size > 1 && assignments.some((assignment) => assignment.nested)) {
    throw new Error(
      'withXybridAndroid: android/settings.gradle sets repositoriesMode conditionally to modes that need ' +
        'different repository placement, so the plugin cannot tell which applies. Set the plugin option ' +
        'repositoriesMode to the mode your build uses (PREFER_PROJECT, PREFER_SETTINGS or FAIL_ON_PROJECT_REPOS).',
    );
  }
  return assignments[assignments.length - 1].scope;
}

// True when the repositories block inside `outerName { }` already lists every
// repository the options ask for.
function scopeHasRepositories(contents, outerName, options) {
  const code = maskCode(contents);
  const outer = findBlock(code, outerName);
  if (!outer) return false;
  const repositories = findBlock(code, 'repositories', outer.open + 1, outer.close);
  if (!repositories) return false;
  const scope = maskComments(contents).slice(repositories.open + 1, repositories.close);
  return managedRepositoriesBlock(scope, options, '') === '';
}

function injectSettingsRepositories(contents, options) {
  const text = stripManagedBlock(contents);
  const dependencies = findBlock(maskCode(text), 'dependencyResolutionManagement');
  if (!dependencies) return { text, mode: 'none' };
  const mode = settingsRepositoryMode(text, options.repositoriesMode);
  return { text: injectIntoBlock(text, dependencies, options), mode };
}

// Index of the `{` that opens allprojects' repositories block, found through
// comments, strings and other declarations, or -1.
function allprojectsRepositoriesOpen(contents) {
  const masked = maskCode(contents);
  const allprojects = findBlock(masked, 'allprojects');
  if (!allprojects) return -1;
  const repositories = findBlock(masked, 'repositories', allprojects.open + 1, allprojects.close);
  return repositories ? repositories.open : -1;
}

function injectProjectRepositories(contents, options) {
  const text = stripManagedBlock(contents);
  const allprojects = findBlock(maskCode(text), 'allprojects');
  if (allprojects) return injectIntoBlock(text, allprojects, options);
  const indent = '    ';
  const managed = managedRepositoriesBlock('', options, `${indent}    `);
  if (!managed) return text;
  const block = `\nallprojects {\n${indent}repositories {\n${managed}\n${indent}}\n}\n`;
  return `${text.replace(/\s*$/, '')}\n${block}`;
}

// Adds the repositories to build.gradle for a settings script in `mode`. In
// 'project' mode they go into allprojects too: React Native's Gradle plugin
// (DependencyUtils.configureRepositories) gives every project its own
// repositories, and a project with any repository ignores the settings ones.
function projectRepositoriesFor(contents, options, mode) {
  if (mode === 'settings') return stripManagedBlock(contents);
  return injectProjectRepositories(contents, options);
}

function setGradleProperty(items, key, value) {
  const existing = items.find((item) => item.type === 'property' && item.key === key);
  if (existing) {
    existing.value = String(value);
  } else {
    items.push({ type: 'property', key, value: String(value) });
  }
}

const HOST_VALUE_MARK = '; replaced host value ';

// The owner comment, as { hostValue } (the value the host had set before the
// plugin took the line over, or null), or null for any other item.
function previewOwner(item) {
  if (item === undefined || item.type !== 'comment') return null;
  const value = item.value.trim();
  if (value === PREVIEW_OWNER_COMMENT) return { hostValue: null };
  if (value.startsWith(PREVIEW_OWNER_COMMENT + HOST_VALUE_MARK)) {
    return { hostValue: value.slice((PREVIEW_OWNER_COMMENT + HOST_VALUE_MARK).length) };
  }
  return null;
}

// Writes the selected preview with its owner comment, or undoes the plugin's
// edit once no preview is selected: a line the plugin added is removed, and a
// host value it replaced (recorded in the owner comment) comes back. A
// host-written xybridKotlinPreview the plugin never took over is left alone.
function applyPreviewProperty(items, preview) {
  const index = items.findIndex((item) => item.type === 'property' && item.key === PREVIEW_PROPERTY);
  const owner = index > 0 ? previewOwner(items[index - 1]) : null;
  // Drop owner comments that no longer sit above the property.
  for (let i = items.length - 1; i >= 0; i -= 1) {
    if (previewOwner(items[i]) && !(owner && i === index - 1)) items.splice(i, 1);
  }
  const propertyIndex = items.findIndex((item) => item.type === 'property' && item.key === PREVIEW_PROPERTY);
  if (preview === null) {
    if (!owner) return;
    if (owner.hostValue === null) {
      items.splice(propertyIndex - 1, 2);
    } else {
      items[propertyIndex].value = owner.hostValue;
      items.splice(propertyIndex - 1, 1);
    }
    return;
  }
  if (propertyIndex === -1) {
    items.push({ type: 'comment', value: PREVIEW_OWNER_COMMENT });
    items.push({ type: 'property', key: PREVIEW_PROPERTY, value: preview });
    return;
  }
  if (!owner) {
    const hostValue = items[propertyIndex].value;
    items.splice(propertyIndex, 0, { type: 'comment', value: PREVIEW_OWNER_COMMENT + HOST_VALUE_MARK + hostValue });
    items[propertyIndex + 1].value = preview;
    return;
  }
  items[propertyIndex].value = preview;
}

function applyGradleProperties(items, options) {
  const minSdk = items.find((item) => item.type === 'property' && item.key === MIN_SDK_PROPERTY);
  if (!minSdk) {
    setGradleProperty(items, MIN_SDK_PROPERTY, options.minSdkVersion);
  } else if (!(Number.parseInt(minSdk.value, 10) >= options.minSdkVersion)) {
    minSdk.value = String(options.minSdkVersion);
  }
  applyPreviewProperty(items, options.preview);
}

function findScript(root, name) {
  for (const file of [name, `${name}.kts`]) {
    const candidate = path.join(root, file);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

// Reads android/settings.gradle(.kts) from disk for a project mod that runs
// before the settings mod (Expo orders mods by first registration).
function readSettingsFile(modRequest) {
  const root = modRequest && modRequest.platformProjectRoot;
  const file = root ? findScript(root, 'settings.gradle') : null;
  return file ? fs.readFileSync(file, 'utf8') : null;
}

// Runs after every mod has written its file: when the settings script's final
// mode needs repositories where none are, add them (and drop build.gradle's
// block once settings owns them). A no-op when the mods already agree.
function reconcileWrittenScripts(root, options) {
  const settingsFile = findScript(root, 'settings.gradle');
  const buildFile = findScript(root, 'build.gradle');
  if (!settingsFile || !buildFile) return;
  const settings = fs.readFileSync(settingsFile, 'utf8');
  const build = fs.readFileSync(buildFile, 'utf8');
  const mode = settingsRepositoryMode(settings, options.repositoriesMode);
  if (mode !== 'none' && !scopeHasRepositories(settings, 'dependencyResolutionManagement', options)) {
    fs.writeFileSync(settingsFile, injectSettingsRepositories(settings, options).text);
  }
  let expected = build;
  if (mode === 'settings') {
    expected = stripManagedBlock(build);
  } else if (!scopeHasRepositories(build, 'allprojects', options)) {
    expected = projectRepositoriesFor(build, options, mode);
  }
  if (expected !== build) fs.writeFileSync(buildFile, expected);
}

function isGradleScript(modResults) {
  return modResults.language === 'groovy' || modResults.language === 'kt';
}

function withXybridAndroid(config, options) {
  const normalized = normalizeOptions(options);
  // null until a mod knows the settings script's repository mode.
  const state = { mode: null };
  config = withGradleProperties(config, (cfg) => {
    applyGradleProperties(cfg.modResults, normalized);
    return cfg;
  });
  if (!normalized.repositories) {
    // The host manages repositories: only remove blocks an earlier prebuild
    // added.
    const strip = (cfg) => {
      if (isGradleScript(cfg.modResults)) cfg.modResults.contents = stripManagedBlock(cfg.modResults.contents);
      return cfg;
    };
    return withProjectBuildGradle(withSettingsGradle(config, strip), strip);
  }
  config = withSettingsGradle(config, (cfg) => {
    if (!isGradleScript(cfg.modResults)) return cfg;
    const result = injectSettingsRepositories(cfg.modResults.contents, normalized);
    cfg.modResults.contents = result.text;
    state.mode = result.mode;
    return cfg;
  });
  config = withProjectBuildGradle(config, (cfg) => {
    if (!isGradleScript(cfg.modResults)) return cfg;
    if (state.mode === null) {
      const settings = readSettingsFile(cfg.modRequest);
      state.mode = settings === null ? 'none' : settingsRepositoryMode(settings, normalized.repositoriesMode);
    }
    cfg.modResults.contents = projectRepositoriesFor(cfg.modResults.contents, normalized, state.mode);
    return cfg;
  });
  // Older @expo/config-plugins without finalized mods keep the mod-time
  // placement.
  if (typeof withFinalizedMod === 'function') {
    config = withFinalizedMod(config, [
      'android',
      async (cfg) => {
        const root = cfg.modRequest && cfg.modRequest.platformProjectRoot;
        if (root) reconcileWrittenScripts(root, normalized);
        return cfg;
      },
    ]);
  }
  return config;
}

module.exports = withXybridAndroid;
module.exports.normalizeOptions = normalizeOptions;
module.exports.injectProjectRepositories = injectProjectRepositories;
module.exports.injectSettingsRepositories = injectSettingsRepositories;
module.exports.settingsRepositoryMode = settingsRepositoryMode;
module.exports.projectRepositoriesFor = projectRepositoriesFor;
module.exports.allprojectsRepositoriesOpen = allprojectsRepositoriesOpen;
module.exports.reconcileWrittenScripts = reconcileWrittenScripts;
module.exports.applyGradleProperties = applyGradleProperties;
module.exports.mavenBlock = mavenBlock;
module.exports.STABLE_REPOSITORY = STABLE_REPOSITORY;
module.exports.PREVIEW_REPOSITORY = PREVIEW_REPOSITORY;
