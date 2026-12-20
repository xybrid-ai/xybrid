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
// It respects centralized repository management: when android/settings.gradle
// already has dependencyResolutionManagement (including FAIL_ON_PROJECT_REPOS
// and PREFER_SETTINGS), the repository goes there; otherwise it is added to
// android/build.gradle's allprojects repositories. The edits are wrapped in
// managed `//` comment markers (valid in Groovy and Kotlin DSL scripts), so
// repeated prebuilds are idempotent, and a managed block left in the file the
// plugin no longer targets is removed.
//
// The preview property is reconciled too: the plugin marks the
// `xybridKotlinPreview` line it writes, and removes that line again once the
// preview option is dropped, so an existing project returns to the stable pin.
// A value the host wrote itself (no marker) is left alone.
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

const { withGradleProperties, withProjectBuildGradle, withSettingsGradle } = loadConfigPlugins();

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
  return {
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

// Adds the managed repositories inside the `{ ... }` block at outer: into its
// `repositories { }` when it has one, otherwise into a new one.
function injectIntoBlock(text, outer, options) {
  const masked = maskComments(text);
  const repositories = findBlock(masked, 'repositories', outer.open + 1, outer.close);
  if (repositories) {
    const indent = blockIndent(text, repositories.open, repositories.close, '        ');
    const scope = masked.slice(repositories.open + 1, repositories.close);
    const managed = managedRepositoriesBlock(scope, options, indent);
    return managed ? insertAfterBrace(text, repositories.open, managed, indent) : text;
  }
  const indent = blockIndent(text, outer.open, outer.close, '    ');
  const managed = managedRepositoriesBlock('', options, `${indent}    `);
  if (!managed) return text;
  const block = `\n${indent}repositories {\n${managed}\n${indent}}\n`;
  return `${text.slice(0, outer.close)}${block}${text.slice(outer.close)}`;
}

// True when the settings script manages dependency repositories itself.
function settingsManagesRepositories(contents) {
  return findBlock(maskComments(contents), 'dependencyResolutionManagement') !== null;
}

function injectSettingsRepositories(contents, options) {
  const text = stripManagedBlock(contents);
  const dependencies = findBlock(maskComments(text), 'dependencyResolutionManagement');
  if (!dependencies) return { text, injected: false };
  return { text: injectIntoBlock(text, dependencies, options), injected: true };
}

function injectProjectRepositories(contents, options) {
  const text = stripManagedBlock(contents);
  const allprojects = findBlock(maskComments(text), 'allprojects');
  if (allprojects) return injectIntoBlock(text, allprojects, options);
  const indent = '    ';
  const managed = managedRepositoriesBlock('', options, `${indent}    `);
  if (!managed) return text;
  const block = `\nallprojects {\n${indent}repositories {\n${managed}\n${indent}}\n}\n`;
  return `${text.replace(/\s*$/, '')}\n${block}`;
}

function setGradleProperty(items, key, value) {
  const existing = items.find((item) => item.type === 'property' && item.key === key);
  if (existing) {
    existing.value = String(value);
  } else {
    items.push({ type: 'property', key, value: String(value) });
  }
}

function isPreviewOwnerComment(item) {
  return item !== undefined && item.type === 'comment' && item.value.trim() === PREVIEW_OWNER_COMMENT;
}

// Writes the selected preview with its owner comment, or removes the line the
// plugin wrote earlier once no preview is selected. A host-written
// xybridKotlinPreview (no owner comment directly above it) is left alone.
function applyPreviewProperty(items, preview) {
  const index = items.findIndex((item) => item.type === 'property' && item.key === PREVIEW_PROPERTY);
  const owned = index > 0 && isPreviewOwnerComment(items[index - 1]);
  // Drop owner comments that no longer sit above the property.
  for (let i = items.length - 1; i >= 0; i -= 1) {
    if (isPreviewOwnerComment(items[i]) && !(owned && i === index - 1)) items.splice(i, 1);
  }
  const propertyIndex = items.findIndex((item) => item.type === 'property' && item.key === PREVIEW_PROPERTY);
  if (preview === null) {
    if (owned) items.splice(propertyIndex - 1, 2);
    return;
  }
  if (propertyIndex === -1) {
    items.push({ type: 'comment', value: PREVIEW_OWNER_COMMENT });
    items.push({ type: 'property', key: PREVIEW_PROPERTY, value: preview });
    return;
  }
  items[propertyIndex].value = preview;
  if (!owned) items.splice(propertyIndex, 0, { type: 'comment', value: PREVIEW_OWNER_COMMENT });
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

// Reads android/settings.gradle(.kts) from disk for a project mod that runs
// before the settings mod (Expo orders mods by first registration).
function readSettingsFile(modRequest) {
  const root = modRequest && modRequest.platformProjectRoot;
  if (!root) return null;
  for (const name of ['settings.gradle', 'settings.gradle.kts']) {
    const file = path.join(root, name);
    if (fs.existsSync(file)) return fs.readFileSync(file, 'utf8');
  }
  return null;
}

function isGradleScript(modResults) {
  return modResults.language === 'groovy' || modResults.language === 'kt';
}

function withXybridAndroid(config, options) {
  const normalized = normalizeOptions(options);
  // null until a mod knows whether settings.gradle owns the repositories.
  const state = { settingsManaged: null };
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
    state.settingsManaged = result.injected;
    return cfg;
  });
  config = withProjectBuildGradle(config, (cfg) => {
    if (!isGradleScript(cfg.modResults)) return cfg;
    if (state.settingsManaged === null) {
      const settings = readSettingsFile(cfg.modRequest);
      state.settingsManaged = settings !== null && settingsManagesRepositories(settings);
    }
    cfg.modResults.contents = state.settingsManaged
      ? stripManagedBlock(cfg.modResults.contents)
      : injectProjectRepositories(cfg.modResults.contents, normalized);
    return cfg;
  });
  return config;
}

module.exports = withXybridAndroid;
module.exports.normalizeOptions = normalizeOptions;
module.exports.injectProjectRepositories = injectProjectRepositories;
module.exports.injectSettingsRepositories = injectSettingsRepositories;
module.exports.applyGradleProperties = applyGradleProperties;
module.exports.mavenBlock = mavenBlock;
module.exports.STABLE_REPOSITORY = STABLE_REPOSITORY;
module.exports.PREVIEW_REPOSITORY = PREVIEW_REPOSITORY;
