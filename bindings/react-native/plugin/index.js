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
// managed comment markers, so repeated prebuilds are idempotent.
//
// Note: React Native's own Gradle plugin can still add project repositories
// during configuration on some React Native versions; FAIL_ON_PROJECT_REPOS
// may therefore need the React Native plugin's own settings mode or a host
// workaround. See bindings/react-native/README.md.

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
const BEGIN_MARKER = '# @xybrid/react-native repositories begin';
const END_MARKER = '# @xybrid/react-native repositories end';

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

function stripManagedBlock(text) {
  const pattern = new RegExp(
    `^[ \\t]*${escapeRegExp(BEGIN_MARKER)}[^\\n]*\\n[\\s\\S]*?^[ \\t]*${escapeRegExp(END_MARKER)}[^\\n]*(?:\\n|$)`,
    'm',
  );
  return text.replace(pattern, '');
}

function hasRepository(text, url) {
  return text.includes(url);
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

function managedRepositoriesBlock(existingText, options, indent) {
  const blocks = [];
  if (options.includeStable && !hasRepository(existingText, STABLE_REPOSITORY)) {
    blocks.push(mavenBlock(STABLE_REPOSITORY, indent));
  }
  if (options.includePreviewRepository && !hasRepository(existingText, PREVIEW_REPOSITORY)) {
    blocks.push(mavenBlock(PREVIEW_REPOSITORY, indent));
  }
  if (blocks.length === 0) return '';
  return [
    `${indent}${BEGIN_MARKER}`,
    ...blocks,
    `${indent}${END_MARKER}`,
  ].join('\n');
}

// Finds the brace matching the `{` at openIndex, skipping strings and line
// comments well enough for generated Gradle build scripts.
function findMatchingBrace(text, openIndex) {
  let depth = 0;
  let quote = null;
  for (let index = openIndex; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];
    if (quote) {
      if (char === '\\') {
        index += 1;
      } else if (char === quote) {
        quote = null;
      }
      continue;
    }
    if (char === '/' && next === '/') {
      const newline = text.indexOf('\n', index);
      if (newline === -1) return -1;
      index = newline;
      continue;
    }
    if (char === '/' && next === '*') {
      const end = text.indexOf('*/', index + 2);
      if (end === -1) return -1;
      index = end + 1;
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

function insertAfterBrace(text, openIndex, insertion) {
  return `${text.slice(0, openIndex + 1)}\n${insertion}${text.slice(openIndex + 1)}`;
}

function injectIntoRepositoriesBlock(text, searchStart, searchEnd, options) {
  const scope = text.slice(searchStart, searchEnd);
  const match = /\brepositories\s*\{/.exec(scope);
  if (!match) return null;
  const openIndex = searchStart + match.index + match[0].lastIndexOf('{');
  const closeIndex = findMatchingBrace(text, openIndex);
  if (openIndex === -1 || closeIndex === -1) return null;
  const indentMatch = /\n([ \t]*)[^\s]/.exec(text.slice(openIndex + 1, closeIndex));
  const indent = indentMatch ? indentMatch[1] : '        ';
  const managed = managedRepositoriesBlock(text, options, indent);
  if (!managed) return text;
  return insertAfterBrace(text, openIndex, managed);
}

function injectSettingsRepositories(contents, options) {
  let text = stripManagedBlock(contents);
  const dependencyMatch = /\bdependencyResolutionManagement\s*\{/.exec(text);
  if (!dependencyMatch) return { text, injected: false };
  const openIndex = text.indexOf('{', dependencyMatch.index);
  const closeIndex = findMatchingBrace(text, openIndex);
  if (openIndex === -1 || closeIndex === -1) return { text, injected: false };
  const within = text.slice(openIndex, closeIndex);
  if (/\brepositories\s*\{/.test(within)) {
    const updated = injectIntoRepositoriesBlock(text, openIndex, closeIndex, options);
    return { text: updated === null ? text : updated, injected: true };
  }
  const indentMatch = /\n([ \t]*)[^\s]/.exec(within.slice(1));
  const indent = indentMatch ? indentMatch[1] : '    ';
  const managed = managedRepositoriesBlock(text, options, `${indent}    `);
  if (!managed) return { text, injected: true };
  const block = `\n${indent}repositories {\n${managed}\n${indent}}\n`;
  text = `${text.slice(0, closeIndex)}${block}${text.slice(closeIndex)}`;
  return { text, injected: true };
}

function injectProjectRepositories(contents, options) {
  let text = stripManagedBlock(contents);
  const allprojectsMatch = /\ballprojects\s*\{/.exec(text);
  if (allprojectsMatch) {
    const allOpen = text.indexOf('{', allprojectsMatch.index);
    const allClose = findMatchingBrace(text, allOpen);
    if (allOpen !== -1 && allClose !== -1) {
      const within = text.slice(allOpen, allClose);
      if (/\brepositories\s*\{/.test(within)) {
        const updated = injectIntoRepositoriesBlock(text, allOpen, allClose, options);
        return updated === null ? text : updated;
      }
      const indentMatch = /\n([ \t]*)[^\s]/.exec(within.slice(1));
      const indent = indentMatch ? indentMatch[1] : '    ';
      const managed = managedRepositoriesBlock(text, options, `${indent}    `);
      if (!managed) return text;
      const block = `\n${indent}repositories {\n${managed}\n${indent}}\n`;
      return `${text.slice(0, allClose)}${block}${text.slice(allClose)}`;
    }
  }
  const indent = '    ';
  const managed = managedRepositoriesBlock(text, options, `${indent}    `);
  if (!managed) return text;
  const block = `\nallprojects {\n${indent}repositories {\n${managed}\n${indent}}\n}\n`;
  return `${text.replace(/\s*$/, '')}\n${block}`;
}

function setGradleProperty(items, key, value) {
  const existing = items.find((item) => item.type === 'property' && item.key === key);
  if (value === null || value === undefined) {
    if (existing) {
      const index = items.indexOf(existing);
      items.splice(index, 1);
    }
    return;
  }
  if (existing) {
    existing.value = String(value);
  } else {
    items.push({ type: 'property', key, value: String(value) });
  }
}

function applyGradleProperties(items, options) {
  const minSdk = items.find((item) => item.type === 'property' && item.key === MIN_SDK_PROPERTY);
  if (!minSdk) {
    items.push({ type: 'property', key: MIN_SDK_PROPERTY, value: String(options.minSdkVersion) });
  } else if (!(Number.parseInt(minSdk.value, 10) >= options.minSdkVersion)) {
    minSdk.value = String(options.minSdkVersion);
  }
  if (options.preview !== null) {
    setGradleProperty(items, PREVIEW_PROPERTY, options.preview);
  }
}

function withXybridAndroid(config, options) {
  const normalized = normalizeOptions(options);
  const state = { settingsInjected: false };
  if (!normalized.repositories) {
    return withGradleProperties(config, (cfg) => {
      applyGradleProperties(cfg.modResults, normalized);
      return cfg;
    });
  }
  config = withGradleProperties(config, (cfg) => {
    applyGradleProperties(cfg.modResults, normalized);
    return cfg;
  });
  config = withSettingsGradle(config, (cfg) => {
    if (cfg.modResults.language !== 'groovy' && cfg.modResults.language !== 'kt') return cfg;
    const result = injectSettingsRepositories(cfg.modResults.contents, normalized);
    cfg.modResults.contents = result.text;
    state.settingsInjected = result.injected;
    return cfg;
  });
  config = withProjectBuildGradle(config, (cfg) => {
    if (state.settingsInjected) return cfg;
    if (cfg.modResults.language !== 'groovy' && cfg.modResults.language !== 'kt') return cfg;
    cfg.modResults.contents = injectProjectRepositories(cfg.modResults.contents, normalized);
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
