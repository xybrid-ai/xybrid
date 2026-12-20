// Tests the opt-in Expo config plugin against the Android project files Expo
// prebuild generates, without installing @expo/config-plugins: a minimal fake
// records the mods the plugin wraps and runs them like Expo does.

import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import Module from 'node:module';
import { test } from 'node:test';

const require = createRequire(import.meta.url);

function makeFakeConfigPlugins() {
  const push = (config, key, fn) => {
    config.mods = config.mods || { gradle: [], settings: [], project: [] };
    config.mods[key].push(fn);
    return config;
  };
  return {
    withGradleProperties: (config, fn) => push(config, 'gradle', fn),
    withSettingsGradle: (config, fn) => push(config, 'settings', fn),
    withProjectBuildGradle: (config, fn) => push(config, 'project', fn),
  };
}

function loadPlugin() {
  const fake = makeFakeConfigPlugins();
  const original = Module._load;
  Module._load = function (request, parent, isMain) {
    if (request === '@expo/config-plugins') return fake;
    return original.call(this, request, parent, isMain);
  };
  try {
    delete require.cache[require.resolve('../plugin')];
    return require('../plugin');
  } finally {
    Module._load = original;
  }
}

const BUILD_GRADLE = `buildscript {
  repositories { google(); mavenCentral() }
}
allprojects {
  repositories {
    google()
    mavenCentral()
  }
}
`;

const SETTINGS_GRADLE = `pluginManagement {
  repositories {
    google()
    mavenCentral()
  }
}
dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    google()
    mavenCentral()
  }
}
rootProject.name = 'example'
`;

function run(config, { properties = [], buildGradle = BUILD_GRADLE, settingsGradle = SETTINGS_GRADLE, language = 'groovy' } = {}) {
  const state = {
    properties: properties.map((item) => ({ ...item })),
    buildGradle,
    settingsGradle,
  };
  for (const mod of config.mods?.gradle ?? []) {
    const cfg = { modResults: state.properties };
    mod(cfg);
    state.properties = cfg.modResults;
  }
  for (const mod of config.mods?.settings ?? []) {
    const cfg = { modResults: { language, contents: state.settingsGradle } };
    mod(cfg);
    state.settingsGradle = cfg.modResults.contents;
  }
  for (const mod of config.mods?.project ?? []) {
    const cfg = { modResults: { language, contents: state.buildGradle } };
    mod(cfg);
    state.buildGradle = cfg.modResults.contents;
  }
  return state;
}

const plugin = loadPlugin();
const BASE = { mods: { gradle: [], settings: [], project: [] } };
const fresh = () => ({ mods: { gradle: [], settings: [], project: [] } });

test('default adds API 29 and a filtered stable repository to project builds', () => {
  const config = plugin(fresh());
  const state = run(config, { settingsGradle: 'rootProject.name = "example"\n' });
  assert.equal(state.properties.find((p) => p.key === 'android.minSdkVersion').value, '29');
  assert.equal(state.properties.filter((p) => p.key === 'xybridKotlinPreview').length, 0);
  assert.match(state.buildGradle, /https:\/\/maven\.xybrid\.dev\/releases/);
  assert.doesNotMatch(state.buildGradle, /https:\/\/maven\.xybrid\.dev\/previews/);
  assert.match(state.buildGradle, /content \{\s*includeGroup\("ai\.xybrid"\)\s*\}/);
  assert.equal(state.settingsGradle, 'rootProject.name = "example"\n');
});

test('preview selection writes the property, adds previews and validates the version', () => {
  const preview = '0.25.0-dev.abcdef123456.42';
  const config = plugin(fresh(), { preview });
  const state = run(config, { settingsGradle: 'rootProject.name = "example"\n' });
  assert.equal(state.properties.find((p) => p.key === 'xybridKotlinPreview').value, preview);
  assert.match(state.buildGradle, /https:\/\/maven\.xybrid\.dev\/releases/);
  assert.match(state.buildGradle, /https:\/\/maven\.xybrid\.dev\/previews/);
  assert.equal((state.buildGradle.match(/content \{/g) || []).length, 2);
  for (const bad of ['0.25.0', '0.25.0-dev.ABC123456789.1', '0.25.0-dev.abc.1', 'latest']) {
    assert.throws(() => plugin(fresh(), { preview: bad }), /preview must match/, bad);
  }
  assert.throws(() => plugin(fresh(), { preview: 42 }), /preview must be an exact/);
});

test('repeated prebuilds are idempotent and keep a higher minSdk', () => {
  let config = plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.7' });
  let state = run(config, {
    settingsGradle: 'rootProject.name = "example"\n',
    properties: [
      { type: 'property', key: 'android.minSdkVersion', value: '31' },
      { type: 'property', key: 'other', value: 'kept' },
    ],
  });
  assert.equal(state.properties.find((p) => p.key === 'android.minSdkVersion').value, '31');
  for (let i = 0; i < 3; i += 1) {
    config = plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.7' });
    state = run(config, { settingsGradle: 'rootProject.name = "example"\n', properties: state.properties, buildGradle: state.buildGradle });
  }
  assert.equal((state.buildGradle.match(/@xybrid\/react-native repositories begin/g) || []).length, 1);
  assert.equal((state.buildGradle.match(/maven\.xybrid\.dev\/releases/g) || []).length, 1);
  assert.equal((state.buildGradle.match(/maven\.xybrid\.dev\/previews/g) || []).length, 1);
  assert.equal(state.properties.filter((p) => p.key === 'android.minSdkVersion').length, 1);
  assert.equal(state.properties.filter((p) => p.key === 'xybridKotlinPreview').length, 1);
  assert.equal(state.properties.find((p) => p.key === 'other').value, 'kept');
  // A host that already has the repository is not given a duplicate.
  const existing = run(plugin(fresh()), {
    settingsGradle: 'rootProject.name = "example"\n',
    buildGradle: BUILD_GRADLE.replace('google()', 'google()\n    maven { url = uri("https://maven.xybrid.dev/releases") }'),
  });
  assert.equal(existing.buildGradle.includes('@xybrid/react-native repositories begin'), false);
});

test('strict settings repositories receive the filtered repository in settings', () => {
  const config = plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.9' });
  const state = run(config);
  assert.match(state.settingsGradle, /dependencyResolutionManagement[\s\S]*maven\.xybrid\.dev\/releases/);
  assert.match(state.settingsGradle, /dependencyResolutionManagement[\s\S]*maven\.xybrid\.dev\/previews/);
  // pluginManagement's repositories are untouched.
  const pluginManagement = state.settingsGradle.slice(0, state.settingsGradle.indexOf('dependencyResolutionManagement'));
  assert.doesNotMatch(pluginManagement, /xybrid\.dev/);
  assert.equal(state.buildGradle, BUILD_GRADLE);
  // Repeat with the already-injected settings file.
  const again = run(plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.9' }), {
    settingsGradle: state.settingsGradle,
    buildGradle: state.buildGradle,
  });
  assert.equal(again.settingsGradle, state.settingsGradle);
});

test('settings mode without a repositories block inserts one inside dependencyResolutionManagement', () => {
  const settings = `pluginManagement { repositories { google() } }
dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)
}
rootProject.name = "x"
`;
  const state = run(plugin(fresh()), { settingsGradle: settings, buildGradle: 'allprojects { repositories { google() } }\n' });
  assert.match(state.settingsGradle, /dependencyResolutionManagement \{\s*repositoriesMode\.set\(RepositoriesMode\.PREFER_SETTINGS\)\s*repositories \{/);
  assert.match(state.settingsGradle, /includeGroup\("ai\.xybrid"\)/);
  assert.doesNotMatch(state.buildGradle, /xybrid\.dev/);
});

test('options can disable repositories, stable, or preview repository', () => {
  const off = run(plugin(fresh(), { repositories: false }));
  assert.equal(off.buildGradle, BUILD_GRADLE);
  assert.equal(off.properties.find((p) => p.key === 'android.minSdkVersion').value, '29');
  const previewOnly = run(plugin(fresh(), { includeStable: false, preview: '0.25.0-dev.abcdef123456.3' }), {
    settingsGradle: 'rootProject.name = "x"\n',
  });
  assert.doesNotMatch(previewOnly.buildGradle, /releases/);
  assert.match(previewOnly.buildGradle, /previews/);
  const stableOnly = run(plugin(fresh(), { includePreviewRepository: true }), {
    settingsGradle: 'rootProject.name = "x"\n',
  });
  assert.match(stableOnly.buildGradle, /previews/);
});
