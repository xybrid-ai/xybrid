// Tests the opt-in Expo config plugin against the Android project files Expo
// prebuild generates, without installing @expo/config-plugins: a minimal fake
// records the mods the plugin wraps and runs them like Expo does.

import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import Module from 'node:module';
import { test } from 'node:test';

const require = createRequire(import.meta.url);

// Mirrors Expo's ordering: files run in the order a mod for them was first
// registered, and the mods of one file run last-registered first.
function makeFakeConfigPlugins() {
  const push = (config, key, fn) => {
    config.mods = config.mods || {};
    config.mods[key] = config.mods[key] || [];
    config.mods[key].push(fn);
    return config;
  };
  return {
    withGradleProperties: (config, fn) => push(config, 'gradle', fn),
    withSettingsGradle: (config, fn) => push(config, 'settings', fn),
    withProjectBuildGradle: (config, fn) => push(config, 'project', fn),
    withFinalizedMod: (config, [, fn]) => push(config, 'finalized', fn),
  };
}

function withFakeModules(load) {
  const fake = makeFakeConfigPlugins();
  const original = Module._load;
  Module._load = function (request, parent, isMain) {
    if (request === '@expo/config-plugins') return fake;
    if (request === '@xybrid/react-native/plugin') return require('../plugin');
    return original.call(this, request, parent, isMain);
  };
  try {
    return load();
  } finally {
    Module._load = original;
  }
}

// Releases come from Maven Central, so by default the plugin adds no
// repository. The placement tests opt in to the stable one, which exercises
// the same code as the preview repository.
const withStable = (options) => ({ includeStable: true, ...options });

function loadPlugin() {
  const defaults = loadDefaultPlugin();
  return Object.assign((config, options) => defaults(config, withStable(options)), defaults, {
    normalizeOptions: (options) => defaults.normalizeOptions(withStable(options)),
  });
}

function loadDefaultPlugin() {
  return withFakeModules(() => {
    delete require.cache[require.resolve('../plugin')];
    return require('../plugin');
  });
}

function loadDevPlugin() {
  return withFakeModules(() => {
    delete require.cache[require.resolve('../plugin')];
    delete require.cache[require.resolve('../example/plugins/withXybridDevAndroid')];
    const dev = require('../example/plugins/withXybridDevAndroid');
    return (config, options) => dev(config, withStable(options));
  });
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

// Runs the recorded mods like Expo: finalized mods last, after the scripts
// are "written" to projectRoot (when given) so they can read them back. The
// returned state's `finalized` promise settles with the finalized mods: they
// run in place (their bodies never await), but they are async, so an error in
// one only shows as that promise's rejection.
function run(
  config,
  { properties = [], buildGradle = BUILD_GRADLE, settingsGradle = SETTINGS_GRADLE, language = 'groovy', projectRoot } = {},
) {
  const state = {
    properties: properties.map((item) => ({ ...item })),
    buildGradle,
    settingsGradle,
  };
  const modRequest = projectRoot ? { platformProjectRoot: projectRoot } : {};
  const finalized = [];
  const entries = Object.entries(config.mods ?? {});
  const ordered = [...entries.filter(([key]) => key !== 'finalized'), ...entries.filter(([key]) => key === 'finalized')];
  for (const [key, mods] of ordered) {
    for (const mod of [...mods].reverse()) {
      if (key === 'gradle') {
        const cfg = { modRequest, modResults: state.properties };
        mod(cfg);
        state.properties = cfg.modResults;
      } else if (key === 'settings') {
        const cfg = { modRequest, modResults: { language, contents: state.settingsGradle } };
        mod(cfg);
        state.settingsGradle = cfg.modResults.contents;
      } else if (key === 'project') {
        const cfg = { modRequest, modResults: { language, contents: state.buildGradle } };
        mod(cfg);
        state.buildGradle = cfg.modResults.contents;
      } else if (projectRoot) {
        const extension = language === 'kt' ? '.kts' : '';
        writeFileSync(join(projectRoot, `settings.gradle${extension}`), state.settingsGradle);
        writeFileSync(join(projectRoot, `build.gradle${extension}`), state.buildGradle);
        finalized.push(Promise.resolve(mod({ modRequest })));
        state.settingsGradle = readFileSync(join(projectRoot, `settings.gradle${extension}`), 'utf8');
        state.buildGradle = readFileSync(join(projectRoot, `build.gradle${extension}`), 'utf8');
      } else {
        finalized.push(Promise.resolve(mod({ modRequest })));
      }
    }
  }
  Object.defineProperty(state, 'finalized', { value: Promise.all(finalized) });
  return state;
}

function withProjectRoot(fn) {
  const root = mkdtempSync(join(tmpdir(), 'xybrid-expo-plugin-'));
  try {
    return fn(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

// A Gradle script the plugin wrote must keep every brace outside comments
// balanced, and the managed markers must be `//` comments alone on their line.
function assertGradleScriptIntact(text) {
  assert.doesNotMatch(text, /^[ \t]*#/m, 'Gradle scripts have no # comments');
  for (const line of text.split('\n')) {
    if (line.includes('@xybrid/react-native repositories')) {
      assert.match(line, /^[ \t]*\/\/ @xybrid\/react-native repositories (begin|end)$/);
    }
  }
  const code = text.replace(/(^|[ \t])\/\/[^\n]*/gm, '$1');
  assert.equal((code.match(/\{/g) || []).length, (code.match(/\}/g) || []).length, 'balanced braces');
}

const plugin = loadPlugin();
const fresh = () => ({});

test('default only sets API 29: releases resolve from Maven Central', () => {
  const byDefault = loadDefaultPlugin();
  // The last script sets the mode in a way the plugin cannot settle. With no
  // repository to place, it must not ask for the repositoriesMode option.
  for (const settingsGradle of [
    'rootProject.name = "example"\n',
    SETTINGS_GRADLE,
    SETTINGS_GRADLE.replace('repositoriesMode.set(', 'if (ci) repositoriesMode.set('),
  ]) {
    for (const options of [undefined, {}, { preview: null }]) {
      withProjectRoot((root) => {
        const state = run(byDefault(fresh(), options), { settingsGradle, projectRoot: root });
        assert.deepEqual(state.properties, [{ type: 'property', key: 'android.minSdkVersion', value: '29' }]);
        assert.equal(state.buildGradle, BUILD_GRADLE);
        assert.equal(state.settingsGradle, settingsGradle);
      });
    }
  }
});

test('a preview adds the preview repository only, and dropping it restores the scripts', () => {
  const byDefault = loadDefaultPlugin();
  for (const settingsGradle of ['rootProject.name = "example"\n', SETTINGS_GRADLE]) {
    const previewed = run(byDefault(fresh(), { preview: '0.25.0-dev.abcdef123456.42' }), { settingsGradle });
    const scripts = previewed.settingsGradle + previewed.buildGradle;
    assert.equal((scripts.match(/maven\.xybrid\.dev\/previews/g) || []).length, 1);
    assert.doesNotMatch(scripts, /maven\.xybrid\.dev\/releases/);
    const back = run(byDefault(fresh()), previewed);
    assert.equal(back.settingsGradle, settingsGradle);
    assert.equal(back.buildGradle, BUILD_GRADLE);
    assert.equal(back.properties.some((p) => p.key === 'xybridKotlinPreview'), false);
  }
});

test('includeStable adds API 29 and a filtered stable repository to project builds', () => {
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
  assertGradleScriptIntact(state.buildGradle);
});

test('a repository already in allprojects is not duplicated; one elsewhere does not count', () => {
  const settingsGradle = 'rootProject.name = "example"\n';
  const releases = 'maven { url = uri("https://maven.xybrid.dev/releases") }';
  const inAllprojects = BUILD_GRADLE.replace('    google()\n', `    google()\n    ${releases}\n`);
  assert.notEqual(inAllprojects, BUILD_GRADLE);
  const existing = run(plugin(fresh()), { settingsGradle, buildGradle: inAllprojects });
  assert.equal(existing.buildGradle, inAllprojects);

  // Only buildscript (or a comment) names the URL: project dependencies still
  // need the repository in allprojects.
  for (const buildGradle of [
    BUILD_GRADLE.replace('repositories { google(); mavenCentral() }', `repositories { google(); ${releases} }`),
    BUILD_GRADLE.replace('    google()\n', `    google()\n    // ${releases}\n`),
  ]) {
    assert.notEqual(buildGradle, BUILD_GRADLE);
    const state = run(plugin(fresh()), { settingsGradle, buildGradle });
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    assert.match(allprojects, /\/\/ @xybrid\/react-native repositories begin\n\s*maven \{\n\s*url = uri\("https:\/\/maven\.xybrid\.dev\/releases"\)/);
    assertGradleScriptIntact(state.buildGradle);
  }
});

test('one-line repository blocks stay valid Gradle across prebuilds', () => {
  const buildGradle = 'allprojects { repositories { google(); mavenCentral() } }\n';
  let state = run(plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.5' }), {
    settingsGradle: 'rootProject.name = "x"\n',
    buildGradle,
  });
  assertGradleScriptIntact(state.buildGradle);
  assert.match(state.buildGradle, /repositories end\n {4}google\(\); mavenCentral\(\) \} \}/);
  for (let i = 0; i < 2; i += 1) {
    const again = run(plugin(fresh(), { preview: '0.25.0-dev.abcdef123456.5' }), {
      settingsGradle: 'rootProject.name = "x"\n',
      buildGradle: state.buildGradle,
    });
    assert.equal(again.buildGradle, state.buildGradle);
    state = again;
  }
  // Dropping the plugin's repositories restores the original script.
  const off = run(plugin(fresh(), { repositories: false }), {
    settingsGradle: 'rootProject.name = "x"\n',
    buildGradle: state.buildGradle,
  });
  assert.equal(off.buildGradle, `allprojects { repositories {\n    google(); mavenCentral() } }\n`);
  assertGradleScriptIntact(off.buildGradle);
});

test('removing the preview option returns an existing project to stable', () => {
  const preview = '0.25.0-dev.abcdef123456.11';
  const settingsGradle = 'rootProject.name = "x"\n';
  const previewed = run(plugin(fresh(), { preview }), { settingsGradle });
  assert.equal(previewed.properties.find((p) => p.key === 'xybridKotlinPreview').value, preview);
  for (const options of [undefined, { preview: null }]) {
    const stable = run(plugin(fresh(), options), {
      settingsGradle,
      properties: previewed.properties,
      buildGradle: previewed.buildGradle,
    });
    assert.equal(stable.properties.some((p) => p.key === 'xybridKotlinPreview'), false);
    assert.equal(stable.properties.some((p) => p.type === 'comment' && /@xybrid\/react-native/.test(p.value)), false);
    assert.doesNotMatch(stable.buildGradle, /maven\.xybrid\.dev\/previews/);
    assert.match(stable.buildGradle, /maven\.xybrid\.dev\/releases/);
  }
  // A preview the host set itself is not the plugin's to remove.
  const hostSet = [{ type: 'property', key: 'xybridKotlinPreview', value: preview }];
  const kept = run(plugin(fresh()), { settingsGradle, properties: hostSet });
  assert.deepEqual(kept.properties.filter((p) => p.key === 'xybridKotlinPreview' || p.type === 'comment'), hostSet);
  // Selecting a preview over a host value takes the line over, and dropping
  // the option gives the host's value back.
  const other = '0.25.0-dev.abcdef123456.12';
  let taken = run(plugin(fresh(), { preview: other }), { settingsGradle, properties: hostSet });
  assert.equal(taken.properties.filter((p) => p.key === 'xybridKotlinPreview').length, 1);
  assert.equal(taken.properties.find((p) => p.key === 'xybridKotlinPreview').value, other);
  // Switching previews keeps the recorded host value.
  const third = '0.25.0-dev.abcdef123456.13';
  taken = run(plugin(fresh(), { preview: third }), { settingsGradle, properties: taken.properties });
  assert.equal(taken.properties.find((p) => p.key === 'xybridKotlinPreview').value, third);
  const released = run(plugin(fresh()), { settingsGradle, properties: taken.properties });
  assert.deepEqual(released.properties.filter((p) => p.key === 'xybridKotlinPreview' || p.type === 'comment'), hostSet);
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
  assert.match(
    state.settingsGradle,
    /dependencyResolutionManagement \{\n {2}\/\/ @xybrid\/react-native repositories begin\n {2}repositories \{[\s\S]*repositories end\n {2}repositoriesMode\.set\(RepositoriesMode\.PREFER_SETTINGS\)/,
  );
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

test('settings taking ownership removes the block an earlier prebuild put in build.gradle', () => {
  const projectFirst = run(plugin(fresh()), { settingsGradle: 'rootProject.name = "example"\n' });
  assert.match(projectFirst.buildGradle, /maven\.xybrid\.dev\/releases/);
  const moved = run(plugin(fresh()), { settingsGradle: SETTINGS_GRADLE, buildGradle: projectFirst.buildGradle });
  assert.match(moved.settingsGradle, /maven\.xybrid\.dev\/releases/);
  assert.equal(moved.buildGradle, BUILD_GRADLE);
  // And back: settings loses dependencyResolutionManagement.
  const back = run(plugin(fresh()), { settingsGradle: 'rootProject.name = "example"\n', buildGradle: moved.buildGradle });
  assert.match(back.buildGradle, /maven\.xybrid\.dev\/releases/);
});

test('a project mod that runs before the settings mod reads settings.gradle from disk', () => {
  withProjectRoot((root) => {
    writeFileSync(join(root, 'settings.gradle'), SETTINGS_GRADLE);
    // Another plugin registered a build.gradle mod first, so Expo runs the
    // project file before the settings file.
    const config = plugin({ mods: { project: [(cfg) => cfg] } });
    assert.deepEqual(Object.keys(config.mods), ['project', 'gradle', 'settings', 'finalized']);
    const state = run(config, { projectRoot: root });
    assert.match(state.settingsGradle, /dependencyResolutionManagement[\s\S]*maven\.xybrid\.dev\/releases/);
    assert.equal(state.buildGradle, BUILD_GRADLE);
  });
});

test('PREFER_PROJECT puts the repository in settings and in allprojects', () => {
  for (const mode of ['', '  repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n']) {
    const settingsGradle = `dependencyResolutionManagement {\n${mode}  repositories {\n    google()\n  }\n}\n`;
    assert.equal(plugin.settingsRepositoryMode(settingsGradle), 'project');
    // Projects that declare repositories ignore the settings ones.
    const both = run(plugin(fresh()), { settingsGradle });
    assert.match(both.settingsGradle, /maven\.xybrid\.dev\/releases/);
    const allprojects = both.buildGradle.slice(both.buildGradle.indexOf('allprojects'));
    assert.match(allprojects, /maven\.xybrid\.dev\/releases/);
    // React Native's Gradle plugin gives every project repositories even
    // without an allprojects block, so the plugin adds one.
    const created = run(plugin(fresh()), { settingsGradle, buildGradle: 'buildscript {\n}\n' });
    assert.match(created.settingsGradle, /maven\.xybrid\.dev\/releases/);
    assert.match(created.buildGradle, /allprojects \{\n {4}repositories \{\n[\s\S]*maven\.xybrid\.dev\/releases/);
    assertGradleScriptIntact(created.buildGradle);
  }
  assert.equal(plugin.settingsRepositoryMode(SETTINGS_GRADLE), 'settings');
  for (const declaration of [
    'repositoriesMode = RepositoriesMode.PREFER_SETTINGS',
    'repositoriesMode.set(\n    RepositoriesMode.FAIL_ON_PROJECT_REPOS\n  )',
    'repositoriesMode\n    .set(RepositoriesMode . PREFER_SETTINGS)',
    // Kotlin scripts can import the constant.
    'repositoriesMode.set(FAIL_ON_PROJECT_REPOS)',
    // Gradle applies the last assignment.
    'repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n  repositoriesMode.set(FAIL_ON_PROJECT_REPOS)',
  ]) {
    assert.equal(
      plugin.settingsRepositoryMode(`dependencyResolutionManagement {\n  ${declaration}\n  repositories { google() }\n}\n`),
      'settings',
      declaration,
    );
  }
  // A multiline strict declaration keeps the repository out of build.gradle.
  const strict = run(plugin(fresh()), {
    settingsGradle: 'dependencyResolutionManagement {\n  repositoriesMode.set(\n    RepositoriesMode.FAIL_ON_PROJECT_REPOS\n  )\n  repositories {\n    google()\n  }\n}\n',
  });
  assert.match(strict.settingsGradle, /maven\.xybrid\.dev\/releases/);
  assert.equal(strict.buildGradle, BUILD_GRADLE);
  assert.equal(
    plugin.settingsRepositoryMode('dependencyResolutionManagement {\n  // repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n'),
    'project',
  );
  assert.equal(
    plugin.settingsRepositoryMode(
      'dependencyResolutionManagement {\n  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n  repositoriesMode = RepositoriesMode.PREFER_PROJECT\n}\n',
    ),
    'project',
  );
  assert.equal(plugin.settingsRepositoryMode('// dependencyResolutionManagement {}\nrootProject.name = "x"\n'), 'none');
});

test('the finalized mod restores the repository when a later settings mod drops dependencyResolutionManagement', () => {
  withProjectRoot((root) => {
    writeFileSync(join(root, 'settings.gradle'), SETTINGS_GRADLE);
    const dropManagement = (cfg) => {
      const text = cfg.modResults.contents;
      cfg.modResults.contents = text.slice(0, text.indexOf('dependencyResolutionManagement')) + text.slice(text.indexOf('rootProject.name'));
      return cfg;
    };
    // Registered before the plugin, so Expo runs it after the plugin's
    // settings mod; the project file still runs first.
    const config = plugin({ mods: { project: [(cfg) => cfg], settings: [dropManagement] } });
    const state = run(config, { projectRoot: root });
    assert.doesNotMatch(state.settingsGradle, /dependencyResolutionManagement/);
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    assert.match(allprojects, /maven\.xybrid\.dev\/releases/);
    assertGradleScriptIntact(state.buildGradle);
  });
  withProjectRoot((root) => {
    // A later settings mod switching to FAIL_ON_PROJECT_REPOS moves the
    // repository out of build.gradle and into settings.
    const addManagement = (cfg) => {
      cfg.modResults.contents = `dependencyResolutionManagement {\n  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n  repositories {\n    google()\n  }\n}\n${cfg.modResults.contents}`;
      return cfg;
    };
    const config = plugin({ mods: { settings: [addManagement] } });
    const state = run(config, { projectRoot: root, settingsGradle: 'rootProject.name = "x"\n' });
    assert.match(state.settingsGradle, /FAIL_ON_PROJECT_REPOS[\s\S]*maven\.xybrid\.dev\/releases/);
    assert.equal(state.buildGradle, BUILD_GRADLE);
  });
});

test('the example dev plugin keeps mavenLocal() ahead of the managed repositories', () => {
  const dev = loadDevPlugin();
  let state = { buildGradle: BUILD_GRADLE, properties: [] };
  for (let i = 0; i < 3; i += 1) {
    state = run(dev(fresh(), { preview: '0.25.0-dev.abcdef123456.8' }), {
      settingsGradle: 'rootProject.name = "example"\n',
      buildGradle: state.buildGradle,
      properties: state.properties,
    });
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    const local = allprojects.indexOf('mavenLocal()');
    assert.notEqual(local, -1);
    assert.ok(local < allprojects.indexOf('maven.xybrid.dev/releases'), 'mavenLocal() first');
    assert.ok(local < allprojects.indexOf('maven.xybrid.dev/previews'), 'mavenLocal() first');
    assert.equal((state.buildGradle.match(/mavenLocal\(\)/g) || []).length, 1);
    assertGradleScriptIntact(state.buildGradle);
  }
});

test('the example puts mavenLocal() first with no options, when the shared plugin adds no repository', async () => {
  const dev = withFakeModules(() => {
    delete require.cache[require.resolve('../example/plugins/withXybridDevAndroid')];
    return require('../example/plugins/withXybridDevAndroid');
  });
  const prebuild = (buildGradle) =>
    withProjectRoot((projectRoot) =>
      run(dev(fresh()), { projectRoot, settingsGradle: "rootProject.name = 'example'\n", buildGradle }),
    );
  const first = prebuild(BUILD_GRADLE);
  await first.finalized;
  assert.match(
    first.buildGradle,
    /allprojects \{\n {2}repositories \{\n {4}mavenLocal\(\)[^\n]*\n {4}google\(\)\n {4}mavenCentral\(\)\n {2}\}/,
  );
  const second = prebuild(first.buildGradle);
  await second.finalized;
  assert.equal(second.buildGradle, first.buildGradle);
  // With no block to put it in, the example adds one: after the blocks Gradle
  // wants first, and before React Native's root plugin, which has Maven Central
  // added to every project when it is applied.
  const block =
    'allprojects {\n    repositories {\n        mavenLocal() // @xybrid/react-native example: working-tree SDK first\n    }\n}\n';
  const apply = 'apply plugin: "com.facebook.react.rootproject"\n';
  for (const [host, expected] of [
    [`buildscript {\n  repositories { google() }\n}\n\n${apply}`, `buildscript {\n  repositories { google() }\n}\n${block}\n${apply}`],
    [`plugins { id 'base' }\nallprojects { }\n${apply}`, `plugins { id 'base' }\n${block}allprojects { }\n${apply}`],
    [`def text = "buildscript { }"\n${apply}`, `${block}def text = "buildscript { }"\n${apply}`],
    ['buildscript { }', `buildscript { }\n${block}`],
    [`buildscript {\r\n}\r\n${apply}`, `buildscript {\r\n}\r\n${block.replaceAll('\n', '\r\n')}${apply}`],
    ['', block],
  ]) {
    const added = prebuild(host);
    await added.finalized;
    assert.equal(added.buildGradle, expected);
    const again = prebuild(added.buildGradle);
    await again.finalized;
    assert.equal(again.buildGradle, expected);
  }
});

test('the example adds its block after a Kotlin script\'s imports', async () => {
  const block =
    'allprojects {\n    repositories {\n        mavenLocal() // @xybrid/react-native example: working-tree SDK first\n    }\n}\n';
  const apply = 'apply(plugin = "com.facebook.react.rootproject")\n';
  const header =
    '// host note\n@file:Suppress(\n    "UNUSED",\n)\n\nimport java.util.Properties\nimport org.gradle.api.tasks.*\n';
  for (const [host, expected] of [
    [`${header}\n${apply}`, `${header}${block}\n${apply}`],
    [`import java.util.Properties;\n${apply}`, `import java.util.Properties;\n${block}${apply}`],
    ['import java.util.Properties', `import java.util.Properties\n${block}`],
    [`${header}plugins { base }\n${apply}`, `${header}plugins { base }\n${block}${apply}`],
    [`val text = "import a.b"\n${apply}`, `${block}val text = "import a.b"\n${apply}`],
    [apply, `${block}${apply}`],
  ]) {
    const finalized = [];
    withProjectRoot((root) => {
      const script = join(root, 'build.gradle.kts');
      writeFileSync(script, host);
      // The second prebuild leaves the script as it is.
      for (let i = 0; i < 2; i += 1) {
        const config = loadDevPlugin()(fresh(), { includeStable: false });
        for (const mod of [...config.mods.finalized].reverse()) {
          finalized.push(mod({ modRequest: { platformProjectRoot: root } }));
        }
        assert.equal(readFileSync(script, 'utf8'), expected);
      }
    });
    await Promise.all(finalized);
  }
});

test('the example dev plugin keeps same-line Gradle code out of its comment', () => {
  const dev = loadDevPlugin();
  let buildGradle = 'allprojects { repositories { google() } }\n';
  const outputs = [];
  for (let i = 0; i < 3; i += 1) {
    buildGradle = run(dev(fresh(), { repositories: false }), {
      settingsGradle: 'rootProject.name = "example"\n',
      buildGradle,
    }).buildGradle;
    outputs.push(buildGradle);
    assertGradleScriptIntact(buildGradle);
    assert.match(buildGradle, /mavenLocal\(\) \/\/ @xybrid\/react-native example: working-tree SDK first\n {4}google\(\) \} \}/);
  }
  assert.equal(outputs[1], outputs[0]);
  assert.equal(outputs[2], outputs[0]);
});

test('the example keeps mavenLocal() first when finalized reconciliation adds repositories', () => {
  withProjectRoot((root) => {
    writeFileSync(join(root, 'settings.gradle'), SETTINGS_GRADLE);
    const dropManagement = (cfg) => {
      const text = cfg.modResults.contents;
      cfg.modResults.contents = text.slice(0, text.indexOf('dependencyResolutionManagement')) + text.slice(text.indexOf('rootProject.name'));
      return cfg;
    };
    const dev = loadDevPlugin();
    const config = dev({ mods: { project: [(cfg) => cfg], settings: [dropManagement] } });
    const state = run(config, { projectRoot: root });
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    const local = allprojects.indexOf('mavenLocal()');
    assert.notEqual(local, -1);
    assert.ok(local < allprojects.indexOf('maven.xybrid.dev/releases'), 'mavenLocal() first');
    assert.equal((state.buildGradle.match(/mavenLocal\(\)/g) || []).length, 1);
    assertGradleScriptIntact(state.buildGradle);
  });
});

test('the example keeps its mavenLocal() line when a later mod puts a comment before repositories', async () => {
  withProjectRoot((root) => {
    const commentBeforeRepositories = (cfg) => {
      cfg.modResults.contents = cfg.modResults.contents.replace(
        /allprojects \{\n/,
        'allprojects {\n  // host note\n  ext.answer = 42\n',
      );
      return cfg;
    };
    const dev = loadDevPlugin();
    // Registered first, so Expo runs it after the example's own project mod.
    const config = dev({ mods: { project: [commentBeforeRepositories] } });
    const state = run(config, { projectRoot: root, settingsGradle: 'rootProject.name = "example"\n' });
    assert.match(state.buildGradle, /\/\/ host note\n {2}ext\.answer = 42\n {2}repositories \{\n {4}mavenLocal\(\)/);
    assert.equal((state.buildGradle.match(/mavenLocal\(\)/g) || []).length, 1);
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    assert.ok(allprojects.indexOf('mavenLocal()') < allprojects.indexOf('maven.xybrid.dev/releases'));
    assertGradleScriptIntact(state.buildGradle);
  });
  // No allprojects repositories block at all once every mod has run (with
  // repositories: false the shared plugin removes the one it added, the
  // example's line with it): the example's finalized pass adds one rather
  // than let the app build against a released SDK.
  const line = '  mavenLocal() // @xybrid/react-native example: working-tree SDK first\n';
  const missing = [];
  const block = `allprojects {\n    repositories {\n      ${line}    }\n}\n`;
  withProjectRoot((root) => {
    const state = run(loadDevPlugin()(fresh(), { repositories: false }), {
      projectRoot: root,
      settingsGradle: 'rootProject.name = "example"\n',
      buildGradle: `buildscript {\n${line}}\n`,
    });
    missing.push(state.finalized);
    assert.equal(state.buildGradle, `buildscript {\n}\n${block}`);
  });
  withProjectRoot((root) => {
    const created = run(loadDevPlugin()(fresh()), {
      projectRoot: root,
      settingsGradle: 'rootProject.name = "example"\n',
      buildGradle: '',
    });
    missing.push(created.finalized);
    assert.match(created.buildGradle, /repositories \{\n {8}mavenLocal\(\)/);
    const state = run(loadDevPlugin()(fresh(), { repositories: false }), {
      projectRoot: root,
      settingsGradle: 'rootProject.name = "example"\n',
      buildGradle: created.buildGradle,
    });
    missing.push(state.finalized);
    assert.equal(state.buildGradle, block);
  });
  await Promise.all(missing);
  // The project mod alone (no finalized pass yet) leaves the file as it is:
  // the shared plugin's finalized pass may still add the block.
  const dev = loadDevPlugin();
  const state = run(dev(fresh(), { repositories: false }), {
    settingsGradle: 'rootProject.name = "example"\n',
    buildGradle: `buildscript {\n${line}}\n`,
  });
  assert.equal(state.buildGradle, `buildscript {\n${line}}\n`);
});

test('mode constants and block names inside strings are not code', () => {
  const settings = (body) => `dependencyResolutionManagement {\n${body}\n  repositories { google() }\n}\n`;
  assert.equal(
    plugin.settingsRepositoryMode(
      settings('  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n  println("repositoriesMode = RepositoriesMode.PREFER_PROJECT")'),
    ),
    'settings',
  );
  assert.equal(
    plugin.settingsRepositoryMode('rootProject.name = "dependencyResolutionManagement { }"\n'),
    'none',
  );
  // A quoted `repositories {` before the real block is skipped.
  const buildGradle =
    'allprojects {\n    ext.repositoryExample = "repositories { mavenCentral() }"\n    repositories { google(); mavenCentral() }\n}\n';
  const state = run(plugin(fresh()), { settingsGradle: 'rootProject.name = "x"\n', buildGradle });
  assert.match(state.buildGradle, /ext\.repositoryExample = "repositories \{ mavenCentral\(\) \}"\n/);
  assert.match(state.buildGradle, /repositories \{\n {8}\/\/ @xybrid\/react-native repositories begin/);
  assertGradleScriptIntact(state.buildGradle);
  assert.equal(plugin.allprojectsRepositoriesOpen(buildGradle), buildGradle.lastIndexOf('repositories {') + 'repositories '.length);
  // The example's helper leaves the string alone too.
  const dev = loadDevPlugin();
  const local = run(dev(fresh(), { repositories: false }), { settingsGradle: 'rootProject.name = "x"\n', buildGradle });
  assert.match(local.buildGradle, /ext\.repositoryExample = "repositories \{ mavenCentral\(\) \}"\n/);
  assert.match(local.buildGradle, /repositories \{\n {8}mavenLocal\(\)/);
});

test('conditional repository modes that disagree need the repositoriesMode option', () => {
  const conditional =
    'dependencyResolutionManagement {\n  if (useSettingsOnly) {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n  } else {\n    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n  }\n  repositories { google() }\n}\n';
  assert.throws(() => plugin.settingsRepositoryMode(conditional), /set the plugin option\s+repositoriesMode/i);
  assert.throws(() => run(plugin(fresh()), { settingsGradle: conditional }), /repositoriesMode/);
  assert.equal(plugin.settingsRepositoryMode(conditional, 'FAIL_ON_PROJECT_REPOS'), 'settings');
  const strict = run(plugin(fresh(), { repositoriesMode: 'FAIL_ON_PROJECT_REPOS' }), { settingsGradle: conditional });
  assert.match(strict.settingsGradle, /maven\.xybrid\.dev\/releases/);
  assert.equal(strict.buildGradle, BUILD_GRADLE);
  const project = run(plugin(fresh(), { repositoriesMode: 'PREFER_PROJECT' }), { settingsGradle: conditional });
  assert.match(project.buildGradle.slice(project.buildGradle.indexOf('allprojects')), /maven\.xybrid\.dev\/releases/);
  // Conditional branches that agree, and straight-line reassignments, need no option.
  assert.equal(
    plugin.settingsRepositoryMode(conditional.replace('PREFER_PROJECT', 'PREFER_SETTINGS')),
    'settings',
  );
  assert.equal(
    plugin.settingsRepositoryMode(
      'dependencyResolutionManagement {\n  repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n',
    ),
    'settings',
  );
  assert.throws(() => plugin(fresh(), { repositoriesMode: 'STRICT' }), /repositoriesMode must be one of/);
});

test('every Groovy and Kotlin string form, and Kotlin nested comments, are skipped', () => {
  const strict = (before) =>
    `${before}\ndependencyResolutionManagement {\n  repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n  repositories {\n    google()\n  }\n}\n`;
  for (const [before, language] of [
    ['def hint = """A literal " character"""', 'groovy'],
    ["def hint = '''It's a ' quote'''", 'groovy'],
    ['def nested = "${ "\\"}" }"', 'groovy'],
    ['def half = total / 2 / (count) // not a slashy string', 'groovy'],
    ['/* see src/*.kt */', 'groovy'],
    ['val path = """C:\\"""', 'kt'],
    ['val quote = \'"\'', 'kt'],
    ['val money = "${\'$\'}{price}"', 'kt'],
    ['/* outer /* inner */ still a comment " */', 'kt'],
  ]) {
    const settings = strict(before);
    assert.equal(plugin.settingsRepositoryMode(settings, null, language), 'settings', before);
    const { text } = plugin.injectSettingsRepositories(settings, plugin.normalizeOptions({}), language);
    assert.ok(text.startsWith(`${before}\n`), before);
    assert.match(text, /repositories \{\n {4}\/\/ @xybrid\/react-native repositories begin/, before);
    assertGradleScriptIntact(text.slice(before.length));
  }
  // Slashy strings are read, but a script that has one needs the option: the
  // plugin then adds a block of its own at the end of the script.
  for (const before of ['def quote = /"/', 'def pattern = $/ " ${"}"} /$']) {
    const settings = strict(before);
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/, before);
    const options = plugin.normalizeOptions({ repositoriesMode: 'PREFER_SETTINGS' });
    const { text } = plugin.injectSettingsRepositories(settings, options);
    assert.ok(text.startsWith(settings.trimEnd()), before);
    assert.match(text, /\n\/\/ @xybrid\/react-native repositories begin\ndependencyResolutionManagement \{\n {4}repositories \{\n {8}maven \{/);
    assert.equal(plugin.injectSettingsRepositories(text, options).text, text);
  }
  // A Kotlin nested comment hides the whole block; the same text in Groovy
  // ends the comment at the first `*/`.
  const commented = '/* a /* b */ dependencyResolutionManagement { repositories { } } */\n';
  assert.equal(plugin.settingsRepositoryMode(commented, null, 'kt'), 'none');
  // A block name inside a triple-quoted string is not the real block.
  for (const [declaration, language] of [
    ['val example = """println("repositories { mavenCentral() }")"""', 'kt'],
    ['def example = """println("repositories { mavenCentral() }")"""', 'groovy'],
  ]) {
    const buildGradle = `allprojects {\n    ${declaration}\n    repositories {\n        google()\n    }\n}\n`;
    const text = plugin.injectProjectRepositories(buildGradle, plugin.normalizeOptions({}), language);
    assert.ok(text.includes(`    ${declaration}\n    repositories {\n        // @xybrid/react-native repositories begin`), language);
  }
});

test("Expo's generated build.gradle keeps its string braces and gets the repository once", () => {
  const buildGradle = `buildscript {
    repositories {
        google()
        mavenCentral()
    }
}
allprojects {
    repositories {
        maven {
            // Android JSC is installed from npm
            url(new File(['node', '--print', "require.resolve('jsc-android/package.json', { paths: [require.resolve('react-native/package.json')] })"].execute(null, rootDir).text.trim(), '../dist'))
        }
        google()
        mavenCentral()
        maven { url 'https://www.jitpack.io' }
    }
}
apply plugin: "expo-root-project"
`;
  let state = run(plugin(fresh()), { settingsGradle: 'rootProject.name = "x"\n', buildGradle });
  for (let i = 0; i < 2; i += 1) {
    state = run(plugin(fresh()), { settingsGradle: 'rootProject.name = "x"\n', buildGradle: state.buildGradle });
  }
  assert.match(state.buildGradle, /allprojects \{\n {4}repositories \{\n {8}\/\/ @xybrid\/react-native repositories begin/);
  assert.equal((state.buildGradle.match(/maven\.xybrid\.dev\/releases/g) || []).length, 1);
  assert.ok(state.buildGradle.includes("{ paths: [require.resolve('react-native/package.json')] }"));
  // A repository already declared with a trailing slash or single quotes counts.
  for (const declared of ["maven { url 'https://maven.xybrid.dev/releases/' }", 'maven { url = uri("https://maven.xybrid.dev/releases") }']) {
    const existing = buildGradle.replace("maven { url 'https://www.jitpack.io' }", declared);
    assert.equal(run(plugin(fresh()), { settingsGradle: 'rootProject.name = "x"\n', buildGradle: existing }).buildGradle, existing);
  }
});

test('a later plain assignment settles the mode; a branch that can leave another mode needs the option', () => {
  const settings = (body) => `dependencyResolutionManagement {\n${body}\n  repositories { google() }\n}\n`;
  const set = (mode) => `repositoriesMode.set(RepositoriesMode.${mode})`;
  const settled = {
    // An earlier conditional assignment is replaced by the plain one after it.
    'if (flag) {\n    PROJECT\n  }\n  SETTINGS': 'settings',
    'if (flag) { STRICT } else { PROJECT }\n  SETTINGS': 'settings',
    // Branches of an if / else if / else chain that agree.
    'if (a) { STRICT } else if (b) { SETTINGS } else { STRICT }': 'settings',
    'if (a) {\n    STRICT\n  }\n  else {\n    SETTINGS\n  }': 'settings',
    'if (a) STRICT\n  else SETTINGS': 'settings',
    // An if without an else that cannot change the scope.
    'SETTINGS\n  if (a) { STRICT }': 'settings',
    // Reads and unrelated ifs do not count.
    'if (a) { println(repositoriesMode.get()) }\n  SETTINGS': 'settings',
    'do { attempts++ } while (attempts < 3)\n  SETTINGS': 'settings',
    // A thrown path fails the build; a return leaves only this block.
    'if (a) {\n    PROJECT\n    throw new GradleException("unsupported")\n  }\n  SETTINGS': 'settings',
    'SETTINGS\n  if (a) return\n  STRICT': 'settings',
  };
  const ambiguous = [
    // No else: Gradle's default PREFER_PROJECT stays when the condition is false.
    'if (useSettingsOnly) { SETTINGS }',
    'if (a) { SETTINGS } else if (b) { STRICT }',
    'SETTINGS\n  if (a) { PROJECT }',
    'if (a) { STRICT } else { PROJECT }',
    // Closures, loops and `when` may run any number of times.
    'gradle.settingsEvaluated { SETTINGS }',
    'flags.each { SETTINGS }',
    'while (retry) SETTINGS',
    'for (mode in modes)\n    SETTINGS',
    // An assignment inside an expression may not run.
    'useStrict && STRICT',
    'useStrict &&\n    STRICT',
    // A return in the block keeps the mode set before it.
    'PROJECT\n  if (a) return\n  SETTINGS',
  ];
  const modes = { STRICT: 'FAIL_ON_PROJECT_REPOS', SETTINGS: 'PREFER_SETTINGS', PROJECT: 'PREFER_PROJECT' };
  const expand = (body) => body.replace(/\b(STRICT|SETTINGS|PROJECT)\b/g, (name) => set(modes[name]));
  for (const [body, scope] of Object.entries(settled)) {
    assert.equal(plugin.settingsRepositoryMode(settings(`  ${expand(body)}`)), scope, body);
  }
  for (const body of ambiguous) {
    assert.throws(() => plugin.settingsRepositoryMode(settings(`  ${expand(body)}`)), /set the plugin option\s+repositoriesMode/i, body);
    assert.equal(plugin.settingsRepositoryMode(settings(`  ${expand(body)}`), 'PREFER_SETTINGS'), 'settings', body);
  }
  assert.throws(
    () => plugin.settingsRepositoryMode(settings(`  when (x) {\n    "a" -> ${set('PREFER_SETTINGS')}\n    else -> ${set('PREFER_PROJECT')}\n  }`), null, 'kt'),
    /settings\.gradle\.kts sets repositoriesMode/,
  );
  // dependencyResolutionManagement reached as a property, outside any block.
  assert.equal(plugin.settingsRepositoryMode(`dependencyResolutionManagement.${set('PREFER_SETTINGS')}\n`), 'settings');
  // A top-level return ends the script, so the mode set before it can be final.
  assert.throws(
    () =>
      plugin.settingsRepositoryMode(
        `if (legacy) {\n  dependencyResolutionManagement.${set('PREFER_SETTINGS')}\n  return\n}\ndependencyResolutionManagement.${set('PREFER_PROJECT')}\n`,
      ),
    /set the plugin option\s+repositoriesMode/i,
  );
});

test('a mode name passed to valueOf is read; a mode from a variable or expression needs the option', () => {
  const settings = (value) => `dependencyResolutionManagement {\n  repositoriesMode.set(${value})\n}\n`;
  for (const [value, language] of [
    ['RepositoriesMode.valueOf("FAIL_ON_PROJECT_REPOS")', 'groovy'],
    ["RepositoriesMode.valueOf('PREFER_SETTINGS')", 'groovy'],
    ['RepositoriesMode.valueOf("FAIL_ON_PROJECT_REPOS")', 'kt'],
    ['enumValueOf<RepositoriesMode>("PREFER_SETTINGS")', 'kt'],
    ['org.gradle.api.initialization.resolve.RepositoriesMode.PREFER_SETTINGS', 'kt'],
  ]) {
    assert.equal(plugin.settingsRepositoryMode(settings(value), null, language), 'settings', value);
  }
  assert.equal(plugin.settingsRepositoryMode('dependencyResolutionManagement {\n  repositoriesMode = RepositoriesMode.PREFER_SETTINGS\n}\n', null, 'kt'), 'settings');
  assert.equal(plugin.settingsRepositoryMode('dependencyResolutionManagement {\n  repositoriesMode.set RepositoriesMode.PREFER_SETTINGS\n}\n'), 'settings');
  for (const value of [
    'chosenMode',
    'RepositoriesMode.valueOf(modeName)',
    'RepositoriesMode.valueOf("${prefix}_SETTINGS")',
    'strict ? RepositoriesMode.FAIL_ON_PROJECT_REPOS : RepositoriesMode.PREFER_PROJECT',
    'Other.PREFER_SETTINGS',
  ]) {
    assert.throws(() => plugin.settingsRepositoryMode(settings(value)), /set the plugin option\s+repositoriesMode/i, value);
  }
  assert.throws(
    () => plugin.settingsRepositoryMode('dependencyResolutionManagement {\n  repositoriesMode.convention(RepositoriesMode.PREFER_SETTINGS)\n}\n'),
    /repositoriesMode/,
  );
});

test('the finalized mod honors the repositoriesMode option for conditional settings', () => {
  const conditional =
    'dependencyResolutionManagement {\n  if (useSettingsOnly) {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n  } else {\n    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n  }\n  repositories { google() }\n}\n';
  withProjectRoot((root) => {
    const state = run(plugin(fresh(), { repositoriesMode: 'FAIL_ON_PROJECT_REPOS' }), { settingsGradle: conditional, projectRoot: root });
    assert.match(state.settingsGradle, /maven\.xybrid\.dev\/releases/);
    assert.equal(state.buildGradle, BUILD_GRADLE);
  });
  withProjectRoot((root) => {
    // A later settings mod drops the plugin's block: the finalized mod puts
    // it back, still following the option.
    const dropManaged = (cfg) => {
      cfg.modResults.contents = cfg.modResults.contents.replace(/\n[ \t]*\/\/ @xybrid\/react-native repositories begin[\s\S]*?repositories end/, '');
      return cfg;
    };
    const config = plugin({ mods: { settings: [dropManaged] } }, { repositoriesMode: 'PREFER_SETTINGS' });
    const state = run(config, { settingsGradle: conditional, projectRoot: root });
    assert.match(state.settingsGradle, /maven\.xybrid\.dev\/releases/);
    assert.equal(state.buildGradle, BUILD_GRADLE);
  });
  withProjectRoot((root) => {
    assert.throws(() => run(plugin(fresh()), { settingsGradle: conditional, projectRoot: root }), /repositoriesMode/);
  });
});

test('Kotlin settings scripts are lexed as Kotlin on disk', () => {
  withProjectRoot((root) => {
    // In Groovy the backslash would escape the closing quotes and leave the
    // rest of the script inside an unterminated string.
    const settings =
      'val windowsPath = """C:\\"""\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    repositories {\n        google()\n    }\n}\n';
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/);
    writeFileSync(join(root, 'settings.gradle.kts'), settings);
    writeFileSync(join(root, 'build.gradle'), BUILD_GRADLE);
    plugin.reconcileWrittenScripts(root, plugin.normalizeOptions({}));
    assert.match(readFileSync(join(root, 'settings.gradle.kts'), 'utf8'), /repositories \{\n {8}\/\/ @xybrid\/react-native repositories begin/);
    assert.equal(readFileSync(join(root, 'build.gradle'), 'utf8'), BUILD_GRADLE);
    // A project mod that runs before the settings mod reads the .kts file
    // from disk with the same lexer.
    const config = plugin({ mods: { project: [(cfg) => cfg] } });
    delete config.mods.finalized;
    const state = run(config, { projectRoot: root, settingsGradle: settings, language: 'kt' });
    assert.equal(state.buildGradle, BUILD_GRADLE);
  });
});

test('a mode set through the dependencyResolutionManagement property gets a settings block', () => {
  const settings = 'dependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\nrootProject.name = "x"\n';
  const state = run(plugin(fresh()), { settingsGradle: settings });
  assert.match(state.settingsGradle, /\n\/\/ @xybrid\/react-native repositories begin\ndependencyResolutionManagement \{\n {4}repositories \{\n {8}maven \{/);
  assert.equal(state.buildGradle, BUILD_GRADLE);
  assertGradleScriptIntact(state.settingsGradle);
  const again = run(plugin(fresh()), { settingsGradle: state.settingsGradle });
  assert.equal(again.settingsGradle, state.settingsGradle);
});

test('Groovy division, slashy strings and line continuations are lexed like Groovy', () => {
  const strict = 'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n';
  const cases = [
    // A division on a continued line, inside parentheses or after a
    // backslash, followed by a `/` in a comment.
    `def h = (a\n    / 2)\n${strict}// https://example.com/\n`,
    `def t = 10 \\\n    / 2\n${strict}// a/b\n`,
    // Unicode identifiers, currency symbols included, are words, so the `/`
    // after one divides.
    `def café = 9\ndef t = café / 3\n${strict}// a/b\n`,
    `def cost€ = 9\ndef t = cost€ / 3\n${strict}// a/b\n`,
    // A backslash line continuation inside a string with CRLF line ends.
    `if (x) {\r\n    throw new GradleException("see \\\r\nhttps://example.com")\r\n}\r\n${strict.replace(/\n/g, '\r\n')}`,
  ];
  for (const settings of cases) {
    assert.equal(plugin.settingsRepositoryMode(settings), 'settings', JSON.stringify(settings));
  }
  // Where a `/` could open a slashy string, Groovy closes it at whatever `/`
  // comes next, Groovy 3 and 4 disagree on some forms, and a lone carriage
  // return is a line break: the plugin asks for the option instead.
  for (const settings of [
    `def t = 10\n    / 2\n${strict}`,
    `def r = 'x' ==~ $/^a$/$\n${strict}`,
    `def d = /C:\\tools\\/\n${strict}`,
    `println $/src/*.kt/$\n${strict}`,
    `def releasePattern = $/^\\d+$$/$\n${strict}def previewPattern = $/^\\d+-dev/$\n`,
    `def releasePattern = $/^\\d+$/$\n${strict}def previewPattern = $/^\\d+-dev$/$\n`,
    `def y = yield / 2\n${strict}// a/b\n`,
    `// settings\r${strict.replace(/\n/g, '\r')}`,
  ]) {
    assert.throws(() => plugin.settingsRepositoryMode(settings), /cannot read for certain/, JSON.stringify(settings));
  }
  const buildGradle = 'allprojects {\n    println $/Using repositories { google() }/$\n    repositories {\n        google()\n    }\n}\n';
  assert.equal(plugin.allprojectsRepositoriesOpen(buildGradle), buildGradle.lastIndexOf('repositories {') + 'repositories '.length);
});

test('Kotlin multi-dollar strings and backtick names are lexed like Kotlin', () => {
  const strict = 'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n';
  for (const settings of [
    `val hint = $$"""Gradle placeholders look like \${name"""\n${strict}`,
    `val hint = $$"one $ and $\${x} and $$\${"}"}"\n${strict}`,
    'dependencyResolutionManagement {\n    fun `return`() = Unit\n    `return`()\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n',
  ]) {
    assert.equal(plugin.settingsRepositoryMode(settings, null, 'kt'), 'settings', JSON.stringify(settings));
  }
});

test('a mode the plugin cannot follow, or a block that may not run, needs the option', () => {
  const set = 'repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)';
  const kotlin = [
    // An early return from the block can skip the assignment.
    `dependencyResolutionManagement {\n    val strict = providers.gradleProperty("strict").orNull ?: return@dependencyResolutionManagement\n    ${set}\n}\n`,
    `dependencyResolutionManagement {\n    when (providers.gradleProperty("s").orNull) { null -> return@dependencyResolutionManagement; else -> {} }\n    ${set}\n}\n`,
    `dependencyResolutionManagement {\n    providers.gradleProperty("s").orNull?.let { return@dependencyResolutionManagement }\n    ${set}\n}\n`,
    `dependencyResolutionManagement {\n    for (x in listOf(1)) { if (x == 1) return@dependencyResolutionManagement }\n    ${set}\n}\n`,
    // The property reached through a scope function, an alias, a getter or
    // an expression.
    `dependencyResolutionManagement {\n    repositoriesMode.apply { set(RepositoriesMode.FAIL_ON_PROJECT_REPOS) }\n}\n`,
    `dependencyResolutionManagement {\n    with(repositoriesMode) { set(RepositoriesMode.FAIL_ON_PROJECT_REPOS) }\n}\n`,
    `dependencyResolutionManagement {\n    val mode = repositoriesMode\n    mode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`,
    `settings.getDependencyResolutionManagement().getRepositoriesMode().set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n`,
    `dependencyResolutionManagement {\n    repositoriesMode!!.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`,
    `dependencyResolutionManagement {\n    (repositoriesMode).set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`,
    // A function that sets the mode when it is called.
    `fun strict() { dependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS) }\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n}\nstrict()\n`,
    // A block that runs only when an expression lets it.
    `providers.gradleProperty("lenient").orNull ?: dependencyResolutionManagement {\n    ${set}\n}\n`,
  ];
  for (const settings of kotlin) {
    assert.throws(() => plugin.settingsRepositoryMode(settings, null, 'kt'), /plugin option repositoriesMode/, JSON.stringify(settings));
  }
  const groovy = [
    // A closure that runs later.
    `gradle.settingsEvaluated { s -> s.dependencyResolutionManagement.${set} }\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n}\n`,
    `System.getenv('XYBRID_STRICT') && dependencyResolutionManagement {\n    ${set}\n}\n`,
    `if (System.getenv('L') == null) println('strict off'); else dependencyResolutionManagement { ${set} }\n`,
    `dependencyResolutionManagement {\n    getRepositoriesMode().set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`,
    `dependencyResolutionManagement {\n    repositoriesMode.with { set(RepositoriesMode.FAIL_ON_PROJECT_REPOS) }\n}\n`,
  ];
  for (const settings of groovy) {
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/, JSON.stringify(settings));
  }
  // assign() is the Kotlin DSL's plain setter; a closure that returns early
  // before the block does not affect it.
  assert.equal(plugin.settingsRepositoryMode(`dependencyResolutionManagement {\n    repositoriesMode.assign(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`, null, 'kt'), 'settings');
  assert.equal(plugin.settingsRepositoryMode(`gradle.beforeProject { p -> if (p.name == 'x') return }\ndependencyResolutionManagement {\n    ${set}\n}\n`), 'settings');
});

test('the repositoriesMode option applies when settings sets the mode outside the file', () => {
  // The mode comes from an applied script the plugin cannot read.
  const settings = "apply from: 'gradle/repositories.gradle'\nrootProject.name = 'x'\n";
  assert.equal(plugin.settingsRepositoryMode(settings), 'none');
  assert.equal(plugin.settingsRepositoryMode(settings, 'PREFER_SETTINGS'), 'settings');
  const state = run(plugin(fresh(), { repositoriesMode: 'PREFER_SETTINGS' }), { settingsGradle: settings });
  assert.match(state.settingsGradle, /\n\/\/ @xybrid\/react-native repositories begin\ndependencyResolutionManagement \{\n {4}repositories \{\n {8}maven \{/);
  assert.equal(state.buildGradle, BUILD_GRADLE);
  const again = run(plugin(fresh(), { repositoriesMode: 'PREFER_SETTINGS' }), { settingsGradle: state.settingsGradle });
  assert.equal(again.settingsGradle, state.settingsGradle);
});

test('a repositories block the plugin adds keeps the script indentation across prebuilds', () => {
  const settings = "dependencyResolutionManagement {\n  versionCatalogs {\n    libs {\n      from(files('x.toml'))\n    }\n  }\n}\n";
  const options = plugin.normalizeOptions({});
  const first = plugin.injectSettingsRepositories(settings, options).text;
  assert.match(first, /^dependencyResolutionManagement \{\n {2}\/\/ @xybrid\/react-native repositories begin\n {2}repositories \{\n {6}maven \{/);
  // Stripping the managed lines gives the script back byte for byte.
  assert.equal(plugin.projectRepositoriesFor(first, options, 'settings'), settings);
  assert.equal(plugin.injectSettingsRepositories(first, options).text, first);
});

test('a triple-quoted string closes on the last three quotes of a run in Groovy too', () => {
  const strict = 'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n';
  const settings =
    `def readme = """Build "app"""" + """\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)\n}\n"""\n${strict}`;
  assert.equal(plugin.settingsRepositoryMode(settings), 'settings');
  assert.equal(plugin.settingsRepositoryMode(`def quip = '''say 'hi''''\n${strict}`), 'settings');
  const { text } = plugin.injectSettingsRepositories(settings, plugin.normalizeOptions({}));
  assert.ok(text.indexOf('maven.xybrid.dev') > text.lastIndexOf('"""'), 'repository added to the real block');
});

test('Kotlin backtick names never hide code or end a block early', () => {
  const strict = 'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n';
  // "$`a\"b`" names the backtick identifier; the string goes on after it.
  assert.equal(plugin.settingsRepositoryMode(`val \`a"b\` = "x"\nval s = "$\`a"b\`"\n${strict}`, null, 'kt'), 'settings');
  const options = plugin.normalizeOptions({});
  for (const name of ['a}', 'x{', 'q"']) {
    const settings = `dependencyResolutionManagement {\n    val \`${name}\` = 1\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n`;
    const first = plugin.injectSettingsRepositories(settings, options, 'kt').text;
    assert.match(first, /\n {4}\/\/ @xybrid\/react-native repositories begin\n {4}repositories \{\n/, name);
    assert.ok(first.trimEnd().endsWith('}'), name);
    assert.equal(plugin.projectRepositoriesFor(first, options, 'settings', 'kt'), settings, name);
    assert.equal(plugin.injectSettingsRepositories(first, options, 'kt').text, first, name);
  }
});

test('edits keep CRLF line ends and trailing spaces, and stripping restores the script', () => {
  const options = plugin.normalizeOptions({ preview: '0.25.0-dev.abcdef123456.8' });
  const settings =
    'dependencyResolutionManagement {\r\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\r\n    repositories {\r\n        google()\r\n    }\r\n}\r\n';
  const first = plugin.injectSettingsRepositories(settings, options).text;
  assert.doesNotMatch(first.replace(/\r\n/g, ''), /\n/, 'every inserted line ends in CRLF');
  assert.equal(plugin.injectSettingsRepositories(first, options).text, first);
  assert.equal(plugin.projectRepositoriesFor(first, options, 'settings'), settings);
  for (const buildGradle of [
    'allprojects {\n    repositories {   \n        google()\n    }\n}\n',
    'allprojects {\r\n    repositories {\t\r\n        google()\r\n    }\r\n}\r\n',
    'allprojects {\r\n    ext.answer = 42\r\n}\r\n',
    'buildscript { }\r\n',
  ]) {
    const once = plugin.injectProjectRepositories(buildGradle, options);
    assert.equal(plugin.injectProjectRepositories(once, options), once, JSON.stringify(buildGradle));
    assert.equal(plugin.projectRepositoriesFor(once, options, 'settings'), buildGradle, JSON.stringify(buildGradle));
    if (buildGradle.includes('\r\n')) assert.doesNotMatch(once.replace(/\r\n/g, ''), /\n/, JSON.stringify(buildGradle));
  }
});

test('the repository never goes into a block behind a braceless if, else or loop', () => {
  const options = plugin.normalizeOptions({});
  const settings =
    "dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    if (System.getenv('CI'))\n        repositories { maven { url 'https://ci-mirror.example/m2' } }\n    repositories {\n        google()\n    }\n}\n";
  const text = plugin.injectSettingsRepositories(settings, options).text;
  assert.ok(text.indexOf('maven.xybrid.dev') > text.indexOf('ci-mirror'), 'the unconditional block gets it');
  assert.match(text, /\n {4}repositories \{\n {8}\/\/ @xybrid\/react-native repositories begin/);
  const conditional =
    "if (System.getenv('XY_CI')) dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n} else dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n";
  assert.equal(plugin.settingsRepositoryMode(conditional), 'settings');
  const added = plugin.injectSettingsRepositories(conditional, options).text;
  assert.equal(added.slice(0, conditional.length), conditional);
  assert.match(added.slice(conditional.length), /^\/\/ @xybrid\/react-native repositories begin\ndependencyResolutionManagement \{/);
  assert.equal(plugin.injectSettingsRepositories(added, options).text, added);
  const buildGradle = "allprojects {\n    if (project.hasProperty('mirror'))\n        repositories { maven { url 'https://mirror.example/m2' } }\n}\n";
  const build = plugin.injectProjectRepositories(buildGradle, options);
  // A block of its own, first in allprojects, outside the braceless branch.
  assert.match(build, /^allprojects \{\n {4}\/\/ @xybrid\/react-native repositories begin\n {4}repositories \{/);
  assert.ok(build.indexOf('repositories end') < build.indexOf('if (project'));
  assert.equal(plugin.projectRepositoriesFor(build, options, 'settings'), buildGradle);
});

test('a mode reached through an if expression, a template or a quoted name needs the option', () => {
  const kotlin = [
    'dependencyResolutionManagement {\n    providers.gradleProperty("o").orNull ?: if (System.getenv("CI") != null) {\n        repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    } else {\n        repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    }\n}\n',
    'dependencyResolutionManagement {\n    fun lockDown() = if (System.getenv("CI") != null) repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS) else Unit\n}\n',
    'val note = "${dependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)}"\n',
  ];
  for (const settings of kotlin) {
    assert.throws(() => plugin.settingsRepositoryMode(settings, null, 'kt'), /plugin option repositoriesMode/, settings);
  }
  const groovy = [
    "dependencyResolutionManagement {\n    it.'repositoriesMode'.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n",
    "dependencyResolutionManagement['repositoriesMode'].set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n",
    "settings.'dependencyResolutionManagement' {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n",
    'println "${dependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)}"\n',
  ];
  for (const settings of groovy) {
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/, settings);
  }
  // A plain string that only mentions the names is not code.
  assert.equal(
    plugin.settingsRepositoryMode('rootProject.name = "dependencyResolutionManagement { }"\nprintln("repositoriesMode is set below")\n'),
    'none',
  );
});

test('an edit that would change how Groovy reads the script is refused', () => {
  // The division is valid only while no later `/` exists; the managed
  // comments would turn it into a slashy string.
  const settings =
    "def heapMiB = Runtime.runtime.maxMemory()\n        / (1024 * 1024)\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    repositories {\n        google()\n    }\n}\n";
  assert.throws(() => plugin.settingsRepositoryMode(settings), /cannot read for certain/);
  const options = plugin.normalizeOptions({ repositoriesMode: 'FAIL_ON_PROJECT_REPOS' });
  assert.throws(() => plugin.injectSettingsRepositories(settings, options), /would change how Gradle reads/);
  const buildGradle = "def t = 10\n    / 2\nallprojects {\n    repositories {\n        google()\n    }\n}\n";
  assert.throws(() => plugin.injectProjectRepositories(buildGradle, plugin.normalizeOptions({})), /would change how Gradle reads/);
  // A build script with a slashy string elsewhere gets a block of its own at
  // the end instead of an edit inside code the plugin may misread.
  const regex = "allprojects {\n    repositories {\n        google()\n    }\n}\ndef release = 'v1' ==~ /v\\d+/\n";
  const appended = plugin.injectProjectRepositories(regex, plugin.normalizeOptions({}));
  assert.equal(appended.slice(0, regex.length), regex);
  assert.match(appended.slice(regex.length), /^\/\/ @xybrid\/react-native repositories begin\nallprojects \{\n {4}repositories \{\n {8}maven \{/);
  assert.equal(plugin.injectProjectRepositories(appended, plugin.normalizeOptions({})), appended);
});

test('a statement left over from a braceless head on an earlier line is not read as running', () => {
  const set = (mode) => `repositoriesMode.set(RepositoriesMode.${mode})`;
  const kotlin = [
    `dependencyResolutionManagement {\n    if (ci)\n        if (strict)\n            ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    `dependencyResolutionManagement {\n    if (strict)\n        for (i in 1..1)\n            ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    `dependencyResolutionManagement {\n    while (n++ < 1)\n        if (strict)\n            ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    // Lines that end in `?`, `!!` or `>` are complete statements.
    `dependencyResolutionManagement {\n    val strict = System.getProperty("strict") as String?\n    if (strict == "true")\n        ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    `dependencyResolutionManagement {\n    val home = System.getenv("HOME")!!\n    if (home.isEmpty())\n        ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    `dependencyResolutionManagement {\n    val unused = if (strict)\n        ${set('FAIL_ON_PROJECT_REPOS')}\n    else Unit\n}\n`,
  ];
  for (const settings of kotlin) {
    assert.throws(() => plugin.settingsRepositoryMode(settings, null, 'kt'), /plugin option repositoriesMode/, settings);
  }
  const groovy = [
    `dependencyResolutionManagement {\n    for (task in gradle.startParameter.taskNames)\n        if (task == 'looseRepos')\n            return\n    ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`,
    // A `;` line between a braceless branch and its else.
    `dependencyResolutionManagement {\n    if (System.getProperty('strict'))\n        ${set('FAIL_ON_PROJECT_REPOS')}\n    ;\n    else\n        ${set('PREFER_PROJECT')}\n}\n`,
  ];
  for (const settings of groovy) {
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/, settings);
  }
  // A wildcard import and a do-while tail end their lines.
  const strict = `dependencyResolutionManagement {\n    ${set('FAIL_ON_PROJECT_REPOS')}\n}\n`;
  assert.equal(plugin.settingsRepositoryMode(`import java.util.*\n${strict}`, null, 'kt'), 'settings');
  assert.equal(plugin.settingsRepositoryMode(`import org.gradle.api.initialization.resolve.*\n${strict}`), 'settings');
  assert.equal(plugin.settingsRepositoryMode(`do { attempts++ } while (attempts < 3)\n${strict}`), 'settings');
});

test('comments and closure parameters on the brace line stay where they are', () => {
  const options = plugin.normalizeOptions({});
  // A comment as the block's first line.
  for (const [settings, language] of [
    ["dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    repositories {\n        // mavenLocal()\n        google()\n    }\n}\n", 'groovy'],
    ['dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    repositories {\n        /* Required for CI */\n        google()\n    }\n}\n', 'kt'],
  ]) {
    const first = plugin.injectSettingsRepositories(settings, options, language).text;
    assert.match(first, /repositories \{\n {8}\/\/ @xybrid\/react-native repositories begin/);
    assert.equal(plugin.injectSettingsRepositories(first, options, language).text, first);
    assert.equal(plugin.projectRepositoriesFor(first, options, 'settings'), settings);
  }
  const generated =
    "allprojects {\n  repositories {\n// @generated begin vendor-maven - expo prebuild (DO NOT MODIFY) sync-abc\n    maven { url 'https://vendor.example/maven' }\n// @generated end vendor-maven\n    google()\n  }\n}\n";
  const build = plugin.injectProjectRepositories(generated, options);
  assert.equal(plugin.injectProjectRepositories(build, options), build);
  assert.equal(plugin.projectRepositoriesFor(build, options, 'settings'), generated);
  // A comment after the brace stays on the brace's line.
  const commented =
    'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    repositories { // order matters\n        google()\n    }\n}\n';
  const once = plugin.injectSettingsRepositories(commented, options, 'kt').text;
  assert.match(once, /repositories \{ \/\/ order matters\n {8}\/\/ @xybrid\/react-native repositories begin/);
  assert.equal(plugin.injectSettingsRepositories(once, options, 'kt').text, once);
  assert.equal(plugin.projectRepositoriesFor(once, options, 'settings'), commented);
  // A closure's parameters stay first in the closure.
  const handler =
    "dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    repositories { handler ->\n        handler.mavenCentral()\n    }\n}\n";
  const withHandler = plugin.injectSettingsRepositories(handler, options).text;
  assert.match(withHandler, /repositories \{ handler ->\n {8}\/\/ @xybrid\/react-native repositories begin/);
  assert.equal(plugin.injectSettingsRepositories(withHandler, options).text, withHandler);
  assert.equal(plugin.projectRepositoriesFor(withHandler, options, 'settings'), handler);
  const oneLine = "allprojects { repositories { r -> r.google() } }\n";
  const moved = plugin.injectProjectRepositories(oneLine, options);
  assert.match(moved, /repositories \{ r ->\n {4}\/\/ @xybrid\/react-native repositories begin[\s\S]*end\n {4}r\.google\(\) \} \}\n$/);
  assert.equal(plugin.injectProjectRepositories(moved, options), moved);
});

test('a stray begin marker never takes the code after it when the managed lines are stripped', () => {
  const options = plugin.normalizeOptions({});
  const buildGradle =
    'buildscript {\n    // @xybrid/react-native repositories begin\n    repositories {\n        google()\n    }\n    dependencies {\n        classpath("com.android.tools.build:gradle")\n    }\n}\nallprojects {\n    repositories {\n        google()\n    }\n}\napply plugin: "com.facebook.react.rootproject"\n';
  const first = plugin.injectProjectRepositories(buildGradle, options);
  assert.equal(plugin.injectProjectRepositories(first, options), first);
  assert.equal(plugin.projectRepositoriesFor(first, options, 'settings'), buildGradle);
  assertGradleScriptIntact(first);
});

test('a block comment that runs on from the brace line never holds the repository', () => {
  const options = plugin.normalizeOptions({});
  const isCode = (text, language) =>
    plugin
      .lexGradle(text, language)
      .tokens.some((token) => token.type === 'string' && token.value === plugin.STABLE_REPOSITORY);
  for (const [buildGradle, language] of [
    ['allprojects {\n    repositories { /* note\n       continued */\n        google()\n    }\n}\n', 'groovy'],
    ['allprojects {\n    repositories { /* outer /* nested */\n       still a comment */\n        google()\n    }\n}\n', 'kt'],
  ]) {
    const first = plugin.injectProjectRepositories(buildGradle, options, language);
    assert.ok(isCode(first, language), first);
    assert.equal(plugin.injectProjectRepositories(first, options, language), first);
    assert.ok(plugin.projectRepositoriesFor(first, options, 'settings').includes('google()'));
  }
});

test('a return that sets the mode, or a loop body on its own line that returns, needs the option', () => {
  const kotlin =
    'dependencyResolutionManagement {\n    repositories { google() }\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    return@dependencyResolutionManagement repositoriesMode.set(\n        RepositoriesMode.PREFER_PROJECT\n    )\n}\n';
  assert.throws(() => plugin.settingsRepositoryMode(kotlin, null, 'kt'), /plugin option repositoriesMode/);
  // A bare return keeps the mode it leaves with.
  const bare =
    'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    if (offline) return@dependencyResolutionManagement\n    repositories { google() }\n}\n';
  assert.equal(plugin.settingsRepositoryMode(bare, null, 'kt'), 'settings');
  for (const loop of ['for (x in [1])', 'while (attempts++ < 1)']) {
    const groovy = `dependencyResolutionManagement {\n    repositories { google() }\n}\n${loop}\n{\n    return\n}\ndependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n`;
    assert.throws(() => plugin.settingsRepositoryMode(groovy), /plugin option repositoriesMode/, loop);
  }
});

test('a block the plugin would add after a return that leaves the script is refused', () => {
  // Slashy string: the plugin appends its own block, which the return skips.
  const settings =
    "def tag = /v1/\ndependencyResolutionManagement {\n    repositories { google() }\n}\nif (System.getenv('SKIP')) return\n";
  const options = plugin.normalizeOptions({ repositoriesMode: 'PREFER_SETTINGS' });
  assert.throws(() => plugin.injectSettingsRepositories(settings, options), /can return before its last line/);
  const buildGradle = "if (System.getenv('SKIP')) {\n    return\n}\napply plugin: 'com.facebook.react.rootproject'\n";
  assert.throws(() => plugin.injectProjectRepositories(buildGradle, plugin.normalizeOptions({})), /can return before its last line/);
  // A return in a function or closure leaves only that.
  const local = "def flavor() { return 'x' }\next.pick = { -> return 1 }\napply plugin: 'com.facebook.react.rootproject'\n";
  const appended = plugin.injectProjectRepositories(local, plugin.normalizeOptions({}));
  assert.equal(appended.slice(0, local.length), local);
  assert.match(appended, /maven\.xybrid\.dev\/releases/);
});

test('a return that leaves only a closure never blocks the appended repository block', () => {
  const options = plugin.normalizeOptions({});
  for (const buildGradle of [
    "for (name in ['debug', 'release']) {\n    tasks.register(name) {\n        doLast { return }\n    }\n}\n",
    'try {\n    [1].each { return }\n} finally {\n}\n',
    "if (System.getenv('CI')) {\n    gradle.projectsEvaluated { return }\n}\n",
    // Groovy lambdas, closure values and function bodies.
    "def upper = (String s) -> { return s.toUpperCase() }\nif (true) {\n    def id = x -> { return x }\n}\n",
    "ext.cfg = [a: { return 1 }]\nfoo(action: { return 1 })\ndef c = System.getenv('X') ? { return 1 } : null\n",
    "def f() { return 1 }\nvoid g() {\n    return\n}\nswitch (x) {\n    case 'a':\n        ext.f = { return 1 }\n        break\n}\n",
  ]) {
    const appended = plugin.injectProjectRepositories(buildGradle, options);
    assert.equal(appended.slice(0, buildGradle.length), buildGradle);
    assert.match(appended, /maven\.xybrid\.dev\/releases/);
  }
  const kotlin = 'fun f(): Int { return 1 }\nfun g() {\n    return\n}\ntasks.register("x") {\n    doLast { if (true) return@doLast }\n}\n';
  assert.match(plugin.injectProjectRepositories(kotlin, options, 'kt'), /maven\.xybrid\.dev\/releases/);
  // A return in a block nested in another still leaves the script: if, try
  // (with resources too), loop, case and switch or when branch bodies, and a
  // Groovy code block. A brace the plugin does not know as a closure counts.
  for (const buildGradle of [
    "for (x in [1]) {\n    if (x) {\n        return\n    }\n}\n",
    "try {\n    if (System.getenv('SKIP')) {\n        return\n    }\n} finally {\n}\n",
    "while (true) {\n    try {\n        return\n    } catch (e) {\n    }\n}\n",
    "switch (System.getenv('X')) {\n    case 'a', 'b': {\n        return\n    }\n}\n",
    "switch (System.getenv('X')) {\n    default: {\n        return\n    }\n}\n",
    "switch (System.getenv('X')) {\n    case 'ci' -> {\n        return\n    }\n}\n",
    "for (x in [1]) {\n    try (def r = new StringReader('')) {\n        return\n    }\n}\n",
    "for (x in [1]) {\n    {\n        return\n    }\n}\n",
    "if (System.getenv('X'))\n{\n    return\n}\n",
  ]) {
    assert.throws(() => plugin.injectProjectRepositories(buildGradle, options), /can return before its last line/, buildGradle);
  }
  for (const buildGradle of [
    'when (System.getenv("X")) {\n    "a" -> { return }\n    else -> {}\n}\n',
    'when {\n    System.getenv("X") != null -> {\n        return\n    }\n}\n',
  ]) {
    assert.throws(() => plugin.injectProjectRepositories(buildGradle, options, 'kt'), /can return before its last line/, buildGradle);
  }
  // The same reading settles the settings script's mode.
  const set = (mode) => `repositoriesMode.set(RepositoriesMode.${mode})`;
  const caseReturn = `dependencyResolutionManagement {\n    ${set('PREFER_PROJECT')}\n    switch (System.getenv('XY_MODE')) {\n        case 'ci': {\n            return\n        }\n    }\n    ${set('PREFER_SETTINGS')}\n}\n`;
  assert.throws(() => plugin.settingsRepositoryMode(caseReturn), /plugin option repositoriesMode/);
  const lambda = `def upper = (String s) -> { return s.toUpperCase() }\ndependencyResolutionManagement {\n    ${set('PREFER_SETTINGS')}\n}\n`;
  assert.equal(plugin.settingsRepositoryMode(lambda), 'settings');
});

test('marker text inside a host string survives stripping', () => {
  const options = plugin.normalizeOptions({});
  for (const [buildGradle, language] of [
    [
      "allprojects {\n    repositories {\n        google()\n    }\n}\next.note = '''\n// @xybrid/react-native repositories begin\nkeep me\n// @xybrid/react-native repositories end\n'''\n",
      'groovy',
    ],
    [
      'allprojects {\n    repositories {\n        google()\n    }\n}\nval note = """\n// @xybrid/react-native repositories begin\nkeep me\n// @xybrid/react-native repositories end\n"""\n',
      'kt',
    ],
  ]) {
    const first = plugin.injectProjectRepositories(buildGradle, options, language);
    assert.match(first, /maven\.xybrid\.dev\/releases/);
    assert.equal(plugin.injectProjectRepositories(first, options, language), first);
    assert.equal(plugin.projectRepositoriesFor(first, options, 'settings', language), buildGradle);
    const off = run(loadPlugin()(fresh(), { repositories: false }), { buildGradle: first, language });
    assert.equal(off.buildGradle, buildGradle);
  }
});

test('case and labelled bodies and a closure body opened by a bare block count their returns', () => {
  const options = plugin.normalizeOptions({});
  for (const buildGradle of [
    'switch (System.getenv("FLAVOR")) {\n  case { it == "lite" }: {\n    return\n  }\n}\n',
    'switch (x) {\n  case System.getenv("X")\n        ?.trim(): { return }\n}\n',
    'switch (x) {\n  case { it > 0 }:\n    { return }\n}\n',
    'outer: {\n    return\n}\n',
  ]) {
    assert.throws(() => plugin.injectProjectRepositories(buildGradle, options), /can return before its last line/, buildGradle);
  }
  const set = `repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)`;
  for (const settings of [
    `dependencyResolutionManagement {\n  switch (System.getenv("XRET")) {\n    case { it != null }: { return }\n  }\n  ${set}\n}\n`,
    `dependencyResolutionManagement { drm ->\n    { if (System.getenv("XRET")) return }\n    ${set}\n}\n`,
    `dependencyResolutionManagement { -> { if (System.getenv("XRET")) return }\n    ${set}\n}\n`,
  ]) {
    assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/, settings);
  }
});

test('a brace on the next line after a call or declaration is its closure or body', () => {
  const options = plugin.normalizeOptions({});
  const groovy =
    'def nodeModules()\n{\n    if (System.getenv("NODE_MODULES")) return System.getenv("NODE_MODULES")\n    return file("../node_modules").absolutePath\n}\n\ntasks.register("cleanNative", Delete)\n{\n    if (!file("build").exists()) return\n    delete "build"\n}\n';
  assert.match(plugin.injectProjectRepositories(groovy, options), /maven\.xybrid\.dev\/releases/);
  const kotlin =
    'fun nodeModules(): String\n{\n    if (System.getenv("NODE_MODULES") != null) return System.getenv("NODE_MODULES")\n    return "late"\n}\ntasks.register("printX")\n{\n    if (project.hasProperty("skip")) return@register\n}\n';
  assert.match(plugin.injectProjectRepositories(kotlin, options, 'kt'), /maven\.xybrid\.dev\/releases/);
  const settings =
    'def nodeModulesDir()\n{\n    return new File(rootDir, "../node_modules")\n}\ngradle.beforeProject\n{ project -> if (project.name == "x") return }\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n}\n';
  assert.equal(plugin.settingsRepositoryMode(settings), 'settings');
  // Groovy attaches `dependencyResolutionManagement\n{` to the call too.
  const nextLine =
    'dependencyResolutionManagement\n{\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    repositories\n    {\n        mavenCentral()\n    }\n}\n';
  assert.equal(plugin.settingsRepositoryMode(nextLine), 'settings');
  const { text } = plugin.injectSettingsRepositories(nextLine, options);
  assert.match(text, /repositories\n {4}\{\n {8}\/\/ @xybrid\/react-native repositories begin/);
  assert.equal(plugin.projectRepositoriesFor(text, options, 'settings'), nextLine);
});

test('a repositories block the plugin creates is the first statement of its block, before any return', () => {
  const options = plugin.normalizeOptions({});
  const buildGradle = 'allprojects {\n    if (project.name == "app") return\n}\n';
  const build = plugin.injectProjectRepositories(buildGradle, options);
  assert.ok(build.indexOf('maven.xybrid.dev') < build.indexOf('return'));
  assert.equal(plugin.injectProjectRepositories(build, options), build);
  assert.equal(plugin.projectRepositoriesFor(build, options, 'settings'), buildGradle);
  const settings =
    'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    if (System.getenv("XRET")) return\n}\n';
  const { text, mode } = plugin.injectSettingsRepositories(settings, options);
  assert.equal(mode, 'settings');
  assert.ok(text.indexOf('maven.xybrid.dev') < text.indexOf('return'));
  assert.equal(plugin.projectRepositoriesFor(text, options, 'settings'), settings);
  const kotlin =
    'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n    if (System.getenv("X") != null) return@dependencyResolutionManagement\n}\n';
  const kt = plugin.injectSettingsRepositories(kotlin, options, 'kt').text;
  assert.ok(kt.indexOf('maven.xybrid.dev') < kt.indexOf('return@'));
});

test('Groovy reads a brace on the next line as a block after a declaration, an import or x++', () => {
  const options = plugin.normalizeOptions({});
  for (const head of ['def localProps', 'import java.util.Properties', 'def n = 0\nn++', 'def v = 1 as Integer']) {
    const buildGradle = `${head}\n{\n    if (!file('local.properties').exists()) return\n}\napply plugin: 'x'\n`;
    assert.throws(() => plugin.injectProjectRepositories(buildGradle, options), /can return before its last line/, head);
  }
  const settings =
    "dependencyResolutionManagement {\n    def mirror\n    {\n        mirror = providers.gradleProperty('mirror').getOrNull()\n        if (mirror) return\n    }\n    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n";
  assert.throws(() => plugin.settingsRepositoryMode(settings), /plugin option repositoriesMode/);
});

test('Kotlin never runs a lambda that starts on the line after a block name', () => {
  const options = plugin.normalizeOptions({});
  const settings =
    'dependencyResolutionManagement\n{\n    settings.dependencyResolutionManagement.repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)\n}\n';
  assert.throws(() => plugin.settingsRepositoryMode(settings, null, 'kt'), /plugin option repositoriesMode/);
  const buildGradle = 'allprojects\n{\n    repositories {\n        google()\n    }\n}\n';
  const build = plugin.injectProjectRepositories(buildGradle, options, 'kt');
  // The plugin adds a block of its own instead of editing the dead lambda.
  assert.equal(build.slice(0, buildGradle.length), buildGradle);
  assert.match(build.slice(buildGradle.length), /^\/\/ @xybrid\/react-native repositories begin\nallprojects \{/);
});

test('a repositories block a return can skip gets a block of the plugin ahead of the return', () => {
  const options = plugin.normalizeOptions({});
  const settings =
    "dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    if (providers.gradleProperty('mirror').isPresent()) {\n        repositories {\n            maven { url = uri(providers.gradleProperty('mirror').get()) }\n        }\n        return\n    }\n    repositories {\n        google()\n        mavenCentral()\n    }\n}\n";
  const { text } = plugin.injectSettingsRepositories(settings, options);
  assert.match(text, /^dependencyResolutionManagement \{\n {4}\/\/ @xybrid\/react-native repositories begin\n {4}repositories \{/);
  assert.ok(text.indexOf('maven.xybrid.dev') < text.indexOf('return'));
  assert.equal(plugin.injectSettingsRepositories(text, options).text, text);
  assert.equal(plugin.projectRepositoriesFor(text, options, 'settings'), settings);
  // A return before the block itself: the plugin cannot add to it safely.
  const buildGradle = 'if (gradle.startParameter.offline) return\nallprojects {\n    repositories {\n        google()\n    }\n}\n';
  assert.throws(() => plugin.injectProjectRepositories(buildGradle, options), /can return before its allprojects block/);
});

test('the block the plugin adds goes after the closure parameter list, whatever its shape', () => {
  const options = plugin.normalizeOptions({});
  for (const [buildGradle, head] of [
    ['allprojects {\n    p ->\n    p.ext.x = 1\n}\n', 'allprojects {\n    p ->\n'],
    ['allprojects { org.gradle.api.Project p ->\n    p.ext.x = 1\n}\n', 'allprojects { org.gradle.api.Project p ->\n'],
    ['allprojects { Map<String, String> m ->\n    m.x = 1\n}\n', 'allprojects { Map<String, String> m ->\n'],
    ['allprojects { Project p\n    ->\n    p.ext.x = 1\n}\n', 'allprojects { Project p\n    ->\n'],
  ]) {
    const build = plugin.injectProjectRepositories(buildGradle, options);
    assert.ok(build.startsWith(`${head}    // @xybrid/react-native repositories begin\n`), build);
    assert.equal(plugin.injectProjectRepositories(build, options), build);
    assert.equal(plugin.projectRepositoriesFor(build, options, 'settings'), buildGradle);
  }
  const settings = 'dependencyResolutionManagement {\n    drm ->\n    drm.repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n}\n';
  const { text } = plugin.injectSettingsRepositories(settings, plugin.normalizeOptions({ repositoriesMode: 'PREFER_SETTINGS' }));
  assert.ok(text.startsWith('dependencyResolutionManagement {\n    drm ->\n    // @xybrid/react-native repositories begin\n'));
  // Groovy would attach a code block that comes first to the added block.
  assert.throws(
    () => plugin.injectProjectRepositories("allprojects {\n    { println 'x' }\n}\n", options),
    /would change how Gradle reads the code/,
  );
  assert.match(plugin.injectProjectRepositories('allprojects {\n    { println("x") }\n}\n', options, 'kt'), /maven\.xybrid\.dev/);
});

test('the example keeps a CRLF build.gradle the same across prebuilds', async () => {
  const buildGradle = 'allprojects {\r\n  repositories {\r\n    google()\r\n  }\r\n}\r\n';
  const outputs = [];
  const finalized = [];
  withProjectRoot((root) => {
    let current = buildGradle;
    for (let i = 0; i < 3; i += 1) {
      const state = run(loadDevPlugin()(fresh()), {
        projectRoot: root,
        settingsGradle: "rootProject.name = 'example'\n",
        buildGradle: current,
      });
      finalized.push(state.finalized);
      outputs.push(state.buildGradle);
      current = state.buildGradle;
    }
  });
  await Promise.all(finalized);
  assert.equal(outputs[1], outputs[0]);
  assert.equal(outputs[2], outputs[0]);
  assert.doesNotMatch(outputs[0].replace(/\r\n/g, ''), /\n/, 'every line ends in CRLF');
  assert.equal((outputs[0].match(/mavenLocal\(\)/g) || []).length, 1);
  assert.match(outputs[0], /repositories \{\r\n {4}mavenLocal\(\)/);
});

test('a closure parameter list is read with the language grammar, and a statement is never taken for one', () => {
  const options = plugin.normalizeOptions({});
  const first = (text) => text.slice(text.indexOf('{') + 1, text.indexOf('// @xybrid/react-native repositories begin')).trim();
  // Groovy reads these as the closure's parameters (checked against
  // Groovy's own parser): the repositories go after the arrow.
  for (const parameters of [
    "String s = 'a' ->",
    'a = x.y ->',
    'a = { it } ->',
    'a = [1, 2] ->',
    'x.y z ->',
    '@Deprecated String s ->',
    "@SuppressWarnings('x') String s ->",
    'final String... a ->',
    'int[] a ->',
    'Map<String,List<String>>m->',
    'List<? extends Number> l ->',
    'a,\n    b ->',
    'var ->',
    'def var ->',
    'in ->',
    'final\n    Project p ->',
    "@SuppressWarnings('unused')\n    Project p ->",
    'static final String x ->',
    'public String x ->',
    'def ... rest ->',
    '->',
  ]) {
    const buildGradle = `allprojects {\n    ${parameters}\n    println 'body'\n}\n`;
    const build = plugin.injectProjectRepositories(buildGradle, options);
    assert.equal(first(build), parameters.trim(), build);
    assert.equal(plugin.projectRepositoriesFor(build, options, 'settings'), buildGradle);
  }
  // Statements, which Groovy reads as the closure's code: the repositories
  // go first, before them. A member assignment of a lambda stays whole.
  for (const statement of [
    'ext.id = (String x) -> x',
    "apply plugin: 'java'",
    'def x = 1',
    'List<String> l = []',
    'it.ext.x = 1',
    "println 'x'",
    '[1, 2].each { }',
    '(x).foo()',
    '-1',
  ]) {
    const buildGradle = `allprojects {\n    ${statement}\n}\n`;
    const build = plugin.injectProjectRepositories(buildGradle, options);
    assert.equal(first(build), '', build);
    assert.ok(build.includes(`// @xybrid/react-native repositories end\n    ${statement}\n}`), build);
  }
  // Kotlin: a declaration is code (a function type's arrow is not a
  // parameter list's), and lambda parameters keep the repositories after them.
  const declaration = 'allprojects {\n    val pick: (String) -> String = { it }\n}\n';
  const kotlin = plugin.injectProjectRepositories(declaration, options, 'kt');
  assert.ok(kotlin.startsWith('allprojects {\n    // @xybrid/react-native repositories begin\n'), kotlin);
  assert.ok(kotlin.includes('// @xybrid/react-native repositories end\n    val pick: (String) -> String = { it }\n'), kotlin);
  // Kotlin tries no parameter list in a closure that starts with an annotation.
  const annotated = 'allprojects {\n    @Suppress("DEPRECATION")\n    buildDir = file("out")\n}\n';
  assert.ok(
    plugin.injectProjectRepositories(annotated, options, 'kt').includes('repositories end\n    @Suppress("DEPRECATION")\n'),
  );
  for (const parameters of ['p ->', '(a, b) ->', 'a: Int, b ->', '_, x, ->', 'x: Map.Entry<String, List<Int>>? ->', '`my p` ->']) {
    const buildGradle = `allprojects {\n    ${parameters}\n    println(1)\n}\n`;
    const build = plugin.injectProjectRepositories(buildGradle, options, 'kt');
    assert.equal(first(build), parameters, build);
    assert.equal(plugin.projectRepositoriesFor(build, options, 'settings', 'kt'), buildGradle);
  }
  // Forms whose reading the plugin does not follow stop it when an arrow
  // follows: a Groovy default value beyond a one-line chain of names,
  // literals, calls and brackets (the first three are statements with a
  // lambda, the next three parameter lists), and a Kotlin function-typed
  // parameter.
  for (const [buildGradle, language] of [
    ["allprojects {\n    def report = c ? null : () -> logger.lifecycle('x')\n}\n", 'groovy'],
    ['allprojects {\n    def f = c ?: () -> 1\n}\n', 'groovy'],
    ['allprojects {\n    def f = (String x) -> x\n}\n', 'groovy'],
    ['allprojects {\n    counts = new HashMap<String, Integer>() -> println counts\n}\n', 'groovy'],
    ['allprojects {\n    a = x\n        ? 1 : 2 -> a\n}\n', 'groovy'],
    ['allprojects {\n    a = 1 +\n        2 -> a\n}\n', 'groovy'],
    ['allprojects {\n    a = (1, 2) -> a\n}\n', 'groovy'],
    ['allprojects {\n    a = foo(1) -> a\n}\n', 'groovy'],
    ['allprojects {\n    a = foo (x) -> x\n}\n', 'groovy'],
    ['allprojects {\n    a = -() -> 1\n}\n', 'groovy'],
    ['allprojects {\n    def f = x in () -> 1\n}\n', 'groovy'],
    ['allprojects {\n    f: (Int) -> Int -> f(1)\n}\n', 'kt'],
  ]) {
    assert.throws(
      () => plugin.injectProjectRepositories(buildGradle, options, language),
      /closure parameter list the plugin cannot read for certain/,
      buildGradle,
    );
  }
});

test('Groovy would pass a lambda or closure that starts the next line to the added block, so the plugin stops', () => {
  const options = plugin.normalizeOptions({});
  for (const code of ['(a, b) -> a', '() -> 1', '{ println 1 }']) {
    assert.throws(
      () => plugin.injectProjectRepositories(`allprojects {\n    ${code}\n}\n`, options),
      /a closure or lambda that Groovy would pass to the added block/,
      code,
    );
    assert.throws(
      () => plugin.injectProjectRepositories(`allprojects {\n    repositories {\n        ${code}\n    }\n}\n`, options),
      /would change how Gradle reads the code/,
      code,
    );
  }
  // Kotlin never passes a lambda on the next line to a call.
  assert.match(plugin.injectProjectRepositories('allprojects {\n    (a, b) -> a\n}\n', options, 'kt'), /maven\.xybrid\.dev/);
});

test('a bare Kotlin return in a lambda counts, one in a function does not', () => {
  const options = plugin.normalizeOptions({});
  for (const script of [
    'listOf(1).forEach { return }\n',
    'run { if (System.getenv("CI") == null) return }\n',
    'listOf(1).forEach { return@run }\n',
  ]) {
    assert.throws(() => plugin.injectProjectRepositories(script, options, 'kt'), /can return before its last line/, script);
  }
  const settings = plugin.normalizeOptions({ repositoriesMode: 'PREFER_SETTINGS' });
  assert.throws(
    () =>
      plugin.injectSettingsRepositories(
        'listOf(1).forEach { return }\ndependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n}\n',
        settings,
        'kt',
      ),
    /can return before its dependencyResolutionManagement block/,
  );
  for (const script of [
    'fun helper(): String { return "x" }\n',
    'fun <T> List<T>.firstOr(): T? { return firstOrNull() }\n',
    'fun String?.orBlank(): String { return this ?: "" }\n',
    'fun f(\n    a: Int,\n): Map<String, Int> {\n    return mapOf()\n}\n',
    'fun f() { listOf(1).forEach { return } }\n',
    'fun f(): Int = run { return 1 }\n',
    'fun <T : Any> pick(a: T): T where T : Comparable<T> { return a }\n',
    'fun handler(): (String) -> Unit { return { println(it) } }\n',
    'subprojects(fun Project.() { if (name == "skip") return })\n',
    'val g = fun(x: Int): Int { return x }\n',
    'val r = object : Runnable { override fun run() { return } }\n',
    'listOf(1).forEach { return@forEach }\n',
    'run outer@ { listOf(1).forEach { return@outer } }\n',
    'tasks.register<Delete>("cleanAll") { if (true) return@register }\n',
    'tasks.withType<JavaCompile> { if (true) return@withType }\n',
  ]) {
    const build = plugin.injectProjectRepositories(script, options, 'kt');
    assert.ok(build.startsWith(script), script);
    assert.match(build, /\/\/ @xybrid\/react-native repositories begin\nallprojects \{\n/, script);
  }
  // A Groovy closure's return always leaves just the closure.
  assert.match(plugin.injectProjectRepositories('[1].each { return }\n', options), /maven\.xybrid\.dev/);
  // A call that starts a statement is not a function, whatever its name, and
  // a return in a string template counts: the repositories go in a block of
  // the plugin's own, first.
  for (const statement of [
    'get("x") { return@allprojects }',
    'set(true) { return@allprojects }',
    'logger.info("p ${if (name.isEmpty()) return@allprojects else name}")',
  ]) {
    const build = plugin.injectProjectRepositories(
      `allprojects {\n    ${statement}\n    repositories {\n        google()\n    }\n}\n`,
      options,
      'kt',
    );
    assert.ok(build.startsWith('allprojects {\n    // @xybrid/react-native repositories begin\n'), build);
  }
  assert.throws(
    () => plugin.injectProjectRepositories('println("${if (true) return else 1}")\n', options, 'kt'),
    /can return before its last line/,
  );
});

test('the example removes only its own mavenLocal() line and goes after a parameter list', async () => {
  const dev = loadDevPlugin();
  const line = 'mavenLocal() // @xybrid/react-native example: working-tree SDK first';
  // The same text in a block comment and a string is the host's.
  const buildGradle =
    `allprojects {\n    /*\n${line}\n    */\n    def note = """\n${line}\n"""\n    repositories { r ->\n        google()\n    }\n}\n`;
  let current = buildGradle;
  const outputs = [];
  for (let i = 0; i < 3; i += 1) {
    current = run(dev(fresh(), { repositories: false }), { settingsGradle: 'rootProject.name = "x"\n', buildGradle: current }).buildGradle;
    outputs.push(current);
  }
  assert.equal(outputs[1], outputs[0]);
  assert.equal(outputs[2], outputs[0]);
  assert.ok(outputs[0].startsWith(`allprojects {\n    /*\n${line}\n    */\n    def note = """\n${line}\n"""\n`), outputs[0]);
  assert.match(outputs[0], /repositories \{ r ->\n {8}mavenLocal\(\) \/\/ @xybrid\/react-native example: working-tree SDK first\n {8}google\(\)/);
  assert.equal(outputs[0].split(line).length - 1, 3);
  // Where the line cannot go first without changing how Groovy reads the
  // block, the project pass leaves the file alone and the finalized pass
  // stops.
  const attached = 'allprojects {\n    repositories {\n        { println 1 }\n        google()\n    }\n}\n';
  const pending = [];
  withProjectRoot((root) => {
    const state = run(loadDevPlugin()(fresh(), { repositories: false }), {
      projectRoot: root,
      settingsGradle: 'rootProject.name = "x"\n',
      buildGradle: attached,
    });
    pending.push(state.finalized);
  });
  assert.equal(run(dev(fresh(), { repositories: false }), { settingsGradle: 'rootProject.name = "x"\n', buildGradle: attached }).buildGradle, attached);
  await assert.rejects(pending[0], /cannot take mavenLocal\(\) first in allprojects\.repositories/);
});

test('the example puts mavenLocal() first in settings when settings owns the repositories', async () => {
  const settingsGradle =
    "dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    repositories {\n        google()\n    }\n}\nrootProject.name = 'example'\n";
  // No allprojects repositories block: Gradle uses the settings ones.
  const buildGradle = "apply plugin: 'base'\n";
  const outputs = [];
  const finalized = [];
  withProjectRoot((root) => {
    let settings = settingsGradle;
    for (let i = 0; i < 3; i += 1) {
      const state = run(loadDevPlugin()(fresh()), { projectRoot: root, settingsGradle: settings, buildGradle });
      finalized.push(state.finalized);
      outputs.push(state);
      settings = state.settingsGradle;
    }
  });
  await Promise.all(finalized);
  const [state] = outputs;
  assert.equal(outputs[1].settingsGradle, state.settingsGradle);
  assert.equal(outputs[2].settingsGradle, state.settingsGradle);
  assert.equal(state.buildGradle, buildGradle);
  const repositories = state.settingsGradle.slice(state.settingsGradle.indexOf('repositories {'));
  const local = repositories.indexOf('mavenLocal()');
  assert.notEqual(local, -1, state.settingsGradle);
  assert.ok(local < repositories.indexOf('maven.xybrid.dev/releases'), 'mavenLocal() first');
  assert.equal((state.settingsGradle.match(/mavenLocal\(\)/g) || []).length, 1);
  assertGradleScriptIntact(state.settingsGradle);
  // Once the project owns the repositories again, the settings line goes.
  const project = run(loadDevPlugin()(fresh(), { repositoriesMode: 'PREFER_PROJECT' }), {
    settingsGradle: state.settingsGradle.replace('PREFER_SETTINGS', 'PREFER_PROJECT'),
    buildGradle: BUILD_GRADLE,
  });
  assert.doesNotMatch(project.settingsGradle, /mavenLocal/);
  assert.match(project.buildGradle, /repositories \{\n {4}mavenLocal\(\)/);
  // Settings that owns the repositories but has no block for the line stops
  // the finalized pass, whatever build.gradle holds.
  const pending = [];
  withProjectRoot((root) => {
    pending.push(
      run(loadDevPlugin()(fresh(), { repositories: false }), {
        projectRoot: root,
        settingsGradle: 'dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n}\n',
        buildGradle: BUILD_GRADLE,
      }).finalized,
    );
  });
  await assert.rejects(
    pending[0],
    /android\/settings\.gradle has no dependencyResolutionManagement \{ repositories \{ \} \} block for mavenLocal\(\)/,
  );
});

test('the example takes its line out of the build script when settings owns the repositories', async () => {
  const settingsGradle =
    "dependencyResolutionManagement {\n    repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)\n    repositories {\n        google()\n    }\n}\n";
  const line = '        mavenLocal() // @xybrid/react-native example: working-tree SDK first\n';
  const pending = [];
  const states = [];
  for (const [language, settings, build] of [
    ['groovy', settingsGradle, `allprojects {\n    repositories {\n${line}        google()\n    }\n}\n`],
    [
      'kt',
      settingsGradle,
      `allprojects {\n    repositories {\n${line}        google()\n    }\n}\n`,
    ],
  ]) {
    withProjectRoot((root) => {
      // The settings script is on disk from an earlier prebuild, so the
      // build script's mod, which runs first, reads its mode.
      writeFileSync(join(root, language === 'kt' ? 'settings.gradle.kts' : 'settings.gradle'), settings);
      const state = run(loadDevPlugin()(fresh(), { repositories: false }), {
        projectRoot: root,
        language,
        settingsGradle: settings,
        buildGradle: build,
      });
      pending.push(state.finalized);
      states.push(state);
    });
  }
  await Promise.all(pending);
  for (const state of states) {
    assert.doesNotMatch(state.buildGradle, /mavenLocal/, state.buildGradle);
    assert.match(state.settingsGradle, /repositories \{\n {8}mavenLocal\(\) \/\/ @xybrid\/react-native example/);
  }
});

test('the example stops on a settings mode it cannot read even when the shared plugin leaves the scripts alone', () => {
  const settingsGradle =
    "def mode = RepositoriesMode.PREFER_SETTINGS\ndependencyResolutionManagement {\n    repositoriesMode.set(mode)\n    repositories {\n        google()\n    }\n}\n";
  assert.throws(
    () => run(loadDevPlugin()(fresh(), { repositories: false }), { settingsGradle, buildGradle: BUILD_GRADLE }),
    /set the plugin option repositoriesMode/i,
  );
  // The option settles it.
  const state = run(loadDevPlugin()(fresh(), { repositories: false, repositoriesMode: 'PREFER_SETTINGS' }), {
    settingsGradle,
    buildGradle: BUILD_GRADLE,
  });
  assert.match(state.settingsGradle, /repositories \{\n {8}mavenLocal\(\)/);
});
