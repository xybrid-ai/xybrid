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

function loadPlugin() {
  return withFakeModules(() => {
    delete require.cache[require.resolve('../plugin')];
    return require('../plugin');
  });
}

function loadDevPlugin() {
  return withFakeModules(() => {
    delete require.cache[require.resolve('../plugin')];
    delete require.cache[require.resolve('../example/plugins/withXybridDevAndroid')];
    return require('../example/plugins/withXybridDevAndroid');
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
// are "written" to projectRoot (when given) so they can read them back.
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
        writeFileSync(join(projectRoot, 'settings.gradle'), state.settingsGradle);
        writeFileSync(join(projectRoot, 'build.gradle'), state.buildGradle);
        mod({ modRequest });
        state.settingsGradle = readFileSync(join(projectRoot, 'settings.gradle'), 'utf8');
        state.buildGradle = readFileSync(join(projectRoot, 'build.gradle'), 'utf8');
      } else {
        mod({ modRequest });
      }
    }
  }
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
  assert.match(state.buildGradle, /repositories end\n {8}google\(\); mavenCentral\(\) \} \}/);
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
  assert.equal(off.buildGradle, `allprojects { repositories {\n        google(); mavenCentral() } }\n`);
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
    assert.match(buildGradle, /mavenLocal\(\) \/\/ @xybrid\/react-native example: working-tree SDK first\n {6}google\(\) \} \}/);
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

test('the example keeps its mavenLocal() line when a later mod puts a comment before repositories', () => {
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
    assert.match(state.buildGradle, /\/\/ host note\n {2}ext\.answer = 42\n {2}repositories \{\n {6}mavenLocal\(\)/);
    assert.equal((state.buildGradle.match(/mavenLocal\(\)/g) || []).length, 1);
    const allprojects = state.buildGradle.slice(state.buildGradle.indexOf('allprojects'));
    assert.ok(allprojects.indexOf('mavenLocal()') < allprojects.indexOf('maven.xybrid.dev/releases'));
    assertGradleScriptIntact(state.buildGradle);
  });
  // No allprojects repositories block at all: the file is left alone.
  const dev = loadDevPlugin();
  const line = '  mavenLocal() // @xybrid/react-native example: working-tree SDK first\n';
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
  assert.match(local.buildGradle, /repositories \{\n {6}mavenLocal\(\)/);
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
