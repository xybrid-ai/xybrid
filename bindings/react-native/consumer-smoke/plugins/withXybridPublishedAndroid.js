// Consumer-smoke config plugin: uses the published package's opt-in Expo plugin
// when the version under test ships it, and falls back to registering the same
// filtered repository for local runs against older baseline packages.
const { withGradleProperties, withProjectBuildGradle } = require('@expo/config-plugins');

function fallback(config) {
  config = withGradleProperties(config, (cfg) => {
    const key = 'android.minSdkVersion';
    const existing = cfg.modResults.find((item) => item.type === 'property' && item.key === key);
    if (!existing) {
      cfg.modResults.push({ type: 'property', key, value: '29' });
    } else if (!(Number.parseInt(existing.value, 10) >= 29)) {
      existing.value = '29';
    }
    return cfg;
  });
  return withProjectBuildGradle(config, (cfg) => {
    if (cfg.modResults.language !== 'groovy') return cfg;
    if (cfg.modResults.contents.includes('maven.xybrid.dev/releases')) return cfg;
    const block = `    maven {
          url = uri("https://maven.xybrid.dev/releases")
          content { includeGroup("ai.xybrid") }
      }
`;
    cfg.modResults.contents = cfg.modResults.contents.replace(
      /allprojects\s*\{\s*repositories\s*\{/,
      (match) => `${match}\n${block}`,
    );
    return cfg;
  });
}

module.exports = function withXybridPublishedAndroid(config, options) {
  try {
    return require('@xybrid/react-native/plugin')(config, options);
  } catch (error) {
    if (error && error.code === 'MODULE_NOT_FOUND' && /@xybrid\/react-native\/plugin/.test(String(error.message))) {
      return fallback(config);
    }
    throw error;
  }
};
