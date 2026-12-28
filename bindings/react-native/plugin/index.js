// Opt-in Expo config plugin for @xybrid/react-native on Android.
//
// It supplies the two host-level Android settings the React Native library
// itself deliberately does not declare:
//
//   * API 29 (Android 10) minimum via android.minSdkVersion;
//   * the filtered Xybrid preview repository when a preview is selected, so
//     only ai.xybrid is resolved from it. Releases come from Maven Central,
//     which React Native apps already use, and need no repository. The
//     includeStable option adds the Xybrid release repository, a fallback
//     that is not live;
//   * an optional exact Kotlin preview version, written as the
//     `xybridKotlinPreview` Gradle property. The committed production pin is
//     never edited.
//
// It follows the host's repository mode. It lexes android/settings.gradle(.kts)
// (lexGradle: comments, every Groovy and Kotlin string form and `${…}`
// templates are not code) and reads its plain repositoriesMode assignments in
// order, through straight-line code and if/else branches. When the mode is
// reached any other way (a closure, loop, when, function, getter, alias or
// variable), or a branch or early return can leave a different mode, it stops
// and asks for the repositoriesMode option instead of guessing; so does a
// script it cannot lex for certain (a Groovy slashy string, for one), which
// gets a block of the plugin's own at its end. Every edit is re-lexed and
// refused if it changes how the original text reads. With
// dependencyResolutionManagement in PREFER_SETTINGS or FAIL_ON_PROJECT_REPOS
// mode, the repository goes into android/settings.gradle only. In
// PREFER_PROJECT mode (Gradle's default), a project that declares
// repositories ignores the settings ones, and React Native's Gradle plugin
// gives every project repositories, so it goes into settings and into
// build.gradle's allprojects repositories. Without
// dependencyResolutionManagement it goes into android/build.gradle's
// allprojects repositories. After every other mod has run, a finalized mod
// checks the written files and repairs the placement if a later mod changed
// the settings script's mode (Expo runs build.gradle mods before
// settings.gradle mods by default). The edits are wrapped in managed `//`
// comment markers (valid in Groovy and Kotlin DSL scripts), so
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
      `withXybridAndroid: repositoriesMode must be one of ${[...REPOSITORIES_MODES].join(', ')}, ` +
        `got '${repositoriesMode}'`,
    );
  }
  const includeStable = opts.includeStable === true;
  return {
    repositoriesMode,
    preview,
    minSdkVersion: Math.max(MIN_SDK, requestedMinSdk),
    // With nothing to add, the plugin never has to understand the Gradle
    // scripts: it only removes blocks an earlier prebuild added.
    repositories: opts.repositories !== false && (includeStable || previewRepository),
    includeStable,
    includePreviewRepository: previewRepository,
  };
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Removes the managed lines, from a begin marker's line through the next end
// marker's line and its line break, where both markers are comments (marker
// text inside a host string stays). That undoes every insertion byte for
// byte, except that code or a block comment the plugin moved off a brace's
// line (`repositories { google() }`) keeps its own line, and a script that
// had no final line break keeps the one an appended block gave it. A begin
// marker never pairs across another one, so a stray marker line in the
// host's code cannot take the code after it along.
function stripManagedBlock(text, language = 'groovy') {
  const begin = `[ \\t]*${escapeRegExp(BEGIN_MARKER)}`;
  const pattern = new RegExp(
    `(?<=^|\\n)${begin}[^\\n]*\\n(?:(?!${begin})[^\\n]*\\n)*?[ \\t]*${escapeRegExp(END_MARKER)}` +
      '[^\\r\\n]*(?:\\r?\\n|$)',
    'g',
  );
  if (!text.includes(BEGIN_MARKER)) return text;
  const comments = new Set(lexGradle(text, language).comments.map(([start]) => start));
  return text.replace(pattern, (region, offset) => {
    const opening = offset + region.indexOf(BEGIN_MARKER);
    const closing = offset + region.lastIndexOf(END_MARKER);
    return comments.has(opening) && comments.has(closing) ? '' : region;
  });
}

// The script's line ending, so inserted lines match the lines around them.
const lineEnding = (text) => (text.includes('\r\n') ? '\r\n' : '\n');

// Words after which a Groovy `/` opens a slashy string instead of dividing:
// keywords that take an operand. Any other word ends an operand, as do string
// literals and closing brackets (the rule of Groovy's own lexer).
const SLASHY_AFTER = new Set([
  'as', 'assert', 'case', 'def', 'default', 'do', 'else', 'final', 'for', 'if', 'in', 'instanceof',
  'new', 'return', 'switch', 'throw', 'var', 'while', 'yield',
]);
// Multi-character operators, longest first; any other character is its own token.
const OPERATORS = [
  '==~', '...', '..<', '?.', '?:', '->', '::', '..', '==', '!=', '<=', '>=', '&&', '||', '++', '--', '+=', '-=', '*=',
  '/=', '%=', '=~',
];
// Identifier characters of both languages: Unicode letters, digits and marks,
// and, as in Java identifiers, currency symbols, connector punctuation and
// format characters (but not a byte order mark).
const WORD = /(?:(?!\uFEFF)[\p{L}\p{N}\p{M}\p{Sc}\p{Pc}\p{Cf}])+/uy;
const IDENTIFIER_START = /[\p{L}_]/u;

function slashyAllowed(previous) {
  if (previous === null || previous.type === 'nl') return true;
  if (previous.type === 'string') return false;
  if (previous.type === 'word') return !previous.quoted && SLASHY_AFTER.has(previous.value);
  return ![')', ']', '}', '++', '--'].includes(previous.value);
}

// Lexes a Gradle script, Groovy or (language 'kt') Kotlin, into
//   code:   the text with every comment and string literal replaced by spaces
//           (line breaks kept), so an index still points at the same
//           character of the original text and a block name, brace or
//           constant inside a comment or string is never read as code;
//   tokens: the code's words ({ quoted } for a Kotlin `backtick` name, never
//           a keyword), string literals ({ value } is the literal's text, or
//           null when it interpolates), punctuation and line breaks;
//   ambiguous: true when the reading rests on Groovy rules the plugin cannot
//           be sure of: a /slashy/ or $/dollar-slashy/$ string, a `/` where
//           Groovy could open one (it closes at whatever `/` comes next, so
//           an edit can change the code before it), or a lone carriage return
//           (a line break to both languages).
// It follows both languages' lexers: '…', "…", triple-quoted strings (Kotlin
// raw strings take no escapes; Kotlin $$"…" strings need $$ for a template),
// Groovy /slashy/ and $/dollar-slashy/$ strings (a `/` opens one only where
// Groovy's lexer allows it, and is a division when it cannot close),
// `${…}` templates holding code and nested strings, backslash line
// continuations, and Kotlin's nested block comments. A one-line literal left
// open stops at its line end.
function lexGradle(text, language = 'groovy') {
  const kotlin = language === 'kt';
  const { length } = text;
  const code = text.split('');
  const tokens = [];
  // [start, end) of every comment, which `code` blanks.
  const comments = [];
  let ambiguous = /\r(?!\n)/.test(text);
  const blank = (from, to) => {
    for (let index = from; index < to; index += 1) if (code[index] !== '\n') code[index] = ' ';
  };
  // Length of the line break at index (\n or \r\n), or 0.
  const lineBreak = (index) => {
    if (text[index] === '\n') return 1;
    return text[index] === '\r' && text[index + 1] === '\n' ? 2 : 0;
  };

  function commentEnd(start) {
    if (text[start + 1] === '/') {
      const end = text.indexOf('\n', start);
      return end === -1 ? length : end;
    }
    if (!kotlin) {
      const end = text.indexOf('*/', start + 2);
      return end === -1 ? length : end + 2;
    }
    let depth = 1;
    let index = start + 2;
    while (index < length && depth > 0) {
      if (text[index] === '/' && text[index + 1] === '*') {
        depth += 1;
        index += 2;
      } else if (text[index] === '*' && text[index + 1] === '/') {
        depth -= 1;
        index += 2;
      } else {
        index += 1;
      }
    }
    return index;
  }

  // The index after a Kotlin `backtick` name opened at start, which cannot
  // span lines (an unclosed one stops at its line end).
  function backtickEnd(start) {
    let index = start + 1;
    while (index < length && text[index] !== '`' && !lineBreak(index) && text[index] !== '\r') index += 1;
    return text[index] === '`' ? index + 1 : index;
  }

  // At a run of `$` in a string that takes templates (`dollars` of them open
  // one), the index after the template it starts, or after the run when it
  // starts none.
  function skipDollars(index, dollars) {
    let run = 0;
    while (text[index + run] === '$') run += 1;
    const last = index + run - 1;
    if (run >= dollars && text[last + 1] === '{') return Math.min(scan(last + 2, false) + 1, length);
    if (run >= dollars && IDENTIFIER_START.test(text[last + 1] || '')) return last + 1;
    // Kotlin's "$`name`" names a backtick identifier.
    if (kotlin && run >= dollars && text[last + 1] === '`') {
      const close = backtickEnd(last + 1);
      if (text[close - 1] === '`') return close;
    }
    return -(index + run);
  }

  // A '…', "…", '''…''' or """…""" literal whose first quote is at start.
  function quoted(start, dollars = 1) {
    const quote = text[start];
    const triple = text[start + 1] === quote && text[start + 2] === quote;
    const from = start + (triple ? 3 : 1);
    const templates = quote === '"';
    const escapes = !(kotlin && triple);
    let interpolated = false;
    let index = from;
    while (index < length) {
      const char = text[index];
      if (escapes && char === '\\') {
        index += 1 + Math.max(lineBreak(index + 1), 1);
        continue;
      }
      if (templates && char === '$') {
        const after = skipDollars(index, dollars);
        if (after >= 0) interpolated = true;
        index = Math.abs(after);
        continue;
      }
      if (triple && text.startsWith(quote.repeat(3), index)) {
        let end = index + 3;
        // A closing triple quote is the last three quotes of a run, in both
        // languages: """say "hi"""" is `say "hi"`.
        while (text[end] === quote) end += 1;
        return { end, value: interpolated ? null : text.slice(from, end - 3) };
      }
      if (!triple && char === quote) return { end: index + 1, value: interpolated ? null : text.slice(from, index) };
      if (!triple && lineBreak(index)) return { end: index, value: null };
      index += 1;
    }
    return { end: length, value: null };
  }

  // A Groovy /slashy/ (or $/dollar-slashy/$) string at start, or null when it
  // cannot close, which makes Groovy read the `/` as a division. When the
  // escapes leave it open, Groovy closes it at the escape's slash instead
  // (`$/^\d+$/$`, `/a\/`).
  function slashy(start, dollar) {
    const from = start + (dollar ? 2 : 1);
    for (const honorEscapes of [true, false]) {
      let interpolated = false;
      let index = from;
      while (index < length) {
        const char = text[index];
        const escape = dollar
          ? char === '$' && (text[index + 1] === '$' || text[index + 1] === '/')
          : char === '\\' && text[index + 1] === '/';
        if (escape && honorEscapes) {
          index += 2;
          continue;
        }
        if (dollar ? char === '/' && text[index + 1] === '$' : char === '/') {
          return { end: index + (dollar ? 2 : 1), value: interpolated ? null : text.slice(from, index) };
        }
        if (char === '$' && !(dollar && text[index + 1] === '/')) {
          const after = skipDollars(index, 1);
          if (after >= 0) interpolated = true;
          index = Math.abs(after);
          continue;
        }
        index += 1;
      }
    }
    return null;
  }

  // Scans code from start. At the top level (emit) it records tokens and runs
  // to the end; inside a `${` template it returns the index of the `}` that
  // closes the template.
  function scan(start, emit) {
    const open = [];
    let previous = null;
    const push = (token) => {
      previous = token;
      if (emit) tokens.push(token);
    };
    let index = start;
    while (index < length) {
      const char = text[index];
      const next = text[index + 1];
      if (char === '\n') {
        const token = { type: 'nl', value: '\n', start: index, end: index + 1 };
        // Groovy's lexer hides line breaks inside ( ) and [ ].
        if (open.length > 0 && open[open.length - 1] !== '{') {
          if (emit) tokens.push(token);
        } else {
          push(token);
        }
        index += 1;
        continue;
      }
      if (!kotlin && char === '\\' && lineBreak(index + 1)) {
        index += 1 + lineBreak(index + 1);
        continue;
      }
      if (/\s/.test(char)) {
        index += 1;
        continue;
      }
      if (char === '/' && (next === '/' || next === '*')) {
        const end = commentEnd(index);
        comments.push([index, end]);
        blank(index, end);
        index = end;
        continue;
      }
      let literal = null;
      if (char === '"' || char === "'") {
        literal = quoted(index);
      } else if (kotlin && char === '$') {
        let run = 0;
        while (text[index + run] === '$') run += 1;
        if (text[index + run] === '"') literal = quoted(index + run, run);
      } else if (!kotlin && char === '$' && next === '/') {
        ambiguous = true;
        literal = slashy(index, true);
      } else if (!kotlin && char === '/' && slashyAllowed(previous)) {
        ambiguous = true;
        literal = slashy(index, false);
      }
      if (literal) {
        blank(index, literal.end);
        push({ type: 'string', value: literal.value, start: index, end: literal.end });
        index = literal.end;
        continue;
      }
      if (kotlin && char === '`') {
        const end = backtickEnd(index);
        const value = text.slice(index + 1, text[end - 1] === '`' ? end - 1 : end);
        // Only the name's identifier characters stay in code, so a brace or
        // quote in it is never read as one.
        for (let at = index; at < end; at += 1) {
          WORD.lastIndex = at;
          if (text[at] === '`' || !WORD.test(text)) code[at] = ' ';
        }
        push({ type: 'word', value, quoted: true, start: index, end });
        index = end;
        continue;
      }
      WORD.lastIndex = index;
      const word = WORD.exec(text);
      if (word) {
        push({ type: 'word', value: word[0], start: index, end: index + word[0].length });
        index += word[0].length;
        continue;
      }
      if (char === '(' || char === '[' || char === '{') open.push(char);
      if (char === ')' || char === ']' || char === '}') {
        if (char === '}' && !emit && open.length === 0) return index;
        open.pop();
      }
      const operator = OPERATORS.find((candidate) => text.startsWith(candidate, index)) || char;
      push({ type: 'punct', value: operator, start: index, end: index + operator.length });
      index += operator.length;
    }
    return length;
  }

  scan(0, true);
  return { code: code.join(''), tokens, ambiguous, comments, language: kotlin ? 'kt' : 'groovy' };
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

const normalizeUrl = (value) => value.trim().replace(/\/+$/, '');

// The URLs written as plain string literals inside `block` (a repository
// declared elsewhere in the file, in a comment or through a template does not
// count).
function repositoryUrls(tokens, block) {
  const urls = new Set();
  for (const token of tokens) {
    if (token.type === 'string' && token.value !== null && token.start > block.open && token.start < block.close) {
      urls.add(normalizeUrl(token.value));
    }
  }
  return urls;
}

// The maven blocks the options ask for that `present` (the URLs the target
// repositories block already declares) lacks.
function repositoryBlocks(present, options, indent) {
  const blocks = [];
  if (options.includeStable && !present.has(STABLE_REPOSITORY)) {
    blocks.push(mavenBlock(STABLE_REPOSITORY, indent));
  }
  if (options.includePreviewRepository && !present.has(PREVIEW_REPOSITORY)) {
    blocks.push(mavenBlock(PREVIEW_REPOSITORY, indent));
  }
  return blocks;
}

// The lines between the markers, joined by \n, or '' when there are none.
function managedLines(lines, indent) {
  if (lines.length === 0) return '';
  return [`${indent}${BEGIN_MARKER}`, ...lines, `${indent}${END_MARKER}`].join('\n');
}

function managedRepositoriesBlock(present, options, indent) {
  return managedLines(repositoryBlocks(present, options, indent), indent);
}

// A new `names[0] { names[1] { …repositories… } }` block at indent, inside the
// markers, so stripping removes the whole block and restores the script.
function managedWrapper(names, options, indent) {
  const level = (depth) => `${indent}${'    '.repeat(depth)}`;
  const blocks = repositoryBlocks(new Set(), options, level(names.length));
  if (blocks.length === 0) return '';
  const opens = names.map((name, depth) => `${level(depth)}${name} {`);
  const closes = names.map((_, depth) => `${level(depth)}}`).reverse();
  return managedLines([...opens, ...blocks, ...closes], indent);
}

// Finds the brace matching the `{` at openIndex in lexed code (comments and
// strings already blanked), or -1.
function findMatchingBrace(code, openIndex) {
  let depth = 0;
  for (let index = openIndex; index < code.length; index += 1) {
    if (code[index] === '{') depth += 1;
    if (code[index] === '}') {
      depth -= 1;
      if (depth === 0) return index;
    }
  }
  return -1;
}

// Finds `name {` in a lexed script (lexGradle) and returns the indexes of its
// braces, or null: a block that begins a statement at the top level of the
// script, or directly inside `outer` (not in a block nested in it, such as an
// `afterEvaluate`, and not the braceless body of an `if`, `else` or loop).
function findBlock(lexed, name, outer = null) {
  const { code, tokens } = lexed;
  const start = outer ? outer.open + 1 : 0;
  const end = outer ? outer.close : code.length;
  // Groovy attaches a `{` on the next line to the call; Kotlin never runs a
  // lambda that starts a line of its own.
  const gap = lexed.language === 'kt' ? '[ \\t]*' : '\\s*';
  const pattern = new RegExp(`\\b${name}${gap}\\{`, 'g');
  pattern.lastIndex = start;
  let depth = 0;
  let scanned = start;
  for (let match = pattern.exec(code); match && match.index < end; match = pattern.exec(code)) {
    for (; scanned < match.index; scanned += 1) {
      if (code[scanned] === '{') depth += 1;
      if (code[scanned] === '}') depth -= 1;
    }
    if (depth !== 0) continue;
    const at = match.index;
    const index = tokens.findIndex(
      (token) => token.type === 'word' && (token.start === at || (token.quoted && token.start + 1 === at)),
    );
    if (index === -1 || !beginsStatement(tokens, index)) continue;
    const open = match.index + match[0].length - 1;
    const close = findMatchingBrace(code, open);
    if (close === -1 || close > end) return null;
    return { open, close };
  }
  return null;
}

// Words that cannot name a closure parameter: Groovy's reserved words and
// Kotlin's hard keywords.
const GROOVY_RESERVED = new Set([
  'assert', 'break', 'case', 'catch', 'class', 'const', 'continue', 'default', 'do', 'else', 'enum', 'extends',
  'false', 'finally', 'for', 'goto', 'if', 'implements', 'import', 'instanceof', 'interface', 'new', 'null',
  'package', 'return', 'super', 'switch', 'this', 'throw', 'throws', 'true', 'try', 'while',
]);
const KOTLIN_HARD_KEYWORDS = new Set([
  'as', 'break', 'class', 'continue', 'do', 'else', 'false', 'for', 'fun', 'if', 'in', 'interface', 'is', 'null',
  'object', 'package', 'return', 'super', 'this', 'throw', 'true', 'try', 'typealias', 'typeof', 'val', 'var',
  'when', 'while',
]);
// Modifiers Groovy takes before a closure parameter.
const GROOVY_MODIFIERS = new Set([
  'def', 'var', 'final', 'public', 'protected', 'private', 'static', 'abstract', 'strictfp', 'transient',
  'volatile', 'native', 'synchronized',
]);

// Where the parameter list of the closure whose `{` is tokens[open] ends:
// the index of its `->`, -1 when the closure has none, or null when the
// plugin cannot tell. Both languages read the start of a closure as
// parameters whenever it fits their grammar, so this follows it:
//   Groovy  `{ p ->`, `{ Project p ->`, `{ org.gradle.api.Project p ->`,
//           `{ Map<String, ?> m ->`, `{ final String... a ->`, `{ @A int[] a ->`,
//           `{ a,\n b ->`, `{ p\n ->`, `{ a = 1, b = [x] ->` (a default value);
//   Kotlin  `{ p ->`, `{ a: Int, b ->`, `{ (k, v): Map.Entry<K, V> ->`, `{ _, x, ->`.
// Code that cannot start a parameter list starts the closure's code:
// `ext.id = (String x) -> x`, `(a, b) -> a` (a Groovy lambda), `println x`,
// Kotlin `val pick: (String) -> String = { it }` or `@Suppress("x") foo()`.
// The plugin does not follow Groovy's expression grammar, so a default
// value other than a one-line chain of names, literals, calls and brackets
// (`a = c ? null : () -> 1` is a statement), and any form it does not
// model, read as parameters only if an arrow follows in the closure: null
// then, -1 when no arrow does. A Kotlin function type in a parameter is null.
function closureArrow(tokens, open, language = 'groovy') {
  const kotlin = language === 'kt';
  const UNSURE = null;
  const FAIL = false;
  // A form the plugin does not model: parameters only if an arrow follows.
  const SOFT = 'soft';
  let at = open + 1;
  const skipBreaks = () => {
    while (at < tokens.length && tokens[at].type === 'nl') at += 1;
  };
  const nextCode = (index) => {
    let next = index;
    while (next < tokens.length && tokens[next].type === 'nl') next += 1;
    return next;
  };
  // Whether a `->` outside brackets follows tokens[from] in the closure.
  const arrowLater = (from) => {
    let depth = 0;
    for (let index = from; index < tokens.length; index += 1) {
      const token = tokens[index];
      if (token.type !== 'punct') continue;
      if (['(', '[', '{'].includes(token.value)) depth += 1;
      else if ([')', ']', '}'].includes(token.value) && (depth -= 1) < 0) return false;
      else if (depth === 0 && token.value === '->') return true;
    }
    return false;
  };
  // Groovy takes line breaks after the `{` or a `,` and before the `->`
  // only; Kotlin anywhere in the list.
  const lineBreakBeforeArrow = () => {
    if (tokens[at] === undefined || tokens[at].type !== 'nl') return;
    const resume = at;
    skipBreaks();
    if (!kotlin && !isPunct(tokens[at], '->')) at = resume;
  };
  const name = (token) =>
    token !== undefined &&
    token.type === 'word' &&
    (kotlin ? !KOTLIN_HARD_KEYWORDS.has(token.value) || token.quoted : !token.quoted && !GROOVY_RESERVED.has(token.value));
  // Skips the balanced `(…)` at tokens[at].
  const skipParens = () => {
    let depth = 0;
    for (; at < tokens.length; at += 1) {
      if (isPunct(tokens[at], '(')) depth += 1;
      if (isPunct(tokens[at], ')') && (depth -= 1) === 0) {
        at += 1;
        return true;
      }
    }
    return false;
  };
  // Type arguments `<…>`: names, `.`, `,`, `?`, `*`, `[]`, nested `<…>`,
  // `extends` / `super` (Groovy) and `in` / `out` (Kotlin), line breaks.
  const typeArguments = () => {
    let depth = 0;
    for (; at < tokens.length; at += 1) {
      const token = tokens[at];
      if (token.type === 'nl') continue;
      if (isPunct(token, '<')) depth += 1;
      else if (isPunct(token, '>')) {
        depth -= 1;
        if (depth === 0) {
          at += 1;
          return true;
        }
      } else if (token.type === 'word') {
        if (!token.quoted && !['extends', 'super', 'in', 'out'].includes(token.value) && !name(token)) return SOFT;
      } else if (!(token.type === 'punct' && ['.', ',', '?', '*', '[', ']'].includes(token.value))) {
        if (kotlin && token.type === 'punct' && ['(', ')', '->'].includes(token.value)) return UNSURE;
        return SOFT;
      }
    }
    return SOFT;
  };
  // A type: a dotted name with type arguments, then Groovy `[]` dimensions or
  // Kotlin `?` marks. A Kotlin function or parenthesized type is unsure.
  const type = () => {
    if (kotlin) {
      if (isWord(tokens[at], 'suspend') && !tokens[at].quoted) {
        at += 1;
        skipBreaks();
      }
      if (isPunct(tokens[at], '(')) return UNSURE;
    }
    for (;;) {
      if (!name(tokens[at])) return FAIL;
      at += 1;
      if (isPunct(tokens[at], '<')) {
        const args = typeArguments();
        if (args !== true) return args;
      }
      if (!isPunct(tokens[at], '.')) break;
      at += 1;
    }
    if (kotlin) {
      while (isPunct(tokens[at], '?')) at += 1;
    } else {
      while (isPunct(tokens[at], '[') && isPunct(tokens[at + 1], ']')) at += 2;
    }
    return true;
  };
  // A Groovy default value, up to a `,` or the `->` outside brackets: true
  // for a one-line dotted chain of names and literals with `[…]` / `{…}`
  // parts (`'a'`, `x.y`, `[1, 2]`, `{ it }`); anything else is an expression
  // the plugin does not read (an operator, a command expression, a line
  // break, or a `(…)` before the arrow, which may hold a lambda's
  // parameters: `a = foo (x) -> x`, `a = -() -> 1`) and decides nothing by
  // itself.
  const defaultValue = () => {
    const first = at;
    let depth = 0;
    let simple = true;
    let last = null;
    for (; at < tokens.length; at += 1) {
      const token = tokens[at];
      if (token.type === 'nl') {
        if (depth > 0) continue;
        if (isPunct(tokens[nextCode(at)], '->')) break;
        return SOFT;
      }
      if (depth === 0 && token.type !== 'punct') {
        // Two operands in a row: a command expression (`foo bar`, `x in y`).
        if (last !== null && last.type !== 'punct') simple = false;
      }
      if (token.type === 'punct') {
        if (['(', '[', '{'].includes(token.value)) {
          depth += 1;
        } else if ([')', ']', '}'].includes(token.value)) {
          if ((depth -= 1) < 0) return FAIL;
        } else if (depth === 0) {
          if (token.value === '->' || token.value === ',') break;
          if (token.value === ';') return FAIL;
          const unary = at === first && ['-', '+', '!', '~'].includes(token.value);
          if (!unary && !['.', '?.'].includes(token.value)) simple = false;
        }
      }
      if (depth === 0 || (depth === 1 && token.type === 'punct' && ['(', '[', '{'].includes(token.value))) last = token;
    }
    if (at >= tokens.length || at === first) return FAIL;
    return simple && !isPunct(last, ')') ? true : SOFT;
  };
  const groovyParameter = () => {
    for (;;) {
      if (isPunct(tokens[at], '@')) {
        at += 1;
        if (!name(tokens[at])) return SOFT;
        at += 1;
        while (isPunct(tokens[at], '.') && name(tokens[at + 1])) at += 2;
        const resume = at;
        skipBreaks();
        if (isPunct(tokens[at], '(')) {
          if (!skipParens()) return SOFT;
        } else {
          at = resume;
        }
        skipBreaks();
        continue;
      }
      const token = tokens[at];
      if (isWord(token) && !token.quoted && GROOVY_MODIFIERS.has(token.value)) {
        // A modifier's word names the parameter when nothing else does: `var ->`.
        const next = tokens[nextCode(at + 1)];
        if (isPunct(next, '->') || isPunct(next, ',') || isPunct(next, '=')) break;
        at += 1;
        skipBreaks();
        continue;
      }
      break;
    }
    // [type] ['...'] name: a lone name is the parameter's; a type needs one.
    if (isPunct(tokens[at], '...')) {
      at += 1;
      if (!name(tokens[at])) return FAIL;
      at += 1;
    } else {
      const start = at;
      const typed = type();
      if (typed !== true) return typed;
      const simple = at === start + 1;
      if (isPunct(tokens[at], '...')) {
        at += 1;
        if (!name(tokens[at])) return FAIL;
        at += 1;
      } else if (name(tokens[at])) {
        at += 1;
      } else if (!simple) {
        return FAIL;
      }
    }
    const resume = at;
    skipBreaks();
    if (isPunct(tokens[at], '=')) {
      at += 1;
      skipBreaks();
      return defaultValue();
    }
    at = resume;
    return true;
  };
  // Kotlin tries a parameter list only when the closure starts with a name
  // or a `(` (destructuring), and reads it as one when the grammar fits.
  const kotlinParameter = () => {
    if (isPunct(tokens[at], '(')) {
      at += 1;
      for (;;) {
        skipBreaks();
        if (isPunct(tokens[at], ')')) break;
        if (!name(tokens[at])) return FAIL;
        at += 1;
        skipBreaks();
        if (isPunct(tokens[at], ':')) {
          at += 1;
          skipBreaks();
          const typed = type();
          if (typed !== true) return typed;
          skipBreaks();
        }
        if (isPunct(tokens[at], ',')) at += 1;
        else if (!isPunct(tokens[at], ')')) return FAIL;
      }
      at += 1;
    } else if (name(tokens[at])) {
      at += 1;
    } else {
      return FAIL;
    }
    skipBreaks();
    if (isPunct(tokens[at], ':')) {
      at += 1;
      skipBreaks();
      const typed = type();
      return typed === FAIL ? SOFT : typed;
    }
    return true;
  };

  skipBreaks();
  if (isPunct(tokens[at], '->')) return at;
  for (;;) {
    const parameter = kotlin ? kotlinParameter() : groovyParameter();
    if (parameter === UNSURE) return UNSURE;
    if (parameter === SOFT) return arrowLater(at) ? UNSURE : -1;
    if (parameter !== true) return -1;
    lineBreakBeforeArrow();
    if (isPunct(tokens[at], '->')) return at;
    if (!isPunct(tokens[at], ',')) return -1;
    at += 1;
    skipBreaks();
    // Kotlin takes a trailing comma.
    if (kotlin && isPunct(tokens[at], '->')) return at;
  }
}

// Tokens a Groovy statement can start with that never join the line before.
const GROOVY_STATEMENT_PUNCT = new Set(['(', '[', '-', '+', '!', '~', '++', '--', '@', ';', '}']);

// Whether Groovy would join the code starting at tokens[index] to a call
// that ends on the line before it, as the added lines do: a closure
// (`{ … }`) or a lambda (`(a, b) -> …`) becomes the call's last argument, and
// a binary operator continues its expression.
function groovyAttaches(tokens, index) {
  const token = tokens[index];
  if (token === undefined || token.type !== 'punct') return false;
  if (!GROOVY_STATEMENT_PUNCT.has(token.value)) return true;
  if (token.value !== '(') return false;
  let depth = 0;
  for (let at = index; at < tokens.length; at += 1) {
    if (isPunct(tokens[at], '(')) depth += 1;
    if (isPunct(tokens[at], ')') && (depth -= 1) === 0) {
      let next = at + 1;
      while (next < tokens.length && tokens[next].type === 'nl') next += 1;
      return isPunct(tokens[next], '->');
    }
  }
  return false;
}

// Inserts the lines of `insertion` (joined by \n) after the `{` at openIndex
// of a lexed script, or after the closure's parameter list
// (`repositories { handler ->`), as whole lines in the script's line ending:
// after that line when nothing but a comment that ends on it follows, so
// stripping restores the line. Returns null where Groovy would read the
// code after the added lines differently, or where the closure's parameter
// list cannot be read for certain.
function insertAfterBrace(text, lexed, openIndex, insertion, indent) {
  const eol = lineEnding(text);
  const lines = insertion.replace(/\n/g, eol);
  const { tokens } = lexed;
  const open = tokens.findIndex((token) => token.start === openIndex);
  const arrow = open === -1 ? -1 : closureArrow(tokens, open, lexed.language);
  if (arrow === null) return null;
  const anchor = arrow === -1 ? openIndex + 1 : tokens[arrow].end;
  const firstIndex = tokens.findIndex((token) => token.start >= anchor && token.type !== 'nl');
  if (lexed.language !== 'kt' && groovyAttaches(tokens, firstIndex)) return null;
  const newline = text.indexOf('\n', anchor);
  const lineEnd = newline === -1 ? text.length : newline;
  const onLine = tokens.filter((token) => token.start >= anchor && token.start < lineEnd && token.type !== 'nl');
  // A block comment that runs on past the line (`repositories { /* note`)
  // would hold lines added after the line break.
  const commentRunsOn = lexed.comments.some(([start, end]) => start < newline && end > newline);
  if (onLine.length === 0 && newline !== -1 && !commentRunsOn) {
    return `${text.slice(0, newline + 1)}${lines}${eol}${text.slice(newline + 1)}`;
  }
  // Code or a comment that runs on follows the brace on its line (a one-line
  // `repositories { google() }`): move it to its own line so it never ends up
  // after the end marker's comment or around the added lines, indented like
  // the block so later prebuilds produce the same text.
  return `${text.slice(0, anchor)}${eol}${lines}${eol}${indent}${text.slice(anchor).replace(/^[ \t]*/, '')}`;
}

// Appends a block as whole lines after the script's last line, so stripping
// it gives the script back byte for byte. A script without a final line break
// gets one first and keeps it: the block then ends in a line break too, so
// code another plugin appends later never lands in the end marker's comment.
function appendBlock(text, block) {
  if (!block) return text;
  const eol = lineEnding(text);
  const separator = text === '' || text.endsWith('\n') ? '' : eol;
  return `${text}${separator}${block.replace(/\n/g, eol)}${eol}`;
}

// The indentation of the block's first line of code, or for an empty block,
// one level (four spaces) deeper than the line that opens it, so a block the
// plugin filled and later emptied again gets the same text back.
function blockIndent(text, open, close) {
  const indentMatch = /\n([ \t]*)[^\s]/.exec(text.slice(open + 1, close));
  if (indentMatch) return indentMatch[1];
  const lineStart = text.lastIndexOf('\n', open) + 1;
  return `${/^[ \t]*/.exec(text.slice(lineStart, open))[0]}    `;
}

// Adds the managed repositories inside the `{ ... }` block at outer: into its
// own `repositories { }` when it has one that the block always reaches,
// otherwise into a new one as the block's first statement, which a `return`
// later in the block cannot skip (repositories blocks add up). `lexed` is
// lexGradle(text). Returns null when the edit cannot be made safely.
function injectIntoBlock(text, lexed, outer, options) {
  const repositories = findBlock(lexed, 'repositories', outer);
  if (repositories && !returnsBefore(text, lexed, outer.open, repositories.open)) {
    const indent = blockIndent(text, repositories.open, repositories.close);
    const managed = managedRepositoriesBlock(repositoryUrls(lexed.tokens, repositories), options, indent);
    return managed ? insertAfterBrace(text, lexed, repositories.open, managed, indent) : text;
  }
  const indent = blockIndent(text, outer.open, outer.close);
  const managed = managedWrapper(['repositories'], options, indent);
  return managed ? insertAfterBrace(text, lexed, outer.open, managed, indent) : text;
}

const REPOSITORIES_MODES = new Set(['PREFER_PROJECT', 'PREFER_SETTINGS', 'FAIL_ON_PROJECT_REPOS']);
// Repository modes that make Gradle use only the settings repositories.
const SETTINGS_ONLY_MODES = new Set(['PREFER_SETTINGS', 'FAIL_ON_PROJECT_REPOS']);
// A line break does not end a statement after these, or before CONTINUES_BEFORE.
// Tokens that also end complete lines (`x!!`, `as String?`, `Map<K, V>`) are
// left out: a line read as ended too early only makes a value unreadable.
const CONTINUES_AFTER = new Set([
  '=', '.', '?.', ',', '(', '[', '+', '-', '*', '/', '%', '&&', '||', ':', '?:', '->', '==', '!=',
  '<', '<=', '>=', '+=', '-=', '*=', '/=', '%=', '..', '::',
]);
const CONTINUES_BEFORE = new Set(['.', '?.', '?:', '&&', '||']);

// Whether the line ending after tokens[index] continues the expression. A
// `*` after a `.` ends a wildcard import.
function continuesAfter(tokens, index) {
  const token = tokens[index];
  if (token.type !== 'punct' || !CONTINUES_AFTER.has(token.value)) return false;
  return !(token.value === '*' && isPunct(tokens[index - 1], '.'));
}

function modeScope(mode) {
  return SETTINGS_ONLY_MODES.has(mode) ? 'settings' : 'project';
}

const isPunct = (token, value) => token !== undefined && token.type === 'punct' && token.value === value;
const isWord = (token, value) =>
  token !== undefined && token.type === 'word' && (value === undefined || token.value === value);
const union = (a, b) => new Set([...a, ...b]);

function skipLineBreaks(tokens, index, to) {
  let next = index;
  while (next < to && tokens[next].type === 'nl') next += 1;
  return next;
}

// match[i] is the index of the bracket closing the one at i, or tokens.length.
function bracketPairs(tokens) {
  const match = new Array(tokens.length).fill(tokens.length);
  const open = [];
  tokens.forEach((token, index) => {
    if (token.type !== 'punct') return;
    if (token.value === '(' || token.value === '[' || token.value === '{') open.push(index);
    else if ([')', ']', '}'].includes(token.value) && open.length > 0) match[open.pop()] = index;
  });
  return match;
}

// The end (exclusive) of the statement starting at from: a `;`, an `else`, a
// bracket closing the enclosing block, or a line break that does not continue
// the expression.
function statementEnd(tokens, match, from, to) {
  let index = from;
  while (index < to) {
    const token = tokens[index];
    if (token.type === 'punct') {
      if (token.value === '(' || token.value === '[' || token.value === '{') {
        index = Math.min(match[index], to) + 1;
        continue;
      }
      if ([')', ']', '}', ';'].includes(token.value)) return index;
    }
    if (index > from && isWord(token, 'else')) return index;
    if (index > from && token.type === 'nl') {
      let before = index - 1;
      while (before > from && tokens[before].type === 'nl') before -= 1;
      const after = tokens[skipLineBreaks(tokens, index, to)];
      const continues =
        continuesAfter(tokens, before) ||
        (after !== undefined && after.type === 'punct' && CONTINUES_BEFORE.has(after.value));
      if (!continues) return index;
    }
    index += 1;
  }
  return Math.min(index, to);
}

// `a.b.c` as ['a', 'b', 'c'], or null.
function dottedPath(items) {
  if (items.length % 2 === 0) return null;
  for (let index = 0; index < items.length; index += 1) {
    if (index % 2 === 0 ? !isWord(items[index]) : !isPunct(items[index], '.')) return null;
  }
  return items.filter((_, index) => index % 2 === 0).map((token) => token.value);
}

const namesModeType = (path) => path !== null && path[path.length - 1] === 'RepositoriesMode';

// The scope of an assigned value: a mode constant (qualified by
// RepositoriesMode, or imported bare), or RepositoriesMode.valueOf("…") /
// enumValueOf<RepositoriesMode>("…") with a literal name. Anything else (a
// variable, a property, a conditional expression) is 'unknown'.
function assignedScope(expression) {
  let items = expression.filter((token) => token.type !== 'nl');
  while (items.length >= 2 && isPunct(items[0], '(') && isPunct(items[items.length - 1], ')')) {
    let depth = 0;
    let closesAtEnd = true;
    for (let index = 0; index < items.length - 1; index += 1) {
      if (isPunct(items[index], '(')) depth += 1;
      if (isPunct(items[index], ')')) depth -= 1;
      if (depth === 0) closesAtEnd = false;
    }
    if (!closesAtEnd) break;
    items = items.slice(1, -1);
  }
  const path = dottedPath(items);
  if (path !== null) {
    const name = path[path.length - 1];
    const qualified = path.length === 1 || namesModeType(path.slice(0, -1));
    return REPOSITORIES_MODES.has(name) && qualified ? modeScope(name) : 'unknown';
  }
  const count = items.length;
  const call = count >= 4 && isPunct(items[count - 1], ')') && isPunct(items[count - 3], '(');
  if (call && items[count - 2].type === 'string') {
    const name = items[count - 2].value;
    const callee = items.slice(0, count - 3);
    const calleePath = dottedPath(callee);
    const valueOf =
      calleePath !== null &&
      calleePath[calleePath.length - 1] === 'valueOf' &&
      (calleePath.length === 1 || namesModeType(calleePath.slice(0, -1)));
    const enumValueOf =
      callee.length >= 4 &&
      isWord(callee[0], 'enumValueOf') &&
      isPunct(callee[1], '<') &&
      isPunct(callee[callee.length - 1], '>') &&
      namesModeType(dottedPath(callee.slice(2, -1)));
    if ((valueOf || enumValueOf) && REPOSITORIES_MODES.has(name)) return modeScope(name);
  }
  return 'unknown';
}

// When the `repositoriesMode` word at index starts an assignment
// (`repositoriesMode = …`, `.set(…)`, `.value(…)`, Groovy's `.set …`),
// returns { end, scope }; null for a read such as `repositoriesMode.get()`.
function modeAssignment(tokens, match, index, to) {
  const next = skipLineBreaks(tokens, index + 1, to);
  if (isPunct(tokens[next], '=')) {
    const end = statementEnd(tokens, match, next + 1, to);
    return { end, scope: assignedScope(tokens.slice(next + 1, end)) };
  }
  if (!isPunct(tokens[next], '.') && !isPunct(tokens[next], '?.')) return null;
  const nameIndex = skipLineBreaks(tokens, next + 1, to);
  const name = tokens[nameIndex];
  if (!isWord(name) || !(MODE_SETTERS.has(name.value) || MODE_UNMODELED.has(name.value))) return null;
  let end;
  let expression;
  if (isPunct(tokens[nameIndex + 1], '(')) {
    const close = Math.min(match[nameIndex + 1], to);
    end = Math.min(close + 1, to);
    expression = tokens.slice(nameIndex + 2, close);
  } else {
    end = statementEnd(tokens, match, nameIndex + 1, to);
    expression = tokens.slice(nameIndex + 1, end);
  }
  return { end, scope: MODE_UNMODELED.has(name.value) ? 'unknown' : assignedScope(expression) };
}

// Words through which a script reaches the mode, and the property calls that
// only read it.
const MODE_WORDS = new Set([
  'repositoriesMode',
  'getRepositoriesMode',
  'setRepositoriesMode',
  'getDependencyResolutionManagement',
]);
const MODE_READS = new Set(['get', 'getOrNull', 'orNull', 'getOrElse', 'isPresent', 'present']);
const MODE_SETTERS = new Set(['set', 'value', 'assign']);
// Property calls that change the mode in a way the plugin does not model.
const MODE_UNMODELED = new Set(['convention', 'unset', 'unsetConvention']);
// What may qualify a repositoriesMode assignment or a
// dependencyResolutionManagement block the plugin follows.
const QUALIFIERS = new Set(['settings', 'dependencyResolutionManagement', 'this', 'it']);

// The words qualifying the word at index (`settings.dependencyResolutionManagement.`),
// the index of the first, and whether they begin a statement, rather than
// sitting inside an expression such as `strict && repositoriesMode…`.
function statementHead(tokens, index, from) {
  let start = index;
  const qualifiers = [];
  while (
    start - 2 >= from &&
    (isPunct(tokens[start - 1], '.') || isPunct(tokens[start - 1], '?.')) &&
    isWord(tokens[start - 2])
  ) {
    qualifiers.push(tokens[start - 2].value);
    start -= 2;
  }
  const result = (starts) => ({ starts, start, qualified: qualifiers.every((word) => QUALIFIERS.has(word)) });
  if (start <= from) return result(true);
  const before = tokens[start - 1];
  if (before.type === 'punct') return result([';', '{', '}'].includes(before.value));
  if (before.type !== 'nl') return result(false);
  let previous = start - 1;
  while (previous >= from && tokens[previous].type === 'nl') previous -= 1;
  return result(previous < from || !continuesAfter(tokens, previous));
}

const isKeyword = (token, value) => isWord(token, value) && !token.quoted;

// Whether the statement starting at tokens[start] is the braceless body of an
// if, else, loop or when branch (`if (useMaven)\n    repositories { … }`),
// which runs only when that head lets it.
function bracelessBody(tokens, start) {
  let before = start - 1;
  while (before >= 0 && tokens[before].type === 'nl') before -= 1;
  if (before < 0) return false;
  const token = tokens[before];
  if (isKeyword(token, 'else') || isKeyword(token, 'do') || isPunct(token, '->')) return true;
  if (!isPunct(token, ')')) return false;
  const opener = openerOf(tokens, before);
  let word = opener - 1;
  while (word >= 0 && tokens[word].type === 'nl') word -= 1;
  if (!['if', 'for', 'while'].some((keyword) => isKeyword(tokens[word], keyword))) return false;
  // The `while (…)` that ends a `do { … }` loop has no body.
  let end = word - 1;
  while (end >= 0 && tokens[end].type === 'nl') end -= 1;
  if (isKeyword(tokens[word], 'while') && isPunct(tokens[end], '}')) {
    let head = openerOf(tokens, end) - 1;
    while (head >= 0 && tokens[head].type === 'nl') head -= 1;
    if (isKeyword(tokens[head], 'do')) return false;
  }
  return true;
}

// The index of the bracket opening the one that closes at tokens[close].
function openerOf(tokens, close) {
  let depth = 0;
  for (let at = close; at >= 0; at -= 1) {
    if (tokens[at].type !== 'punct') continue;
    if ([')', ']', '}'].includes(tokens[at].value)) depth += 1;
    if (['(', '[', '{'].includes(tokens[at].value)) depth -= 1;
    if (depth === 0) return at;
  }
  return -1;
}

// Whether the word at index begins a statement that runs with the code around
// it: not part of an expression, and not a braceless body.
function beginsStatement(tokens, index) {
  const head = statementHead(tokens, index, 0);
  return head.starts && !bracelessBody(tokens, head.start);
}

// Reads the repositoriesMode assignments of a lexed settings script. The mode
// is followed only through code that runs in place, once, in order: the top
// level, a dependencyResolutionManagement block that begins a statement, and
// the branches of if / else if / else chains. There an assignment that
// begins a statement replaces the possible scopes, a chain yields its
// branches' outcomes (plus the incoming scopes when it has no final else),
// a `return` keeps the scopes it leaves with, and a `throw` drops its path
// (the build fails). Anything else that reaches the mode makes the result
// opaque: an assignment inside an expression, a closure, a lambda, a loop, a
// when / switch or a try block (which may run later, repeatedly or not at
// all), a getter, an alias, a scope function, or a value the plugin cannot
// read. Returns { opaque, scopes, returns }, where `returns` says whether
// a path can return from the script before its end. With `range`, [from, to)
// of the tokens, reads that stretch of a block's body instead.
function readRepositoryModes(tokens, language = 'groovy', range = null) {
  const kotlin = language === 'kt';
  const match = bracketPairs(tokens);
  let opaque = false;

  // `repositoriesMode.get()` and the like only read the mode.
  const isRead = (index, to) => {
    const dot = skipLineBreaks(tokens, index + 1, to);
    const name = tokens[skipLineBreaks(tokens, dot + 1, to)];
    return (isPunct(tokens[dot], '.') || isPunct(tokens[dot], '?.')) && isWord(name) && MODE_READS.has(name.value);
  };
  const reachesMode = (from, to) => {
    for (let index = from; index < to; index += 1) {
      const token = tokens[index];
      if (!isWord(token) || !MODE_WORDS.has(token.value)) continue;
      if (!(token.value === 'repositoriesMode' && isRead(index, to))) return true;
    }
    return false;
  };
  const close = (index, to) => Math.min(match[index], to);
  const opener = [];
  match.forEach((end, start) => {
    if (end < tokens.length) opener[end] = start;
  });
  const previousCode = (index) => {
    let at = index - 1;
    while (at >= 0 && tokens[at].type === 'nl') at -= 1;
    return at;
  };
  // The keyword before the `(…)` that closes at tokens[at], or undefined.
  const parenHead = (at) => (opener[at] === undefined ? undefined : tokens[previousCode(opener[at])]);
  // Whether the `{` at index opens the body of a `when (…)` / `when` or
  // `switch (…)`.
  const opensBranches = (index) => {
    const before = tokens[previousCode(index)];
    if (isKeyword(before, 'when')) return true;
    const head = isPunct(before, ')') ? parenHead(previousCode(index)) : undefined;
    return isKeyword(head, 'when') || isKeyword(head, 'switch');
  };
  // The `{` that most closely encloses tokens[index], or -1.
  const enclosingBrace = (index) => {
    let depth = 0;
    for (let at = index - 1; at >= 0; at -= 1) {
      if (tokens[at].type !== 'punct') continue;
      if ([')', ']', '}'].includes(tokens[at].value)) depth += 1;
      if (['(', '[', '{'].includes(tokens[at].value)) {
        if (depth === 0) return tokens[at].value === '{' ? at : -1;
        depth -= 1;
      }
    }
    return -1;
  };
  // A `{` that opens an if, loop, try, catch, when or switch body rather than
  // a closure. The brace may start a line of its own (`for (x in xs)\n{`).
  const opensControlBody = (index) => {
    const at = previousCode(index);
    const before = tokens[at];
    if (['do', 'try', 'finally', 'else', 'when'].some((word) => isKeyword(before, word))) return true;
    if (!isPunct(before, ')')) return false;
    const head = parenHead(at);
    return ['if', 'for', 'while', 'catch', 'switch', 'when', 'synchronized', 'try'].some((word) =>
      isKeyword(head, word),
    );
  };
  // Whether the token at `at` begins a statement: the first of the script,
  // or after `;`, `{`, `}` or a line break the line before does not continue.
  const startsStatement = (at) => {
    const previous = previousCode(at);
    if (previous < 0) return true;
    const token = tokens[previous];
    if (token.type === 'punct' && [';', '{', '}'].includes(token.value)) return true;
    return previous < at - 1 && !continuesAfter(tokens, previous);
  };
  // Whether the `->` at tokens[at] ends the parameter list of the closure
  // that encloses it (`{ drm ->`, `{ ->`), so what follows starts its body.
  // (Only a closure has parameters; an if or loop body does not.) A list the
  // plugin cannot read for certain counts, so a return after it counts too,
  // and leaves the mode unsettled.
  const parameterArrow = (at) => {
    const brace = enclosingBrace(at);
    if (brace === -1 || !opensClosure(brace)) return false;
    const arrow = closureArrow(tokens, brace, language);
    if (arrow === null) opaque = true;
    return arrow === null || arrow === at;
  };
  // Whether the word at `at` ends a plain dotted name that starts a statement
  // (`afterEvaluate`, `gradle.beforeProject`).
  const plainName = (at) => {
    let start = at;
    while ((isPunct(tokens[start - 1], '.') || isPunct(tokens[start - 1], '?.')) && isWord(tokens[start - 2])) {
      start -= 2;
    }
    return startsStatement(start);
  };
  // Whether the `{` at index opens a closure or lambda: a call's trailing
  // argument (`doLast {`, `register(name) {`) or a value (`= {`, `, {`,
  // `(x) -> {`, `[a: {`). On the next line, Groovy attaches it to a call
  // (`tasks.register(name)\n{`), an index, a literal or a plain dotted name
  // (`afterEvaluate\n{`) only; Kotlin never runs a lambda there, so it
  // cannot return either. Any other brace is read as a block whose returns
  // can leave the code around it: a control body, a `case …:` or labelled
  // statement's body, a Kotlin `when` or Groovy `switch` branch (`-> {`), a
  // Groovy code block that starts a statement (after `;`, `{`, `}`, a
  // closure's parameter arrow, a declaration, an import or `x++`, or at the
  // start of the script). An unknown form so errs towards counting a return.
  const opensClosure = (index) => {
    if (opensControlBody(index)) return false;
    const at = previousCode(index);
    if (at < 0) return false;
    const before = tokens[at];
    if (before.type === 'punct') {
      if ([';', '{', '}'].includes(before.value)) return false;
      if (before.value === '->') {
        const brace = enclosingBrace(at);
        return !(brace !== -1 && opensBranches(brace)) && !parameterArrow(at);
      }
      if (before.value === ':') {
        const brace = enclosingBrace(at);
        const label = isWord(tokens[at - 1]) && startsStatement(at - 1);
        return !(brace !== -1 && opensBranches(brace)) && !label;
      }
    }
    if (kotlin || at === index - 1) return true;
    if (before.type === 'punct') return [')', ']'].includes(before.value) || continuesAfter(tokens, at);
    if (before.type === 'word' && !before.quoted) return plainName(at);
    return true;
  };
  // The name a Kotlin `return@name` uses for the closure whose `{` is at
  // index: the call it is passed to (`forEach {`, `register("x") {`) or an
  // explicit label (`outer@ {`), or null.
  const closureLabel = (index) => {
    let at = previousCode(index);
    if (isPunct(tokens[at], '@')) at = previousCode(at);
    else if (isPunct(tokens[at], ')') && opener[at] !== undefined) at = previousCode(opener[at]);
    // Type arguments: `register<Copy>("x") {`, `withType<JavaCompile> {`.
    if (isPunct(tokens[at], '>')) at = beforeAngles(at);
    return isWord(tokens[at]) ? tokens[at].value : null;
  };
  const labelsOf = (labels, index) => {
    const label = closureLabel(index);
    return new Set(label === null ? labels : [...labels, label]);
  };
  // The token before the `<…>` that the `>` at tokens[at] closes, or -1.
  const beforeAngles = (at) => {
    let depth = 0;
    for (let index = at; index >= 0; index -= 1) {
      if (isPunct(tokens[index], '>')) depth += 1;
      if (isPunct(tokens[index], '<') && (depth -= 1) === 0) return previousCode(index);
    }
    return -1;
  };
  // The end (exclusive) of the Kotlin function declared by the `fun` at
  // tokens[index], within [index, to), or -1 when it is not one (`fun
  // interface`): its value parameters, then a return type, a `where` clause
  // and a block or `=` expression body. Named, extension (`fun <T> A<T>.f(`),
  // anonymous (`fun(x: Int)`, `fun Project.()`) and local functions alike.
  const functionEnd = (index, to) => {
    let at = index + 1;
    let angles = 0;
    for (; at < to; at += 1) {
      const token = tokens[at];
      if (isPunct(token, '<')) angles += 1;
      else if (isPunct(token, '>')) angles -= 1;
      else if (isPunct(token, '(') && angles === 0) break;
      else if (token.type === 'punct' && ['{', '}', '=', ';'].includes(token.value)) return -1;
    }
    if (at >= to) return -1;
    at = close(at, to) + 1;
    let depth = 0;
    for (; at < to; at += 1) {
      const token = tokens[at];
      if (token.type !== 'punct') continue;
      if (['(', '[', '<'].includes(token.value)) depth += 1;
      else if ([')', ']', '>'].includes(token.value)) depth -= 1;
      else if (depth === 0 && token.value === '{') return close(at, to) + 1;
      else if (depth === 0 && token.value === '=') return statementEnd(tokens, match, at + 1, to);
      else if (['}', ';'].includes(token.value)) return at;
    }
    return to;
  };
  const isFunction = (index) => kotlin && isKeyword(tokens[index], 'fun') && !isPunct(tokens[index - 1], '.');
  // Whether a `return` in [from, to) can leave the enclosing in-place code:
  // any return in an if, loop, try, when or switch body or a parenthesized
  // expression. Inside closures (`labels` names them), a Groovy return
  // leaves just the closure, as does a Kotlin `return@name` to one of them;
  // a bare Kotlin return in a lambda leaves the code around it (an inline
  // lambda's caller) or is refused by the compiler, so it counts. Nothing in
  // a Kotlin function can leave the script.
  function canReturn(from, to, labels) {
    for (let index = from; index < to; index += 1) {
      const token = tokens[index];
      if (isFunction(index)) {
        const end = functionEnd(index, to);
        if (end !== -1) {
          index = end - 1;
          continue;
        }
      }
      if (isPunct(token, '{') && opensClosure(index)) {
        const end = close(index, to);
        if (canReturn(index + 1, end, labelsOf(labels || [], index))) return true;
        index = end;
        continue;
      }
      if (!isKeyword(token, 'return')) continue;
      if (labels === null) return true;
      if (!isPunct(tokens[index + 1], '@')) {
        if (kotlin) return true;
        continue;
      }
      if (!isWord(tokens[index + 2]) || !labels.has(tokens[index + 2].value)) return true;
    }
    return false;
  }

  // Whether the statement holding the word at index runs in place within
  // [from, …): it begins a statement, and unless it is the first statement of
  // a braceless branch body (from), it is not one left over from a head
  // whose body sits on a later line (`for (…)\n    if (…)\n        …`).
  const inPlace = (index, from) => {
    const head = statementHead(tokens, index, from);
    return head.starts && (head.start <= from || !bracelessBody(tokens, head.start));
  };

  // Code that does not run in place: it must not reach the mode, and a
  // `return` in it may leave the enclosing block with the current scopes.
  function elsewhere(from, to, current, escaped, labels = null) {
    if (reachesMode(from, to)) opaque = true;
    return canReturn(from, to, labels) ? union(escaped, current) : escaped;
  }

  function branch(from, to, possible) {
    const start = skipLineBreaks(tokens, from, to);
    if (isPunct(tokens[start], '{')) {
      const end = close(start, to);
      return { end: end + 1, ...sequence(start + 1, end, possible) };
    }
    const end = statementEnd(tokens, match, start, to);
    return { end, ...sequence(start, end, possible) };
  }

  function ifChain(index, to, possible) {
    const condition = skipLineBreaks(tokens, index + 1, to);
    if (!isPunct(tokens[condition], '(')) return null;
    let escaped = elsewhere(condition + 1, close(condition, to), possible, new Set());
    const branches = [branch(close(condition, to) + 1, to, possible)];
    let exhaustive = false;
    for (;;) {
      let after = branches[branches.length - 1].end;
      while (after < to && (tokens[after].type === 'nl' || isPunct(tokens[after], ';'))) after += 1;
      const elseIndex = after;
      if (!isKeyword(tokens[elseIndex], 'else')) break;
      const nextIf = skipLineBreaks(tokens, elseIndex + 1, to);
      const nextCondition = skipLineBreaks(tokens, nextIf + 1, to);
      if (isKeyword(tokens[nextIf], 'if') && isPunct(tokens[nextCondition], '(')) {
        escaped = elsewhere(nextCondition + 1, close(nextCondition, to), possible, escaped);
        branches.push(branch(close(nextCondition, to) + 1, to, possible));
        continue;
      }
      branches.push(branch(elseIndex + 1, to, possible));
      exhaustive = true;
      break;
    }
    return {
      end: branches[branches.length - 1].end,
      possible: branches.map((item) => item.possible).reduce(union, exhaustive ? new Set() : possible),
      escaped: branches.map((item) => item.escaped).reduce(union, escaped),
    };
  }

  // Runs [from, to) in place from `possible`: { possible, escaped }, where
  // `escaped` holds the scopes of paths that returned early.
  function sequence(from, to, possible) {
    let current = possible;
    let escaped = new Set();
    let index = from;
    while (index < to) {
      const token = tokens[index];
      const keyword =
        token.type === 'word' && !token.quoted && !isPunct(tokens[index - 1], '.') && !isPunct(tokens[index - 1], '?.');
      // An `if` inside an expression (`x ?: if (…) …`) may not run; its parts
      // are read as the expression's below.
      if (keyword && token.value === 'if' && inPlace(index, from)) {
        const chain = ifChain(index, to, current);
        if (chain !== null) {
          current = chain.possible;
          escaped = union(escaped, chain.escaped);
          index = chain.end;
          continue;
        }
      }
      if (keyword && ['while', 'for', 'do'].includes(token.value)) {
        // A braceless loop body: `for (mode in modes) repositoriesMode.set(…)`.
        let bodyStart = index + 1;
        if (token.value !== 'do') {
          const condition = skipLineBreaks(tokens, index + 1, to);
          if (isPunct(tokens[condition], '(')) {
            escaped = elsewhere(condition + 1, close(condition, to), current, escaped);
            bodyStart = close(condition, to) + 1;
          } else {
            bodyStart = -1;
          }
          // The `while (…)` that ends a `do { … }` loop has no body.
          let before = index - 1;
          while (before > from && tokens[before].type === 'nl') before -= 1;
          const doLoop =
            isPunct(tokens[before], '}') && opener[before] !== undefined && isKeyword(tokens[opener[before] - 1], 'do');
          if (token.value === 'while' && doLoop && bodyStart !== -1) {
            index = bodyStart;
            continue;
          }
        }
        const body = bodyStart === -1 ? -1 : skipLineBreaks(tokens, bodyStart, to);
        if (body !== -1 && !isPunct(tokens[body], '{')) {
          const end = statementEnd(tokens, match, body, to);
          escaped = elsewhere(body, end, current, escaped);
          index = Math.max(end, index + 1);
          continue;
        }
      }
      if (isFunction(index)) {
        // A function's code runs only when it is called, and its returns
        // leave the function.
        const end = functionEnd(index, to);
        if (end !== -1) {
          if (reachesMode(index + 1, end)) opaque = true;
          index = end;
          continue;
        }
      }
      if (keyword && (token.value === 'return' || token.value === 'throw')) {
        const leaves = inPlace(index, from);
        if (token.value === 'return') {
          // `return repositoriesMode.set(…)` changes the mode on its way out.
          const value = tokens[index + 1];
          const bare = value === undefined || value.type === 'nl' || isPunct(value, ';') || isPunct(value, '}');
          if (!bare && reachesMode(index + 1, statementEnd(tokens, match, index + 1, to))) opaque = true;
          escaped = union(escaped, current);
        }
        // A return or throw inside an expression (`x ?: return`) may not run.
        if (leaves) return { possible: new Set(), escaped };
        index += 1;
        continue;
      }
      if (isWord(token) && MODE_WORDS.has(token.value)) {
        const assignment = token.value === 'repositoriesMode' ? modeAssignment(tokens, match, index, to) : null;
        const head = statementHead(tokens, index, from);
        if (assignment !== null && head.qualified && inPlace(index, from)) {
          if (assignment.scope === 'unknown') opaque = true;
          current = new Set([assignment.scope]);
          index = Math.max(assignment.end, index + 1);
          continue;
        }
        if (!(token.value === 'repositoriesMode' && isRead(index, to))) opaque = true;
        index += 1;
        continue;
      }
      if (token.type === 'punct' && ['{', '(', '['].includes(token.value)) {
        const end = close(index, to);
        // Groovy attaches a `{` on the next line to the word before it.
        const name = kotlin ? index - 1 : previousCode(index);
        const block =
          name >= from && isWord(tokens[name], 'dependencyResolutionManagement') ? statementHead(tokens, name, from) : null;
        if (token.value === '{' && block !== null && block.qualified && inPlace(name, from)) {
          // A return inside the block leaves the block, not the script.
          const inner = sequence(index + 1, end, current);
          current = union(inner.possible, inner.escaped);
        } else {
          const labels = token.value === '{' && opensClosure(index) ? labelsOf([], index) : null;
          escaped = elsewhere(index + 1, end, current, escaped, labels);
        }
        index = end + 1;
        continue;
      }
      index += 1;
    }
    return { possible: current, escaped };
  }

  const [start, stop] = range || [0, tokens.length];
  const outcome = sequence(start, stop, new Set(['project']));
  return {
    opaque,
    scopes: union(outcome.possible, outcome.escaped),
    returns: outcome.escaped.size > 0 || outcome.possible.size === 0,
  };
}

const scriptName = (base, language) => (language === 'kt' ? `${base}.kts` : base);

function unsettledMode(language, reason) {
  return new Error(
    `withXybridAndroid: android/${scriptName('settings.gradle', language)} ${reason}, so the plugin cannot tell ` +
      'where the Xybrid repository must go. Set the plugin option repositoriesMode to the mode your build uses ' +
      '(PREFER_PROJECT, PREFER_SETTINGS or FAIL_ON_PROJECT_REPOS).',
  );
}

const MODE_NAMES = new Set([...MODE_WORDS, 'dependencyResolutionManagement']);
const MENTIONS_MODE = /dependencyResolutionManagement|repositoriesMode/i;

// Whether a string literal may reach the mode as code: a template (its code
// runs), or a name Groovy reads as a property or method (`it.'repositoriesMode'`,
// `settings['dependencyResolutionManagement']`, a string that is just the name).
function stringReachesMode(tokens, contents) {
  return tokens.some((token, index) => {
    if (token.type !== 'string' || !MENTIONS_MODE.test(contents.slice(token.start, token.end))) return false;
    if (token.value === null || MODE_NAMES.has(token.value.trim())) return true;
    const before = tokens[index - 1];
    return before !== undefined && before.type === 'punct' && ['.', '?.', '[', '&', '@', '::'].includes(before.value);
  });
}

// Where the settings script puts project dependency repositories:
//   'none'     no dependencyResolutionManagement; projects declare their own;
//   'settings' PREFER_SETTINGS / FAIL_ON_PROJECT_REPOS: settings only;
//   'project'  PREFER_PROJECT (explicit or Gradle's default): settings, unless
//              a project declares repositories itself, which React Native's
//              Gradle plugin does for every project.
// `override`, the plugin's repositoriesMode option, replaces what the script
// says. Otherwise the script's plain repositoriesMode assignments decide, read
// in order (Gradle applies the last one that runs) through straight-line code
// and if/else branches. When the mode is reached any other way (a closure,
// loop, when or switch, function, scope function, string template, getter,
// alias or variable), a branch or early return can leave a different mode, or
// the lexer cannot read the script for certain, the plugin stops and asks for
// the option rather than guess.
function settingsRepositoryMode(contents, override = null, language = 'groovy') {
  if (override !== null) return modeScope(override);
  if (!/dependencyResolutionManagement/i.test(contents)) return 'none';
  const lexed = lexGradle(contents, language);
  if (lexed.ambiguous) {
    throw unsettledMode(
      language,
      'uses syntax the plugin cannot read for certain (a Groovy slashy string, a "/" where one could start, or ' +
        'a lone carriage return)',
    );
  }
  if (!stringReachesMode(lexed.tokens, contents)) {
    if (!/dependencyResolutionManagement/i.test(lexed.code)) return 'none';
    const { opaque, scopes } = readRepositoryModes(lexed.tokens, language);
    if (!opaque && scopes.size === 1 && !scopes.has('unknown')) return [...scopes][0];
  }
  throw unsettledMode(
    language,
    'sets repositoriesMode in a way the plugin cannot settle from the script (conditionally, inside a closure, ' +
      'loop, function or string template, or through a getter, alias or variable)',
  );
}

const sameToken = (a, b) =>
  a.type === b.type &&
  a.value === b.value &&
  a.start === b.start &&
  a.end === b.end &&
  Boolean(a.quoted) === Boolean(b.quoted);
const shifted = (token, by) => ({ ...token, start: token.start + by, end: token.end + by });

// Throws unless `after`, the plugin's edit of `before`, lexes as before's
// tokens with the inserted text's own tokens between them: an edit must not
// change how any character of the script reads (a `/` it adds can close a
// Groovy slashy string opened earlier, for one).
function assertEditKeepsCode(before, after, language, file) {
  if (before === after) return;
  const original = lexGradle(before, language).tokens;
  let common = 0;
  while (common < before.length && before[common] === after[common]) common += 1;
  // Back to the end of the last token before the change, so the inserted
  // span never starts inside a comment it happens to share a prefix with.
  const prefix = original.reduce((end, token) => (token.end <= common ? Math.max(end, token.end) : end), 0);
  const limit = Math.min(before.length, after.length) - prefix;
  let suffix = 0;
  while (suffix < limit && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) suffix += 1;
  const inserted = lexGradle(after.slice(prefix, after.length - suffix), language).tokens;
  const expected = [
    ...original.filter((token) => token.end <= prefix),
    ...inserted.map((token) => shifted(token, prefix)),
    ...original
      .filter((token) => token.start >= before.length - suffix)
      .map((token) => shifted(token, after.length - before.length)),
  ];
  const actual = lexGradle(after, language).tokens;
  if (actual.length === expected.length && actual.every((token, index) => sameToken(token, expected[index]))) return;
  throw editRefused(file);
}

// True when the repositories block inside the top-level `outerName { }`
// already lists every repository the options ask for.
function scopeHasRepositories(contents, outerName, options, language = 'groovy') {
  const lexed = lexGradle(contents, language);
  const outer = findBlock(lexed, outerName);
  if (!outer) return false;
  const repositories = findBlock(lexed, 'repositories', outer);
  if (!repositories) return false;
  return managedRepositoriesBlock(repositoryUrls(lexed.tokens, repositories), options, '') === '';
}

// Whether a string template among tokens[from, to) of `text` holds code with
// a `return` (`"${if (skip) return@allprojects else name}"`). The lexer
// skips template code, so the return analysis cannot see it: such a return
// counts wherever it is.
function templateReturns(text, tokens, from, to) {
  for (let index = from; index < to; index += 1) {
    const token = tokens[index];
    if (token.type !== 'string' || token.value !== null) continue;
    const raw = text.slice(token.start, token.end);
    for (let at = raw.indexOf('${'); at !== -1; at = raw.indexOf('${', at + 2)) {
      let depth = 0;
      let end = at + 1;
      for (; end < raw.length; end += 1) {
        if (raw[end] === '{') depth += 1;
        else if (raw[end] === '}' && (depth -= 1) === 0) break;
      }
      if (/\breturn\b/.test(raw.slice(at + 2, end))) return true;
    }
  }
  return false;
}

// Whether the script can return before its last line, where a block added at
// the end would never run: a return that leaves the script, or in a script
// the lexer cannot read for certain, the word `return` anywhere.
function mayReturnEarly(text, lexed) {
  if (lexed.ambiguous) return /\breturn\b/.test(text);
  return (
    readRepositoryModes(lexed.tokens, lexed.language).returns ||
    templateReturns(text, lexed.tokens, 0, lexed.tokens.length)
  );
}

// Whether code between the characters `from` and `to` of a lexed `text` (a
// block's body up to a statement in it, or the script up to a block) can
// return before reaching `to`.
function returnsBefore(text, lexed, from, to) {
  const { tokens } = lexed;
  const first = from < 0 ? 0 : tokens.findIndex((token) => token.start > from);
  let last = tokens.findIndex((token) => token.start >= to);
  if (last === -1) last = tokens.length;
  // Back to the start of the statement holding `to` (`settings.repositories {`).
  const name = (token) =>
    (token.type === 'word' && !isKeyword(token, 'return')) || isPunct(token, '.') || isPunct(token, '?.');
  while (last > first && name(tokens[last - 1])) last -= 1;
  if (first === -1 || first >= last) return false;
  return readRepositoryModes(tokens, lexed.language, [first, last]).returns || templateReturns(text, tokens, first, last);
}

function editRefused(file) {
  return new Error(
    `withXybridAndroid: adding the Xybrid repository to android/${file} would change how Gradle reads the code ` +
      'around it (a Groovy slashy string or a "/" that the added lines would close, a closure or lambda that ' +
      'Groovy would pass to the added block, or a closure parameter list the plugin cannot read for certain, ' +
      'for example). Add the ' +
      'repository yourself and set the plugin option repositories to false.',
  );
}

// Adds the repositories to the block `name` the lexed script declares, or to a
// new block of that name at the end. A script the lexer cannot read for
// certain always gets the new block, rather than an edit inside code the
// plugin may misread (repositories in two blocks add up).
function injectRepositories(text, name, options, language, file) {
  const lexed = lexGradle(text, language);
  const outer = lexed.ambiguous ? null : findBlock(lexed, name);
  const block = outer ? '' : managedWrapper([name, 'repositories'], options, '');
  if (block && mayReturnEarly(text, lexed)) {
    throw new Error(
      `withXybridAndroid: android/${file} can return before its last line, so a ${name} block the plugin adds ` +
        'at the end might never run. Add the repository yourself and set the plugin option repositories to false.',
    );
  }
  if (outer && returnsBefore(text, lexed, -1, outer.open)) {
    throw new Error(
      `withXybridAndroid: android/${file} can return before its ${name} block, so the repository the plugin adds ` +
        'there might never run. Add the repository yourself and set the plugin option repositories to false.',
    );
  }
  const edited = outer ? injectIntoBlock(text, lexed, outer, options) : appendBlock(text, block);
  if (edited === null) throw editRefused(file);
  assertEditKeepsCode(text, edited, language, file);
  return edited;
}

function injectSettingsRepositories(contents, options, language = 'groovy') {
  const text = stripManagedBlock(contents, language);
  const mode = settingsRepositoryMode(text, options.repositoriesMode, language);
  if (mode === 'none') return { text, mode };
  const file = scriptName('settings.gradle', language);
  return { text: injectRepositories(text, 'dependencyResolutionManagement', options, language, file), mode };
}

// Index of the `{` that opens allprojects' own repositories block, found
// through comments, strings and other declarations, or -1.
function allprojectsRepositoriesOpen(contents, language = 'groovy') {
  const lexed = lexGradle(contents, language);
  const allprojects = findBlock(lexed, 'allprojects');
  if (!allprojects) return -1;
  const repositories = findBlock(lexed, 'repositories', allprojects);
  return repositories ? repositories.open : -1;
}

// Where code starts in the repositories block of the script's `block`
// (allprojects, dependencyResolutionManagement): just after its `{`, or after
// its closure parameter list (`repositories { r ->`). -1 when the script has
// no such block; null when a line added there could change how Gradle reads
// the script: it cannot be lexed for certain, the parameter list cannot be
// read for certain, or Groovy would join the code after the line to it.
function repositoriesBody(contents, block, language = 'groovy') {
  const lexed = lexGradle(contents, language);
  if (lexed.ambiguous) return null;
  const outer = findBlock(lexed, block);
  const repositories = outer && findBlock(lexed, 'repositories', outer);
  if (!repositories) return -1;
  const { tokens } = lexed;
  const open = tokens.findIndex((token) => token.start === repositories.open);
  const arrow = closureArrow(tokens, open, language);
  if (arrow === null) return null;
  const anchor = arrow === -1 ? repositories.open + 1 : tokens[arrow].end;
  const first = tokens.findIndex((token) => token.start >= anchor && token.type !== 'nl');
  return language !== 'kt' && groovyAttaches(tokens, first) ? null : anchor;
}

function injectProjectRepositories(contents, options, language = 'groovy') {
  const text = stripManagedBlock(contents, language);
  return injectRepositories(text, 'allprojects', options, language, scriptName('build.gradle', language));
}

// Adds the repositories to build.gradle for a settings script in `mode`. In
// 'project' mode they go into allprojects too: React Native's Gradle plugin
// (DependencyUtils.configureRepositories) gives every project its own
// repositories, and a project with any repository ignores the settings ones.
function projectRepositoriesFor(contents, options, mode, language = 'groovy') {
  if (mode === 'settings') return stripManagedBlock(contents, language);
  return injectProjectRepositories(contents, options, language);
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

const fileLanguage = (file) => (file.endsWith('.kts') ? 'kt' : 'groovy');
const scriptLanguage = (modResults) => (modResults.language === 'kt' ? 'kt' : 'groovy');

// Reads android/settings.gradle(.kts) from disk for a project mod that runs
// before the settings mod (Expo orders mods by first registration), as
// { contents, language }, or null.
function readSettingsFile(modRequest) {
  const root = modRequest && modRequest.platformProjectRoot;
  const file = root ? findScript(root, 'settings.gradle') : null;
  return file ? { contents: fs.readFileSync(file, 'utf8'), language: fileLanguage(file) } : null;
}

// Runs after every mod has written its file: when the settings script's final
// mode needs repositories where none are, add them (and drop build.gradle's
// block once settings owns them). A no-op when the mods already agree.
function reconcileWrittenScripts(root, options) {
  const settingsFile = findScript(root, 'settings.gradle');
  const buildFile = findScript(root, 'build.gradle');
  if (!settingsFile || !buildFile) return;
  const settingsLanguage = fileLanguage(settingsFile);
  const buildLanguage = fileLanguage(buildFile);
  const settings = fs.readFileSync(settingsFile, 'utf8');
  const build = fs.readFileSync(buildFile, 'utf8');
  const mode = settingsRepositoryMode(settings, options.repositoriesMode, settingsLanguage);
  if (mode !== 'none' && !scopeHasRepositories(settings, 'dependencyResolutionManagement', options, settingsLanguage)) {
    fs.writeFileSync(settingsFile, injectSettingsRepositories(settings, options, settingsLanguage).text);
  }
  let expected = build;
  if (mode === 'settings') {
    expected = stripManagedBlock(build, buildLanguage);
  } else if (!scopeHasRepositories(build, 'allprojects', options, buildLanguage)) {
    expected = projectRepositoriesFor(build, options, mode, buildLanguage);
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
    // Nothing to add, or the host manages repositories: only remove blocks an
    // earlier prebuild added.
    const strip = (cfg) => {
      if (isGradleScript(cfg.modResults)) {
        cfg.modResults.contents = stripManagedBlock(cfg.modResults.contents, scriptLanguage(cfg.modResults));
      }
      return cfg;
    };
    return withProjectBuildGradle(withSettingsGradle(config, strip), strip);
  }
  config = withSettingsGradle(config, (cfg) => {
    if (!isGradleScript(cfg.modResults)) return cfg;
    const result = injectSettingsRepositories(cfg.modResults.contents, normalized, scriptLanguage(cfg.modResults));
    cfg.modResults.contents = result.text;
    state.mode = result.mode;
    return cfg;
  });
  config = withProjectBuildGradle(config, (cfg) => {
    if (!isGradleScript(cfg.modResults)) return cfg;
    if (state.mode === null) {
      const settings = readSettingsFile(cfg.modRequest);
      state.mode =
        settings === null
          ? 'none'
          : settingsRepositoryMode(settings.contents, normalized.repositoriesMode, settings.language);
    }
    cfg.modResults.contents = projectRepositoriesFor(
      cfg.modResults.contents,
      normalized,
      state.mode,
      scriptLanguage(cfg.modResults),
    );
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
module.exports.repositoriesBody = repositoriesBody;
module.exports.reconcileWrittenScripts = reconcileWrittenScripts;
module.exports.applyGradleProperties = applyGradleProperties;
module.exports.mavenBlock = mavenBlock;
module.exports.lexGradle = lexGradle;
module.exports.STABLE_REPOSITORY = STABLE_REPOSITORY;
module.exports.PREVIEW_REPOSITORY = PREVIEW_REPOSITORY;
