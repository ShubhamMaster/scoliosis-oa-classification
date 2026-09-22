/**
 * Flattens src/theme/tokens.js into src/theme/theme.generated.css.
 *
 * Run manually with `npm run theme`; the Vite plugin in vite.config.ts runs it
 * automatically on startup and on every save of tokens.js, so the generated
 * file is never edited by hand and never goes stale.
 *
 * Naming rule: nested keys join with '-' and camelCase becomes kebab-case.
 *   colors.primary[600]          -> --color-primary-600
 *   colors.severity.mild[500]    -> --color-severity-mild-500
 *   typography.size.lg           -> --font-size-lg
 *   shadow.focusDanger           -> --shadow-focus-danger
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const TOKENS_PATH = resolve(here, '../src/theme/tokens.js');
const OUTPUT_PATH = resolve(here, '../src/theme/theme.generated.css');

/** Prefix applied to each top-level token group. */
const GROUP_PREFIX = {
  colors: 'color',
  semantic: '',
  typography: 'font',
  spacing: 'space',
  radius: 'radius',
  borderWidth: 'border',
  shadow: 'shadow',
  motion: 'motion',
  layout: 'layout',
  zIndex: 'z',
  components: 'ui',
};

const kebab = (value) =>
  String(value)
    .replace(/([a-z0-9])([A-Z])/g, '$1-$2')
    .replace(/[\s_.]+/g, '-')
    .toLowerCase();

function flatten(node, path, output) {
  for (const [key, value] of Object.entries(node)) {
    const next = [...path, kebab(key)];
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      flatten(value, next, output);
    } else {
      output.set(next.filter(Boolean).join('-'), String(value));
    }
  }
}

/** Human-readable heading for each token group, in emission order. */
const GROUP_TITLE = {
  colors: 'Colour palette',
  semantic: 'Semantic roles — components reference these, not raw ramp steps',
  typography: 'Typography',
  spacing: 'Spacing',
  radius: 'Shape — corner radii',
  borderWidth: 'Shape — border widths',
  shadow: 'Elevation',
  motion: 'Motion',
  layout: 'Layout',
  zIndex: 'Stacking order',
  components: 'Component geometry',
};

/** `typography.family.sans` -> `--font-sans`, which is what stylesheets read. */
const RENAMES = new Map([
  ['font-family-sans', 'font-sans'],
  ['font-family-mono', 'font-mono'],
]);

function buildVariables(theme) {
  /** @type {Array<[string, Map<string,string>]>} */
  const groups = [];

  for (const [group, values] of Object.entries(theme)) {
    if (group === 'breakpoints') continue; // emitted as media queries instead
    const prefix = GROUP_PREFIX[group] ?? kebab(group);
    const flat = new Map();
    flatten(values, prefix ? [prefix] : [], flat);

    const renamed = new Map();
    for (const [key, value] of flat) renamed.set(RENAMES.get(key) ?? key, value);

    groups.push([GROUP_TITLE[group] ?? kebab(group), renamed]);
  }

  return groups;
}

function section(title) {
  return `\n  /* ${'-'.repeat(68)} */\n  /* ${title} */\n  /* ${'-'.repeat(68)} */\n`;
}

function render(theme) {
  let body = '';
  for (const [title, variables] of buildVariables(theme)) {
    if (variables.size === 0) continue;
    body += section(title);
    for (const [key, value] of variables) body += `  --${key}: ${value};\n`;
  }

  const breakpointComment = Object.entries(theme.breakpoints)
    .map(([key, value]) => `   *   ${key.padEnd(4)} >= ${value}px`)
    .join('\n');

  // Breakpoints cannot be CSS variables inside a media query, so they are
  // emitted as literal values here — still generated from the same tokens.
  const responsive = Object.entries(theme.breakpoints)
    .map(
      ([key, value]) => `
@media (min-width: ${value}px) {
  :root { --bp-${key}: 1; }
  .show-${key}-up { display: revert !important; }
  .hide-${key}-up { display: none !important; }
}`
    )
    .join('');

  return `/*
 * ============================================================================
 *  AUTO-GENERATED — DO NOT EDIT
 * ============================================================================
 *  Source        : src/theme/tokens.js
 *  Generator     : scripts/generate-theme.mjs
 *  Regenerate    : npm run theme   (also runs automatically via the Vite plugin)
 *
 *  Edit the token source, not this file. Every value below is derived.
 *
 *  Breakpoints in this build:
${breakpointComment}
 * ============================================================================
 */

:root {
${body.trimStart()}
  /* Breakpoint flags — set to 1 once the viewport is at or above each width. */
  --bp-xs: 0;
  --bp-sm: 0;
  --bp-md: 0;
  --bp-lg: 0;
  --bp-xl: 0;
  --bp-2xl: 0;
}
${responsive}
`;
}

export function generateTheme() {
  // Cache-bust the import so the Vite plugin picks up edits without a restart.
  const source = readFileSync(TOKENS_PATH, 'utf8');
  const stamp = source.length + '-' + Date.now();
  return import(`${pathToFileURL(TOKENS_PATH).href}?v=${stamp}`).then((module) => {
    const css = render(module.theme ?? module.default);
    mkdirSync(dirname(OUTPUT_PATH), { recursive: true });

    let previous = '';
    try {
      previous = readFileSync(OUTPUT_PATH, 'utf8');
    } catch {
      /* first run */
    }
    // Writing an identical file would retrigger the watcher in a loop.
    if (previous !== css) writeFileSync(OUTPUT_PATH, css, 'utf8');
    return css;
  });
}

const invokedDirectly =
  process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url;

if (invokedDirectly) {
  generateTheme()
    .then((css) => {
      const count = (css.match(/^\s+--/gm) || []).length;
      console.log(`theme: wrote ${count} CSS variables to src/theme/theme.generated.css`);
    })
    .catch((error) => {
      console.error('theme: generation failed\n', error);
      process.exit(1);
    });
}
