# OrthoScan AI — Frontend

React 18 + TypeScript + Vite. Light clinical interface for the scoliosis / knee OA screening API.

```bash
npm install
npm run dev        # http://localhost:5173, proxies /api to port 8000
npm run build      # regenerates the theme, typechecks, then builds
npm run theme      # regenerate theme.generated.css only
npm run typecheck
```

---

## The theme system

**`src/theme/tokens.js` is the only place any visual value is declared.** Colours, the severity
tone ramps, the typography scale, spacing, radii, border widths, shadows, animation durations and
easings, breakpoints, z-index layers and component geometry all live there.

```
src/theme/tokens.js
        │  scripts/generate-theme.mjs          (flattens to CSS custom properties)
        ▼
src/theme/theme.generated.css                  (auto-generated, gitignored)
        │  imported first in src/index.css
        ▼
every stylesheet consumes var(--...)
```

`colors.primary[600]` becomes `--color-primary-600`; `motion.duration.fast` becomes
`--motion-duration-fast`; `components['control-height-md']` becomes `--ui-control-height-md`.

The Vite plugin in `vite.config.ts` runs the generator on startup and re-runs it whenever
`tokens.js` changes, so re-theming is live in development and correct in the production build.
`tokens.js` is plain ESM (not TS) precisely so the Node generator and the React app can import the
same file.

### To re-theme the application

Edit `tokens.js`. Save. Done — no stylesheet, component or TypeScript file needs to change.

### Severity tones

Backend grades carry a `tone` (`normal` / `mild` / `moderate` / `severe`). Wrapping a subtree in
`<ToneScope tone={...}>` sets `--tone-solid`, `--tone-surface`, `--tone-surface-strong`,
`--tone-border` and `--tone-text` from `colors.severity` in the tokens. Components then style
themselves against those variables without knowing which severity they are rendering — so adding a
grade server-side, or re-mapping one to a different tone, requires no frontend change.

---

## Responsiveness

Layout adapts by available space rather than by device guesswork:

- `clamp()` for fluid type, spacing and section gaps — continuous scaling, no jumps
- `repeat(auto-fit, minmax(...))` grids that reflow to their container
- `flex-wrap` toolbars and chip rows
- `grid-template-areas` where element order must change (the history rows)

There are only four media queries in the entire application — in `styles/app.css` and
`styles/components.css` — for the things that genuinely cannot be expressed fluidly: swapping the
header nav for a thumb-reachable bottom bar, and revealing the second column on the analyze page.
Their values mirror the `breakpoints` block in `tokens.js` and are documented at the top of the
generated CSS.

---

## Motion

All durations and easings come from `motion` in the tokens. Only `transform` and `opacity` are
animated, so nothing triggers layout or paint. Everything is disabled under
`prefers-reduced-motion` (bottom of `styles/animations.css`).

Animation is feedback, not decoration: no entrance sequence delays interaction, and the scan
progress indicator disappears the instant the response resolves.

---

## Structure

```
src/
  theme/
    tokens.js             SOURCE OF TRUTH — edit this to re-theme
    theme.generated.css   auto-generated
    index.ts              typed token access, toneVars(), cssVar()
  styles/
    reset.css             element defaults
    animations.css        keyframes + motion utilities + reduced-motion
    utilities.css         layout primitives, buttons, badges, forms, tables
    app.css               header, nav, page scaffolding, footer, hero
    components.css        viewer, upload, gauges, history, feedback
  components/
    RadiographViewer.tsx  scan / heat map / draggable compare wipe + overlays
    UploadZone.tsx        drag-drop / click / paste, client-side validation
    ConfidenceRing.tsx    SVG gauge
    ProbabilityBars.tsx   full grade distribution
    SeverityScale.tsx     renders any backend grading scale
    Metrics.tsx           stat cards, pipeline timings, quality meter, data list
    Feedback.tsx          alerts, calibration banner, toasts, skeletons, progress
    ToneScope.tsx         severity tone scoping
    Icon.tsx              inline icon set (no icon package)
  pages/                  Dashboard, Analyze, History, ModelInfo
  lib/                    api.ts (typed client), types.ts, format.ts
  app/                    AppContext (metadata + toasts), Layout (shell)
```

`Dashboard` ships with the shell; the other routes are lazy-loaded.

---

## Configuration

`VITE_API_BASE` overrides the API origin (default `/api`, proxied to port 8000 in dev). An unset or
blank value falls back to `/api`. If the backend is missing or unreachable the interface still
loads, shows an "Analysis server is not reachable" banner with a Retry button, and only the
analyse action is disabled.

No clinical constant is hard-coded here — grade labels, angle ranges, tones and thresholds all
come from `GET /api/meta/scales` and `GET /api/meta/config`.
