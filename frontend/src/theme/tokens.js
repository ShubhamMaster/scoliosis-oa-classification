/**
 * ============================================================================
 *  DESIGN TOKENS — THE SINGLE SOURCE OF TRUTH FOR THE ENTIRE UI
 * ============================================================================
 *
 *  Nothing in this application hard-codes a colour, a spacing value, a radius,
 *  a font size, a shadow, a duration or a breakpoint. Every one of them is
 *  declared here and only here.
 *
 *  HOW IT REACHES THE SCREEN
 *  -------------------------
 *    tokens.js  ->  scripts/generate-theme.mjs  ->  src/theme/theme.generated.css
 *
 *  The generator flattens this object into CSS custom properties on `:root`
 *  (e.g. `colors.primary[600]` becomes `--color-primary-600`) and every
 *  stylesheet in the app consumes them via `var(...)`. A Vite plugin re-runs
 *  the generator whenever this file changes, so edits are live in dev.
 *
 *  TO RE-THEME THE WHOLE APPLICATION
 *  ---------------------------------
 *    1. Edit the values below.
 *    2. Save.
 *  That's it. No stylesheet, component or TypeScript file needs to change.
 *
 *  The app is intentionally light-only: clinical imaging is read against a
 *  light neutral background so the radiograph itself is the darkest element
 *  on screen and perceived contrast in the x-ray is maximised.
 * ============================================================================
 */

/* -------------------------------------------------------------------------- */
/*  1. COLOUR PALETTE                                                          */
/* -------------------------------------------------------------------------- */

export const colors = {
  /** Brand / primary action colour — a calm, clinical blue. */
  primary: {
    50: '#eff5ff',
    100: '#dbe8fe',
    200: '#bfd7fe',
    300: '#93bbfd',
    400: '#6098fa',
    500: '#3b76f6',
    600: '#2159e8',
    700: '#1a45d4',
    800: '#1c3aac',
    900: '#1d3688',
    950: '#152354',
  },

  /** Secondary accent — teal, used for explainability and data highlights. */
  accent: {
    50: '#effdfa',
    100: '#c8fbf0',
    200: '#91f5e3',
    300: '#53e7d2',
    400: '#22cfbc',
    500: '#0ab2a3',
    600: '#028f85',
    700: '#05726c',
    800: '#095b58',
    900: '#0c4b49',
    950: '#002d2e',
  },

  /** Neutral ramp — every surface, border and text colour derives from here. */
  neutral: {
    0: '#ffffff',
    25: '#fcfdfe',
    50: '#f7f9fc',
    100: '#eef2f8',
    200: '#e3e9f2',
    300: '#cfd8e6',
    400: '#9aa8bf',
    500: '#6b7a93',
    600: '#4d5b72',
    700: '#38445a',
    800: '#263041',
    850: '#1f2836',
    900: '#161d29',
    950: '#0c1119',
  },

  /**
   * Clinical severity tones. These map 1:1 onto the `tone` field returned by
   * the backend grading scales (`app/ml/grading.py`), so adding a grade server
   * side only requires a tone entry here.
   */
  severity: {
    normal: {
      50: '#ecfdf3',
      100: '#d1fadf',
      200: '#a6f4c5',
      400: '#32d583',
      500: '#12b76a',
      600: '#039855',
      700: '#027a48',
      900: '#054f31',
    },
    mild: {
      50: '#fffaeb',
      100: '#fef0c7',
      200: '#fedf89',
      400: '#fdb022',
      500: '#f79009',
      600: '#dc6803',
      700: '#b54708',
      900: '#7a2e0e',
    },
    moderate: {
      50: '#fff4ed',
      100: '#ffe6d5',
      200: '#ffd6ae',
      400: '#ff914d',
      500: '#ef6820',
      600: '#e04f16',
      700: '#b93815',
      900: '#772917',
    },
    severe: {
      50: '#fef3f2',
      100: '#fee4e2',
      200: '#fecdca',
      400: '#f97066',
      500: '#f04438',
      600: '#d92d20',
      700: '#b42318',
      900: '#7a271a',
    },
  },

  /** Status colours for toasts, banners and form validation. */
  status: {
    info: '#2159e8',
    infoSurface: '#eff5ff',
    success: '#039855',
    successSurface: '#ecfdf3',
    warning: '#dc6803',
    warningSurface: '#fffaeb',
    danger: '#d92d20',
    dangerSurface: '#fef3f2',
  },

  /** Fixed values that are not part of a ramp. */
  common: {
    white: '#ffffff',
    black: '#000000',
    transparent: 'transparent',
    /** Backdrop behind modals and the image lightbox. */
    overlay: 'rgba(12, 17, 25, 0.55)',
    /** Tint used for drag-over states on the upload zone. */
    dropTint: 'rgba(33, 89, 232, 0.06)',
    /** The neutral mat a radiograph is displayed against. */
    imageMat: '#0c1119',
  },
};

/**
 * Semantic aliases. Components reference THESE, not raw ramp steps, so a
 * palette swap only requires changing the ramp above.
 */
export const semantic = {
  // Surfaces
  'bg-canvas': colors.neutral[50],
  'bg-surface': colors.neutral[0],
  'bg-surface-raised': colors.neutral[0],
  'bg-subtle': colors.neutral[100],
  'bg-muted': colors.neutral[200],
  'bg-inverse': colors.neutral[900],
  'bg-brand-subtle': colors.primary[50],
  'bg-accent-subtle': colors.accent[50],

  // Text
  'text-primary': colors.neutral[900],
  'text-secondary': colors.neutral[600],
  'text-tertiary': colors.neutral[500],
  'text-placeholder': colors.neutral[400],
  'text-inverse': colors.neutral[0],
  'text-brand': colors.primary[700],
  'text-link': colors.primary[600],

  // Borders
  'border-subtle': colors.neutral[200],
  'border-default': colors.neutral[300],
  'border-strong': colors.neutral[400],
  'border-brand': colors.primary[500],
  'border-focus': colors.primary[500],

  // Interactive
  'action-primary': colors.primary[600],
  'action-primary-hover': colors.primary[700],
  'action-primary-active': colors.primary[800],
  'action-secondary': colors.neutral[0],
  'action-secondary-hover': colors.neutral[100],
  'action-ghost-hover': colors.primary[50],
  'action-disabled': colors.neutral[200],
  'action-disabled-text': colors.neutral[400],
};

/* -------------------------------------------------------------------------- */
/*  2. TYPOGRAPHY                                                              */
/* -------------------------------------------------------------------------- */

export const typography = {
  family: {
    sans: "'Inter', 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif",
    /** Used for measurements, IDs and anything that must align in columns. */
    mono: "'JetBrains Mono', 'SF Mono', 'Cascadia Mono', Consolas, monospace",
  },

  /**
   * Fluid type scale. `clamp()` means the UI adapts continuously between
   * mobile and desktop instead of jumping at breakpoints — this is why very
   * few media queries are needed anywhere in the stylesheets.
   */
  size: {
    '2xs': 'clamp(0.625rem, 0.61rem + 0.08vw, 0.6875rem)',
    xs: 'clamp(0.6875rem, 0.67rem + 0.09vw, 0.75rem)',
    sm: 'clamp(0.8125rem, 0.79rem + 0.1vw, 0.875rem)',
    base: 'clamp(0.875rem, 0.85rem + 0.12vw, 0.9375rem)',
    md: 'clamp(0.9375rem, 0.9rem + 0.15vw, 1rem)',
    lg: 'clamp(1rem, 0.96rem + 0.2vw, 1.125rem)',
    xl: 'clamp(1.125rem, 1.06rem + 0.3vw, 1.375rem)',
    '2xl': 'clamp(1.375rem, 1.24rem + 0.6vw, 1.75rem)',
    '3xl': 'clamp(1.625rem, 1.4rem + 1vw, 2.25rem)',
    '4xl': 'clamp(2rem, 1.6rem + 1.8vw, 3rem)',
    '5xl': 'clamp(2.5rem, 1.9rem + 2.6vw, 3.75rem)',
  },

  weight: {
    regular: '400',
    medium: '500',
    semibold: '600',
    bold: '700',
  },

  leading: {
    none: '1',
    tight: '1.2',
    snug: '1.35',
    normal: '1.55',
    relaxed: '1.7',
  },

  tracking: {
    tighter: '-0.03em',
    tight: '-0.015em',
    normal: '0',
    wide: '0.02em',
    wider: '0.06em',
    widest: '0.12em',
  },
};

/* -------------------------------------------------------------------------- */
/*  3. SPACING — 4px base grid                                                 */
/* -------------------------------------------------------------------------- */

export const spacing = {
  0: '0',
  px: '1px',
  0.5: '0.125rem',
  1: '0.25rem',
  1.5: '0.375rem',
  2: '0.5rem',
  2.5: '0.625rem',
  3: '0.75rem',
  3.5: '0.875rem',
  4: '1rem',
  5: '1.25rem',
  6: '1.5rem',
  7: '1.75rem',
  8: '2rem',
  10: '2.5rem',
  12: '3rem',
  14: '3.5rem',
  16: '4rem',
  20: '5rem',
  24: '6rem',
  32: '8rem',
};

/* -------------------------------------------------------------------------- */
/*  4. SHAPE                                                                   */
/* -------------------------------------------------------------------------- */

export const radius = {
  none: '0',
  xs: '0.25rem',
  sm: '0.375rem',
  md: '0.5rem',
  lg: '0.75rem',
  xl: '1rem',
  '2xl': '1.25rem',
  '3xl': '1.75rem',
  full: '9999px',
};

export const borderWidth = {
  0: '0',
  thin: '1px',
  medium: '1.5px',
  thick: '2px',
  heavy: '3px',
};

/* -------------------------------------------------------------------------- */
/*  5. ELEVATION                                                               */
/* -------------------------------------------------------------------------- */

/** Soft, layered shadows — the depth cue for a light clinical interface. */
export const shadow = {
  none: 'none',
  xs: '0 1px 2px rgba(16, 24, 40, 0.05)',
  sm: '0 1px 3px rgba(16, 24, 40, 0.08), 0 1px 2px rgba(16, 24, 40, 0.05)',
  md: '0 4px 8px -2px rgba(16, 24, 40, 0.08), 0 2px 4px -2px rgba(16, 24, 40, 0.05)',
  lg: '0 12px 16px -4px rgba(16, 24, 40, 0.07), 0 4px 6px -2px rgba(16, 24, 40, 0.04)',
  xl: '0 20px 24px -4px rgba(16, 24, 40, 0.09), 0 8px 8px -4px rgba(16, 24, 40, 0.03)',
  '2xl': '0 28px 56px -12px rgba(16, 24, 40, 0.18)',
  /** Focus ring — keyboard accessibility is not optional. */
  focus: '0 0 0 3px rgba(33, 89, 232, 0.22)',
  focusDanger: '0 0 0 3px rgba(217, 45, 32, 0.20)',
  /** Inner shadow used on the radiograph viewport. */
  inset: 'inset 0 1px 3px rgba(16, 24, 40, 0.10)',
};

/* -------------------------------------------------------------------------- */
/*  6. MOTION                                                                  */
/* -------------------------------------------------------------------------- */

/**
 * Durations are deliberately short. Animation here is feedback, not
 * decoration — an interface a clinician uses repeatedly must never feel like
 * it is making them wait. Every animation in the app is also wrapped in a
 * `prefers-reduced-motion` guard (see animations.css).
 */
export const motion = {
  duration: {
    instant: '80ms',
    fast: '140ms',
    normal: '220ms',
    slow: '340ms',
    slower: '520ms',
    deliberate: '800ms',
  },
  easing: {
    /** Default for most transitions. */
    standard: 'cubic-bezier(0.2, 0, 0, 1)',
    /** Elements entering the screen. */
    entrance: 'cubic-bezier(0.05, 0.7, 0.1, 1)',
    /** Elements leaving. */
    exit: 'cubic-bezier(0.3, 0, 0.8, 0.15)',
    /** Subtle overshoot for confirmations and badges. */
    spring: 'cubic-bezier(0.34, 1.56, 0.64, 1)',
    linear: 'linear',
  },
  /** Stagger step for list/grid entrance choreography. */
  stagger: '55ms',
};

/* -------------------------------------------------------------------------- */
/*  7. LAYOUT                                                                  */
/* -------------------------------------------------------------------------- */

export const layout = {
  'container-max': '1320px',
  'container-narrow': '860px',
  'container-pad': 'clamp(1rem, 4vw, 2.5rem)',
  'header-height': '4rem',
  'section-gap': 'clamp(2rem, 5vw, 4.5rem)',
  'card-pad': 'clamp(1rem, 2.5vw, 1.75rem)',
  /** Minimum column width for auto-fitting grids — drives responsiveness. */
  'grid-min-sm': '13rem',
  'grid-min-md': '17rem',
  'grid-min-lg': '22rem',
};

/** Breakpoints, in pixels. Consumed by the generator for media queries and
 *  exported for the handful of JS checks that need them. */
export const breakpoints = {
  xs: 480,
  sm: 640,
  md: 768,
  lg: 1024,
  xl: 1280,
  '2xl': 1536,
};

export const zIndex = {
  base: '0',
  raised: '10',
  sticky: '100',
  header: '200',
  dropdown: '300',
  overlay: '400',
  modal: '500',
  toast: '600',
  tooltip: '700',
};

/* -------------------------------------------------------------------------- */
/*  8. COMPONENT-LEVEL TOKENS                                                  */
/* -------------------------------------------------------------------------- */

/** Values that describe recurring component geometry. */
export const components = {
  'control-height-sm': '2rem',
  'control-height-md': '2.5rem',
  'control-height-lg': '3rem',
  'control-height-xl': '3.5rem',
  'icon-sm': '1rem',
  'icon-md': '1.25rem',
  'icon-lg': '1.5rem',
  'icon-xl': '2rem',
  'avatar-sm': '2rem',
  'avatar-md': '2.5rem',
  'progress-track': '0.5rem',
  'scrollbar-width': '0.625rem',
  'viewer-min-height': 'clamp(18rem, 42vh, 30rem)',
  // Tallest the radiograph may be drawn; its width follows from its own aspect ratio.
  'viewer-max-height': 'min(72vh, 44rem)',
};

/* -------------------------------------------------------------------------- */
/*  9. THEME OBJECT                                                            */
/* -------------------------------------------------------------------------- */

export const theme = {
  colors,
  semantic,
  typography,
  spacing,
  radius,
  borderWidth,
  shadow,
  motion,
  layout,
  breakpoints,
  zIndex,
  components,
};

export default theme;
