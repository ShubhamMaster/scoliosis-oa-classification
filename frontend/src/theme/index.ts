/**
 * Typed access to the design tokens from TypeScript.
 *
 * Components should prefer CSS variables (`var(--color-primary-600)`) for
 * anything the stylesheet can express. This module exists for the cases that
 * genuinely need a value in JS — SVG geometry, canvas drawing, and mapping a
 * backend `tone` onto its colour set.
 *
 * Both paths read the SAME `tokens.js`, so there is still exactly one place to
 * change the theme.
 */

import { theme } from './tokens';
import type { Tone } from '../lib/types';

export { theme };
export const { colors, motion, breakpoints, spacing, radius, shadow } = theme;

/**
 * CSS custom properties that scope an element to one severity tone.
 *
 * Any component inside a `ToneScope` can then use `var(--tone-solid)` etc.
 * without knowing which severity it is rendering — which is why adding a new
 * severity tier to the backend needs no new CSS.
 */
export type ToneVars = {
  '--tone-surface': string;
  '--tone-surface-strong': string;
  '--tone-border': string;
  '--tone-solid': string;
  '--tone-solid-strong': string;
  '--tone-text': string;
};

const TONE_FALLBACK: Tone = 'normal';

export function toneVars(tone: string | null | undefined): ToneVars {
  const key = (tone ?? TONE_FALLBACK) as Tone;
  const ramp = colors.severity[key] ?? colors.severity[TONE_FALLBACK];

  return {
    '--tone-surface': ramp[50],
    '--tone-surface-strong': ramp[100],
    '--tone-border': ramp[200],
    '--tone-solid': ramp[500],
    '--tone-solid-strong': ramp[600],
    '--tone-text': ramp[700],
  };
}

/** Ordered tones, used for legends and the severity scale strip. */
export const TONE_ORDER: Tone[] = ['normal', 'mild', 'moderate', 'severe'];

/** Reads a generated CSS variable at runtime (for canvas/SVG that needs a literal). */
export function cssVar(name: string, fallback = ''): string {
  if (typeof window === 'undefined') return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

/** Parses a motion duration token ("220ms") into a number for JS timers. */
export function durationMs(token: keyof typeof motion.duration): number {
  return Number.parseFloat(motion.duration[token]) || 0;
}
