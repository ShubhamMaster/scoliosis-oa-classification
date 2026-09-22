/**
 * Circular confidence gauge.
 *
 * Drawn with SVG so it stays crisp at any size and scales with the layout
 * rather than a fixed pixel box. The arc animates on by stroke-dashoffset —
 * a compositor-friendly property — and respects reduced-motion via
 * animations.css.
 */

import { useId } from 'react';
import { percent } from '../lib/format';
import { ToneScope } from './ToneScope';

interface ConfidenceRingProps {
  /** 0–1 */
  value: number;
  tone?: string | null;
  label?: string;
  sublabel?: string;
  /** Diameter in px of the SVG viewBox; the rendered size is fluid. */
  size?: number;
  thickness?: number;
}

export function ConfidenceRing({
  value,
  tone = 'normal',
  label,
  sublabel,
  size = 132,
  thickness = 10,
}: ConfidenceRingProps) {
  const gradientId = useId();
  const clamped = Math.max(0, Math.min(1, value));
  const radius = (size - thickness) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - clamped);

  return (
    <ToneScope tone={tone} className="confidence-ring">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        role="img"
        aria-label={`${label ?? 'Confidence'}: ${percent(clamped, 1)}`}
      >
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="var(--tone-solid)" />
            <stop offset="100%" stopColor="var(--tone-solid-strong)" />
          </linearGradient>
        </defs>

        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--tone-surface-strong)"
          strokeWidth={thickness}
        />
        <circle
          className="confidence-ring__arc"
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={`url(#${gradientId})`}
          strokeWidth={thickness}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          style={{ ['--draw-length' as string]: circumference }}
        />
      </svg>

      <div className="confidence-ring__center">
        <span className="confidence-ring__value">{percent(clamped, 0)}</span>
        {sublabel && <span className="confidence-ring__sublabel">{sublabel}</span>}
      </div>
    </ToneScope>
  );
}
