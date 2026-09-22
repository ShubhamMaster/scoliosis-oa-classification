/**
 * Scopes a subtree to one clinical severity tone.
 *
 * Children then style themselves with `var(--tone-solid)`, `var(--tone-surface)`
 * and friends without ever knowing which severity they are showing. That is
 * what lets the backend introduce a new grade or re-map an existing one to a
 * different tone with no frontend change at all.
 */

import type { CSSProperties, ElementType, ReactNode } from 'react';
import { toneVars } from '../theme';

interface ToneScopeProps {
  tone: string | null | undefined;
  as?: ElementType;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
  [key: string]: unknown;
}

export function ToneScope({
  tone,
  as: Component = 'div',
  className,
  style,
  children,
  ...rest
}: ToneScopeProps) {
  return (
    <Component
      className={className}
      style={{ ...toneVars(tone), ...style } as CSSProperties}
      {...rest}
    >
      {children}
    </Component>
  );
}

/** A tone-coloured pill, e.g. "Moderate Scoliosis". */
export function ToneBadge({
  tone,
  children,
  withDot = true,
  className = '',
}: {
  tone: string | null | undefined;
  children: ReactNode;
  withDot?: boolean;
  className?: string;
}) {
  return (
    <ToneScope tone={tone} as="span" className={`badge badge-tone ${className}`.trim()}>
      {withDot && <span className="dot" style={{ backgroundColor: 'var(--tone-solid)' }} />}
      {children}
    </ToneScope>
  );
}
