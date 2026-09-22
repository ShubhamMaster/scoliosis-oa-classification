/**
 * Per-grade probability distribution.
 *
 * Showing the full distribution rather than just the winning grade is a
 * deliberate clinical choice: a 0.41/0.39 split between "moderate" and
 * "severe" is a very different result from 0.96/0.02, and a screening tool
 * must make that visible.
 */

import { percent } from '../lib/format';
import type { ClassProbability } from '../lib/types';
import { ToneScope } from './ToneScope';

interface ProbabilityBarsProps {
  items: ClassProbability[];
  /** Grade code the model selected — highlighted in the list. */
  selected: string;
}

export function ProbabilityBars({ items, selected }: ProbabilityBarsProps) {
  return (
    <ul className="prob-list stagger">
      {items.map((item, index) => {
        const isSelected = item.code === selected;
        return (
          <ToneScope
            key={item.code}
            tone={item.tone}
            as="li"
            className={`prob-row${isSelected ? ' prob-row--selected' : ''}`}
            style={{ ['--i' as string]: index }}
          >
            <span className="prob-row__label">
              <span className="dot" style={{ backgroundColor: 'var(--tone-solid)' }} />
              <span className="truncate">{item.label}</span>
            </span>

            <span className="prob-row__track">
              <span
                className="prob-row__fill"
                style={{ width: `${Math.max(item.probability * 100, 1.5)}%` }}
              />
            </span>

            <span className="prob-row__value mono">{percent(item.probability, 1)}</span>
          </ToneScope>
        );
      })}
    </ul>
  );
}
