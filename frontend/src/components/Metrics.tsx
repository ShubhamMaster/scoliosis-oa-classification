/**
 * Small measurement/readout components shared across pages.
 */

import type { ReactNode } from 'react';
import { milliseconds } from '../lib/format';
import { Icon, type IconName } from './Icon';
import { ToneScope } from './ToneScope';

/* -------------------------------------------------------------------------- */
/*  Stat card                                                                  */
/* -------------------------------------------------------------------------- */

export function StatCard({
  icon,
  label,
  value,
  hint,
  tone,
  index = 0,
}: {
  icon: IconName;
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: string | null;
  index?: number;
}) {
  return (
    <ToneScope
      tone={tone ?? 'normal'}
      className={`stat-card${tone ? ' stat-card--toned' : ''}`}
      style={{ ['--i' as string]: index }}
    >
      <span className="stat-card__icon">
        <Icon name={icon} />
      </span>
      <div className="stat-card__body">
        <p className="stat-card__label">{label}</p>
        <p className="stat-card__value">{value}</p>
        {hint && <p className="stat-card__hint">{hint}</p>}
      </div>
    </ToneScope>
  );
}

/* -------------------------------------------------------------------------- */
/*  Pipeline timings                                                           */
/* -------------------------------------------------------------------------- */

const STAGE_LABELS: Record<string, string> = {
  preprocess: 'Preprocessing',
  route: 'Region routing',
  classify: 'Classification',
  gradcam: 'Grad-CAM backward pass',
  measure: 'Cobb measurement',
  render: 'Overlay rendering',
  persist: 'Storage',
};

/**
 * Where the milliseconds actually went. Shown instead of a vague spinner so
 * performance is inspectable rather than asserted.
 */
export function PipelineTimeline({
  timings,
  total,
}: {
  timings: Record<string, number>;
  total: number;
}) {
  const entries = Object.entries(timings).filter(([, value]) => value > 0);
  const max = Math.max(...entries.map(([, value]) => value), 1);

  return (
    <div className="timeline">
      <ul className="timeline__list stagger">
        {entries.map(([stage, value], index) => (
          <li key={stage} className="timeline__row" style={{ ['--i' as string]: index }}>
            <span className="timeline__label">{STAGE_LABELS[stage] ?? stage}</span>
            <span className="timeline__track">
              <span className="timeline__fill" style={{ width: `${(value / max) * 100}%` }} />
            </span>
            <span className="timeline__value mono">{milliseconds(value)}</span>
          </li>
        ))}
      </ul>
      <div className="timeline__total">
        <Icon name="clock" size="sm" />
        <span>
          Total <strong className="mono">{milliseconds(total)}</strong> on the server
        </span>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  Image quality                                                              */
/* -------------------------------------------------------------------------- */

/** Maps a 0–100 image-quality score onto the severity tones (inverted). */
function qualityTone(score: number): string {
  if (score >= 70) return 'normal';
  if (score >= 50) return 'mild';
  if (score >= 30) return 'moderate';
  return 'severe';
}

export function QualityMeter({
  score,
  sharpness,
  contrast,
  brightness,
}: {
  score: number;
  sharpness: number;
  contrast: number;
  brightness: number;
}) {
  return (
    <ToneScope tone={qualityTone(score)} className="quality">
      <div className="quality__head">
        <span className="quality__score mono">{score.toFixed(0)}</span>
        <span className="quality__of text-xs text-tertiary">/ 100</span>
      </div>

      <div className="quality__bar">
        <span className="quality__fill" style={{ width: `${Math.max(score, 2)}%` }} />
      </div>

      <dl className="quality__metrics">
        <div>
          <dt>Sharpness</dt>
          <dd className="mono">{sharpness.toFixed(0)}</dd>
        </div>
        <div>
          <dt>Contrast</dt>
          <dd className="mono">{contrast.toFixed(0)}</dd>
        </div>
        <div>
          <dt>Brightness</dt>
          <dd className="mono">{brightness.toFixed(0)}</dd>
        </div>
      </dl>
    </ToneScope>
  );
}

/* -------------------------------------------------------------------------- */
/*  Key/value readout                                                          */
/* -------------------------------------------------------------------------- */

export function DataList({ items }: { items: Array<[string, ReactNode]> }) {
  return (
    <dl className="data-list">
      {items.map(([key, value]) => (
        <div key={key} className="data-list__row">
          <dt>{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
