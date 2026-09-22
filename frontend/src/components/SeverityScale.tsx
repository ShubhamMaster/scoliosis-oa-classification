/**
 * The full clinical grading scale, with the predicted grade marked.
 *
 * Every grade, label, tone and angle range is supplied by the backend scale
 * definition — this component renders whatever scale it is handed, which is
 * why one component serves both Cobb severity bands and the five-point
 * Kellgren-Lawrence scale.
 */

import { degrees } from '../lib/format';
import type { ScaleDefinition } from '../lib/types';
import { ToneScope } from './ToneScope';

interface SeverityScaleProps {
  scale: ScaleDefinition;
  activeCode: string;
  /** Measured Cobb angle — draws a position marker on the angle axis. */
  measuredAngle?: number | null;
}

/** Upper bound used to lay out the open-ended final band on the angle axis. */
const ANGLE_AXIS_MAX = 60;

export function SeverityScale({ scale, activeCode, measuredAngle = null }: SeverityScaleProps) {
  const hasAngles = scale.grades.every((grade) => grade.angle_min !== null);
  const markerPosition =
    measuredAngle != null
      ? Math.max(0, Math.min(100, (measuredAngle / ANGLE_AXIS_MAX) * 100))
      : null;

  return (
    <div className="scale">
      <div className="scale__track stagger">
        {scale.grades.map((grade, index) => {
          const isActive = grade.code === activeCode;
          return (
            <ToneScope
              key={grade.code}
              tone={grade.tone}
              className={`scale__band${isActive ? ' scale__band--active' : ''}`}
              style={{ ['--i' as string]: index }}
              title={grade.summary}
            >
              <span className="scale__band-bar" />
              <span className="scale__band-label">{grade.short_label}</span>
              {hasAngles && (
                <span className="scale__band-range mono">
                  {grade.angle_max === null
                    ? `${grade.angle_min}°+`
                    : `${grade.angle_min}–${grade.angle_max! - 1}°`}
                </span>
              )}
            </ToneScope>
          );
        })}
      </div>

      {markerPosition !== null && (
        <div className="scale__axis" aria-hidden="true">
          <div className="scale__marker" style={{ left: `${markerPosition}%` }}>
            <span className="scale__marker-pin" />
            <span className="scale__marker-value mono">{degrees(measuredAngle!)}</span>
          </div>
        </div>
      )}

      <p className="text-xs text-tertiary scale__reference">{scale.reference}</p>
    </div>
  );
}
