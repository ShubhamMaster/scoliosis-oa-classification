/**
 * The full clinical report for one scan.
 *
 * Used in two places: inline on the Analyze page right after a scan, and on
 * the stand-alone report page (`/report/:scanId`) for stored scans. The layout
 * is driven by the width of the report itself (a CSS container query), not the
 * viewport, so it is one column in the narrow Analyze panel or on a phone and
 * two columns — radiograph beside the findings — wherever there is room.
 */

import type { ReactNode } from 'react';
import { degrees, formatDateTime, milliseconds, percent } from '../lib/format';
import type { ScaleDefinition, ScanReport } from '../lib/types';
import { ConfidenceRing } from './ConfidenceRing';
import { Alert } from './Feedback';
import { Icon } from './Icon';
import { DataList, PipelineTimeline, QualityMeter } from './Metrics';
import { ProbabilityBars } from './ProbabilityBars';
import { RadiographViewer } from './RadiographViewer';
import { SeverityScale } from './SeverityScale';
import { ToneBadge, ToneScope } from './ToneScope';

interface ReportViewProps {
  report: ScanReport;
  scale: ScaleDefinition | null;
  /** Buttons shown under the verdict (download, print, navigation). */
  actions?: ReactNode;
}

/** Held-out accuracy of each output level, in plain words. Numbers come from the backend. */
function reliabilityText(report: ScanReport): string | null {
  const acc = report.clinical?.held_out_accuracy;
  if (!acc) return null;
  const pct = (value: number | null | undefined) => (value == null ? null : percent(value, 1));
  if (report.region.code === 'knee') {
    const parts = [
      pct(acc.oa_detection) && `osteoarthritis present or absent: ${pct(acc.oa_detection)}`,
      pct(acc.severity_group) && `severity group: ${pct(acc.severity_group)}`,
      pct(acc.exact_grade) && `exact KL grade: ${pct(acc.exact_grade)}`,
      pct(acc.within_one_grade) && `within one KL grade: ${pct(acc.within_one_grade)}`,
    ].filter(Boolean);
    return parts.length
      ? `Correct on held-out test radiographs — ${parts.join('; ')}. Use the severity group and the OA decision for screening; treat the exact grade as indicative.`
      : null;
  }
  const parts = [
    pct(acc.band_from_angle) && `severity band from the predicted angle: ${pct(acc.band_from_angle)}`,
    pct(acc.band_from_class_head) && `class head alone: ${pct(acc.band_from_class_head)}`,
    acc.angle_mae_deg != null && `mean Cobb angle error: ${acc.angle_mae_deg.toFixed(1)}°`,
  ].filter(Boolean);
  return parts.length ? `Correct on held-out synthetic test radiographs — ${parts.join('; ')}.` : null;
}

/** The three or four numbers a reader wants before anything else. */
function keyFigures(report: ScanReport): Array<{ label: string; value: string; hint?: string }> {
  const figures: Array<{ label: string; value: string; hint?: string }> = [];
  if (report.cobb) {
    figures.push({
      label: 'Cobb angle',
      value: degrees(report.cobb.angle_deg),
      hint: report.cobb.method === 'model' ? 'regression network' : 'geometric trace',
    });
  }
  if (report.clinical?.oa_probability !== undefined) {
    figures.push({
      label: 'OA probability',
      value: percent(report.clinical.oa_probability, 0),
      hint: report.clinical.oa_present ? 'osteoarthritis present' : 'no definite osteoarthritis',
    });
  }
  figures.push({
    label: report.prediction.source === 'cobb_angle' ? 'Trace quality' : 'Confidence',
    value: percent(report.prediction.confidence, 0),
    hint: report.prediction.low_confidence ? 'below reporting threshold' : 'for the reported grade',
  });
  if (report.spine_screening) {
    figures.push({
      label: 'Screening',
      value: report.spine_screening.predicted_label,
      hint: `${percent(report.spine_screening.confidence, 0)} · real-radiograph network`,
    });
  }
  figures.push({
    label: 'Image quality',
    value: `${report.quality.score.toFixed(0)} / 100`,
    hint: report.quality.notes.length ? 'see notes' : 'no quality issues flagged',
  });
  return figures;
}

export function ReportView({ report, scale, actions }: ReportViewProps) {
  const reliability = reliabilityText(report);
  const processed = report.images.processed ?? report.images.processed_url ?? null;
  const heatmap = report.images.heatmap ?? report.images.heatmap_url ?? null;

  return (
    <div className="report">
      <ToneScope tone={report.prediction.tone} className="card verdict animate-rise">
        <div className="verdict__head">
          <div className="stack-sm" style={{ minWidth: 0 }}>
            <div className="row-tight">
              <Icon
                name={report.region.code === 'spine' ? 'spine' : 'knee'}
                size="sm"
                className="text-secondary"
              />
              <span className="text-xs text-tertiary">{report.region.label}</span>
            </div>
            <h2 className="verdict__title">{report.prediction.grade_label}</h2>
            <p className="text-sm text-secondary">{report.condition.name}</p>
          </div>

          <ConfidenceRing
            value={report.prediction.confidence}
            tone={report.prediction.tone}
            sublabel={report.prediction.source === 'cobb_angle' ? 'trace quality' : 'confidence'}
          />
        </div>

        <p className="verdict__summary">{report.prediction.summary}</p>

        <div className="verdict__chips">
          <ToneBadge tone={report.prediction.tone}>{report.prediction.short_label}</ToneBadge>
          {report.cobb && (
            <span className="badge badge-brand">
              Cobb {degrees(report.cobb.angle_deg)} ({report.cobb.method})
            </span>
          )}
          {report.prediction.source === 'cobb_angle' && (
            <span className="badge badge-accent">Graded from measured angle</span>
          )}
          {report.prediction.source === 'cobb_angle_model' && (
            <span className="badge badge-accent">Band from predicted Cobb angle</span>
          )}
          {report.clinical?.group_label && report.clinical.tone && (
            <ToneBadge tone={report.clinical.tone}>{report.clinical.group_label}</ToneBadge>
          )}
          {report.clinical?.oa_present !== undefined && (
            <span className="badge badge-brand">
              {report.clinical.oa_present ? 'Osteoarthritis present' : 'No definite osteoarthritis'}
            </span>
          )}
          <span className="badge badge-neutral">
            <Icon name="clock" size="sm" />
            {milliseconds(report.pipeline.total_ms)}
          </span>
          {report.prediction.low_confidence && (
            <span className="badge badge-neutral">Low confidence</span>
          )}
        </div>

        <dl className="key-figures">
          {keyFigures(report).map((figure) => (
            <div key={figure.label} className="key-figure">
              <dt>{figure.label}</dt>
              <dd className="mono">{figure.value}</dd>
              {figure.hint && <span className="key-figure__hint">{figure.hint}</span>}
            </div>
          ))}
        </dl>

        {actions && <div className="verdict__actions no-print">{actions}</div>}
      </ToneScope>

      {report.notes.length > 0 && (
        <Alert variant={report.model.calibrated ? 'warning' : 'danger'} title="Notes on this result">
          <ul className="note-list">
            {report.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </Alert>
      )}

      <div className="report__body">
        <div className="report__visual">
          <div className="card-flush animate-rise">
            <RadiographViewer
              scanImage={processed}
              heatmapImage={heatmap}
              regionsOfInterest={report.explainability.regions_of_interest}
              cobb={report.cobb}
              contentBox={report.display?.content_box ?? null}
              filename={report.filename}
            />
          </div>
        </div>

        <div className="report__details">
          {report.plain_language && (
            <div className="card plain animate-rise">
              <div className="card-header">
                <div>
                  <p className="eyebrow">In simple words</p>
                  <h3 className="card-title">{report.plain_language.headline}</h3>
                </div>
              </div>
              <dl className="plain__points">
                {report.plain_language.points.map((point) => (
                  <div key={point.title} className="plain__point">
                    <dt>{point.title}</dt>
                    <dd>{point.text}</dd>
                  </div>
                ))}
              </dl>
              <div className="plain__next">
                <Icon name="arrow-right" size="sm" />
                <div>
                  <strong>What to do next</strong>
                  <p>{report.plain_language.next_step}</p>
                </div>
              </div>
              <p className="disclaimer">{report.plain_language.reminder}</p>
            </div>
          )}

          {scale && (
            <div className="card animate-rise">
              <div className="card-header">
                <div>
                  <h3 className="card-title">{scale.name}</h3>
                  <p className="card-subtitle">{scale.measurement}</p>
                </div>
              </div>
              <SeverityScale
                scale={scale}
                activeCode={report.prediction.grade_code}
                measuredAngle={report.cobb?.angle_deg ?? null}
              />
            </div>
          )}

          <div className="card animate-rise">
            <div className="card-header">
              <div>
                <h3 className="card-title">Clinical interpretation</h3>
                <p className="card-subtitle">Generated from the {scale?.name ?? 'grading'} scale</p>
              </div>
            </div>
            <div className="stack">
              <Finding title="Radiographic findings" body={report.prediction.radiographic_findings} />
              <Finding title="Recommendation" body={report.prediction.recommendation} />
              {reliability && <Finding title="How reliable is this output" body={reliability} />}
              {report.cobb && (
                <Finding
                  title="Cobb angle measurement"
                  body={
                    `Reported angle ${degrees(report.cobb.angle_deg)} via the ${report.cobb.method} estimator` +
                    (report.cobb.model_angle_deg !== null
                      ? ` (regression head ${degrees(report.cobb.model_angle_deg)})`
                      : '') +
                    '. ' +
                    (report.cobb.column
                      ? `Spinal column located by the column network (${percent(report.cobb.column.confidence, 0)} confidence); ` +
                        `its centreline gives ${degrees(report.cobb.column.angle_deg ?? 0)} as an independent cross-check.`
                      : `Geometric midline trace: ${degrees(report.cobb.geometric_angle_deg)} ` +
                        `(trace quality ${percent(report.cobb.geometric_confidence, 0)}).`)
                  }
                />
              )}
              {report.spine_screening && (
                <div className="stack">
                  <Finding
                    title="Real-radiograph spine screening"
                    body={
                      `${report.spine_screening.predicted_label} ` +
                      `(${percent(report.spine_screening.confidence, 0)} confidence, ` +
                      `${report.spine_screening.model.backbone}, trained on ` +
                      `${report.spine_screening.model.dataset ?? 'real spinal radiographs'}).`
                    }
                  />
                  <ProbabilityBars
                    items={report.spine_screening.probabilities}
                    selected={report.spine_screening.predicted_code}
                  />
                </div>
              )}
              <p className="disclaimer">{report.disclaimer}</p>
            </div>
          </div>
        </div>
      </div>

      <div className="report__grid">
        <div className="card animate-rise">
          <div className="card-header">
            <div>
              <h3 className="card-title">Classifier distribution</h3>
              <p className="card-subtitle">
                Top-2 margin {percent(report.prediction.margin, 1)} · entropy{' '}
                {report.prediction.entropy.toFixed(2)}
                {report.prediction.source === 'cobb_angle' && ' · not used for the reported grade'}
                {report.prediction.source === 'cobb_angle_model' &&
                  ' · cross-check only; the band comes from the Cobb angle'}
              </p>
            </div>
          </div>
          <ProbabilityBars
            items={report.prediction.probabilities}
            selected={report.prediction.classifier_grade_code}
          />
        </div>

        <div className="card animate-rise">
          <div className="card-header">
            <div>
              <h3 className="card-title">Image quality</h3>
              <p className="card-subtitle">Objective, no-reference metrics</p>
            </div>
          </div>
          <QualityMeter
            score={report.quality.score}
            sharpness={report.quality.sharpness}
            contrast={report.quality.contrast}
            brightness={report.quality.brightness}
          />
        </div>

        <div className="card animate-rise">
          <div className="card-header">
            <div>
              <h3 className="card-title">Pipeline timing</h3>
              <p className="card-subtitle">Measured server-side, per stage</p>
            </div>
          </div>
          <PipelineTimeline timings={report.pipeline.timings_ms} total={report.pipeline.total_ms} />
        </div>

        <div className="card animate-rise">
          <div className="card-header">
            <div>
              <h3 className="card-title">Run details</h3>
              <p className="card-subtitle">Provenance for this result</p>
            </div>
          </div>
          <DataList
            items={[
              ['Scan ID', <span className="mono">{report.scan_id}</span>],
              ['Captured', formatDateTime(report.created_at)],
              ['Source file', report.filename],
              [
                'Region routing',
                report.region.source === 'user'
                  ? 'Set manually'
                  : `${percent(report.region.confidence, 1)} confidence`,
              ],
              ['Backbone', <span className="mono">{report.model.backbone}</span>],
              [
                'Weights',
                report.model.calibrated ? (
                  <span className="badge badge-accent">{report.model.checkpoint ?? 'trained'}</span>
                ) : (
                  <span className="badge badge-neutral">Uncalibrated</span>
                ),
              ],
              ...(report.model.ensemble
                ? ([
                    [
                      'Ensemble',
                      `${report.model.ensemble.size} networks voted · ` +
                        `${percent(report.model.ensemble.agreement, 0)} chose this grade`,
                    ],
                  ] as Array<[string, ReactNode]>)
                : []),
              ['Device', <span className="mono">{report.model.device}</span>],
              ['Explainability', report.explainability.enabled ? 'Grad-CAM' : 'Disabled'],
              [
                'Preprocessing',
                <span className="text-xs mono">{report.pipeline.preprocess_stages.join(' → ')}</span>,
              ],
            ]}
          />
        </div>
      </div>
    </div>
  );
}

function Finding({ title, body }: { title: string; body: string }) {
  return (
    <div className="finding">
      <h4 className="finding__title">{title}</h4>
      <p className="finding__body">{body}</p>
    </div>
  );
}
