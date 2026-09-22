/**
 * The scan workflow: upload -> analyse -> read the report.
 *
 * Performance notes
 * -----------------
 * * The object URL preview renders the moment a file is chosen, so the user
 *   sees their radiograph before any network activity.
 * * The report payload carries the processed image and heat map inline as
 *   WebP data URIs, so the result paints with zero follow-up requests.
 * * There are no artificial delays anywhere: the progress indicator is
 *   removed the instant the response resolves.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Alert, ScanProgress } from '../components/Feedback';
import { Icon } from '../components/Icon';
import { DataList, PipelineTimeline, QualityMeter } from '../components/Metrics';
import { ProbabilityBars } from '../components/ProbabilityBars';
import { RadiographViewer } from '../components/RadiographViewer';
import { SeverityScale } from '../components/SeverityScale';
import { ConfidenceRing } from '../components/ConfidenceRing';
import { ToneBadge, ToneScope } from '../components/ToneScope';
import { UploadZone } from '../components/UploadZone';
import { useApp } from '../app/AppContext';
import { analyze, getTextReport } from '../lib/api';
import { degrees, formatDateTime, milliseconds, percent } from '../lib/format';
import type { RegionCode, ScanReport } from '../lib/types';

type RegionChoice = 'auto' | RegionCode;

const REGION_CHOICES: Array<{ value: RegionChoice; label: string }> = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'spine', label: 'Spine' },
  { value: 'knee', label: 'Knee' },
];

export function AnalyzePage() {
  const { config, scaleFor, notify } = useApp();
  const navigate = useNavigate();

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [region, setRegion] = useState<RegionChoice>('auto');
  const [explain, setExplain] = useState(true);
  const [save, setSave] = useState(true);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ScanReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  // Object URLs are a leak if they are not revoked when the file changes.
  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const handleSelect = useCallback((chosen: File) => {
    setFile(chosen);
    setReport(null);
    setError(null);
  }, []);

  const handleClear = useCallback(() => {
    setFile(null);
    setReport(null);
    setError(null);
  }, []);

  const runAnalysis = async () => {
    if (!file || busy) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setBusy(true);
    setError(null);
    setReport(null);

    try {
      const result = await analyze(file, {
        region: region === 'auto' ? null : region,
        explain,
        save,
        signal: controller.signal,
      });
      setReport(result);
      notify(
        `Analysis complete in ${milliseconds(result.pipeline.total_ms)}`,
        result.prediction.low_confidence ? 'warning' : 'success',
      );
      // Let the result render before scrolling to it.
      requestAnimationFrame(() =>
        resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
      );
    } catch (caught) {
      if ((caught as Error)?.name === 'AbortError') return;
      const message = caught instanceof Error ? caught.message : 'Analysis failed.';
      setError(message);
      notify(message, 'danger');
    } finally {
      setBusy(false);
    }
  };

  const downloadReport = async () => {
    if (!report) return;
    try {
      const { text } = await getTextReport(report.scan_id);
      const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `orthoscan-${report.scan_id}.txt`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (caught) {
      notify(caught instanceof Error ? caught.message : 'Could not build the report.', 'danger');
    }
  };

  const scale = report ? scaleFor(report.region.code) : null;

  return (
    <div className="container page">
      <header className="page__header">
        <p className="eyebrow">New analysis</p>
        <h1>Upload a radiograph</h1>
        <p className="text-lead">
          Spinal or knee X-ray. The body region is detected automatically, severity is graded
          against the clinical scale, and a Grad-CAM heat map shows the evidence behind the call.
        </p>
      </header>

      <div className="analyze-grid">
        {/* ---------------------------------------------------------------- */}
        {/*  Input panel                                                      */}
        {/* ---------------------------------------------------------------- */}
        <section className="card stack animate-rise" aria-label="Scan input">
          <UploadZone
            config={config}
            file={file}
            previewUrl={previewUrl}
            onSelect={handleSelect}
            onClear={handleClear}
            disabled={busy}
          />

          <div className="stack-sm">
            <span className="field-label">Body region</span>
            <div className="segmented" role="group" aria-label="Body region">
              {REGION_CHOICES.map((choice) => (
                <button
                  key={choice.value}
                  type="button"
                  aria-pressed={region === choice.value}
                  disabled={busy}
                  onClick={() => setRegion(choice.value)}
                >
                  {choice.label}
                </button>
              ))}
            </div>
            <p className="field-hint">
              Auto-detect routes the image to the spine or knee network. Override it if the
              detected region is wrong.
            </p>
          </div>

          <div className="stack-sm">
            <Toggle
              checked={explain}
              onChange={setExplain}
              disabled={busy}
              label="Generate Grad-CAM explanation"
              hint="Adds roughly 200 ms — worth it for clinical interpretability."
            />
            <Toggle
              checked={save}
              onChange={setSave}
              disabled={busy}
              label="Save to scan history"
            />
          </div>

          <button
            type="button"
            className="btn btn-primary btn-lg"
            onClick={runAnalysis}
            disabled={!file || busy}
          >
            {busy ? (
              <>
                <Icon name="refresh" size="sm" className="animate-spin" />
                Analysing…
              </>
            ) : (
              <>
                <Icon name="scan" size="sm" />
                Analyse radiograph
              </>
            )}
          </button>

          <ScanProgress active={busy} />

          {error && (
            <Alert variant="danger" title="Analysis failed" onDismiss={() => setError(null)}>
              {error}
            </Alert>
          )}
        </section>

        {/* ---------------------------------------------------------------- */}
        {/*  Result panel                                                     */}
        {/* ---------------------------------------------------------------- */}
        <section className="stack" ref={resultRef} aria-label="Scan result">
          {!report && !busy && <IdlePanel hasFile={Boolean(file)} />}

          {report && (
            <>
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
                    sublabel={
                      report.prediction.source === 'cobb_angle' ? 'trace quality' : 'confidence'
                    }
                  />
                </div>

                <p className="verdict__summary">{report.prediction.summary}</p>

                <div className="verdict__chips">
                  <ToneBadge tone={report.prediction.tone}>
                    {report.prediction.short_label}
                  </ToneBadge>
                  {report.cobb && (
                    <span className="badge badge-brand">
                      Cobb {degrees(report.cobb.angle_deg)} ({report.cobb.method})
                    </span>
                  )}
                  {report.prediction.source === 'cobb_angle' && (
                    <span className="badge badge-accent">Graded from measured angle</span>
                  )}
                  <span className="badge badge-neutral">
                    <Icon name="clock" size="sm" />
                    {milliseconds(report.pipeline.total_ms)}
                  </span>
                  {report.prediction.low_confidence && (
                    <span className="badge badge-neutral">Low confidence</span>
                  )}
                </div>

                <div className="verdict__actions no-print">
                  <button type="button" className="btn btn-secondary btn-sm" onClick={downloadReport}>
                    <Icon name="download" size="sm" />
                    Download report
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => window.print()}
                  >
                    Print
                  </button>
                  {report.saved && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => navigate('/history')}
                    >
                      View in history
                      <Icon name="arrow-right" size="sm" />
                    </button>
                  )}
                </div>
              </ToneScope>

              {report.notes.length > 0 && (
                <Alert
                  variant={report.model.calibrated ? 'warning' : 'danger'}
                  title="Notes on this result"
                >
                  <ul className="note-list">
                    {report.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </Alert>
              )}

              <div className="card-flush animate-rise">
                <RadiographViewer
                  scanImage={report.images.processed}
                  heatmapImage={report.images.heatmap}
                  regionsOfInterest={report.explainability.regions_of_interest}
                  cobb={report.cobb}
                  filename={report.filename}
                />
              </div>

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

              <div className="grid-auto-md">
                <div className="card animate-rise">
                  <div className="card-header">
                    <div>
                      <h3 className="card-title">Classifier distribution</h3>
                      <p className="card-subtitle">
                        Top-2 margin {percent(report.prediction.margin, 1)} · entropy{' '}
                        {report.prediction.entropy.toFixed(2)}
                        {report.prediction.source === 'cobb_angle' &&
                          ' · not used for the reported grade'}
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
              </div>

              <div className="card animate-rise">
                <div className="card-header">
                  <div>
                    <h3 className="card-title">Clinical interpretation</h3>
                    <p className="card-subtitle">Generated from the {scale?.name ?? 'grading'} scale</p>
                  </div>
                </div>
                <div className="stack">
                  <Finding
                    title="Radiographic findings"
                    body={report.prediction.radiographic_findings}
                  />
                  <Finding title="Recommendation" body={report.prediction.recommendation} />
                  {report.cobb && (
                    <Finding
                      title="Cobb angle measurement"
                      body={
                        `Reported angle ${degrees(report.cobb.angle_deg)} via the ${report.cobb.method} ` +
                        `estimator. Geometric midline trace: ${degrees(report.cobb.geometric_angle_deg)} ` +
                        `(trace quality ${percent(report.cobb.geometric_confidence, 0)})` +
                        (report.cobb.model_angle_deg !== null
                          ? `; regression head: ${degrees(report.cobb.model_angle_deg)}.`
                          : '.')
                      }
                    />
                  )}
                  <p className="disclaimer">{report.disclaimer}</p>
                </div>
              </div>

              <div className="grid-auto-md">
                <div className="card animate-rise">
                  <div className="card-header">
                    <div>
                      <h3 className="card-title">Pipeline timing</h3>
                      <p className="card-subtitle">Measured server-side, per stage</p>
                    </div>
                  </div>
                  <PipelineTimeline
                    timings={report.pipeline.timings_ms}
                    total={report.pipeline.total_ms}
                  />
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
                          <span className="badge badge-accent">
                            {report.model.checkpoint ?? 'trained'}
                          </span>
                        ) : (
                          <span className="badge badge-neutral">Uncalibrated</span>
                        ),
                      ],
                      ['Device', <span className="mono">{report.model.device}</span>],
                      ['Explainability', report.explainability.enabled ? 'Grad-CAM' : 'Disabled'],
                      [
                        'Preprocessing',
                        <span className="text-xs mono">
                          {report.pipeline.preprocess_stages.join(' → ')}
                        </span>,
                      ],
                    ]}
                  />
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  Local pieces                                                               */
/* -------------------------------------------------------------------------- */

function Toggle({
  checked,
  onChange,
  label,
  hint,
  disabled,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  label: string;
  hint?: string;
  disabled?: boolean;
}) {
  return (
    <div>
      <label className="switch">
        <input
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span className="switch-track">
          <span className="switch-thumb" />
        </span>
        <span>{label}</span>
      </label>
      {hint && <p className="field-hint">{hint}</p>}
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

function IdlePanel({ hasFile }: { hasFile: boolean }) {
  return (
    <div className="card idle-panel animate-fade">
      <span className="idle-panel__icon">
        <Icon name={hasFile ? 'sparkle' : 'image'} size="lg" />
      </span>
      <h3 className="card-title">{hasFile ? 'Ready to analyse' : 'No radiograph yet'}</h3>
      <p className="text-sm text-secondary">
        {hasFile
          ? 'Press “Analyse radiograph” to run the pipeline. Typical end-to-end time is well under a second.'
          : 'Upload a spinal or knee X-ray on the left. Results, the severity grade and the Grad-CAM explanation appear here.'}
      </p>
    </div>
  );
}
