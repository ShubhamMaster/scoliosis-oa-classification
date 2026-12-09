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
import { CropTool } from '../components/CropTool';
import { Alert, ScanProgress } from '../components/Feedback';
import { Icon } from '../components/Icon';
import { ReportView } from '../components/ReportView';
import { UploadZone } from '../components/UploadZone';
import { useApp } from '../app/AppContext';
import { analyze, ApiError, cropFile, getTextReport } from '../lib/api';
import { milliseconds } from '../lib/format';
import type { CropSuggestion, RegionCode, ScanReport } from '../lib/types';

type RegionChoice = 'auto' | RegionCode;

const REGION_CHOICES: Array<{ value: RegionChoice; label: string }> = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'spine', label: 'Spine' },
  { value: 'knee', label: 'Knee' },
];

export function AnalyzePage() {
  const { config, scaleFor, notify, online, loading: serverChecking } = useApp();
  // Only block once a check has actually failed; while one is in flight the button stays usable.
  const serverDown = !online && !serverChecking;
  const navigate = useNavigate();

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [region, setRegion] = useState<RegionChoice>('auto');
  const [explain, setExplain] = useState(true);
  const [save, setSave] = useState(true);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ScanReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  // True when the input gate refused the upload (not a spine/knee radiograph).
  const [rejected, setRejected] = useState(false);
  const [rejectionTitle, setRejectionTitle] = useState<string | null>(null);
  const [cropping, setCropping] = useState(false);
  const [suggestions, setSuggestions] = useState<CropSuggestion[]>([]);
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

  // On a phone the crop tool opens below the form; bring it into view.
  useEffect(() => {
    if (cropping) resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [cropping]);

  const handleSelect = useCallback((chosen: File) => {
    setFile(chosen);
    setReport(null);
    setError(null);
    setCropping(false);
  }, []);

  const handleClear = useCallback(() => {
    setFile(null);
    setReport(null);
    setError(null);
    setCropping(false);
  }, []);

  const runAnalysis = async (override?: File) => {
    const target = override ?? file;
    if (!target || busy || serverDown) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setBusy(true);
    setError(null);
    setRejected(false);
    setSuggestions([]);
    setReport(null);

    try {
      const result = await analyze(target, {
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
      const wasRejected = caught instanceof ApiError && caught.code === 'unsupported_image';
      setRejected(wasRejected);
      setRejectionTitle(caught instanceof ApiError ? caught.title : null);
      setSuggestions(caught instanceof ApiError ? caught.suggestions : []);
      setError(message);
      notify(
        wasRejected
          ? `Not analysed: ${(caught as ApiError).title ?? 'not a spine or knee X-ray'}`
          : message,
        wasRejected ? 'warning' : 'danger',
      );
    } finally {
      setBusy(false);
    }
  };

  // Analyse one of the regions the server proposed (one knee of two, one X-ray of several).
  const analyseSuggestion = async (suggestion: CropSuggestion) => {
    if (!file || busy) return;
    try {
      const cropped = await cropFile(file, suggestion.box, suggestion.region);
      setFile(cropped);
      setCropping(false);
      await runAnalysis(cropped);
    } catch (caught) {
      notify(caught instanceof Error ? caught.message : 'Could not crop the image.', 'danger');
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
            onCrop={() => setCropping(true)}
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
            onClick={() => void runAnalysis()}
            disabled={!file || busy || serverDown}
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

          {serverDown && (
            <p className="field-hint">
              Analysis is paused because the server is not reachable. Your file stays selected —
              use Retry above once it is back.
            </p>
          )}

          <ScanProgress active={busy} />

          {error && (
            <Alert
              variant={rejected ? 'warning' : 'danger'}
              title={
                rejected
                  ? `Not analysed — ${rejectionTitle ?? 'not a spine or knee X-ray'}`
                  : 'Analysis failed'
              }
              onDismiss={() => setError(null)}
            >
              {error}
              {rejected && file && !cropping && (
                <div className="alert__action">
                  {suggestions.map((suggestion) => (
                    <button
                      key={`${suggestion.box.x}-${suggestion.box.y}`}
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => void analyseSuggestion(suggestion)}
                    >
                      {suggestion.label}
                    </button>
                  ))}
                  <button type="button" className="btn btn-secondary btn-sm" onClick={() => setCropping(true)}>
                    {suggestions.length > 0 ? 'Select the area myself' : 'Crop the picture to one X-ray'}
                  </button>
                </div>
              )}
            </Alert>
          )}
        </section>

        {/* ---------------------------------------------------------------- */}
        {/*  Result panel                                                     */}
        {/* ---------------------------------------------------------------- */}
        <section className="stack" ref={resultRef} aria-label="Scan result">
          {cropping && file && previewUrl && (
            <CropTool
              src={previewUrl}
              file={file}
              onDone={handleSelect}
              onCancel={() => setCropping(false)}
            />
          )}

          {!report && !busy && !cropping && <IdlePanel hasFile={Boolean(file)} />}

          {report && (
            <ReportView
              report={report}
              scale={scale}
              actions={
                <>
                  <button type="button" className="btn btn-secondary btn-sm" onClick={downloadReport}>
                    <Icon name="download" size="sm" />
                    Download report
                  </button>
                  <button type="button" className="btn btn-ghost btn-sm" onClick={() => window.print()}>
                    Print
                  </button>
                  {report.saved && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => navigate(`/report/${report.scan_id}`)}
                    >
                      Open full report
                      <Icon name="arrow-right" size="sm" />
                    </button>
                  )}
                </>
              }
            />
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
