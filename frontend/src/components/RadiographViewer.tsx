/**
 * Radiograph viewer with an explainability overlay.
 *
 * Three view modes:
 *   `scan`    the preprocessed radiograph on its own
 *   `overlay` the Grad-CAM heatmap blended over it
 *   `compare` a draggable split so the clinician can wipe between the two and
 *             see exactly what the heatmap is covering
 *
 * The spine midline and the model's regions of interest are drawn as an SVG
 * layer in normalised (0–1) coordinates, so they stay aligned at any rendered
 * size without JavaScript recalculating anything on resize.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import type { CobbResult, RegionOfInterest } from '../lib/types';
import { Icon } from './Icon';

type ViewMode = 'scan' | 'overlay' | 'compare';

interface RadiographViewerProps {
  scanImage: string | null;
  heatmapImage: string | null;
  regionsOfInterest?: RegionOfInterest[];
  cobb?: CobbResult | null;
  filename?: string;
  /** Start in compare mode when an explanation exists. */
  defaultMode?: ViewMode;
}

const MODE_LABELS: Record<ViewMode, string> = {
  scan: 'Radiograph',
  overlay: 'Heat map',
  compare: 'Compare',
};

export function RadiographViewer({
  scanImage,
  heatmapImage,
  regionsOfInterest = [],
  cobb = null,
  filename,
  defaultMode = 'compare',
}: RadiographViewerProps) {
  const hasHeatmap = Boolean(heatmapImage);
  const [mode, setMode] = useState<ViewMode>(hasHeatmap ? defaultMode : 'scan');
  const [split, setSplit] = useState(55);
  const [showRegions, setShowRegions] = useState(true);
  const [showMidline, setShowMidline] = useState(true);
  const frameRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  // A new scan may or may not have an explanation; keep the mode valid.
  useEffect(() => {
    if (!hasHeatmap && mode !== 'scan') setMode('scan');
  }, [hasHeatmap, mode]);

  const updateSplit = useCallback((clientX: number) => {
    const frame = frameRef.current;
    if (!frame) return;
    const rect = frame.getBoundingClientRect();
    if (rect.width === 0) return;
    const ratio = ((clientX - rect.left) / rect.width) * 100;
    setSplit(Math.max(0, Math.min(100, ratio)));
  }, []);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (mode !== 'compare') return;
    draggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateSplit(event.clientX);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateSplit(event.clientX);
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  // Keyboard control of the split — the wipe must not be mouse-only.
  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (mode !== 'compare') return;
    const step = event.shiftKey ? 10 : 2;
    if (event.key === 'ArrowLeft') {
      setSplit((value) => Math.max(0, value - step));
      event.preventDefault();
    } else if (event.key === 'ArrowRight') {
      setSplit((value) => Math.min(100, value + step));
      event.preventDefault();
    }
  };

  if (!scanImage) {
    return (
      <div className="viewer viewer--empty">
        <Icon name="image" size="lg" />
        <p className="text-sm text-secondary">No radiograph loaded</p>
      </div>
    );
  }

  const midline = cobb?.midline ?? [];
  const showOverlayLayer = mode === 'overlay' || mode === 'compare';

  return (
    <div className="viewer">
      <div className="viewer__toolbar no-print">
        <div className="segmented" role="group" aria-label="Viewer mode">
          {(Object.keys(MODE_LABELS) as ViewMode[]).map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={mode === value}
              disabled={value !== 'scan' && !hasHeatmap}
              onClick={() => setMode(value)}
            >
              {MODE_LABELS[value]}
            </button>
          ))}
        </div>

        <div className="viewer__toggles">
          {regionsOfInterest.length > 0 && (
            <button
              type="button"
              className={`chip-toggle${showRegions ? ' chip-toggle--on' : ''}`}
              aria-pressed={showRegions}
              onClick={() => setShowRegions((v) => !v)}
            >
              <Icon name="layers" size="sm" />
              Focus areas
            </button>
          )}
          {midline.length > 0 && (
            <button
              type="button"
              className={`chip-toggle${showMidline ? ' chip-toggle--on' : ''}`}
              aria-pressed={showMidline}
              onClick={() => setShowMidline((v) => !v)}
            >
              <Icon name="spine" size="sm" />
              Spinal midline
            </button>
          )}
        </div>
      </div>

      <div
        ref={frameRef}
        className={`viewer__frame viewer__frame--${mode}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={handleKeyDown}
        role={mode === 'compare' ? 'slider' : undefined}
        tabIndex={mode === 'compare' ? 0 : undefined}
        aria-label={mode === 'compare' ? 'Reveal heat map' : undefined}
        aria-valuenow={mode === 'compare' ? Math.round(split) : undefined}
        aria-valuemin={mode === 'compare' ? 0 : undefined}
        aria-valuemax={mode === 'compare' ? 100 : undefined}
        style={{ ['--split' as string]: `${split}%` }}
      >
        <img
          className="viewer__image"
          src={scanImage}
          alt={filename ? `Preprocessed radiograph: ${filename}` : 'Preprocessed radiograph'}
          draggable={false}
        />

        {showOverlayLayer && heatmapImage && (
          <img
            className={`viewer__image viewer__image--overlay${
              mode === 'compare' ? ' viewer__image--clipped' : ''
            }`}
            src={heatmapImage}
            alt="Grad-CAM heat map highlighting the regions that drove the prediction"
            draggable={false}
          />
        )}

        <svg className="viewer__annotations" viewBox="0 0 100 100" preserveAspectRatio="none">
          {showMidline && midline.length > 1 && (
            <polyline
              className="viewer__midline"
              points={midline.map((p) => `${p.x * 100},${p.y * 100}`).join(' ')}
              vectorEffect="non-scaling-stroke"
            />
          )}
          {showRegions &&
            regionsOfInterest.map((roi, index) => (
              <rect
                key={`${roi.x}-${roi.y}-${index}`}
                className="viewer__roi"
                x={roi.x * 100}
                y={roi.y * 100}
                width={roi.width * 100}
                height={roi.height * 100}
                rx="1"
                vectorEffect="non-scaling-stroke"
                style={{ ['--i' as string]: index }}
              />
            ))}
        </svg>

        {cobb?.apex && showMidline && (
          <span
            className="viewer__apex"
            style={{ left: `${cobb.apex.x * 100}%`, top: `${cobb.apex.y * 100}%` }}
            title={`Curve apex — ${cobb.angle_deg.toFixed(1)}°`}
          >
            <span className="viewer__apex-dot" />
            <span className="viewer__apex-label mono">{cobb.angle_deg.toFixed(1)}°</span>
          </span>
        )}

        {mode === 'compare' && (
          <div className="viewer__handle" aria-hidden="true">
            <span className="viewer__handle-grip" />
          </div>
        )}
      </div>

      <p className="viewer__caption text-xs text-tertiary">
        {mode === 'compare'
          ? 'Drag the divider — or use the arrow keys — to wipe between the radiograph and the heat map.'
          : mode === 'overlay'
            ? 'Warmer colours mark the regions that most influenced the prediction.'
            : 'Preprocessed radiograph: border-cropped, contrast-enhanced and denoised.'}
      </p>
    </div>
  );
}
