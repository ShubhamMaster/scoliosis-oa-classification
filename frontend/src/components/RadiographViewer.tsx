/**
 * Radiograph viewer with an explainability overlay.
 *
 * Three view modes:
 *   `scan`    the preprocessed radiograph on its own
 *   `overlay` the Grad-CAM heatmap blended over it
 *   `compare` a draggable split so the clinician can wipe between the two and
 *             see exactly what the heatmap is covering
 *
 * Geometry — why the markings stay on the anatomy
 * ------------------------------------------------
 * The server works on a square, letterboxed copy of the radiograph, and every
 * marking (spinal column, midline, apex, focus boxes) is expressed in that
 * square's normalised 0–1 coordinates. The viewer therefore builds a `canvas`
 * element that is *exactly* that square and puts the images and the SVG layer
 * inside it, so they can never drift apart. The visible `stage` is a window
 * onto the canvas showing only the part that contains the radiograph (the
 * `contentBox`), which hides the letterbox bars and lets a tall spine film use
 * the full height. Nothing is recomputed in JavaScript on resize.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import type { CobbResult, ContentBox, RegionOfInterest } from '../lib/types';
import { Icon } from './Icon';

type ViewMode = 'scan' | 'overlay' | 'compare';

interface RadiographViewerProps {
  scanImage: string | null;
  heatmapImage: string | null;
  regionsOfInterest?: RegionOfInterest[];
  cobb?: CobbResult | null;
  /** Where the radiograph sits inside the square working image (normalised). */
  contentBox?: ContentBox | null;
  filename?: string;
  /** Start in compare mode when an explanation exists. */
  defaultMode?: ViewMode;
}

const MODE_LABELS: Record<ViewMode, string> = {
  scan: 'Radiograph',
  overlay: 'Heat map',
  compare: 'Compare',
};

const FULL_BOX: ContentBox = { x: 0, y: 0, width: 1, height: 1 };

const toPoints = (points: Array<{ x: number; y: number }>) =>
  points.map((p) => `${p.x * 100},${p.y * 100}`).join(' ');

export function RadiographViewer({
  scanImage,
  heatmapImage,
  regionsOfInterest = [],
  cobb = null,
  contentBox = null,
  filename,
  defaultMode = 'compare',
}: RadiographViewerProps) {
  const hasHeatmap = Boolean(heatmapImage);
  const [mode, setMode] = useState<ViewMode>(hasHeatmap ? defaultMode : 'scan');
  const [split, setSplit] = useState(55);
  const [showRegions, setShowRegions] = useState(true);
  const [showSpine, setShowSpine] = useState(true);
  const stageRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  // A new scan may or may not have an explanation; keep the mode valid.
  useEffect(() => {
    if (!hasHeatmap && mode !== 'scan') setMode('scan');
  }, [hasHeatmap, mode]);

  const updateSplit = useCallback((clientX: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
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

  const box =
    contentBox && contentBox.width > 0.05 && contentBox.height > 0.05 ? contentBox : FULL_BOX;
  const midline = cobb?.midline ?? [];
  const column = cobb?.column ?? null;
  const columnOutline =
    column && column.left_edge.length > 1
      ? [...column.left_edge, ...[...column.right_edge].reverse()]
      : [];
  const hasSpineMarks = midline.length > 1 || columnOutline.length > 2;
  const showOverlayLayer = mode === 'overlay' || mode === 'compare';

  // The stage shows `box`; the canvas is the whole square, shifted and scaled so that
  // `box` exactly fills the stage. The wipe position is converted into canvas space.
  const stageStyle = {
    '--viewer-aspect': String(box.width / box.height),
    '--split': `${split}%`,
  } as CSSProperties;
  const canvasStyle = {
    width: `${100 / box.width}%`,
    height: `${100 / box.height}%`,
    left: `${(-box.x / box.width) * 100}%`,
    top: `${(-box.y / box.height) * 100}%`,
    '--clip-right': `${100 - (box.x + (split / 100) * box.width) * 100}%`,
  } as CSSProperties;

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
          {hasSpineMarks && (
            <button
              type="button"
              className={`chip-toggle${showSpine ? ' chip-toggle--on' : ''}`}
              aria-pressed={showSpine}
              onClick={() => setShowSpine((v) => !v)}
            >
              <Icon name="spine" size="sm" />
              {column ? 'Spinal column' : 'Spinal midline'}
            </button>
          )}
        </div>
      </div>

      <div className="viewer__frame">
        <div
          ref={stageRef}
          className={`viewer__stage viewer__stage--${mode}`}
          style={stageStyle}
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
        >
          <div className="viewer__canvas" style={canvasStyle}>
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
              {showSpine && columnOutline.length > 2 && (
                <polygon
                  className="viewer__column"
                  points={toPoints(columnOutline)}
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {showSpine && midline.length > 1 && (
                <polyline
                  className="viewer__midline"
                  points={toPoints(midline)}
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

            {cobb?.apex && showSpine && (
              <span
                className={`viewer__apex${cobb.apex.x > 0.6 ? ' viewer__apex--left' : ''}`}
                style={{ left: `${cobb.apex.x * 100}%`, top: `${cobb.apex.y * 100}%` }}
                title={`Curve apex — ${cobb.angle_deg.toFixed(1)}°`}
              >
                <span className="viewer__apex-dot" />
                <span className="viewer__apex-label mono">{cobb.angle_deg.toFixed(1)}°</span>
              </span>
            )}
          </div>

          {mode === 'compare' && (
            <div className="viewer__handle" aria-hidden="true">
              <span className="viewer__handle-grip" />
            </div>
          )}
        </div>
      </div>

      <p className="viewer__caption text-xs text-tertiary">
        {mode === 'compare'
          ? 'Drag the divider — or use the arrow keys — to wipe between the radiograph and the heat map.'
          : mode === 'overlay'
            ? 'Warmer colours mark the regions that most influenced the prediction.'
            : 'Preprocessed radiograph: border-cropped, contrast-enhanced and denoised.'}
        {showSpine && column
          ? ' The shaded band is the spinal column found by the column network; the dashed line is its centreline.'
          : showSpine && midline.length > 1
            ? ' The dashed line is an approximate brightness-based midline trace.'
            : ''}
      </p>
    </div>
  );
}
