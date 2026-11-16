/**
 * Crop an upload to one radiograph before analysing it.
 *
 * Real-world pictures are rarely the tidy single view the networks were trained
 * on: a knee film usually shows both knees, a spine picture may be a before /
 * after pair, a phone photo includes the lightbox and the desk. Rather than
 * guessing, the user draws a box around the one view to analyse — one knee
 * joint, or one front view of the spine — and that region is what gets uploaded.
 *
 * Mouse, touch and keyboard all work: drag on the picture to draw a box, drag
 * inside it to move it, drag a corner to resize it, or use the arrow keys
 * (Shift to resize). Cropping happens in the browser at the image's full
 * resolution; nothing is sent until "Use this area" is pressed.
 */

import { useCallback, useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react';
import { Icon } from './Icon';

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface CropToolProps {
  src: string;
  file: File;
  onDone: (cropped: File) => void;
  onCancel: () => void;
}

type Drag =
  | { kind: 'draw'; anchorX: number; anchorY: number }
  | { kind: 'move'; offsetX: number; offsetY: number }
  | null;

const MIN = 0.06;
const START: Box = { x: 0.12, y: 0.12, w: 0.76, h: 0.76 };
const CORNERS = ['nw', 'ne', 'sw', 'se'] as const;

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

export function CropTool({ src, file, onDone, onCancel }: CropToolProps) {
  const [box, setBox] = useState<Box>(START);
  const [busy, setBusy] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const dragRef = useRef<Drag>(null);

  const locate = useCallback((event: { clientX: number; clientY: number }) => {
    const rect = stageRef.current!.getBoundingClientRect();
    return {
      x: clamp((event.clientX - rect.left) / rect.width, 0, 1),
      y: clamp((event.clientY - rect.top) / rect.height, 0, 1),
    };
  }, []);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    const point = locate(event);
    const corner = (event.target as HTMLElement).dataset.corner;
    if (corner) {
      // Resizing = redrawing from the opposite corner.
      dragRef.current = {
        kind: 'draw',
        anchorX: corner.includes('w') ? box.x + box.w : box.x,
        anchorY: corner.includes('n') ? box.y + box.h : box.y,
      };
    } else if (
      point.x > box.x && point.x < box.x + box.w && point.y > box.y && point.y < box.y + box.h
    ) {
      dragRef.current = { kind: 'move', offsetX: point.x - box.x, offsetY: point.y - box.y };
    } else {
      dragRef.current = { kind: 'draw', anchorX: point.x, anchorY: point.y };
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    const point = locate(event);
    if (drag.kind === 'move') {
      setBox((current) => ({
        ...current,
        x: clamp(point.x - drag.offsetX, 0, 1 - current.w),
        y: clamp(point.y - drag.offsetY, 0, 1 - current.h),
      }));
    } else {
      const x = Math.min(drag.anchorX, point.x);
      const y = Math.min(drag.anchorY, point.y);
      setBox({
        x,
        y,
        w: Math.max(MIN, Math.abs(point.x - drag.anchorX)),
        h: Math.max(MIN, Math.abs(point.y - drag.anchorY)),
      });
    }
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    dragRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    // Keep the box inside the picture after a draw that ran to the edge.
    setBox((current) => {
      const w = Math.min(current.w, 1 - current.x);
      const h = Math.min(current.h, 1 - current.y);
      return { ...current, w, h };
    });
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = 0.02;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    setBox((current) =>
      event.shiftKey
        ? {
            ...current,
            w: clamp(current.w + move[0], MIN, 1 - current.x),
            h: clamp(current.h + move[1], MIN, 1 - current.y),
          }
        : {
            ...current,
            x: clamp(current.x + move[0], 0, 1 - current.w),
            y: clamp(current.y + move[1], 0, 1 - current.h),
          },
    );
  };

  const apply = async () => {
    const image = imageRef.current;
    if (!image || busy) return;
    setBusy(true);
    try {
      const sx = Math.round(box.x * image.naturalWidth);
      const sy = Math.round(box.y * image.naturalHeight);
      const sw = Math.max(1, Math.round(box.w * image.naturalWidth));
      const sh = Math.max(1, Math.round(box.h * image.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = sw;
      canvas.height = sh;
      canvas.getContext('2d')!.drawImage(image, sx, sy, sw, sh, 0, 0, sw, sh);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('The browser could not crop this image.');
      const stem = file.name.replace(/\.[^.]+$/, '');
      onDone(new File([blob], `${stem}-crop.png`, { type: 'image/png' }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card crop animate-rise">
      <div className="card-header">
        <div>
          <h3 className="card-title">Select the X-ray to analyse</h3>
          <p className="card-subtitle">
            Draw a box around <strong>one</strong> view: a single knee joint, or one front view of
            the spine from neck to pelvis. Leave out labels, borders and other X-rays.
          </p>
        </div>
      </div>

      <div className="crop__frame">
        <div
          ref={stageRef}
          className="crop__stage"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onKeyDown={handleKeyDown}
          tabIndex={0}
          role="application"
          aria-label="Crop area. Arrow keys move the box, Shift plus arrow keys resize it."
        >
          <img ref={imageRef} className="crop__image" src={src} alt="" draggable={false} />
          <div
            className="crop__box"
            style={{
              left: `${box.x * 100}%`,
              top: `${box.y * 100}%`,
              width: `${box.w * 100}%`,
              height: `${box.h * 100}%`,
            }}
          >
            {CORNERS.map((corner) => (
              <span key={corner} className={`crop__handle crop__handle--${corner}`} data-corner={corner} />
            ))}
          </div>
        </div>
      </div>

      <div className="crop__actions">
        <button type="button" className="btn btn-primary" onClick={apply} disabled={busy}>
          <Icon name="scan" size="sm" />
          Use this area
        </button>
        <button type="button" className="btn btn-secondary" onClick={() => setBox(START)} disabled={busy}>
          Reset
        </button>
        <button type="button" className="btn btn-ghost" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
      </div>
    </div>
  );
}
