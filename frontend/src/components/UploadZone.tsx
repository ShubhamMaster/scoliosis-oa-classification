/**
 * Drag-and-drop / click / paste upload surface.
 *
 * Validation happens here rather than after the round trip, so an oversized or
 * unsupported file is rejected instantly instead of after an upload. The
 * limits come from `GET /api/meta/config` — they are not duplicated in the UI.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import { bytes, shortenFilename } from '../lib/format';
import type { AppConfig } from '../lib/types';
import { Icon } from './Icon';

interface UploadZoneProps {
  onSelect: (file: File) => void;
  config: AppConfig | null;
  disabled?: boolean;
  /** Currently staged file, shown as a preview inside the zone. */
  file: File | null;
  previewUrl: string | null;
  onClear: () => void;
  /** Open the crop tool for the staged image. */
  onCrop?: () => void;
}

export function UploadZone({
  onSelect,
  config,
  disabled = false,
  file,
  previewUrl,
  onClear,
  onCrop,
}: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const accept = config?.accepted_mime_types.join(',') ?? 'image/*';
  const maxBytes = config?.max_upload_bytes ?? 20 * 1024 * 1024;

  const validate = useCallback(
    (candidate: File): string | null => {
      if (config && config.accepted_mime_types.length > 0) {
        const type = candidate.type.toLowerCase();
        if (type && !config.accepted_mime_types.includes(type)) {
          return `${candidate.type} is not a supported image format.`;
        }
      }
      if (candidate.size > maxBytes) {
        return `File is ${bytes(candidate.size)} — the limit is ${bytes(maxBytes)}.`;
      }
      if (candidate.size === 0) return 'That file is empty.';
      return null;
    },
    [config, maxBytes],
  );

  const accept_file = useCallback(
    (candidate: File | null | undefined) => {
      if (!candidate) return;
      const problem = validate(candidate);
      setError(problem);
      if (!problem) onSelect(candidate);
    },
    [onSelect, validate],
  );

  // Pasting a screenshot of an x-ray is a genuinely common clinical workflow.
  useEffect(() => {
    if (disabled) return undefined;
    const handlePaste = (event: ClipboardEvent) => {
      const item = Array.from(event.clipboardData?.items ?? []).find((entry) =>
        entry.type.startsWith('image/'),
      );
      if (item) accept_file(item.getAsFile());
    };
    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [accept_file, disabled]);

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    accept_file(event.dataTransfer.files?.[0]);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!disabled) setDragging(true);
  };

  if (file && previewUrl) {
    return (
      <div className="upload upload--filled animate-scale">
        <img className="upload__preview" src={previewUrl} alt="" />
        <div className="upload__meta">
          <p className="upload__filename truncate" title={file.name}>
            {shortenFilename(file.name, 34)}
          </p>
          <p className="text-xs text-tertiary">
            {bytes(file.size)} · {file.type || 'image'}
          </p>
        </div>
        <div className="row-tight">
          {onCrop && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onCrop}
              disabled={disabled}
              title="Select one X-ray or one knee inside this picture"
            >
              Crop
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => inputRef.current?.click()}
            disabled={disabled}
          >
            Replace
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-sm btn-icon"
            onClick={onClear}
            disabled={disabled}
            aria-label="Remove selected image"
          >
            <Icon name="close" size="sm" />
          </button>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept={accept}
          className="visually-hidden"
          onChange={(event) => accept_file(event.target.files?.[0])}
        />
      </div>
    );
  }

  return (
    <div className="stack-sm">
      <div
        className={`upload${isDragging ? ' upload--dragging' : ''}${
          disabled ? ' upload--disabled' : ''
        }`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={() => setDragging(false)}
role="button"
        tabIndex={disabled ? -1 : 0}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            if (!disabled) inputRef.current?.click();
          }
        }}
        aria-label="Upload an X-ray image"
      >
        <span className="upload__icon">
          <Icon name="upload" size="lg" />
        </span>

        <p className="upload__title">
          Drop an X-ray here, <span className="upload__link">browse</span> or paste
        </p>
        <p className="text-xs text-tertiary">
          Spinal (PA) or knee (AP) radiograph · PNG, JPEG, BMP, TIFF, WebP · up to{' '}
          {bytes(maxBytes)}
        </p>

        <input
          ref={inputRef}
          type="file"
          accept={accept}
          className="visually-hidden"
          disabled={disabled}
          onChange={(event) => accept_file(event.target.files?.[0])}
        />
      </div>

      {error && (
        <div className="alert alert-danger animate-fade" role="alert">
          <Icon name="alert" className="alert-icon" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
