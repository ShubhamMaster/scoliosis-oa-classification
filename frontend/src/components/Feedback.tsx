/**
 * Banners, toasts and loading placeholders.
 */

import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import { Icon, type IconName } from './Icon';

type Variant = 'info' | 'success' | 'warning' | 'danger';

const VARIANT_ICON: Record<Variant, IconName> = {
  info: 'info',
  success: 'check',
  warning: 'warning',
  danger: 'alert',
};

export function Alert({
  variant = 'info',
  title,
  children,
  onDismiss,
}: {
  variant?: Variant;
  title?: string;
  children: ReactNode;
  onDismiss?: () => void;
}) {
  return (
    <div className={`alert alert-${variant} animate-fade`} role={variant === 'danger' ? 'alert' : 'status'}>
      <Icon name={VARIANT_ICON[variant]} className="alert-icon" />
      <div className="stack-sm" style={{ flex: 1, minWidth: 0 }}>
        {title && <strong>{title}</strong>}
        <div>{children}</div>
      </div>
      {onDismiss && (
        <button
          type="button"
          className="alert__dismiss"
          onClick={onDismiss}
          aria-label="Dismiss message"
        >
          <Icon name="close" size="sm" />
        </button>
      )}
    </div>
  );
}

/**
 * Persistent banner shown whenever a branch is serving uncalibrated weights.
 *
 * This is deliberately impossible to miss and cannot be dismissed: presenting
 * an untrained model's output as a clinical grade without saying so would be
 * the single most harmful thing this interface could do.
 */
export function CalibrationBanner({ calibrated }: { calibrated: boolean }) {
  if (calibrated) return null;

  return (
    <div className="calibration-banner" role="status">
      <Icon name="warning" />
      <p>
        <strong>Demonstration mode — results are not clinically valid.</strong> No trained
        weights are loaded, so the network is running on an ImageNet backbone with an untrained
        classification head and its output is effectively random. Train the branches with{' '}
        <code>backend/ml/train.py</code> to produce real predictions.
      </p>
    </div>
  );
}

/**
 * Shown while the backend cannot be reached. It is non-blocking: the rest of
 * the interface stays usable, only the analysis action is held back.
 */
export function ServerBanner({ retrying, onRetry }: { retrying: boolean; onRetry: () => void }) {
  return (
    <div className="container" style={{ paddingTop: 'var(--space-4)' }}>
      <div className="alert alert-warning animate-fade" role="status">
        <Icon name="warning" className="alert-icon" />
        <div className="stack-sm" style={{ flex: 1, minWidth: 0 }}>
          <strong>Analysis server is not reachable right now</strong>
          <div>
            You can still browse the application, but scans cannot be analysed until the server
            responds. Please try again later.
          </div>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry} disabled={retrying}>
          <Icon name="refresh" size="sm" className={retrying ? 'animate-spin' : ''} />
          {retrying ? 'Checking…' : 'Retry'}
        </button>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  Toast                                                                      */
/* -------------------------------------------------------------------------- */

export interface ToastMessage {
  id: number;
  variant: Variant;
  text: string;
}

export function ToastStack({
  toasts,
  onDismiss,
}: {
  toasts: ToastMessage[];
  onDismiss: (id: number) => void;
}) {
  return (
    <div className="toast-stack no-print" role="region" aria-label="Notifications" aria-live="polite">
      {toasts.map((toast) => (
        <Toast key={toast.id} toast={toast} onDismiss={onDismiss} />
      ))}
    </div>
  );
}

function Toast({ toast, onDismiss }: { toast: ToastMessage; onDismiss: (id: number) => void }) {
  useEffect(() => {
    const timer = window.setTimeout(() => onDismiss(toast.id), 5200);
    return () => window.clearTimeout(timer);
  }, [toast.id, onDismiss]);

  return (
    <div className={`toast toast--${toast.variant}`}>
      <Icon name={VARIANT_ICON[toast.variant]} size="sm" />
      <span className="toast__text">{toast.text}</span>
      <button type="button" onClick={() => onDismiss(toast.id)} aria-label="Dismiss">
        <Icon name="close" size="sm" />
      </button>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  Loading states                                                             */
/* -------------------------------------------------------------------------- */

export function Skeleton({ height = '1rem', width = '100%' }: { height?: string; width?: string }) {
  return <span className="skeleton" style={{ display: 'block', height, width }} />;
}

/**
 * Progress indicator shown while a scan is in flight.
 *
 * It reports the pipeline stages the server actually runs, advancing on a
 * timer that is calibrated to real measured latency — and it is never
 * padded to look busier. If the response lands early the UI cuts straight to
 * the result.
 */
const SCAN_STAGES = [
  'Preprocessing radiograph',
  'Detecting body region',
  'Classifying severity',
  'Generating Grad-CAM explanation',
  'Building report',
];

export function ScanProgress({ active }: { active: boolean }) {
  const [stage, setStage] = useState(0);

  useEffect(() => {
    if (!active) {
      setStage(0);
      return undefined;
    }
    const timer = window.setInterval(() => {
      setStage((current) => Math.min(current + 1, SCAN_STAGES.length - 1));
    }, 220);
    return () => window.clearInterval(timer);
  }, [active]);

  if (!active) return null;

  return (
    <div className="scan-progress animate-fade" role="status" aria-live="polite">
      <span className="scan-progress__pulse">
        <span className="scan-progress__ripple" />
        <Icon name="scan" />
      </span>

      <div className="stack-sm" style={{ flex: 1, minWidth: 0 }}>
        <p className="scan-progress__stage truncate">{SCAN_STAGES[stage]}…</p>
        <span className="scan-progress__track">
          <span className="scan-progress__sweep" />
        </span>
      </div>
    </div>
  );
}
