/**
 * Typed client for the OrthoScan API.
 *
 * Requests go to `/api` on the same origin — the Vite dev server proxies that
 * to FastAPI, and in production the app is served behind the same reverse
 * proxy. Set `VITE_API_BASE` to point elsewhere.
 */

import type {
  AnalyzeOptions,
  AppConfig,
  ContentBox,
  CropSuggestion,
  ModelStatus,
  ScalesResponse,
  ScanListResponse,
  ScanReport,
  ScanStats,
} from './types';

/** Cut a normalised box out of an image file, in the browser, at full resolution. */
export async function cropFile(file: File, box: ContentBox, suffix = 'crop'): Promise<File> {
  const bitmap = await createImageBitmap(file);
  const sx = Math.round(box.x * bitmap.width);
  const sy = Math.round(box.y * bitmap.height);
  const sw = Math.max(1, Math.round(box.width * bitmap.width));
  const sh = Math.max(1, Math.round(box.height * bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = sw;
  canvas.height = sh;
  canvas.getContext('2d')!.drawImage(bitmap, sx, sy, sw, sh, 0, 0, sw, sh);
  bitmap.close();
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('The browser could not crop this image.');
  return new File([blob], `${file.name.replace(/\.[^.]+$/, '')}-${suffix}.png`, { type: 'image/png' });
}

/** An unset or blank `VITE_API_BASE` falls back to the same-origin `/api`. */
const BASE = (((import.meta.env.VITE_API_BASE as string | undefined) ?? '').trim() || '/api').replace(
  /\/+$/,
  '',
);

/** How long a metadata request may take before the server counts as unreachable. */
const REQUEST_TIMEOUT_MS = 10_000;
/** Analysis can include a cold model load, so it gets far longer. */
const ANALYZE_TIMEOUT_MS = 120_000;

const UNREACHABLE_MESSAGE = 'Could not reach the analysis server.';

export class ApiError extends Error {
  readonly status: number;
  /** Machine-readable reason, e.g. `unsupported_image` when the input gate rejects an upload. */
  readonly code: string | null;
  /** Short headline for a rejected upload, e.g. "This looks like a hand or wrist X-ray". */
  readonly title: string | null;
  /** Parts of a rejected picture that could be analysed on their own. */
  suggestions: CropSuggestion[] = [];

  constructor(
    message: string,
    status: number,
    code: string | null = null,
    title: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.title = title;
  }
}

interface ErrorInfo {
  message: string;
  code: string | null;
  title?: string | null;
  suggestions?: CropSuggestion[];
}

async function readError(response: Response): Promise<ErrorInfo> {
  const info = await readErrorBody(response);
  return typeof info === 'string' ? { message: info, code: null } : info;
}

async function readErrorBody(response: Response): Promise<string | ErrorInfo> {
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (body?.detail && typeof body.detail.message === 'string') {
      return {
        message: body.detail.message,
        code: body.detail.code ?? null,
        title: typeof body.detail.title === 'string' ? body.detail.title : null,
        suggestions: Array.isArray(body.detail.suggestions) ? body.detail.suggestions : [],
      };
    }
    if (Array.isArray(body?.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg ?? 'Invalid input').join('; ');
    }
  } catch {
    /* non-JSON error body */
  }
  return `Request failed with status ${response.status}.`;
}

/** True when the failure means "no usable backend" rather than a rejected request. */
export const isServerDown = (error: unknown): boolean =>
  error instanceof ApiError && (error.status === 0 || error.status >= 500);

async function request<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = REQUEST_TIMEOUT_MS,
): Promise<T> {
  // Combine the caller's abort signal with a timeout, so a hung server cannot
  // leave the UI waiting forever.
  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const outer = init?.signal;
  const forwardAbort = () => controller.abort();
  if (outer?.aborted) controller.abort();
  else outer?.addEventListener('abort', forwardAbort);

  try {
    let response: Response;
    try {
      response = await fetch(`${BASE}${path}`, { ...init, signal: controller.signal });
    } catch (error) {
      if ((error as Error)?.name === 'AbortError' && !timedOut) throw error;
      throw new ApiError(UNREACHABLE_MESSAGE, 0);
    }

    if (!response.ok) {
      const { message, code, title, suggestions } = await readError(response);
      // A 5xx from a gateway (502/503/504) has no useful body; say what it means.
      const text = response.status >= 502 && code === null ? UNREACHABLE_MESSAGE : message;
      const error = new ApiError(text, response.status, code, title ?? null);
      error.suggestions = suggestions ?? [];
      throw error;
    }
    if (response.status === 204) return undefined as T;
    try {
      return (await response.json()) as T;
    } catch {
      // A static host with no backend behind `/api` answers 200 with index.html.
      throw new ApiError(UNREACHABLE_MESSAGE, 0);
    }
  } finally {
    window.clearTimeout(timer);
    outer?.removeEventListener('abort', forwardAbort);
  }
}

/* -------------------------------------------------------------------------- */
/*  Metadata — fetched once at startup                                         */
/* -------------------------------------------------------------------------- */

export const getConfig = () => request<AppConfig>('/meta/config');
export const getScales = () => request<ScalesResponse>('/meta/scales');
export const getModels = () => request<ModelStatus>('/meta/models');
export const getReadiness = () =>
  request<{ ready: boolean; device: string; load_seconds: number | null }>('/ready');

/* -------------------------------------------------------------------------- */
/*  Analysis                                                                   */
/* -------------------------------------------------------------------------- */

export async function analyze(file: File, options: AnalyzeOptions = {}): Promise<ScanReport> {
  const form = new FormData();
  form.append('file', file);
  if (options.region) form.append('region', options.region);
  form.append('explain', String(options.explain ?? true));
  form.append('save', String(options.save ?? true));

  return request<ScanReport>(
    '/analyze',
    { method: 'POST', body: form, signal: options.signal },
    ANALYZE_TIMEOUT_MS,
  );
}

/* -------------------------------------------------------------------------- */
/*  History                                                                    */
/* -------------------------------------------------------------------------- */

export function listScans(params: { limit?: number; offset?: number; region?: string } = {}) {
  const query = new URLSearchParams();
  if (params.limit != null) query.set('limit', String(params.limit));
  if (params.offset != null) query.set('offset', String(params.offset));
  if (params.region) query.set('region', params.region);
  const suffix = query.toString();
  return request<ScanListResponse>(`/scans${suffix ? `?${suffix}` : ''}`);
}

export const getScanStats = () => request<ScanStats>('/scans/stats');
export const getScan = (scanId: string) => request<ScanReport>(`/scans/${scanId}`);
export const getTextReport = (scanId: string) =>
  request<{ scan_id: string; text: string }>(`/scans/${scanId}/report`);
export const deleteScan = (scanId: string) =>
  request<void>(`/scans/${scanId}`, { method: 'DELETE' });

/** Absolute URL for a stored image, used by the history thumbnails. */
export const scanImageUrl = (scanId: string, kind: 'processed' | 'heatmap') =>
  `${BASE}/scans/${scanId}/image/${kind}`;
