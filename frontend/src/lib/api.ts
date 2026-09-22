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
  ModelStatus,
  ScalesResponse,
  ScanListResponse,
  ScanReport,
  ScanStats,
} from './types';

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '/api';

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (Array.isArray(body?.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg ?? 'Invalid input').join('; ');
    }
  } catch {
    /* non-JSON error body */
  }
  return `Request failed with status ${response.status}.`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch (error) {
    if ((error as Error)?.name === 'AbortError') throw error;
    throw new ApiError(
      'Could not reach the analysis server. Is the backend running on port 8000?',
      0,
    );
  }

  if (!response.ok) throw new ApiError(await readError(response), response.status);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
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

  return request<ScanReport>('/analyze', {
    method: 'POST',
    body: form,
    signal: options.signal,
  });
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
