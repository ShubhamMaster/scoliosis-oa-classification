/**
 * Application-wide state: backend metadata and the toast queue.
 *
 * Config, grading scales and model status are fetched once in parallel at
 * startup and shared from here. No page refetches them, so navigating between
 * pages costs nothing.
 */

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type { ReactNode } from 'react';
import { getConfig, getModels, getScales } from '../lib/api';
import type { AppConfig, ModelStatus, ScaleDefinition, ScalesResponse } from '../lib/types';
import type { ToastMessage } from '../components/Feedback';

interface AppState {
  config: AppConfig | null;
  scales: ScalesResponse | null;
  models: ModelStatus | null;
  /** True when the backend responded at all. */
  online: boolean;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  scaleFor: (region: string) => ScaleDefinition | null;
  /** True only when every diagnostic branch has trained weights loaded. */
  calibrated: boolean;
  toasts: ToastMessage[];
  notify: (text: string, variant?: ToastMessage['variant']) => void;
  dismissToast: (id: number) => void;
}

const AppContext = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [scales, setScales] = useState<ScalesResponse | null>(null);
  const [models, setModels] = useState<ModelStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastId = useRef(0);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      // One round trip's worth of latency, not three.
      const [configData, scalesData, modelsData] = await Promise.all([
        getConfig(),
        getScales(),
        getModels(),
      ]);
      // A host with no backend can still answer 200 with something that is not
      // our API; refuse it here instead of letting pages crash on missing fields.
      if (
        !Array.isArray(configData?.accepted_mime_types) ||
        !Array.isArray(scalesData?.scales) ||
        typeof modelsData !== 'object' ||
        modelsData === null
      ) {
        throw new Error('The analysis server returned an unexpected response.');
      }
      setConfig(configData);
      setScales(scalesData);
      setModels(modelsData);
      setError(null);
    } catch (caught) {
      setConfig(null);
      setError(caught instanceof Error ? caught.message : 'Failed to reach the backend.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const notify = useCallback((text: string, variant: ToastMessage['variant'] = 'info') => {
    toastId.current += 1;
    setToasts((current) => [...current, { id: toastId.current, variant, text }]);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);

  const scaleFor = useCallback(
    (region: string) => scales?.scales.find((scale) => scale.body_region === region) ?? null,
    [scales],
  );

  const calibrated = useMemo(() => {
    const branches = Object.values(models?.branches ?? {});
    return branches.length > 0 && branches.every((branch) => branch.calibrated);
  }, [models]);

  const value = useMemo<AppState>(
    () => ({
      config,
      scales,
      models,
      online: error === null && config !== null,
      loading,
      error,
      refresh,
      scaleFor,
      calibrated,
      toasts,
      notify,
      dismissToast,
    }),
    [
      config,
      scales,
      models,
      error,
      loading,
      refresh,
      scaleFor,
      calibrated,
      toasts,
      notify,
      dismissToast,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
  const context = useContext(AppContext);
  if (!context) throw new Error('useApp must be used inside <AppProvider>.');
  return context;
}
