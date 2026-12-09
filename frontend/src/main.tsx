import { StrictMode, Suspense, lazy } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Route, Routes } from 'react-router-dom';

import './index.css';
import { AppProvider } from './app/AppContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Layout } from './app/Layout';
import { DashboardPage } from './pages/Dashboard';

/**
 * The dashboard is bundled with the shell because it is the landing route;
 * the rest are code-split so the initial payload stays small and the first
 * paint is immediate.
 */
const AnalyzePage = lazy(() =>
  import('./pages/Analyze').then((module) => ({ default: module.AnalyzePage })),
);
const HistoryPage = lazy(() =>
  import('./pages/History').then((module) => ({ default: module.HistoryPage })),
);
const ReportPage = lazy(() =>
  import('./pages/Report').then((module) => ({ default: module.ReportPage })),
);
const ModelInfoPage = lazy(() =>
  import('./pages/ModelInfo').then((module) => ({ default: module.ModelInfoPage })),
);

function RouteFallback() {
  return (
    <div className="container page">
      <div className="stack">
        <span className="skeleton" style={{ height: '2.5rem', width: '40%' }} />
        <span className="skeleton" style={{ height: '1rem', width: '70%' }} />
        <span className="skeleton" style={{ height: '18rem' }} />
      </div>
    </div>
  );
}

function NotFound() {
  return (
    <div className="container page">
      <div className="card empty-state">
        <h1>Page not found</h1>
        <p className="text-secondary">That route does not exist.</p>
        <a className="btn btn-primary" href="/">
          Back to the dashboard
        </a>
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
    <BrowserRouter>
      <AppProvider>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<DashboardPage />} />
            <Route
              path="analyze"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <AnalyzePage />
                </Suspense>
              }
            />
            <Route
              path="history"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <HistoryPage />
                </Suspense>
              }
            />
            <Route
              path="report/:scanId"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <ReportPage />
                </Suspense>
              }
            />
            <Route
              path="model"
              element={
                <Suspense fallback={<RouteFallback />}>
                  <ModelInfoPage />
                </Suspense>
              }
            />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </AppProvider>
    </BrowserRouter>
    </ErrorBoundary>
  </StrictMode>,
);
