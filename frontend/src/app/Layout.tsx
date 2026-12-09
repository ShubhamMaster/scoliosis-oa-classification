/**
 * Application shell: header, navigation, footer.
 *
 * The navigation collapses to a bottom bar on narrow screens — a thumb-reachable
 * pattern that keeps all four destinations one tap away on a phone without a
 * hamburger menu hiding them.
 */

import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { CalibrationBanner, ServerBanner, ToastStack } from '../components/Feedback';
import { Icon, type IconName } from '../components/Icon';
import { useApp } from './AppContext';

interface NavItem {
  to: string;
  label: string;
  icon: IconName;
  end?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Dashboard', icon: 'chart', end: true },
  { to: '/analyze', label: 'New scan', icon: 'scan' },
  { to: '/history', label: 'History', icon: 'history' },
  { to: '/model', label: 'Model', icon: 'model' },
];

export function Layout() {
  const { config, models, calibrated, online, loading, refresh, toasts, dismissToast } = useApp();
  const { pathname } = useLocation();

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <header className="app-header no-print">
        <div className="container app-header__inner">
          <NavLink to="/" className="brand" aria-label={`${config?.app_name ?? 'OrthoScan AI'} home`}>
            <span className="brand__mark">
              <Icon name="spine" />
            </span>
            <span className="brand__text">
              <span className="brand__name">{config?.app_name ?? 'OrthoScan AI'}</span>
              <span className="brand__tagline">Scoliosis &amp; Knee OA screening</span>
            </span>
          </NavLink>

          <nav className="app-nav" aria-label="Primary">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) => `app-nav__link${isActive ? ' app-nav__link--active' : ''}`}
              >
                <Icon name={item.icon} size="sm" />
                <span>{item.label}</span>
              </NavLink>
            ))}
          </nav>

          <div className="app-header__status">
            <span
              className={`status-pill${online ? ' status-pill--online' : ' status-pill--offline'}`}
              title={
                online
                  ? `Backend online — inference on ${models?.device ?? 'unknown device'}`
                  : 'Backend unreachable'
              }
            >
              <span className="dot" />
              <span className="status-pill__text">
                {online ? (models?.device ?? 'online').toUpperCase() : 'OFFLINE'}
              </span>
            </span>
          </div>
        </div>
      </header>

      {/* With no backend there are no model weights to report on, so only warn when online. */}
      <CalibrationBanner calibrated={calibrated || !online} />
      {!online && !(loading && !config) && (
        <ServerBanner retrying={loading} onRetry={() => void refresh()} />
      )}

      <main id="main" className="app-main">
        <ErrorBoundary inline resetKey={pathname}>
          <Outlet />
        </ErrorBoundary>
      </main>

      <footer className="app-footer no-print">
        <div className="container app-footer__inner">
          <p className="text-xs text-tertiary">
            {config?.app_name ?? 'OrthoScan AI'} v{config?.app_version ?? '—'} · Computer-aided
            screening support. Not a diagnosis — every finding must be confirmed by a qualified
            clinician.
          </p>
          <p className="text-xs text-tertiary">
            Cobb angle · Kellgren-Lawrence · Grad-CAM explainability
          </p>
        </div>
      </footer>

      {/* Mobile navigation — same destinations, thumb-reachable. */}
      <nav className="mobile-nav no-print" aria-label="Primary mobile">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            className={({ isActive }) => `mobile-nav__link${isActive ? ' mobile-nav__link--active' : ''}`}
          >
            <Icon name={item.icon} />
            <span>{item.label}</span>
          </NavLink>
        ))}
      </nav>

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}
