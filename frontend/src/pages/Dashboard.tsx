/**
 * Landing page: what the system does, how it is performing, and a direct
 * route into a scan.
 */

import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Icon } from '../components/Icon';
import { StatCard } from '../components/Metrics';
import { Skeleton } from '../components/Feedback';
import { ToneBadge } from '../components/ToneScope';
import { useApp } from '../app/AppContext';
import { getScanStats } from '../lib/api';
import { milliseconds, percent, relativeTime, shortenFilename } from '../lib/format';
import type { ScanStats } from '../lib/types';

const CAPABILITIES = [
  {
    icon: 'spine' as const,
    title: 'Scoliosis severity',
    body: 'Spinal radiographs are graded into Cobb angle bands — normal, mild, moderate and severe — with the curve midline traced and the apex marked.',
  },
  {
    icon: 'knee' as const,
    title: 'Knee osteoarthritis',
    body: 'Knee radiographs receive a Kellgren-Lawrence grade from 0 to 4, the standard radiographic scale for osteoarthritis severity.',
  },
  {
    icon: 'eye' as const,
    title: 'Explainable by default',
    body: 'Every prediction ships with a Grad-CAM heat map and bounding boxes over the regions that actually drove the decision.',
  },
  {
    icon: 'layers' as const,
    title: 'Automatic routing',
    body: 'A lightweight gate identifies the body region first, so a clinician never has to tell the system what they uploaded.',
  },
];

export function DashboardPage() {
  const { models, calibrated, online } = useApp();
  const [stats, setStats] = useState<ScanStats | null>(null);
  const [loadingStats, setLoadingStats] = useState(true);

  useEffect(() => {
    let cancelled = false;
    getScanStats()
      .then((data) => {
        if (!cancelled) setStats(data);
      })
      .catch(() => {
        /* history is optional — the dashboard still works without it */
      })
      .finally(() => {
        if (!cancelled) setLoadingStats(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="container page">
      {/* ------------------------------------------------------------------ */}
      {/*  Hero                                                               */}
      {/* ------------------------------------------------------------------ */}
      <section className="hero">
        <div className="hero__content animate-rise">
          <p className="eyebrow">Computer-aided orthopaedic screening</p>
          <h1 className="hero__title">
            Early detection of <span className="hero__accent">scoliosis</span> and{' '}
            <span className="hero__accent">knee osteoarthritis</span> from a single X-ray
          </h1>
          <p className="text-lead">
            Upload a spinal or knee radiograph and get a severity grade against the clinical
            standard — Cobb angle or Kellgren-Lawrence — with a visual explanation of exactly
            which region drove the result.
          </p>

          <div className="row hero__actions">
            <Link to="/analyze" className="btn btn-primary btn-lg">
              <Icon name="scan" size="sm" />
              Start a scan
            </Link>
            <Link to="/model" className="btn btn-secondary btn-lg">
              Model details
              <Icon name="arrow-right" size="sm" />
            </Link>
          </div>

          <div className="hero__meta">
            <span className="badge badge-brand">
              <Icon name="cpu" size="sm" />
              {models?.device?.toUpperCase() ?? '—'}
            </span>
            <span className="badge badge-neutral">
              Transfer learning · {models?.branches?.spine?.backbone ?? 'ResNet-50'} /{' '}
              {models?.branches?.knee?.backbone ?? 'DenseNet-121'}
            </span>
            <span className={`badge ${calibrated ? 'badge-accent' : 'badge-neutral'}`}>
              {calibrated ? 'Trained weights loaded' : 'Demonstration weights'}
            </span>
          </div>
        </div>

        <div className="hero__visual animate-scale" aria-hidden="true">
          <PipelineDiagram />
        </div>
      </section>

      {/* ------------------------------------------------------------------ */}
      {/*  Statistics                                                         */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="row-between page__section-head">
          <div>
            <h2>Activity</h2>
            <p className="text-sm text-secondary">Aggregated across every saved scan</p>
          </div>
          <Link to="/history" className="btn btn-ghost btn-sm">
            Full history
            <Icon name="arrow-right" size="sm" />
          </Link>
        </div>

        {loadingStats ? (
          <div className="grid-auto-sm">
            {Array.from({ length: 4 }).map((_, index) => (
              <div key={index} className="card">
                <Skeleton height="3.5rem" />
              </div>
            ))}
          </div>
        ) : (
          <div className="grid-auto-sm stagger">
            <StatCard
              index={0}
              icon="scan"
              label="Scans analysed"
              value={stats?.total ?? 0}
              hint={
                stats && stats.total > 0
                  ? `${stats.by_region.spine ?? 0} spine · ${stats.by_region.knee ?? 0} knee`
                  : 'No scans yet'
              }
            />
            <StatCard
              index={1}
              icon="clock"
              label="Median server time"
              value={stats?.average_latency_ms ? milliseconds(stats.average_latency_ms) : '—'}
              hint="Preprocess → grade → explain"
            />
            <StatCard
              index={2}
              icon="chart"
              label="Mean confidence"
              value={stats?.average_confidence != null ? percent(stats.average_confidence, 1) : '—'}
              hint={
                stats && stats.low_confidence_count > 0
                  ? `${stats.low_confidence_count} flagged low`
                  : 'All above threshold'
              }
            />
            <StatCard
              index={3}
              icon="alert"
              label="Moderate or severe"
              value={stats?.flagged_count ?? 0}
              tone={stats && stats.flagged_count > 0 ? 'moderate' : 'normal'}
              hint="Cases warranting review first"
            />
          </div>
        )}
      </section>

      {/* ------------------------------------------------------------------ */}
      {/*  Recent scans                                                       */}
      {/* ------------------------------------------------------------------ */}
      {stats && stats.latest.length > 0 && (
        <section className="page__section">
          <div className="card-flush">
            <div className="table-wrap" style={{ border: 'none' }}>
              <table className="table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>Region</th>
                    <th>Finding</th>
                    <th>Confidence</th>
                    <th>When</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.latest.map((scan) => (
                    <tr key={scan.scan_id}>
                      <td className="mono text-xs">{shortenFilename(scan.filename, 22)}</td>
                      <td className="text-secondary">{scan.region}</td>
                      <td>
                        <ToneBadge tone={scan.tone}>{scan.grade_label}</ToneBadge>
                      </td>
                      <td className="mono">{percent(scan.confidence, 1)}</td>
                      <td className="text-secondary text-xs">{relativeTime(scan.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* ------------------------------------------------------------------ */}
      {/*  Capabilities                                                       */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="page__section-head">
          <h2>What the system does</h2>
          <p className="text-sm text-secondary">
            A unified two-branch pipeline — most published work handles one condition in isolation.
          </p>
        </div>

        <div className="grid-auto-md stagger">
          {CAPABILITIES.map((item, index) => (
            <article key={item.title} className="card feature lift interactive" style={{ ['--i' as string]: index }}>
              <span className="feature__icon">
                <Icon name={item.icon} />
              </span>
              <h3 className="card-title">{item.title}</h3>
              <p className="text-sm text-secondary">{item.body}</p>
            </article>
          ))}
        </div>
      </section>

      {!online && (
        <section className="page__section">
          <div className="alert alert-danger">
            <Icon name="alert" className="alert-icon" />
            <span>
              The analysis backend is not reachable. Start it with{' '}
              <code>uvicorn app.main:app --port 8000</code> from the <code>backend/</code>{' '}
              directory.
            </span>
          </div>
        </section>
      )}
    </div>
  );
}

/**
 * Inline SVG of the processing pipeline from the project synopsis.
 * Drawn with theme variables so it re-colours with the rest of the app.
 */
function PipelineDiagram() {
  const steps = ['X-ray', 'Preprocess', 'CNN', 'Grade', 'Grad-CAM'];

  return (
    <svg viewBox="0 0 320 400" className="pipeline-diagram" role="presentation">
      <defs>
        <linearGradient id="pipe-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--color-primary-500)" />
          <stop offset="100%" stopColor="var(--color-accent-500)" />
        </linearGradient>
      </defs>

      {steps.map((label, index) => {
        const y = 28 + index * 78;
        return (
          <g key={label} className="pipeline-diagram__step" style={{ ['--i' as string]: index }}>
            {index < steps.length - 1 && (
              <line
                x1="160"
                y1={y + 30}
                x2="160"
                y2={y + 78 - 30}
                stroke="var(--border-default)"
                strokeWidth="2"
                strokeDasharray="4 5"
              />
            )}
            <rect
              x="40"
              y={y}
              width="240"
              height="58"
              rx="14"
              fill="var(--bg-surface)"
              stroke="var(--border-subtle)"
            />
            <circle cx="76" cy={y + 29} r="15" fill="url(#pipe-grad)" opacity="0.14" />
            <circle cx="76" cy={y + 29} r="6" fill="url(#pipe-grad)" />
            <text
              x="104"
              y={y + 34}
              fill="var(--text-primary)"
              fontSize="15"
              fontFamily="var(--font-sans)"
              fontWeight="600"
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
