/**
 * Scan history — filter, review and delete past runs.
 *
 * Thumbnails load from the stored-image endpoint with `loading="lazy"`, so a
 * long history list costs one small request per row that actually scrolls
 * into view.
 */

import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Alert, Skeleton } from '../components/Feedback';
import { Icon } from '../components/Icon';
import { ToneBadge } from '../components/ToneScope';
import { useApp } from '../app/AppContext';
import { deleteScan, listScans, scanImageUrl } from '../lib/api';
import { degrees, formatDateTime, milliseconds, percent, shortenFilename } from '../lib/format';
import type { RegionCode, ScanSummary } from '../lib/types';

const PAGE_SIZE = 20;

type Filter = 'all' | RegionCode;

const FILTERS: Array<{ value: Filter; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'spine', label: 'Spine' },
  { value: 'knee', label: 'Knee' },
];

export function HistoryPage() {
  const { notify } = useApp();
  const [items, setItems] = useState<ScanSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [filter, setFilter] = useState<Filter>('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);

  const load = useCallback(
    async (nextOffset: number, nextFilter: Filter, append: boolean) => {
      setLoading(true);
      try {
        const data = await listScans({
          limit: PAGE_SIZE,
          offset: nextOffset,
          region: nextFilter === 'all' ? undefined : nextFilter,
        });
        setItems((current) => (append ? [...current, ...data.items] : data.items));
        setTotal(data.total);
        setOffset(nextOffset);
        setError(null);
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : 'Could not load scan history.');
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    void load(0, filter, false);
  }, [filter, load]);

  const handleDelete = async (scanId: string) => {
    setPendingDelete(scanId);
    try {
      await deleteScan(scanId);
      setItems((current) => current.filter((item) => item.scan_id !== scanId));
      setTotal((current) => Math.max(0, current - 1));
      notify('Scan deleted.', 'success');
    } catch (caught) {
      notify(caught instanceof Error ? caught.message : 'Delete failed.', 'danger');
    } finally {
      setPendingDelete(null);
    }
  };

  const hasMore = items.length < total;

  return (
    <div className="container page">
      <header className="page__header">
        <p className="eyebrow">Records</p>
        <h1>Scan history</h1>
        <p className="text-lead">
          Every saved analysis, newest first. Thumbnails show the Grad-CAM overlay where one was
          generated.
        </p>
      </header>

      <div className="row-between page__toolbar">
        <div className="segmented" role="group" aria-label="Filter by region">
          {FILTERS.map((option) => (
            <button
              key={option.value}
              type="button"
              aria-pressed={filter === option.value}
              onClick={() => setFilter(option.value)}
            >
              {option.label}
            </button>
          ))}
        </div>

        <div className="row-tight">
          <span className="text-sm text-secondary">
            {total} {total === 1 ? 'scan' : 'scans'}
          </span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => void load(0, filter, false)}
            disabled={loading}
          >
            <Icon name="refresh" size="sm" className={loading ? 'animate-spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      {error && <Alert variant="danger">{error}</Alert>}

      {loading && items.length === 0 && (
        <div className="stack">
          {Array.from({ length: 4 }).map((_, index) => (
            <div key={index} className="card">
              <Skeleton height="4.5rem" />
            </div>
          ))}
        </div>
      )}

      {!loading && items.length === 0 && !error && (
        <div className="card empty-state">
          <Icon name="history" size="lg" className="text-tertiary" />
          <h3 className="card-title">No scans yet</h3>
          <p className="text-sm text-secondary">
            Analysed radiographs are recorded here automatically.
          </p>
          <Link to="/analyze" className="btn btn-primary">
            <Icon name="scan" size="sm" />
            Run the first scan
          </Link>
        </div>
      )}

      {items.length > 0 && (
        <ul className="history-list stagger">
          {items.map((scan, index) => (
            <li
              key={scan.scan_id}
              className="history-row card interactive"
              style={{ ['--i' as string]: Math.min(index, 12) }}
            >
              <img
                className="history-row__thumb"
                src={scanImageUrl(scan.scan_id, scan.heatmap_image ? 'heatmap' : 'processed')}
                alt=""
                loading="lazy"
                decoding="async"
                width={64}
                height={64}
              />

              <div className="history-row__main">
                <div className="row-tight">
                  <Icon
                    name={scan.region === 'spine' ? 'spine' : 'knee'}
                    size="sm"
                    className="text-tertiary"
                  />
                  <Link
                    to={`/report/${scan.scan_id}`}
                    className="history-row__file mono truncate"
                    title={`Open the report for ${scan.filename}`}
                  >
                    {shortenFilename(scan.filename, 30)}
                  </Link>
                  {!scan.calibrated && <span className="badge badge-neutral">Uncalibrated</span>}
                </div>
                <p className="text-xs text-tertiary">
                  {formatDateTime(scan.created_at)} · {scan.condition}
                </p>
              </div>

              <div className="history-row__finding">
                <ToneBadge tone={scan.tone}>{scan.grade_label}</ToneBadge>
                {scan.cobb_angle != null && (
                  <span className="text-xs text-tertiary mono">{degrees(scan.cobb_angle)}</span>
                )}
              </div>

              <dl className="history-row__stats">
                <div>
                  <dt>Confidence</dt>
                  <dd className="mono">{percent(scan.confidence, 1)}</dd>
                </div>
                <div>
                  <dt>Quality</dt>
                  <dd className="mono">{scan.quality_score.toFixed(0)}</dd>
                </div>
                <div>
                  <dt>Time</dt>
                  <dd className="mono">{milliseconds(scan.total_ms)}</dd>
                </div>
              </dl>

              <div className="history-row__actions">
                <Link
                  to={`/report/${scan.scan_id}`}
                  className="btn btn-secondary btn-sm"
                  aria-label={`Open the report for ${scan.filename}`}
                >
                  Open report
                </Link>
                <button
                  type="button"
                  className="btn btn-danger btn-sm btn-icon"
                  onClick={() => void handleDelete(scan.scan_id)}
                  disabled={pendingDelete === scan.scan_id}
                  aria-label={`Delete scan ${scan.filename}`}
                >
                  <Icon name="trash" size="sm" />
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}

      {hasMore && (
        <div className="row" style={{ justifyContent: 'center' }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void load(offset + PAGE_SIZE, filter, true)}
            disabled={loading}
          >
            {loading ? 'Loading…' : `Load ${Math.min(PAGE_SIZE, total - items.length)} more`}
          </button>
        </div>
      )}
    </div>
  );
}
