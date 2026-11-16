/**
 * Stand-alone report page for a stored scan (`/report/:scanId`).
 *
 * Shares `ReportView` with the Analyze page, so a report looks the same the
 * moment it is produced and a month later. Works from a phone to a wide
 * monitor, and prints as a single clean column.
 */

import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { Alert, Skeleton } from '../components/Feedback';
import { Icon } from '../components/Icon';
import { ReportView } from '../components/ReportView';
import { useApp } from '../app/AppContext';
import { ApiError, deleteScan, getScan, getTextReport } from '../lib/api';
import { formatDateTime } from '../lib/format';
import type { ScanReport } from '../lib/types';

export function ReportPage() {
  const { scanId = '' } = useParams();
  const { scaleFor, notify } = useApp();
  const navigate = useNavigate();
  const [report, setReport] = useState<ScanReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setReport(null);
    setError(null);
    setMissing(false);
    getScan(scanId)
      .then((data) => {
        if (!cancelled) setReport(data);
      })
      .catch((caught) => {
        if (cancelled) return;
        if (caught instanceof ApiError && caught.status === 404) setMissing(true);
        else setError(caught instanceof Error ? caught.message : 'Could not load this report.');
      });
    return () => {
      cancelled = true;
    };
  }, [scanId]);

  const download = async () => {
    try {
      const { text } = await getTextReport(scanId);
      const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
      const link = document.createElement('a');
      link.href = url;
      link.download = `orthoscan-${scanId}.txt`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (caught) {
      notify(caught instanceof Error ? caught.message : 'Could not build the report.', 'danger');
    }
  };

  const remove = async () => {
    if (!window.confirm('Delete this scan and its images? This cannot be undone.')) return;
    setDeleting(true);
    try {
      await deleteScan(scanId);
      notify('Scan deleted', 'success');
      navigate('/history');
    } catch (caught) {
      notify(caught instanceof Error ? caught.message : 'Could not delete this scan.', 'danger');
      setDeleting(false);
    }
  };

  return (
    <div className="container page">
      <header className="page__header">
        <Link to="/history" className="btn btn-ghost btn-sm no-print" style={{ alignSelf: 'flex-start' }}>
          <Icon name="arrow-right" size="sm" style={{ transform: 'rotate(180deg)' }} />
          All scans
        </Link>
        <div className="report-head">
          <div className="report-head__title">
            <p className="eyebrow">Screening report</p>
            <h1>{report ? report.filename : missing ? 'Report not found' : 'Loading report…'}</h1>
            {report && (
              <p className="text-sm text-secondary">
                {formatDateTime(report.created_at)} · scan <span className="mono">{report.scan_id}</span>
              </p>
            )}
          </div>
        </div>
      </header>

      {error && <Alert variant="danger" title="Could not load this report">{error}</Alert>}

      {missing && (
        <div className="card empty-state">
          <Icon name="history" size="lg" className="text-tertiary" />
          <h3 className="card-title">This scan no longer exists</h3>
          <p className="text-sm text-secondary">It may have been deleted from the history.</p>
          <Link to="/history" className="btn btn-primary">
            Back to history
          </Link>
        </div>
      )}

      {!report && !error && !missing && (
        <div className="stack">
          <div className="card">
            <Skeleton height="9rem" />
          </div>
          <div className="card">
            <Skeleton height="22rem" />
          </div>
        </div>
      )}

      {report && (
        <ReportView
          report={report}
          scale={scaleFor(report.region.code)}
          actions={
            <>
              <button type="button" className="btn btn-secondary btn-sm" onClick={download}>
                <Icon name="download" size="sm" />
                Download report
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => window.print()}>
                Print
              </button>
              <Link to="/analyze" className="btn btn-ghost btn-sm">
                <Icon name="scan" size="sm" />
                New scan
              </Link>
              <button
                type="button"
                className="btn btn-danger btn-sm"
                onClick={remove}
                disabled={deleting}
              >
                <Icon name="trash" size="sm" />
                Delete
              </button>
            </>
          }
        />
      )}
    </div>
  );
}
