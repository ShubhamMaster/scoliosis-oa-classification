/**
 * Model transparency page.
 *
 * Shows what is actually loaded — backbone, checkpoint, training date, metrics
 * — and the complete clinical grading scales the system applies. When a branch
 * has no trained checkpoint, this page says so plainly rather than displaying
 * a plausible-looking but meaningless accuracy figure.
 */

import { Alert } from '../components/Feedback';
import { Icon } from '../components/Icon';
import { DataList } from '../components/Metrics';
import { ToneScope } from '../components/ToneScope';
import { useApp } from '../app/AppContext';
import { compactNumber, formatDateTime, milliseconds, percent } from '../lib/format';
import type { BranchInfo, ScaleDefinition } from '../lib/types';

const BRANCH_TITLES: Record<string, string> = {
  spine: 'Spine branch — Scoliosis',
  knee: 'Knee branch — Osteoarthritis',
  spine_detect: 'Spine screening — real radiographs',
};

export function ModelInfoPage() {
  const { models, scales, calibrated, loading } = useApp();

  if (loading) {
    return (
      <div className="container page">
        <p className="text-secondary">Loading model status…</p>
      </div>
    );
  }

  const branches = Object.entries(models?.branches ?? {});

  return (
    <div className="container page">
      <header className="page__header">
        <p className="eyebrow">Transparency</p>
        <h1>Model &amp; grading reference</h1>
        <p className="text-lead">
          Exactly what is running, how it was trained, and the clinical scales every prediction is
          mapped onto.
        </p>
      </header>

      {!calibrated && (
        <Alert variant="warning" title="One or more branches are uncalibrated">
          A branch without a checkpoint runs an ImageNet-pretrained trunk with a randomly
          initialised classification head. Its output is not a clinical grade. Train it with{' '}
          <code>python ml/train.py --branch knee --data data/knee</code> and restart the API.
        </Alert>
      )}

      {/* ------------------------------------------------------------------ */}
      {/*  Runtime                                                            */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Runtime</h2>
              <p className="card-subtitle">Inference environment</p>
            </div>
            <span className="badge badge-brand">
              <Icon name="cpu" size="sm" />
              {models?.device?.toUpperCase() ?? '—'}
            </span>
          </div>

          <DataList
            items={[
              ['PyTorch', <span className="mono">{models?.torch_version ?? '—'}</span>],
              ['Device', <span className="mono">{models?.device ?? '—'}</span>],
              ['CUDA available', models?.cuda_available ? 'Yes' : 'No'],
              ['Input resolution', <span className="mono">{models?.image_size}×{models?.image_size}</span>],
              [
                'Startup load time',
                models?.load_seconds != null ? `${models.load_seconds.toFixed(2)} s` : '—',
              ],
              [
                'Region router',
                models?.router ? (
                  <span>
                    <span className="mono">{models.router.backbone}</span>{' '}
                    {models.router.calibrated ? (
                      <span className="badge badge-accent">trained</span>
                    ) : (
                      <span className="badge badge-neutral">uncalibrated</span>
                    )}
                  </span>
                ) : (
                  '—'
                ),
              ],
              [
                'Spine markings',
                models?.spine_column?.enabled ? (
                  <span>
                    <span className="badge badge-accent">column network</span>{' '}
                    {typeof models.spine_column.metrics?.centreline_error_pct_width === 'number'
                      ? `centreline within ${models.spine_column.metrics.centreline_error_pct_width}% of image width on test films`
                      : ''}
                  </span>
                ) : (
                  <span className="badge badge-neutral">geometric trace</span>
                ),
              ],
              [
                'Image describer',
                models?.describer?.enabled ? (
                  <span>
                    <span className="badge badge-accent">active</span>{' '}
                    names {models.describer.classes?.length ?? 0} kinds of image
                    {typeof models.describer.metrics?.accuracy === 'number'
                      ? ` · ${percent(models.describer.metrics.accuracy as number, 0)} cross-validated accuracy`
                      : ''}
                  </span>
                ) : (
                  <span className="badge badge-neutral">not installed</span>
                ),
              ],
              [
                'Input scope gate',
                models?.scope_gate?.enabled ? (
                  <span>
                    <span className="badge badge-accent">active</span>{' '}
                    {models.scope_gate.bank_images} reference radiographs
                  </span>
                ) : (
                  <span className="badge badge-neutral">not installed</span>
                ),
              ],
            ]}
          />
          <p className="field-hint">
            All networks are loaded and warmed at server startup, so the first scan is no slower
            than the hundredth.
          </p>
        </div>
      </section>

      {/* ------------------------------------------------------------------ */}
      {/*  Branches                                                           */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="page__section-head">
          <h2>Diagnostic branches</h2>
          <p className="text-sm text-secondary">
            Independent networks, each with its own backbone, input size and head: knee grading, spine severity + Cobb angle, and real-radiograph spine screening.
          </p>
        </div>

        <div className="grid-auto-md stagger">
          {branches.map(([key, branch], index) => (
            <BranchCard key={key} branchKey={key} branch={branch} index={index} />
          ))}
        </div>
      </section>

      {/* ------------------------------------------------------------------ */}
      {/*  Grading scales                                                     */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="page__section-head">
          <h2>Clinical grading scales</h2>
          <p className="text-sm text-secondary">
            Served from the backend — the interface holds no clinical constants of its own.
          </p>
        </div>

        <div className="stack-lg">
          {scales?.scales.map((scale) => <ScaleTable key={scale.key} scale={scale} />)}
        </div>
      </section>

      {/* ------------------------------------------------------------------ */}
      {/*  Method                                                             */}
      {/* ------------------------------------------------------------------ */}
      <section className="page__section">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">How a scan is processed</h2>
              <p className="card-subtitle">Eight stages, all timed and reported per scan</p>
            </div>
          </div>

          <ol className="method-list">
            {[
              [
                'Preprocessing',
                'Decode (8 or 16-bit), crop the collimator border, CLAHE contrast enhancement, edge-preserving denoise, letterbox resize — no aspect-ratio distortion, because that would change joint-space width and curve geometry.',
              ],
              [
                'Scope gate',
                'Before anything is graded, the image is compared with thousands of reference spine and knee radiographs. If it is not close to any of them — a hand or chest X-ray, a photo, a screenshot — the upload is rejected and no report is produced.',
              ],
              [
                'Region routing',
                'A MobileNetV3-Small gate classifies the radiograph as spine or knee, so the wrong branch is never applied silently.',
              ],
              [
                'Severity classification',
                'The branch backbone, fine-tuned by transfer learning, produces a probability over every grade in the scale — not just a single label.',
              ],
              [
                'Grad-CAM',
                'Gradients of the winning class flow back to the last convolutional block. The forward pass is shared with classification, so the explanation costs only a backward pass.',
              ],
              [
                'Cobb measurement',
                'For spines, the midline is traced from the image and the maximum tangent divergence measured, alongside the regression head’s estimate. Disagreement between the two is reported, not averaged away.',
              ],
              [
                'Overlay rendering',
                'The heat map is blended only above a saliency threshold so untouched anatomy stays diagnostically readable.',
              ],
              [
                'Reporting',
                'Grade, confidence, distribution, quality metrics, notes and provenance are returned together with the images inline.',
              ],
            ].map(([title, body], index) => (
              <li key={title} className="method-list__item" style={{ ['--i' as string]: index }}>
                <span className="method-list__index mono">{String(index + 1).padStart(2, '0')}</span>
                <div>
                  <h4 className="method-list__title">{title}</h4>
                  <p className="text-sm text-secondary">{body}</p>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>
    </div>
  );
}

function BranchCard({
  branchKey,
  branch,
  index,
}: {
  branchKey: string;
  branch: BranchInfo;
  index: number;
}) {
  const accuracy = branch.metrics?.accuracy as number | undefined;
  const balanced = branch.metrics?.balanced_accuracy as number | undefined;
  const angleMae = branch.metrics?.angle_mae_deg as number | undefined;
  const ensemble = branch.ensemble ?? null;
  const ensembleAccuracy = ensemble?.metrics?.accuracy as number | undefined;
  const ensembleKappa = ensemble?.metrics?.quadratic_kappa as number | undefined;

  return (
    <article className="card stack" style={{ ['--i' as string]: index }}>
      <div className="card-header">
        <div>
          <h3 className="card-title">{BRANCH_TITLES[branchKey] ?? branchKey}</h3>
          <p className="card-subtitle mono">{branch.backbone}</p>
        </div>
        <span className={`badge ${branch.calibrated ? 'badge-accent' : 'badge-neutral'}`}>
          {branch.calibrated ? 'Trained' : 'Uncalibrated'}
        </span>
      </div>

      <DataList
        items={[
          ['Classes', String(branch.num_classes)],
          ['Parameters', compactNumber(branch.parameters)],
          ['Checkpoint', branch.checkpoint ? <span className="mono">{branch.checkpoint}</span> : '—'],
          ['Trained', formatDateTime(branch.trained_at)],
          [
            'Warm forward pass',
            branch.warm_latency_ms != null ? milliseconds(branch.warm_latency_ms) : '—',
          ],
          [
            ensemble ? 'Held-out accuracy (single network)' : 'Held-out accuracy',
            accuracy != null ? percent(accuracy, 2) : 'Not evaluated',
          ],
          [
            'Balanced accuracy',
            balanced != null ? percent(balanced, 2) : 'Not evaluated',
          ],
          ...(ensemble
            ? ([
                ['Ensemble', `${ensemble.name} · ${ensemble.size} networks, soft vote`],
                [
                  'Held-out accuracy (ensemble)',
                  ensembleAccuracy != null ? percent(ensembleAccuracy, 2) : 'Not evaluated',
                ],
                [
                  'Weighted kappa (ensemble)',
                  ensembleKappa != null ? ensembleKappa.toFixed(3) : 'Not evaluated',
                ],
              ] as Array<[string, React.ReactNode]>)
            : []),
          ...(branchKey === 'spine'
            ? ([['Cobb angle MAE', angleMae != null ? `${angleMae.toFixed(2)}°` : 'Not evaluated']] as Array<
                [string, React.ReactNode]
              >)
            : []),
        ]}
      />

      {!branch.calibrated && (
        <p className="field-hint">
          No checkpoint found at <code>backend/weights/</code>. Predictions from this branch are
          not clinically meaningful.
        </p>
      )}
    </article>
  );
}

function ScaleTable({ scale }: { scale: ScaleDefinition }) {
  return (
    <div className="card-flush">
      <div className="scale-table__head">
        <div>
          <h3 className="card-title">{scale.name}</h3>
          <p className="card-subtitle">
            {scale.condition} · {scale.measurement}
          </p>
        </div>
        <span className="badge badge-neutral">{scale.grades.length} grades</span>
      </div>

      <div className="table-wrap" style={{ border: 'none', borderRadius: 0 }}>
        <table className="table">
          <thead>
            <tr>
              <th>Grade</th>
              {scale.grades[0]?.angle_min !== null && <th>Range</th>}
              <th>Radiographic findings</th>
              <th>Recommendation</th>
            </tr>
          </thead>
          <tbody>
            {scale.grades.map((grade) => (
              <ToneScope key={grade.code} tone={grade.tone} as="tr">
                <td>
                  <span className="row-tight">
                    <span className="dot" style={{ backgroundColor: 'var(--tone-solid)' }} />
                    <strong>{grade.label}</strong>
                  </span>
                </td>
                {grade.angle_min !== null && (
                  <td className="mono text-xs">
                    {grade.angle_max === null
                      ? `≥ ${grade.angle_min}°`
                      : `${grade.angle_min}–${grade.angle_max - 1}°`}
                  </td>
                )}
                <td className="text-xs text-secondary">{grade.radiographic_findings}</td>
                <td className="text-xs text-secondary">{grade.recommendation}</td>
              </ToneScope>
            ))}
          </tbody>
        </table>
      </div>

      <p className="scale-table__foot text-xs text-tertiary">{scale.reference}</p>
    </div>
  );
}
