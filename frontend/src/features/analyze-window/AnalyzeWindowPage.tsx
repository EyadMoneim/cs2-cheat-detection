import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { EChartsOption } from 'echarts';
import { motion } from 'motion/react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  FileCheck2,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
  X,
} from 'lucide-react';
import { apiClient, ApiClientError } from '../../api/client';
import { EChart } from '../../components/EChart';
import { LimitationsNotice } from '../../components/StatusNotices';
import type { ThemeMode } from '../../hooks/useTheme';
import {
  formatBytes,
  formatDecimal,
  formatMapName,
  formatSigned,
  formatWeaponName,
} from '../../lib/format';
import { appendHistoryFromPrediction } from '../../lib/historyStorage';
import type {
  ModelSummary,
  PredictResponse,
  ValidateWindowResponse,
} from '../../schemas/api';

interface AnalyzeWindowPageProps {
  theme: ThemeMode;
}

interface ClientCheckResult {
  passed: boolean;
  checks: Array<{ label: string; ok: boolean; detail: string }>;
}

const CLIENT_MAX_BYTES = 5 * 1024 * 1024; // 5 MB

async function inspectParquetFileClientSide(file: File): Promise<ClientCheckResult> {
  const checks: Array<{ label: string; ok: boolean; detail: string }> = [];

  const extOk = file.name.toLowerCase().endsWith('.parquet');
  checks.push({
    label: 'File extension',
    ok: extOk,
    detail: extOk ? '.parquet verified' : 'Expected a .parquet file',
  });

  const sizeOk = file.size > 0 && file.size <= CLIENT_MAX_BYTES;
  checks.push({
    label: 'File size',
    ok: sizeOk,
    detail:
      file.size === 0
        ? 'File is empty (0 B)'
        : file.size > CLIENT_MAX_BYTES
          ? `${formatBytes(file.size)} exceeds 5 MB upload limit`
          : `${formatBytes(file.size)} (within 5 MB limit)`,
  });

  // Lightweight PAR1 magic header/footer check via native File.slice (no heavy Parquet JS parser)
  let magicOk = false;
  let magicDetail = 'Could not read header bytes';
  if (file.size >= 8) {
    try {
      const head = new Uint8Array(await file.slice(0, 4).arrayBuffer());
      const tail = new Uint8Array(await file.slice(file.size - 4, file.size).arrayBuffer());
      const headStr = String.fromCharCode(...head);
      const tailStr = String.fromCharCode(...tail);
      magicOk = headStr === 'PAR1' && tailStr === 'PAR1';
      magicDetail = magicOk
        ? 'Valid PAR1 Apache Parquet header & footer'
        : `Unexpected signature (head="${headStr.replace(/[^\x20-\x7E]/g, '?')}")`;
    } catch {
      magicOk = false;
      magicDetail = 'Unable to inspect binary header';
    }
  } else {
    magicDetail = 'File too short to be a valid Parquet container';
  }
  checks.push({
    label: 'Parquet binary signature',
    ok: magicOk,
    detail: magicDetail,
  });

  return {
    passed: checks.every((c) => c.ok),
    checks,
  };
}

export function AnalyzeWindowPage({ theme }: AnalyzeWindowPageProps) {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('svm_rbf');
  const [modelsError, setModelsError] = useState<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [clientCheck, setClientCheck] = useState<ClientCheckResult | null>(null);
  const [isDragActive, setIsDragActive] = useState(false);

  const [busyAction, setBusyAction] = useState<'validate' | 'predict' | null>(null);
  const [validationResult, setValidationResult] = useState<ValidateWindowResponse | null>(null);
  const [predictionResult, setPredictionResult] = useState<PredictResponse | null>(null);
  const [apiError, setApiError] = useState<{
    code: string;
    message: string;
    details?: Record<string, unknown>;
  } | null>(null);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadModels = useCallback(async (signal?: AbortSignal) => {
    setModelsError(null);
    try {
      const res = await apiClient.getModels(signal);
      if (signal?.aborted) return;
      setModels(res.models);
      setSelectedModelId(res.official_model_id);
    } catch (err) {
      if (signal?.aborted) return;
      setModelsError(
        err instanceof ApiClientError
          ? err.message
          : 'Could not retrieve available models from backend.',
      );
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadModels(controller.signal);
    return () => controller.abort();
  }, [loadModels]);

  const handleSelectFile = useCallback(async (chosen: File | null) => {
    setValidationResult(null);
    setPredictionResult(null);
    setApiError(null);
    setStorageWarning(null);
    setFile(chosen);
    if (!chosen) {
      setClientCheck(null);
      return;
    }
    const result = await inspectParquetFileClientSide(chosen);
    setClientCheck(result);
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setIsDragActive(false);
      const dropped = e.dataTransfer.files?.[0] ?? null;
      if (dropped) {
        void handleSelectFile(dropped);
      }
    },
    [handleSelectFile],
  );

  const runValidate = useCallback(async () => {
    if (!file) return;
    setBusyAction('validate');
    setApiError(null);
    setValidationResult(null);
    try {
      const res = await apiClient.validateWindow(file);
      setValidationResult(res);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setApiError({ code: err.code, message: err.message, details: err.details });
      } else {
        setApiError({
          code: 'UNEXPECTED_ERROR',
          message: 'An unexpected error occurred during schema validation.',
        });
      }
    } finally {
      setBusyAction(null);
    }
  }, [file]);

  const runPredict = useCallback(async () => {
    if (!file) return;
    setBusyAction('predict');
    setApiError(null);
    setPredictionResult(null);
    setStorageWarning(null);
    try {
      const res = await apiClient.predictWindow(file, selectedModelId);
      setPredictionResult(res);
      const saved = appendHistoryFromPrediction(res);
      if (saved.storageError) {
        setStorageWarning(saved.storageError);
      }
    } catch (err) {
      if (err instanceof ApiClientError) {
        setApiError({ code: err.code, message: err.message, details: err.details });
      } else {
        setApiError({
          code: 'UNEXPECTED_ERROR',
          message: 'An unexpected error occurred during inference.',
        });
      }
    } finally {
      setBusyAction(null);
    }
  }, [file, selectedModelId]);

  const isDark = theme === 'dark';
  const scoreChartOption = useMemo<EChartsOption>(() => {
    if (!predictionResult) return {};
    const { score, prediction } = predictionResult;
    const isMargin = score.score_type === 'decision_function';
    const minVal = isMargin ? Math.min(-3.5, Math.floor(score.value - 0.5)) : 0;
    const maxVal = isMargin ? Math.max(6.5, Math.ceil(score.value + 0.5)) : 1;
    const barColor = prediction === 1 ? '#ef4444' : '#22c55e';
    const axisColor = isDark ? '#7e7e8c' : '#5c5c6b';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(17,17,22,0.08)';

    return {
      grid: { top: 28, left: 20, right: 24, bottom: 26, containLabel: true },
      xAxis: {
        type: 'value',
        min: minVal,
        max: maxVal,
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: axisColor, fontSize: 11 },
      },
      yAxis: {
        type: 'category',
        data: [isMargin ? 'Margin' : 'Vote Fraction'],
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: isDark ? '#f4f4f6' : '#111116', fontWeight: 500 },
      },
      series: [
        {
          type: 'bar',
          barWidth: 22,
          data: [
            {
              value: score.value,
              itemStyle: {
                color: barColor,
                borderRadius: 6,
              },
            },
          ],
          label: {
            show: true,
            position: score.value >= score.decision_threshold ? 'right' : 'left',
            formatter: isMargin ? formatSigned(score.value, 4) : formatDecimal(score.value, 4),
            color: isDark ? '#f4f4f6' : '#111116',
            fontFamily: 'Geist Mono Variable, monospace',
            fontWeight: 600,
          },
          markLine: {
            symbol: ['none', 'none'],
            silent: true,
            lineStyle: {
              color: '#a78bfa',
              width: 2,
              type: 'dashed',
            },
            label: {
              formatter: isMargin ? 'Boundary 0.0' : 'Threshold 0.50',
              color: '#a78bfa',
              fontSize: 11,
            },
            data: [{ xAxis: score.decision_threshold }],
          },
        },
      ],
    };
  }, [predictionResult, isDark]);

  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.25 }}
      style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}
    >
      {/* Page Header */}
      <section className="page-header">
        <div className="page-header-copy">
          <h1>Analyze Context Window</h1>
          <p>
            Upload a single original CS2CD Parquet context window (<span className="mono">256</span>{' '}
            ticks × <span className="mono">44</span> float32 gameplay features). The FastAPI backend
            runs the exact approved Stage 03 feature-engineering transformation (233 features) and
            evaluates it using the frozen scikit-learn pipeline.
          </p>
        </div>
        <span className="badge badge-accent mono">Server-Side Stage 03 Pipeline</span>
      </section>

      {/* Model Selection */}
      <section className="card">
        <div className="card-header" style={{ marginBottom: '12px' }}>
          <div>
            <h2>1. Select Approved Model Pipeline</h2>
            <p className="card-subtitle">
              Official RBF SVM is the primary Stage 05 test-evaluated model. Bonus Random Forest is
              optionally available for academic comparison (validation-only governance).
            </p>
          </div>
          {modelsError && (
            <button type="button" className="btn" onClick={() => void loadModels()}>
              <RefreshCw size={14} />
              Retry Models
            </button>
          )}
        </div>

        {modelsError ? (
          <div className="notice notice-negative">
            <AlertCircle size={18} style={{ flexShrink: 0 }} />
            <div>
              <strong>Backend models unavailable:</strong> {modelsError}
            </div>
          </div>
        ) : (
          <div className="model-selector-grid">
            {models.map((m) => {
              const active = m.model_id === selectedModelId;
              return (
                <button
                  key={m.model_id}
                  type="button"
                  className={`model-option ${active ? 'selected' : ''}`}
                  onClick={() => setSelectedModelId(m.model_id)}
                  aria-pressed={active}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '8px',
                    }}
                  >
                    <span style={{ fontWeight: 600, fontSize: '0.94rem' }}>{m.display_name}</span>
                    <span
                      className={`badge ${
                        m.role === 'official' ? 'badge-accent' : 'badge-warning'
                      } mono`}
                    >
                      {m.role === 'official' ? 'Official · Test Evaluated' : 'Bonus · Val Only'}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    {m.preprocessing} · Score: <span className="mono">{m.score_semantics.score_type}</span>
                  </div>
                  <div
                    className="mono"
                    style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}
                  >
                    SHA-256: {m.artifact_sha256_prefix} · {m.active_features}/{m.input_features}{' '}
                    active features
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Dropzone & Upload Validation */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2>2. Upload Raw Parquet Context Window</h2>
            <p className="card-subtitle">
              Browser checks file extension, size, and Parquet container signature only. All schema,
              float32 dtype, finiteness, and 233-feature extraction checks run strictly on the backend.
            </p>
          </div>
          <span className="badge mono">.parquet · max 5 MB</span>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".parquet,application/octet-stream"
          style={{ display: 'none' }}
          onChange={(e) => void handleSelectFile(e.target.files?.[0] ?? null)}
        />

        <div
          className={`dropzone ${isDragActive ? 'drag-active' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="Drop a CS2 Parquet context window file here or click to browse"
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragActive(true);
          }}
          onDragLeave={() => setIsDragActive(false)}
          onDrop={handleDrop}
        >
          <div className="dropzone-icon">
            <UploadCloud size={24} />
          </div>
          <div>
            <div style={{ fontWeight: 600, fontSize: '0.98rem' }}>
              {isDragActive
                ? 'Release to stage Parquet window'
                : 'Drop a CS2 .parquet window here, or click to browse'}
            </div>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', marginTop: '4px' }}>
              Accepts a single unmodified 256-tick × 44-feature CS2CD context-window Parquet file.
              Filenames and player IDs are never used as prediction features.
            </p>
          </div>
        </div>

        {file && (
          <div style={{ marginTop: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div className="file-chip">
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0 }}>
                <FileSpreadsheet size={20} style={{ color: 'var(--accent-bright)', flexShrink: 0 }} />
                <div style={{ minWidth: 0 }}>
                  <div
                    className="mono"
                    style={{
                      fontWeight: 600,
                      fontSize: '0.86rem',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {file.name}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    {formatBytes(file.size)} · Ready for backend Stage 03 validation
                  </div>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-icon"
                onClick={() => {
                  if (fileInputRef.current) fileInputRef.current.value = '';
                  void handleSelectFile(null);
                }}
                aria-label="Remove selected file"
              >
                <X size={16} />
              </button>
            </div>

            {clientCheck && (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
                  gap: '8px',
                }}
              >
                {clientCheck.checks.map((c) => (
                  <div key={c.label} className="telemetry-tile">
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '6px',
                        fontSize: '0.76rem',
                        fontWeight: 500,
                        color: c.ok ? 'var(--positive)' : 'var(--negative)',
                      }}
                    >
                      {c.ok ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
                      {c.label}
                    </div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                      {c.detail}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px' }}>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busyAction !== null || (clientCheck !== null && !clientCheck.passed)}
                onClick={() => void runPredict()}
              >
                {busyAction === 'predict' ? (
                  <>
                    <Loader2 size={15} className="spin" />
                    Running Stage 03 + Inference…
                  </>
                ) : (
                  <>
                    <ScanSearch size={15} />
                    Analyze Window ({selectedModel?.role === 'bonus' ? 'Random Forest' : 'RBF SVM'})
                  </>
                )}
              </button>

              <button
                type="button"
                className="btn"
                disabled={busyAction !== null}
                onClick={() => void runValidate()}
              >
                {busyAction === 'validate' ? (
                  <>
                    <Loader2 size={15} className="spin" />
                    Validating Schema…
                  </>
                ) : (
                  <>
                    <FileCheck2 size={15} />
                    Validate Schema Only
                  </>
                )}
              </button>

              {clientCheck && !clientCheck.passed && (
                <span style={{ fontSize: '0.8rem', color: 'var(--negative)' }}>
                  Client-side check failed. You can still run backend validation to inspect the
                  exact server error.
                </span>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Honest Active Loading State */}
      {busyAction !== null && (
        <div className="notice notice-accent" role="status" aria-live="polite">
          <Loader2 size={18} className="spin" style={{ flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong>
              {busyAction === 'validate'
                ? 'Validating Parquet window on FastAPI backend…'
                : 'Executing Stage 03 feature aggregation and model inference on FastAPI backend…'}
            </strong>
            <div style={{ fontSize: '0.81rem', color: 'var(--text-secondary)', marginTop: '3px' }}>
              Uploading raw 256 × 44 Parquet file, verifying schema & finiteness, extracting 233
              float32 features, and running the loaded scikit-learn pipeline.
            </div>
          </div>
        </div>
      )}

      {/* Structured API Error State */}
      {apiError && (
        <motion.div
          className="notice notice-negative"
          role="alert"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <AlertCircle size={19} style={{ flexShrink: 0, marginTop: '2px' }} />
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <strong>Request Rejected</strong>
              <span className="badge badge-negative mono">{apiError.code}</span>
            </div>
            <p style={{ color: 'var(--text-primary)' }}>{apiError.message}</p>
            {apiError.details && Object.keys(apiError.details).length > 0 && (
              <pre
                className="mono"
                style={{
                  margin: 0,
                  padding: '10px 12px',
                  borderRadius: '8px',
                  background: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                  fontSize: '0.76rem',
                  overflowX: 'auto',
                  color: 'var(--text-secondary)',
                }}
              >
                {JSON.stringify(apiError.details, null, 2)}
              </pre>
            )}
            <div>
              <button
                type="button"
                className="btn"
                onClick={() => void runPredict()}
                disabled={!file || busyAction !== null}
              >
                <RefreshCw size={14} />
                Retry Analysis
              </button>
            </div>
          </div>
        </motion.div>
      )}

      {/* Schema Validation Only Success */}
      {validationResult && !predictionResult && (
        <motion.section
          className="card"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="card-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <CheckCircle2 size={20} style={{ color: 'var(--positive)' }} />
              <div>
                <h2>Stage 03 Schema Validation Passed</h2>
                <p className="card-subtitle">{validationResult.message}</p>
              </div>
            </div>
            <span className="badge badge-positive mono">256×44 → 233 Valid</span>
          </div>

          <ul
            style={{
              margin: '0 0 16px',
              paddingLeft: '20px',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
              gap: '6px 18px',
              color: 'var(--text-secondary)',
              fontSize: '0.83rem',
            }}
          >
            {validationResult.checks_passed.map((chk) => (
              <li key={chk}>{chk}</li>
            ))}
          </ul>

          <div className="telemetry-grid">
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Detected Map</span>
              <span className="telemetry-tile-value">
                {formatMapName(validationResult.window_summary.detected_map)}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Primary Weapon</span>
              <span className="telemetry-tile-value">
                {formatWeaponName(validationResult.window_summary.primary_weapon)}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Shots / Kills</span>
              <span className="telemetry-tile-value">
                {validationResult.window_summary.shots_fired} /{' '}
                {validationResult.window_summary.kills_in_window}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Mean Attacker Velocity</span>
              <span className="telemetry-tile-value">
                {formatDecimal(validationResult.window_summary.mean_attacker_vel, 4)}
              </span>
            </div>
          </div>
        </motion.section>
      )}

      {/* Prediction Result Panel */}
      {predictionResult && (
        <motion.section
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
          style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}
        >
          <div
            className="card-elevated"
            style={{
              borderColor:
                predictionResult.prediction === 1
                  ? 'var(--negative-border)'
                  : 'var(--positive-border)',
            }}
          >
            <div className="card-header">
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <span
                    className={`badge ${
                      predictionResult.prediction === 1 ? 'badge-negative' : 'badge-positive'
                    } mono`}
                  >
                    {predictionResult.prediction === 1 ? (
                      <ShieldAlert size={13} />
                    ) : (
                      <ShieldCheck size={13} />
                    )}
                    Context Window Prediction: {predictionResult.predicted_label} (
                    {predictionResult.prediction})
                  </span>
                  <span className="badge mono">
                    {predictionResult.inference_time_ms.toFixed(1)} ms
                  </span>
                </div>
                <h2>
                  {predictionResult.prediction === 1
                    ? 'Window Classified as Positive Class (cheater)'
                    : 'Window Classified as Negative Class (not_cheater)'}
                </h2>
                <p style={{ color: 'var(--text-secondary)', maxWidth: '78ch', fontSize: '0.88rem' }}>
                  {predictionResult.window_assessment}
                </p>
              </div>
              <button type="button" className="btn" onClick={() => void runPredict()}>
                <RefreshCw size={14} />
                Re-run
              </button>
            </div>

            {/* Model Score & Visual Gauge */}
            <div className="grid-12" style={{ alignItems: 'center', marginBottom: '18px' }}>
              <div className="span-5" style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <span className="telemetry-tile-label">
                  {predictionResult.score.unit_label}
                </span>
                <div
                  className="mono"
                  style={{
                    fontSize: '2.1rem',
                    fontWeight: 600,
                    letterSpacing: '-0.03em',
                    color:
                      predictionResult.prediction === 1 ? 'var(--negative)' : 'var(--positive)',
                  }}
                >
                  {predictionResult.score.score_type === 'decision_function'
                    ? formatSigned(predictionResult.score.value, 4)
                    : formatDecimal(predictionResult.score.value, 4)}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                  <span className="badge mono">
                    Type: {predictionResult.score.score_type}
                  </span>
                  <span className="badge badge-warning mono">Uncalibrated Score</span>
                </div>
                <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  {predictionResult.score.interpretation}
                </p>
              </div>

              <div className="span-7">
                <EChart
                  option={scoreChartOption}
                  height={145}
                  ariaLabel="Model score relative to decision threshold"
                />
              </div>
            </div>

            {/* Extracted Window Telemetry Summary */}
            <div style={{ marginBottom: '18px' }}>
              <h3 style={{ marginBottom: '10px', color: 'var(--text-secondary)' }}>
                Window Telemetry Summary (Derived from 256×44 Raw Window)
              </h3>
              <div className="telemetry-grid">
                <div className="telemetry-tile">
                  <span className="telemetry-tile-label">Map</span>
                  <span className="telemetry-tile-value">
                    {formatMapName(predictionResult.window_summary.detected_map)}
                  </span>
                </div>
                <div className="telemetry-tile">
                  <span className="telemetry-tile-label">Primary Weapon</span>
                  <span className="telemetry-tile-value">
                    {formatWeaponName(predictionResult.window_summary.primary_weapon)}
                  </span>
                </div>
                <div className="telemetry-tile">
                  <span className="telemetry-tile-label">Shots / Kills</span>
                  <span className="telemetry-tile-value">
                    {predictionResult.window_summary.shots_fired} /{' '}
                    {predictionResult.window_summary.kills_in_window}
                  </span>
                </div>
                <div className="telemetry-tile">
                  <span className="telemetry-tile-label">Kill Flags</span>
                  <span className="telemetry-tile-value" style={{ fontSize: '0.82rem' }}>
                    {[
                      predictionResult.window_summary.headshot_kill && 'HS',
                      predictionResult.window_summary.wallbang_kill && 'Wallbang',
                      predictionResult.window_summary.smoke_kill && 'Smoke',
                    ]
                      .filter(Boolean)
                      .join(' · ') || 'Standard'}
                  </span>
                </div>
              </div>
            </div>

            {/* Model & Pipeline Provenance */}
            <div
              style={{
                padding: '14px',
                borderRadius: 'var(--radius-md)',
                background: 'var(--bg-inset)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '10px',
                  marginBottom: '10px',
                  flexWrap: 'wrap',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '7px', fontWeight: 600 }}>
                  <Cpu size={15} style={{ color: 'var(--accent-bright)' }} />
                  Model & Pipeline Provenance
                </span>
                <span className="badge mono">
                  SHA-256: {predictionResult.model_provenance.artifact_sha256_prefix}
                </span>
              </div>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
                  gap: '10px',
                  fontSize: '0.8rem',
                }}
              >
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Model: </span>
                  <span className="mono">{predictionResult.model_provenance.display_name}</span>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Pipeline Steps: </span>
                  <span className="mono">
                    {predictionResult.model_provenance.pipeline_steps.join(' → ')}
                  </span>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Dimensions: </span>
                  <span className="mono">
                    256×44 → {predictionResult.model_provenance.input_features} →{' '}
                    {predictionResult.model_provenance.active_features} active
                  </span>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Role: </span>
                  <span>{predictionResult.model_provenance.role_label}</span>
                </div>
              </div>
            </div>
          </div>

          {storageWarning && (
            <div className="notice notice-warning">
              <AlertCircle size={16} style={{ flexShrink: 0 }} />
              <span>{storageWarning}</span>
            </div>
          )}

          <LimitationsNotice items={predictionResult.limitations} compact />
        </motion.section>
      )}
    </motion.div>
  );
}
