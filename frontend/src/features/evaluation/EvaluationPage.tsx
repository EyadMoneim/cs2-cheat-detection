import { useCallback, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import type { EChartsOption } from 'echarts';
import { motion } from 'motion/react';
import {
  ArrowUpDown,
  Info,
  Lock,
  Maximize2,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { apiClient, ApiClientError, resolveApiUrl } from '../../api/client';
import { EChart } from '../../components/EChart';
import { BackendOfflineCard } from '../../components/StatusNotices';
import type { ThemeMode } from '../../hooks/useTheme';
import { formatInt, formatPct, formatSigned } from '../../lib/format';
import type {
  ConfusionMatrixData,
  EvaluationMetrics,
  EvaluationModelsResponse,
  FigureReference,
  ModelEvaluationDetailResponse,
} from '../../schemas/api';

interface EvaluationPageProps {
  theme: ThemeMode;
}

type SortKey =
  | 'rank_val_ap'
  | 'average_precision'
  | 'roc_auc'
  | 'f1'
  | 'precision'
  | 'recall'
  | 'balanced_accuracy'
  | 'accuracy'
  | 'specificity'
  | 'final_fit_time_sec';

export function EvaluationPage({ theme }: EvaluationPageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialModel = searchParams.get('model') || 'svm_rbf';

  const [overview, setOverview] = useState<EvaluationModelsResponse | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(initialModel);
  const [detail, setDetail] = useState<ModelEvaluationDetailResponse | null>(null);
  const [activeSplit, setActiveSplit] = useState<'test' | 'validation'>('test');
  const [sortKey, setSortKey] = useState<SortKey>('rank_val_ap');
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [zoomFigure, setZoomFigure] = useState<FigureReference | null>(null);

  const [loadingOverview, setLoadingOverview] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadOverview = useCallback(async (signal?: AbortSignal) => {
    setLoadingOverview(true);
    setError(null);
    try {
      const res = await apiClient.getEvaluationModels(signal);
      if (signal?.aborted) return;
      setOverview(res);
    } catch (err) {
      if (signal?.aborted) return;
      setError(
        err instanceof ApiClientError
          ? err.message
          : 'Failed to load model evaluation reports from backend.',
      );
    } finally {
      if (!signal?.aborted) setLoadingOverview(false);
    }
  }, []);

  const loadDetail = useCallback(async (modelId: string, signal?: AbortSignal) => {
    setLoadingDetail(true);
    try {
      const res = await apiClient.getModelEvaluation(modelId, signal);
      if (signal?.aborted) return;
      setDetail(res);
      setActiveSplit(res.test_evaluation ? 'test' : 'validation');
    } catch (err) {
      if (signal?.aborted) return;
      setError(
        err instanceof ApiClientError
          ? err.message
          : `Failed to load detailed evaluation for ${modelId}.`,
      );
    } finally {
      if (!signal?.aborted) setLoadingDetail(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadOverview(controller.signal);
    return () => controller.abort();
  }, [loadOverview]);

  useEffect(() => {
    const controller = new AbortController();
    void loadDetail(selectedModelId, controller.signal);
    return () => controller.abort();
  }, [selectedModelId, loadDetail]);

  const handleSelectModel = (modelId: string) => {
    setSelectedModelId(modelId);
    setSearchParams({ model: modelId }, { replace: true });
  };

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(key === 'rank_val_ap' || key === 'final_fit_time_sec');
    }
  };

  const sortedModels = useMemo(() => {
    if (!overview) return [];
    const list = [...overview.models];
    list.sort((a, b) => {
      const getVal = (row: (typeof list)[number]): number => {
        if (sortKey === 'rank_val_ap') return row.rank_val_ap;
        if (sortKey === 'final_fit_time_sec') return row.final_fit_time_sec;
        return row.validation_metrics[sortKey] ?? 0;
      };
      const diff = getVal(a) - getVal(b);
      return sortAsc ? diff : -diff;
    });
    return list;
  }, [overview, sortKey, sortAsc]);

  const isDark = theme === 'dark';
  const textColor = isDark ? '#b8b8c2' : '#4a4a57';
  const mutedColor = isDark ? '#7e7e8c' : '#717182';
  const gridColor = isDark ? 'rgba(255,255,255,0.07)' : 'rgba(17,17,22,0.08)';
  const tooltipBg = isDark ? '#141418' : '#ffffff';
  const tooltipBorder = isDark ? 'rgba(255,255,255,0.14)' : 'rgba(17,17,22,0.14)';
  const tooltipText = isDark ? '#f4f4f6' : '#111116';

  const activeMetrics: EvaluationMetrics | null = detail
    ? activeSplit === 'test' && detail.test_evaluation
      ? detail.test_evaluation.metrics
      : detail.validation_metrics
    : null;

  const activeConfusion: ConfusionMatrixData | null = detail
    ? activeSplit === 'test' && detail.test_evaluation
      ? detail.test_evaluation.confusion_matrix
      : detail.validation_confusion_matrix
    : null;

  const confusionOption = useMemo<EChartsOption>(() => {
    if (!activeConfusion) return {};
    const { tn, fp, fn, tp } = activeConfusion;
    const maxCell = Math.max(tn, fp, fn, tp, 1);
    const negRowTotal = tn + fp || 1;
    const posRowTotal = fn + tp || 1;

    const cells: Array<[number, number, number, string, string]> = [
      [0, 1, tn, 'TN', `${((tn / negRowTotal) * 100).toFixed(1)}%`],
      [1, 1, fp, 'FP', `${((fp / negRowTotal) * 100).toFixed(1)}%`],
      [0, 0, fn, 'FN', `${((fn / posRowTotal) * 100).toFixed(1)}%`],
      [1, 0, tp, 'TP', `${((tp / posRowTotal) * 100).toFixed(1)}%`],
    ];

    return {
      tooltip: {
        position: 'top',
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const p = params as { data: [number, number, number, string, string] };
          const [, , count, tag, rowPct] = p.data;
          return `<strong>${tag}</strong>: ${formatInt(count)} windows (${rowPct} of true class)`;
        },
      },
      grid: { top: 24, left: 16, right: 24, bottom: 26, containLabel: true },
      xAxis: {
        type: 'category',
        data: ['Pred: not_cheater (0)', 'Pred: cheater (1)'],
        axisLabel: { color: textColor, fontSize: 11 },
        splitArea: { show: false },
      },
      yAxis: {
        type: 'category',
        data: ['True: cheater (1)', 'True: not_cheater (0)'],
        axisLabel: { color: textColor, fontSize: 11 },
        splitArea: { show: false },
      },
      visualMap: {
        min: 0,
        max: maxCell,
        show: false,
        inRange: {
          color: isDark
            ? ['#181820', '#3b2667', '#6d28d9', '#8b5cf6']
            : ['#f3f0ff', '#ddd6fe', '#a78bfa', '#7c3aed'],
        },
      },
      series: [
        {
          type: 'heatmap',
          data: cells,
          itemStyle: {
            borderRadius: 10,
            borderColor: isDark ? '#0e0e11' : '#ffffff',
            borderWidth: 4,
          },
          label: {
            show: true,
            formatter: (params: unknown) => {
              const p = params as { data: [number, number, number, string, string] };
              return `${p.data[3]}\n${formatInt(p.data[2])}\n(${p.data[4]})`;
            },
            color: '#ffffff',
            fontFamily: 'Geist Mono Variable, monospace',
            fontSize: 12,
            lineHeight: 18,
            fontWeight: 600,
          },
        },
      ],
    };
  }, [activeConfusion, isDark, textColor, tooltipBg, tooltipBorder, tooltipText]);

  const marginSummaryOption = useMemo<EChartsOption>(() => {
    if (!detail?.test_evaluation) return {};
    const subsets = detail.test_evaluation.decision_score_summary.filter((s) =>
      ['TN', 'TP', 'FP', 'FN'].some((prefix) => s.subset.startsWith(prefix)),
    );
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const list = params as Array<{ dataIndex: number }>;
          const row = subsets[list[0]?.dataIndex ?? 0];
          if (!row) return '';
          return [
            `<strong>${row.subset}</strong> (n=${formatInt(row.n)})`,
            `Median: ${formatSigned(row.median, 4)} · Mean: ${formatSigned(row.mean, 4)}`,
            `IQR [p25, p75]: [${formatSigned(row.p25, 3)}, ${formatSigned(row.p75, 3)}]`,
            `Range: [${formatSigned(row.min, 3)}, ${formatSigned(row.max, 3)}]`,
            `Within |margin| ≤ 0.5: ${row.pct_within_abs_0_5.toFixed(1)}%`,
          ].join('<br/>');
        },
      },
      grid: { top: 24, left: 16, right: 20, bottom: 24, containLabel: true },
      xAxis: {
        type: 'category',
        data: subsets.map((s) => s.subset.split(' ')[0]),
        axisLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: textColor, fontSize: 12, fontWeight: 600 },
      },
      yAxis: {
        type: 'value',
        name: 'Signed Margin',
        nameTextStyle: { color: mutedColor, fontSize: 11 },
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: mutedColor, fontSize: 11 },
      },
      series: [
        {
          name: 'Margin Distribution',
          type: 'boxplot',
          itemStyle: {
            color: 'rgba(139, 92, 246, 0.25)',
            borderColor: '#a78bfa',
            borderWidth: 2,
          },
          data: subsets.map((s) => [s.min, s.p25, s.median, s.p75, s.max]),
          markLine: {
            symbol: ['none', 'none'],
            silent: true,
            lineStyle: { color: '#fbbf24', type: 'dashed', width: 1.5 },
            label: { formatter: 'Boundary 0.0', color: '#fbbf24', fontSize: 11 },
            data: [{ yAxis: 0 }],
          },
        },
      ],
    };
  }, [detail, gridColor, mutedColor, textColor, tooltipBg, tooltipBorder, tooltipText]);

  const groupErrorOption = useMemo<EChartsOption>(() => {
    if (!detail?.test_evaluation) return {};
    const topGroups = detail.test_evaluation.group_errors.slice(0, 18);
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const list = params as Array<{ dataIndex: number }>;
          const g = topGroups[list[0]?.dataIndex ?? 0];
          if (!g) return '';
          return [
            `<strong>${g.group_id}</strong> (${g.n_windows} windows, ${g.n_players} players)`,
            `Error rate: <strong>${(g.error_rate * 100).toFixed(2)}%</strong> (${g.total_errors} errors)`,
            `FP: ${g.fp} · FN: ${g.fn} · Share of all test errors: ${g.share_of_all_test_errors_pct.toFixed(2)}%`,
          ].join('<br/>');
        },
      },
      grid: { top: 20, left: 14, right: 16, bottom: 38, containLabel: true },
      xAxis: {
        type: 'category',
        data: topGroups.map((g) => g.match_id),
        axisLabel: { color: mutedColor, fontSize: 10, rotate: 40 },
        axisLine: { lineStyle: { color: gridColor } },
      },
      yAxis: {
        type: 'value',
        name: 'Error Rate (%)',
        nameTextStyle: { color: mutedColor, fontSize: 11 },
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: mutedColor, fontSize: 11, formatter: '{value}%' },
      },
      series: [
        {
          name: 'Match Error Rate',
          type: 'bar',
          barMaxWidth: 22,
          data: topGroups.map((g) => ({
            value: Number((g.error_rate * 100).toFixed(2)),
            itemStyle: {
              color: g.error_rate >= 0.4 ? '#ef4444' : g.error_rate >= 0.25 ? '#fbbf24' : '#8b5cf6',
              borderRadius: [5, 5, 0, 0],
            },
          })),
        },
      ],
    };
  }, [detail, gridColor, mutedColor, tooltipBg, tooltipBorder, tooltipText]);

  const rfImportanceOption = useMemo<EChartsOption>(() => {
    if (!detail?.feature_importance) return {};
    const top20 = [...detail.feature_importance.slice(0, 20)].reverse();
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
        formatter: (params: unknown) => {
          const list = params as Array<{ dataIndex: number }>;
          const item = top20[list[0]?.dataIndex ?? 0];
          if (!item) return '';
          return [
            `<strong class="mono">#${item.rank} ${item.feature}</strong>`,
            `Mean impurity importance: <strong>${(item.importance_mean * 100).toFixed(2)}%</strong>`,
            `Std across 300 trees: ±${(item.importance_std * 100).toFixed(2)}%`,
            `Cumulative share: ${(item.cumulative_importance * 100).toFixed(2)}%`,
          ].join('<br/>');
        },
      },
      grid: { top: 14, left: 10, right: 24, bottom: 16, containLabel: true },
      xAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: mutedColor, fontSize: 11, formatter: '{value}%' },
      },
      yAxis: {
        type: 'category',
        data: top20.map((f) => f.feature),
        axisLine: { lineStyle: { color: gridColor } },
        axisLabel: {
          color: textColor,
          fontSize: 11,
          fontFamily: 'Geist Mono Variable, monospace',
        },
      },
      series: [
        {
          name: 'Impurity Importance',
          type: 'bar',
          barMaxWidth: 14,
          itemStyle: {
            color: '#22c55e',
            borderRadius: [0, 4, 4, 0],
          },
          data: top20.map((f) => Number((f.importance_mean * 100).toFixed(3))),
        },
      ],
    };
  }, [detail, gridColor, mutedColor, textColor, tooltipBg, tooltipBorder, tooltipText]);

  if (loadingOverview) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <div className="skeleton" style={{ height: 90 }} />
        <div className="skeleton" style={{ height: 340 }} />
        <div className="skeleton" style={{ height: 380 }} />
      </div>
    );
  }

  if (error || !overview) {
    return (
      <BackendOfflineCard
        message={error ?? 'Model evaluation reports could not be loaded.'}
        onRetry={() => void loadOverview()}
      />
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.25 }}
      style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}
    >
      {/* Header */}
      <section className="page-header">
        <div className="page-header-copy">
          <h1>Model Evaluation & Comparison</h1>
          <p>
            Approved Stage 04 classical models (10), Stage 04F Bonus Random Forest (1), and the
            frozen Stage 05 Test evaluation of the Official RBF SVM. No models were retrained,
            retuned, or newly evaluated on the test split.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn ${selectedModelId === 'svm_rbf' ? 'btn-primary' : ''}`}
            onClick={() => handleSelectModel('svm_rbf')}
          >
            <ShieldCheck size={15} />
            Official RBF SVM (Test + Val)
          </button>
          <button
            type="button"
            className={`btn ${selectedModelId === 'random_forest_bonus' ? 'btn-primary' : ''}`}
            onClick={() => handleSelectModel('random_forest_bonus')}
          >
            <Sparkles size={15} />
            Bonus Random Forest (Val Only)
          </button>
        </div>
      </section>

      {/* Governance Callout */}
      <div className="notice notice-accent">
        <Info size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>
            Evaluation Split Governance (Validation vs. Frozen Test)
          </div>
          <ul
            style={{
              margin: 0,
              paddingLeft: '18px',
              display: 'flex',
              flexDirection: 'column',
              gap: '3px',
              fontSize: '0.81rem',
              color: 'var(--text-secondary)',
            }}
          >
            {overview.governance_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Complete 11-Model Validation Comparison Table */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2>Stage 04 / 04F Validation Split Comparison (All 11 Models)</h2>
            <p className="card-subtitle">
              Evaluated on {formatInt(overview.validation_split_summary.samples)} validation windows
              across {overview.validation_split_summary.groups} match groups (prevalence{' '}
              {formatPct(overview.validation_split_summary.positive_prevalence, 2)}). Click any row
              to inspect its detailed metrics, confusion matrix, and approved curves.
            </p>
          </div>
          <span className="badge badge-info mono">Validation Split Only</span>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('rank_val_ap')}>
                    Rank <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>Model</th>
                <th>Governance</th>
                <th>
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort('average_precision')}
                  >
                    Val AP <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('roc_auc')}>
                    ROC-AUC <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('accuracy')}>
                    Acc <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort('balanced_accuracy')}
                  >
                    Bal Acc <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('precision')}>
                    Prec <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('recall')}>
                    Recall <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button type="button" className="sort-btn" onClick={() => handleSort('f1')}>
                    F1 <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort('specificity')}
                  >
                    Spec <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-btn"
                    onClick={() => handleSort('final_fit_time_sec')}
                  >
                    Fit (s) <ArrowUpDown size={12} />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {sortedModels.map((row) => {
                const isSelected = row.model_id === selectedModelId;
                return (
                  <tr
                    key={row.model_id}
                    className={isSelected ? 'selected-row' : undefined}
                    style={{ cursor: 'pointer' }}
                    onClick={() => handleSelectModel(row.model_id)}
                  >
                    <td className="mono" style={{ fontWeight: 600 }}>
                      #{row.rank_val_ap}
                    </td>
                    <td>
                      <div style={{ fontWeight: 600 }}>{row.display_name}</div>
                      <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {row.score_type}
                      </div>
                    </td>
                    <td>
                      {row.is_official ? (
                        <span className="badge badge-accent mono">Official · Test Evaluated</span>
                      ) : row.is_bonus ? (
                        <span className="badge badge-warning mono">Bonus · Val Only</span>
                      ) : (
                        <span className="badge mono">Stage 04 · Val Only</span>
                      )}
                    </td>
                    <td className="mono" style={{ fontWeight: 600, color: 'var(--accent-bright)' }}>
                      {formatPct(row.validation_metrics.average_precision, 2)}
                    </td>
                    <td className="mono">{formatPct(row.validation_metrics.roc_auc, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.accuracy, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.balanced_accuracy, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.precision, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.recall, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.f1, 2)}</td>
                    <td className="mono">{formatPct(row.validation_metrics.specificity, 2)}</td>
                    <td className="mono" style={{ color: 'var(--text-muted)' }}>
                      {row.final_fit_time_sec.toFixed(1)}s
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Selected Model Detailed Inspection */}
      {loadingDetail || !detail || !activeMetrics || !activeConfusion ? (
        <div className="skeleton" style={{ height: 420 }} />
      ) : (
        <section style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <div className="card-elevated">
            <div className="card-header" style={{ flexWrap: 'wrap' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px', flexWrap: 'wrap' }}>
                  <span
                    className={`badge ${
                      detail.is_official
                        ? 'badge-accent'
                        : detail.is_bonus
                          ? 'badge-positive'
                          : 'badge-info'
                    }`}
                  >
                    {detail.role}
                  </span>
                  <span
                    className={`badge ${
                      activeSplit === 'test' ? 'badge-accent' : 'badge-info'
                    } mono`}
                  >
                    Viewing:{' '}
                    {activeSplit === 'test' && detail.test_evaluation
                      ? `Stage 05 Frozen Test (${formatInt(detail.test_evaluation.samples)} windows)`
                      : `Stage 04/04F Validation (${formatInt(detail.validation_samples)} windows)`}
                  </span>
                </div>
                <h2>{detail.display_name}</h2>
                <p className="card-subtitle">
                  <span className="mono">{detail.preprocessing}</span> · Best params:{' '}
                  <span className="mono">{detail.best_hyperparameters}</span>
                </p>
              </div>

              {/* Split Toggle (Test unlocked ONLY for Official RBF SVM) */}
              <div className="segmented-tabs" role="tablist" aria-label="Evaluation split selector">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeSplit === 'test'}
                  className={`segmented-tab ${activeSplit === 'test' ? 'active' : ''}`}
                  disabled={!detail.test_evaluation}
                  onClick={() => setActiveSplit('test')}
                  title={
                    detail.test_evaluation
                      ? 'View frozen Stage 05 test metrics'
                      : 'Test split is locked for this model'
                  }
                >
                  {!detail.test_evaluation && <Lock size={12} style={{ marginRight: 5 }} />}
                  Frozen Test
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeSplit === 'validation'}
                  className={`segmented-tab ${activeSplit === 'validation' ? 'active' : ''}`}
                  onClick={() => setActiveSplit('validation')}
                >
                  Validation
                </button>
              </div>
            </div>

            {!detail.test_evaluation && (
              <div className="notice notice-warning" style={{ marginBottom: '16px' }}>
                <Lock size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                <span>{detail.test_evaluation_note}</span>
              </div>
            )}

            {/* Metrics Grid */}
            <div className="telemetry-grid" style={{ marginBottom: '20px' }}>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Average Precision (AP)</span>
                <span className="telemetry-tile-value" style={{ color: 'var(--accent-bright)' }}>
                  {formatPct(activeMetrics.average_precision, 2)}
                </span>
                <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  5-fold CV: {formatPct(detail.cv_ap_mean, 2)} ± {formatPct(detail.cv_ap_std, 2)}
                </span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">ROC-AUC</span>
                <span className="telemetry-tile-value">{formatPct(activeMetrics.roc_auc, 2)}</span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Accuracy</span>
                <span className="telemetry-tile-value">{formatPct(activeMetrics.accuracy, 2)}</span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Balanced Accuracy</span>
                <span className="telemetry-tile-value">
                  {formatPct(activeMetrics.balanced_accuracy, 2)}
                </span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Precision (Class 1)</span>
                <span className="telemetry-tile-value">{formatPct(activeMetrics.precision, 2)}</span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Recall (Sensitivity)</span>
                <span className="telemetry-tile-value">{formatPct(activeMetrics.recall, 2)}</span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">F1-Score</span>
                <span className="telemetry-tile-value">{formatPct(activeMetrics.f1, 2)}</span>
              </div>
              <div className="telemetry-tile">
                <span className="telemetry-tile-label">Specificity (TNR)</span>
                <span className="telemetry-tile-value">
                  {formatPct(activeMetrics.specificity, 2)}
                </span>
                {activeMetrics.false_positive_rate !== null &&
                  activeMetrics.false_positive_rate !== undefined && (
                    <span
                      className="mono"
                      style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}
                    >
                      FPR {formatPct(activeMetrics.false_positive_rate, 2)} · FNR{' '}
                      {formatPct(activeMetrics.false_negative_rate, 2)}
                    </span>
                  )}
              </div>
            </div>

            {/* Confusion Matrix + Approved ROC/PR Curves */}
            <div className="grid-12">
              <div className="card span-5" style={{ background: 'var(--bg-inset)' }}>
                <div className="card-header" style={{ marginBottom: '8px' }}>
                  <div>
                    <h3>Confusion Matrix</h3>
                    <p className="card-subtitle">
                      Total: {formatInt(activeConfusion.total)} windows ({activeSplit})
                    </p>
                  </div>
                  <span className="badge mono">
                    FP {formatInt(activeConfusion.fp)} · FN {formatInt(activeConfusion.fn)}
                  </span>
                </div>
                <EChart
                  option={confusionOption}
                  height={270}
                  ariaLabel={`Confusion matrix for ${detail.display_name} on ${activeSplit} split`}
                />
              </div>

              <div className="card span-7" style={{ background: 'var(--bg-inset)' }}>
                <div className="card-header" style={{ marginBottom: '12px' }}>
                  <div>
                    <h3>Approved ROC & Precision-Recall Curves</h3>
                    <p className="card-subtitle">
                      Frozen figures generated directly from approved Stage 04 / 04F / 05 evaluation
                      notebooks (click any curve to inspect full resolution).
                    </p>
                  </div>
                </div>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: '12px',
                  }}
                >
                  {detail.figures.map((fig) => (
                    <div
                      key={fig.figure_id}
                      style={{
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '8px',
                        padding: '10px',
                        borderRadius: 'var(--radius-md)',
                        background: 'var(--bg-surface)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: '6px',
                        }}
                      >
                        <span
                          className={`badge ${
                            fig.split === 'test' ? 'badge-accent' : 'badge-info'
                          } mono`}
                        >
                          {fig.split}
                        </span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          style={{ width: 28, height: 28 }}
                          onClick={() => setZoomFigure(fig)}
                          aria-label={`Zoom ${fig.title}`}
                        >
                          <Maximize2 size={14} />
                        </button>
                      </div>
                      <button
                        type="button"
                        className="figure-frame"
                        style={{ padding: 0, cursor: 'zoom-in' }}
                        onClick={() => setZoomFigure(fig)}
                      >
                        <img
                          src={resolveApiUrl(fig.url)}
                          alt={fig.title}
                          loading="lazy"
                        />
                      </button>
                      <div style={{ fontSize: '0.78rem', fontWeight: 600 }}>{fig.title}</div>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                        {fig.caption}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Model-Specific Deep Diagnostics */}
          {detail.test_evaluation && activeSplit === 'test' && (
            <div className="grid-2">
              <div className="card">
                <div className="card-header">
                  <div>
                    <h3>Stage 05 Test Decision Margin Distribution</h3>
                    <p className="card-subtitle">
                      Exact min / p25 / median / p75 / max signed margin (<span className="mono">decision_function</span>)
                      by confusion outcome. Notice 59.8% of False Positives sit near the boundary
                      (|margin| ≤ 0.5).
                    </p>
                  </div>
                  <span className="badge badge-accent mono">Stage 05 Test</span>
                </div>
                <EChart
                  option={marginSummaryOption}
                  height={290}
                  ariaLabel="Boxplot of RBF SVM signed decision margins across TN, TP, FP, and FN"
                />
              </div>

              <div className="card">
                <div className="card-header">
                  <div>
                    <h3>Per-Match Group Error Rate (Top 18 of 48 Test Matches)</h3>
                    <p className="card-subtitle">
                      Errors are heavily clustered by match group: top 5 matches account for 31.15%
                      of all test errors, reflecting weak player-level label heterogeneity.
                    </p>
                  </div>
                  <span className="badge badge-accent mono">48 Test Groups</span>
                </div>
                <EChart
                  option={groupErrorOption}
                  height={290}
                  ariaLabel="Bar chart of error rates across test match groups"
                />
              </div>
            </div>
          )}

          {/* Feature Importance (Only when a verified artifact exists) */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>Feature Importance & Model Interpretability</h3>
                <p className="card-subtitle">{detail.feature_importance_note}</p>
              </div>
              <span className="badge mono">
                {detail.feature_importance ? 'Stage 04F Artifact' : 'Not Applicable'}
              </span>
            </div>

            {detail.feature_importance ? (
              <EChart
                option={rfImportanceOption}
                height={520}
                ariaLabel="Horizontal bar chart of top 20 Random Forest impurity-based feature importances"
              />
            ) : (
              <div
                style={{
                  padding: '20px',
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                  fontSize: '0.84rem',
                }}
              >
                Feature importance values are intentionally omitted for{' '}
                <strong>{detail.display_name}</strong> rather than approximated or fabricated.
                Switch to <strong>Bonus Random Forest</strong> above to inspect the verified Stage
                04F impurity-based feature importance table (229 active features).
              </div>
            )}
          </div>
        </section>
      )}

      {/* Lightbox Modal for High-Res Approved Curves */}
      {zoomFigure && (
        <div
          className="modal-overlay"
          role="dialog"
          aria-modal="true"
          aria-label={zoomFigure.title}
          onClick={() => setZoomFigure(null)}
        >
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div className="card-header" style={{ marginBottom: '14px' }}>
              <div>
                <span className="badge badge-accent mono" style={{ marginBottom: '6px' }}>
                  Approved Figure · {zoomFigure.split}
                </span>
                <h2>{zoomFigure.title}</h2>
                <p className="card-subtitle">{zoomFigure.caption}</p>
              </div>
              <button
                type="button"
                className="btn btn-icon"
                onClick={() => setZoomFigure(null)}
                aria-label="Close figure preview"
              >
                <X size={17} />
              </button>
            </div>
            <div className="figure-frame">
              <img src={resolveApiUrl(zoomFigure.url)} alt={zoomFigure.title} />
            </div>
          </div>
        </div>
      )}
    </motion.div>
  );
}
