import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import type { EChartsOption } from 'echarts';
import { motion } from 'motion/react';
import {
  ArrowRight,
  Database,
  Layers,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Target,
  TrendingUp,
} from 'lucide-react';
import { apiClient, ApiClientError } from '../../api/client';
import { EChart } from '../../components/EChart';
import { BackendOfflineCard, LimitationsNotice } from '../../components/StatusNotices';
import { useAnimatedNumber } from '../../hooks/useAnimatedNumber';
import type { ThemeMode } from '../../hooks/useTheme';
import { formatInt, formatPct } from '../../lib/format';
import type { DashboardOverviewResponse } from '../../schemas/api';

interface DashboardPageProps {
  theme: ThemeMode;
}

function AnimatedKpiCard({
  label,
  target,
  format,
  badge,
  badgeTone,
  metaLeft,
  metaRight,
  icon,
  delay,
}: {
  label: string;
  target: number;
  format: 'int' | 'pct';
  badge: string;
  badgeTone: 'badge-accent' | 'badge-positive' | 'badge-info' | 'badge-warning';
  metaLeft: string;
  metaRight: string;
  icon: React.ReactNode;
  delay: number;
}) {
  const animated = useAnimatedNumber(target, 680);
  const display = format === 'int' ? formatInt(animated) : formatPct(animated, 2);

  return (
    <motion.div
      className="card card-interactive kpi-card"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.32, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="kpi-label">
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '7px' }}>
          {icon}
          {label}
        </span>
        <span className={`badge ${badgeTone} mono`}>{badge}</span>
      </div>
      <div className="kpi-value">{display}</div>
      <div className="kpi-meta">
        <span>{metaLeft}</span>
        <span className="mono">{metaRight}</span>
      </div>
    </motion.div>
  );
}

export function DashboardPage({ theme }: DashboardPageProps) {
  const [data, setData] = useState<DashboardOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const overview = await apiClient.getDashboardOverview(signal);
      if (signal?.aborted) return;
      setData(overview);
    } catch (err) {
      if (signal?.aborted) return;
      setError(
        err instanceof ApiClientError
          ? err.message
          : 'Failed to load dashboard overview from backend.',
      );
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadData(controller.signal);
    return () => controller.abort();
  }, [loadData]);

  const isDark = theme === 'dark';
  const textColor = isDark ? '#b8b8c2' : '#4a4a57';
  const mutedColor = isDark ? '#7e7e8c' : '#717182';
  const gridColor = isDark ? 'rgba(255,255,255,0.07)' : 'rgba(17,17,22,0.08)';
  const tooltipBg = isDark ? '#141418' : '#ffffff';
  const tooltipBorder = isDark ? 'rgba(255,255,255,0.14)' : 'rgba(17,17,22,0.14)';
  const tooltipText = isDark ? '#f4f4f6' : '#111116';

  const splitChartOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const labels = data.splits.map((s) => `${s.label}\n(${s.groups} groups)`);
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
      },
      legend: {
        top: 0,
        right: 0,
        textStyle: { color: textColor, fontSize: 12 },
      },
      grid: { top: 38, left: 16, right: 16, bottom: 16, containLabel: true },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: textColor, fontSize: 11, lineHeight: 16 },
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: mutedColor, fontSize: 11 },
      },
      series: [
        {
          name: 'Cheater (1)',
          type: 'bar',
          stack: 'windows',
          barMaxWidth: 52,
          itemStyle: { color: '#8b5cf6', borderRadius: [0, 0, 4, 4] },
          data: data.splits.map((s) => s.cheater_count),
        },
        {
          name: 'Not Cheater (0)',
          type: 'bar',
          stack: 'windows',
          barMaxWidth: 52,
          itemStyle: { color: isDark ? '#38bdf8' : '#0284c7', borderRadius: [6, 6, 0, 0] },
          data: data.splits.map((s) => s.not_cheater_count),
        },
      ],
    };
  }, [data, gridColor, isDark, mutedColor, textColor, tooltipBg, tooltipBorder, tooltipText]);

  const rankingChartOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const ordered = [...data.model_highlights].reverse();
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        textStyle: { color: tooltipText, fontSize: 12 },
        valueFormatter: (v) => `${Number(v).toFixed(2)}%`,
      },
      legend: {
        top: 0,
        right: 0,
        textStyle: { color: textColor, fontSize: 12 },
      },
      grid: { top: 36, left: 10, right: 24, bottom: 12, containLabel: true },
      xAxis: {
        type: 'value',
        min: 80,
        max: 93,
        splitLine: { lineStyle: { color: gridColor } },
        axisLabel: {
          color: mutedColor,
          fontSize: 11,
          formatter: '{value}%',
        },
      },
      yAxis: {
        type: 'category',
        data: ordered.map((m) => m.display_name),
        axisLine: { lineStyle: { color: gridColor } },
        axisLabel: { color: textColor, fontSize: 11 },
      },
      series: [
        {
          name: 'Val Average Precision',
          type: 'bar',
          barMaxWidth: 11,
          data: ordered.map((m) => ({
            value: Number((m.validation_metrics.average_precision * 100).toFixed(2)),
            itemStyle: {
              color: m.is_official
                ? '#8b5cf6'
                : m.is_bonus
                  ? '#22c55e'
                  : isDark
                    ? '#525260'
                    : '#9ca3af',
              borderRadius: [0, 4, 4, 0],
            },
          })),
        },
        {
          name: 'Val ROC-AUC',
          type: 'bar',
          barMaxWidth: 11,
          itemStyle: {
            color: isDark ? 'rgba(167, 139, 250, 0.35)' : 'rgba(124, 58, 237, 0.28)',
            borderRadius: [0, 4, 4, 0],
          },
          data: ordered.map((m) => Number((m.validation_metrics.roc_auc * 100).toFixed(2))),
        },
      ],
    };
  }, [data, gridColor, isDark, mutedColor, textColor, tooltipBg, tooltipBorder, tooltipText]);

  if (loading) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <div className="skeleton" style={{ height: 96 }} />
        <div className="kpi-grid">
          {[0, 1, 2, 3].map((idx) => (
            <div key={idx} className="skeleton" style={{ height: 122 }} />
          ))}
        </div>
        <div className="grid-2">
          <div className="skeleton" style={{ height: 360 }} />
          <div className="skeleton" style={{ height: 360 }} />
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <BackendOfflineCard
        message={error ?? 'Dashboard metrics could not be loaded.'}
        onRetry={() => void loadData()}
      />
    );
  }

  const testMetrics = data.official_test_summary.metrics;
  const valOfficial = data.official_validation_summary.metrics;
  const valBonus = data.bonus_validation_summary.metrics;

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.25 }}
      style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}
    >
      {/* Hero Header */}
      <section className="page-header">
        <div className="page-header-copy">
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '10px' }}>
            <span className="badge badge-accent mono">Official Model: RBF SVM (Stage 05)</span>
            <span className="badge badge-positive mono">Bonus Ensemble: Random Forest (Val Only)</span>
            <span className="badge mono">Group Overlap: {data.dataset.group_overlap}</span>
          </div>
          <h1>{data.project_title}</h1>
          <p>{data.project_subtitle}</p>
        </div>
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <Link to="/analyze" className="btn btn-primary">
            <ScanSearch size={16} />
            Analyze Parquet Window
          </Link>
          <Link to="/evaluation" className="btn">
            Explore 11 Models
            <ArrowRight size={15} />
          </Link>
        </div>
      </section>

      {/* Primary KPI Cards */}
      <section className="kpi-grid" aria-label="Key project metrics">
        <AnimatedKpiCard
          label="Primary cdata Windows"
          target={data.dataset.total_windows}
          format="int"
          badge="Stage 03"
          badgeTone="badge-info"
          metaLeft={`${data.dataset.total_match_groups} match groups`}
          metaRight={`${formatPct(data.dataset.cheater_prevalence, 1)} positive`}
          icon={<Database size={15} style={{ color: 'var(--info)' }} />}
          delay={0.02}
        />
        <AnimatedKpiCard
          label="Official Test Avg Precision"
          target={testMetrics.average_precision}
          format="pct"
          badge="Stage 05 Test"
          badgeTone="badge-accent"
          metaLeft="RBF SVM · 4,754 windows"
          metaRight={`Val ${formatPct(valOfficial.average_precision, 2)}`}
          icon={<Sparkles size={15} style={{ color: 'var(--accent-bright)' }} />}
          delay={0.07}
        />
        <AnimatedKpiCard
          label="Official Test ROC-AUC"
          target={testMetrics.roc_auc}
          format="pct"
          badge="Stage 05 Test"
          badgeTone="badge-accent"
          metaLeft="48 unseen test matches"
          metaRight={`Bal Acc ${formatPct(testMetrics.balanced_accuracy, 2)}`}
          icon={<TrendingUp size={15} style={{ color: 'var(--accent-bright)' }} />}
          delay={0.12}
        />
        <AnimatedKpiCard
          label="Official Test Precision"
          target={testMetrics.precision}
          format="pct"
          badge="Stage 05 Test"
          badgeTone="badge-positive"
          metaLeft={`Recall ${formatPct(testMetrics.recall, 2)} · F1 ${formatPct(testMetrics.f1, 2)}`}
          metaRight={`TNR ${formatPct(testMetrics.specificity, 2)}`}
          icon={<Target size={15} style={{ color: 'var(--positive)' }} />}
          delay={0.17}
        />
      </section>

      {/* Visual Analytics Row */}
      <section className="grid-12">
        <div className="card span-5">
          <div className="card-header">
            <div>
              <h2>Group-Isolated Dataset Splits</h2>
              <p className="card-subtitle">
                {data.dataset.split_strategy}. {formatInt(data.dataset.excluded_ncdata_windows)}{' '}
                legitimate-only <span className="mono">ncdata</span> windows kept excluded.
              </p>
            </div>
            <span className="badge mono">0 group overlap</span>
          </div>
          <EChart
            option={splitChartOption}
            height={310}
            ariaLabel="Stacked bar chart of train, validation, and test window class distributions"
          />
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
              gap: '8px',
              marginTop: '12px',
            }}
          >
            {data.splits.map((s) => (
              <div key={s.split} className="telemetry-tile">
                <span className="telemetry-tile-label">{s.label}</span>
                <span className="telemetry-tile-value">{formatInt(s.samples)}</span>
                <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  {s.groups} groups · {formatPct(s.cheater_ratio, 1)} pos
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="card span-7">
          <div className="card-header">
            <div>
              <h2>Validation Benchmark Across All 11 Models</h2>
              <p className="card-subtitle">
                Measured strictly on the Stage 04/04F validation split (4,667 windows · 48 groups).
                Violet marks Official RBF SVM; green marks Bonus Random Forest.
              </p>
            </div>
            <span className="badge badge-info mono">Validation Split</span>
          </div>
          <EChart
            option={rankingChartOption}
            height={390}
            ariaLabel="Horizontal bar chart comparing Validation Average Precision and ROC-AUC across 11 models"
          />
        </div>
      </section>

      {/* Official vs Bonus Model Governance Highlights */}
      <section className="grid-2">
        <div className="card card-interactive">
          <div className="card-header">
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                <span className="badge badge-accent">Official Final Model</span>
                <span className="badge mono">Stage 05 Frozen Test</span>
              </div>
              <h2>{data.official_model_name}</h2>
              <p className="card-subtitle">
                Pipeline: <span className="mono">VarianceThreshold(0.0) → StandardScaler → SVC</span>{' '}
                ({formatInt(data.official_test_summary.n_support_vectors)} support vectors)
              </p>
            </div>
            <ShieldCheck size={20} style={{ color: 'var(--accent-bright)', flexShrink: 0 }} />
          </div>

          <div className="telemetry-grid" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }}>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Test Avg Precision</span>
              <span className="telemetry-tile-value" style={{ color: 'var(--accent-bright)' }}>
                {formatPct(testMetrics.average_precision, 2)}
              </span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Val: {formatPct(valOfficial.average_precision, 2)}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Test ROC-AUC</span>
              <span className="telemetry-tile-value">{formatPct(testMetrics.roc_auc, 2)}</span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Val: {formatPct(valOfficial.roc_auc, 2)}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Test F1 / Accuracy</span>
              <span className="telemetry-tile-value">{formatPct(testMetrics.f1, 2)}</span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Acc: {formatPct(testMetrics.accuracy, 2)}
              </span>
            </div>
          </div>

          <div style={{ marginTop: '14px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              Score output: <span className="mono">decision_function</span> signed margin (boundary{' '}
              <span className="mono">0.0</span>; not a probability)
            </span>
            <Link to="/evaluation?model=svm_rbf" className="btn" style={{ padding: '6px 12px' }}>
              Test Diagnostics
              <ArrowRight size={14} />
            </Link>
          </div>
        </div>

        <div className="card card-interactive">
          <div className="card-header">
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                <span className="badge badge-positive">Bonus Upgraded Model</span>
                <span className="badge badge-warning mono">Validation Only · Test Locked</span>
              </div>
              <h2>{data.bonus_model_name}</h2>
              <p className="card-subtitle">
                Pipeline: <span className="mono">VarianceThreshold(0.0) → RandomForestClassifier</span>{' '}
                (unscaled, class_weight=balanced)
              </p>
            </div>
            <Layers size={20} style={{ color: 'var(--positive)', flexShrink: 0 }} />
          </div>

          <div className="telemetry-grid" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }}>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Val Avg Precision</span>
              <span className="telemetry-tile-value" style={{ color: 'var(--positive)' }}>
                {formatPct(valBonus.average_precision, 2)}
              </span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                +{formatPct(data.bonus_validation_summary.delta_val_ap_vs_official, 2)} vs SVM
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Val ROC-AUC</span>
              <span className="telemetry-tile-value">{formatPct(valBonus.roc_auc, 2)}</span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                CV AP: {formatPct(data.bonus_validation_summary.cv_ap_mean, 2)}
              </span>
            </div>
            <div className="telemetry-tile">
              <span className="telemetry-tile-label">Test Evaluation</span>
              <span className="telemetry-tile-value" style={{ color: 'var(--warning)' }}>
                Locked
              </span>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Preserves Stage 05 protocol
              </span>
            </div>
          </div>

          <div style={{ marginTop: '14px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              Score output: <span className="mono">predict_proba</span> uncalibrated vote fraction
              (threshold <span className="mono">0.50</span>)
            </span>
            <Link
              to="/evaluation?model=random_forest_bonus"
              className="btn"
              style={{ padding: '6px 12px' }}
            >
              Validation Report
              <ArrowRight size={14} />
            </Link>
          </div>
        </div>
      </section>

      {/* Stage 03 Feature Pipeline Overview */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2>Stage 03 Feature-Engineering Representation</h2>
            <p className="card-subtitle">
              All online inference runs the exact server-side Stage 03 transformation (never
              approximated in the browser), reducing{' '}
              <span className="mono">
                {data.feature_pipeline.raw_ticks} × {data.feature_pipeline.raw_features} ={' '}
                {formatInt(data.feature_pipeline.raw_values_per_window)}
              </span>{' '}
              raw tick values to{' '}
              <span className="mono">{data.feature_pipeline.engineered_features}</span> float32
              features ({data.feature_pipeline.dimensionality_reduction_pct}% reduction), with{' '}
              <span className="mono">{data.feature_pipeline.active_features_post_vt}</span> active
              after train-fitted <span className="mono">VarianceThreshold(0.0)</span>.
            </p>
          </div>
          <span className="badge badge-accent mono">256×44 → 233 → 229</span>
        </div>

        <div className="telemetry-grid">
          {data.feature_pipeline.aggregation_groups.map((grp) => (
            <div key={grp.name} className="telemetry-tile">
              <span className="telemetry-tile-label">{grp.name}</span>
              <span className="telemetry-tile-value">{grp.engineered} features</span>
              <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                {grp.raw} raw × {grp.stats} stat{grp.stats > 1 ? 's' : ''}
              </span>
            </div>
          ))}
        </div>
      </section>

      {/* Academic Limitations Notice */}
      <LimitationsNotice items={data.academic_context} />
    </motion.div>
  );
}
