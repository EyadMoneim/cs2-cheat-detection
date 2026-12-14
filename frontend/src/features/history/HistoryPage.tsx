import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'motion/react';
import {
  AlertCircle,
  Clock,
  Lock,
  ScanSearch,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import {
  formatBytes,
  formatDecimal,
  formatMapName,
  formatSigned,
  formatTimestamp,
} from '../../lib/format';
import {
  clearHistory,
  readHistory,
  removeHistoryEntry,
} from '../../lib/historyStorage';
import type { AnalysisHistoryEntry } from '../../schemas/api';

export function HistoryPage() {
  const initial = useMemo(() => readHistory(), []);
  const [entries, setEntries] = useState<AnalysisHistoryEntry[]>(initial.entries);
  const [storageError, setStorageError] = useState<string | null>(initial.storageError);
  const [searchQuery, setSearchQuery] = useState('');
  const [labelFilter, setLabelFilter] = useState<'all' | 'cheater' | 'not_cheater'>('all');
  const [confirmClear, setConfirmClear] = useState(false);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return entries.filter((item) => {
      if (labelFilter !== 'all' && item.predicted_label !== labelFilter) return false;
      if (!q) return true;
      return (
        item.filename.toLowerCase().includes(q) ||
        item.model_display_name.toLowerCase().includes(q) ||
        item.detected_map.toLowerCase().includes(q)
      );
    });
  }, [entries, searchQuery, labelFilter]);

  const cheaterCount = entries.filter((e) => e.prediction === 1).length;
  const legitCount = entries.length - cheaterCount;

  const handleDeleteOne = (id: string) => {
    const res = removeHistoryEntry(id);
    setEntries(res.entries);
    setStorageError(res.storageError);
  };

  const handleClearAll = () => {
    const res = clearHistory();
    setEntries([]);
    setStorageError(res.storageError);
    setConfirmClear(false);
  };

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
          <h1>Analysis History</h1>
          <p>
            Lightweight local record of recent context-window predictions executed in this browser.
            Review timestamps, filenames, model versions, and documented scores.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <Link to="/analyze" className="btn btn-primary">
            <ScanSearch size={15} />
            New Analysis
          </Link>
          {entries.length > 0 && !confirmClear && (
            <button type="button" className="btn btn-danger" onClick={() => setConfirmClear(true)}>
              <Trash2 size={15} />
              Clear History
            </button>
          )}
          {confirmClear && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <button type="button" className="btn btn-danger" onClick={handleClearAll}>
                Confirm Clear ({entries.length})
              </button>
              <button type="button" className="btn" onClick={() => setConfirmClear(false)}>
                Cancel
              </button>
            </div>
          )}
        </div>
      </section>

      {/* Privacy & Retention Notice */}
      <div className="notice">
        <Lock size={17} style={{ flexShrink: 0, marginTop: '2px', color: 'var(--accent-bright)' }} />
        <div>
          <strong>Local Privacy & Retention Policy:</strong> Only minimal prediction summaries
          (timestamp, filename, file size, prediction label, score, map, and model provenance) are
          stored in your browser&apos;s <span className="mono">localStorage</span> (capped at 100
          entries). Raw Parquet context windows and 233-feature vectors are <strong>never</strong>{' '}
          saved in browser storage or persisted on the backend.
        </div>
      </div>

      {storageError && (
        <div className="notice notice-warning" role="alert">
          <AlertCircle size={17} style={{ flexShrink: 0 }} />
          <span>{storageError}</span>
        </div>
      )}

      {/* Summary Strip */}
      <section className="kpi-grid" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' }}>
        <div className="card kpi-card">
          <span className="kpi-label">Stored Summaries</span>
          <span className="kpi-value">{entries.length}</span>
          <span className="kpi-meta">Max 100 local browser entries</span>
        </div>
        <div className="card kpi-card">
          <span className="kpi-label">Positive Class (cheater)</span>
          <span className="kpi-value" style={{ color: 'var(--negative)' }}>
            {cheaterCount}
          </span>
          <span className="kpi-meta">Window-level classifications</span>
        </div>
        <div className="card kpi-card">
          <span className="kpi-label">Negative Class (not_cheater)</span>
          <span className="kpi-value" style={{ color: 'var(--positive)' }}>
            {legitCount}
          </span>
          <span className="kpi-meta">Window-level classifications</span>
        </div>
      </section>

      {/* Filter & History Table */}
      <section className="card">
        <div className="card-header" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flex: 1, minWidth: 220 }}>
            <Search size={15} style={{ color: 'var(--text-muted)' }} />
            <input
              type="search"
              className="input-control"
              style={{ width: 'min(340px, 100%)' }}
              placeholder="Filter by filename, model, or map…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Filter analysis history"
            />
          </div>

          <div className="segmented-tabs" role="group" aria-label="Filter by prediction class">
            {(['all', 'cheater', 'not_cheater'] as const).map((opt) => (
              <button
                key={opt}
                type="button"
                className={`segmented-tab ${labelFilter === opt ? 'active' : ''}`}
                onClick={() => setLabelFilter(opt)}
              >
                {opt === 'all' ? 'All' : opt}
              </button>
            ))}
          </div>
        </div>

        {entries.length === 0 ? (
          <div className="empty-state">
            <Clock size={32} style={{ color: 'var(--text-muted)' }} />
            <h3>No analysis summaries recorded yet</h3>
            <p style={{ maxWidth: '50ch', fontSize: '0.86rem' }}>
              Upload and classify a 256-tick CS2 Parquet context window to record its prediction
              summary here.
            </p>
            <Link to="/analyze" className="btn btn-primary">
              <ScanSearch size={15} />
              Go to Analyze Window
            </Link>
          </div>
        ) : filtered.length === 0 ? (
          <div className="empty-state">
            <h3>No matching history entries</h3>
            <p style={{ fontSize: '0.85rem' }}>
              Try clearing your search filter or switching the class filter back to All.
            </p>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>File</th>
                  <th>Window Prediction</th>
                  <th>Model Score</th>
                  <th>Model & SHA-256</th>
                  <th>Map</th>
                  <th>Latency</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => (
                  <tr key={item.id}>
                    <td className="mono" style={{ fontSize: '0.78rem', whiteSpace: 'nowrap' }}>
                      {formatTimestamp(item.timestamp)}
                    </td>
                    <td>
                      <div className="mono" style={{ fontWeight: 500, fontSize: '0.82rem' }}>
                        {item.filename}
                      </div>
                      <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                        {formatBytes(item.file_size_bytes)}
                      </div>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          item.prediction === 1 ? 'badge-negative' : 'badge-positive'
                        } mono`}
                      >
                        {item.prediction === 1 ? (
                          <ShieldAlert size={12} />
                        ) : (
                          <ShieldCheck size={12} />
                        )}
                        {item.predicted_label}
                      </span>
                    </td>
                    <td>
                      <div className="mono" style={{ fontWeight: 600 }}>
                        {item.score_type === 'decision_function'
                          ? formatSigned(item.score_value, 4)
                          : formatDecimal(item.score_value, 4)}
                      </div>
                      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {item.score_type}
                      </div>
                    </td>
                    <td>
                      <div style={{ fontWeight: 500, fontSize: '0.82rem' }}>
                        {item.model_display_name}
                      </div>
                      <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {item.artifact_sha256_prefix}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: '0.8rem' }}>
                      {formatMapName(item.detected_map)}
                    </td>
                    <td className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      {item.inference_time_ms.toFixed(1)} ms
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-ghost btn-icon"
                        onClick={() => handleDeleteOne(item.id)}
                        aria-label={`Remove ${item.filename} from history`}
                        title="Remove entry"
                      >
                        <Trash2 size={14} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </motion.div>
  );
}
