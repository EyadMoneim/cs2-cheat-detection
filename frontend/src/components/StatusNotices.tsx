import { AlertTriangle, RefreshCw, ShieldAlert } from 'lucide-react';
import { API_BASE_URL } from '../api/client';

interface BackendOfflineCardProps {
  message: string;
  onRetry: () => void;
}

export function BackendOfflineCard({ message, onRetry }: BackendOfflineCardProps) {
  return (
    <div className="card" role="alert">
      <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span className="badge badge-negative">
            <AlertTriangle size={14} />
            Backend Offline
          </span>
          <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            Target: {API_BASE_URL}
          </span>
        </div>

        <div>
          <h2>Unable to load live research metrics from FastAPI</h2>
          <p style={{ color: 'var(--text-secondary)', marginTop: '6px', maxWidth: '72ch' }}>
            {message} No fabricated or fallback mock metrics are displayed when the backend is
            unreachable.
          </p>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '10px',
          }}
        >
          <button type="button" className="btn btn-primary" onClick={onRetry}>
            <RefreshCw size={15} />
            Retry Connection
          </button>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            Verify local uvicorn server and Cloudflare Tunnel status.
          </span>
        </div>
      </div>
    </div>
  );
}

interface LimitationsNoticeProps {
  items: string[];
  compact?: boolean;
}

export function LimitationsNotice({ items, compact = false }: LimitationsNoticeProps) {
  return (
    <div className="notice notice-warning">
      <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
      <div style={{ display: 'flex', flexDirection: 'column', gap: compact ? '4px' : '8px' }}>
        <div style={{ fontWeight: 600, fontSize: '0.86rem' }}>
          Academic Research Scope & Weak-Label Notice
        </div>
        <ul
          style={{
            margin: 0,
            paddingLeft: '18px',
            display: 'flex',
            flexDirection: 'column',
            gap: '4px',
            color: 'var(--text-secondary)',
            fontSize: '0.82rem',
          }}
        >
          {items.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
