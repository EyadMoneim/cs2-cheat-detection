import { useState, type ReactNode } from 'react';
import { NavLink, useLocation, Link } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Cpu,
  History,
  LayoutDashboard,
  Menu,
  Moon,
  RefreshCw,
  ScanSearch,
  Sun,
  X,
} from 'lucide-react';
import type { BackendHealthState } from '../hooks/useBackendHealth';
import type { ThemeMode } from '../hooks/useTheme';

interface AppShellProps {
  children: ReactNode;
  healthState: BackendHealthState;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const NAV_ITEMS = [
  { to: '/', label: 'Overview Dashboard', icon: LayoutDashboard, end: true },
  { to: '/analyze', label: 'Analyze Window', icon: ScanSearch, end: false },
  { to: '/evaluation', label: 'Model Evaluation', icon: BarChart3, end: false },
  { to: '/history', label: 'Analysis History', icon: History, end: false },
];

const ROUTE_TITLES: Record<string, { title: string; badge: string }> = {
  '/': { title: 'Overview Dashboard', badge: 'CS2CD · Stage 03–05' },
  '/analyze': { title: 'Analyze Context Window', badge: '256×44 → 233 Features' },
  '/evaluation': { title: 'Model Evaluation', badge: '11 Models · Governance Verified' },
  '/history': { title: 'Analysis History', badge: 'Browser Summary Cache' },
};

export function AppShell({ children, healthState, theme, onToggleTheme }: AppShellProps) {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const location = useLocation();
  const routeMeta = ROUTE_TITLES[location.pathname] ?? ROUTE_TITLES['/'];

  const officialLoaded = healthState.health?.loaded_models.find(
    (m) => m.model_id === healthState.health?.official_model_id,
  );

  return (
    <div className="lab-shell">
      <div
        className={`lab-sidebar-backdrop ${mobileNavOpen ? 'open' : ''}`}
        onClick={() => setMobileNavOpen(false)}
        aria-hidden="true"
      />

      <aside
        className={`lab-sidebar ${mobileNavOpen ? 'open' : ''}`}
        aria-label="Primary navigation"
      >
        <div className="lab-brand">
          <div className="lab-brand-mark" aria-hidden="true">
            <Activity size={19} />
          </div>
          <div style={{ minWidth: 0, flex: 1 }}>
            <div className="lab-brand-title">CS2 Intelligence Lab</div>
            <div className="lab-brand-sub">ML Research Workbench</div>
          </div>
          <button
            type="button"
            className="lab-menu-btn"
            aria-label="Close navigation menu"
            onClick={() => setMobileNavOpen(false)}
          >
            <X size={17} />
          </button>
        </div>

        <nav className="lab-nav">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => `lab-nav-item ${isActive ? 'active' : ''}`}
              onClick={() => setMobileNavOpen(false)}
            >
              <Icon size={17} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="lab-sidebar-footer">
          <div className="lab-status-card">
            <div className="lab-status-row">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 500 }}>
                <span className={`lab-status-dot ${healthState.connection}`} />
                <span>
                  {healthState.connection === 'online'
                    ? 'Backend Connected'
                    : healthState.connection === 'checking'
                      ? 'Checking API…'
                      : 'Backend Offline'}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-icon"
                style={{ width: 26, height: 26 }}
                onClick={healthState.refresh}
                title="Refresh backend connectivity"
                aria-label="Refresh backend connectivity"
              >
                <RefreshCw
                  size={13}
                  className={healthState.connection === 'checking' ? 'spin' : undefined}
                />
              </button>
            </div>

            <div className="lab-status-row" style={{ color: 'var(--text-muted)' }}>
              <span>Official Model</span>
              <span className="mono" style={{ color: 'var(--accent-bright)' }}>
                {officialLoaded ? 'RBF SVM' : 'Unavailable'}
              </span>
            </div>

            {healthState.connection === 'online' && healthState.latencyMs !== null && (
              <div className="lab-status-row" style={{ color: 'var(--text-muted)' }}>
                <span>API Latency</span>
                <span className="mono">{healthState.latencyMs} ms</span>
              </div>
            )}

            {officialLoaded && (
              <div className="lab-status-row" style={{ color: 'var(--text-muted)' }}>
                <span>Active Features</span>
                <span className="mono">
                  {officialLoaded.active_features} / {officialLoaded.input_features}
                </span>
              </div>
            )}
          </div>
        </div>
      </aside>

      <div className="lab-main">
        <header className="lab-topbar">
          <div className="lab-topbar-left">
            <button
              type="button"
              className="lab-menu-btn"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={18} />
            </button>
            <span style={{ fontWeight: 600, fontSize: '0.94rem', letterSpacing: '-0.015em' }}>
              {routeMeta.title}
            </span>
            <span className="badge mono" style={{ display: 'inline-flex' }}>
              {routeMeta.badge}
            </span>
          </div>

          <div className="lab-topbar-right">
            <span
              className={`badge ${
                healthState.connection === 'online'
                  ? 'badge-positive'
                  : healthState.connection === 'checking'
                    ? 'badge-warning'
                    : 'badge-negative'
              }`}
              title={healthState.error ?? 'FastAPI health check status'}
            >
              <Cpu size={13} />
              <span className="mono">
                {healthState.connection === 'online'
                  ? 'RBF SVM · Ready'
                  : healthState.connection === 'checking'
                    ? 'Connecting'
                    : 'API Offline'}
              </span>
            </span>

            {location.pathname !== '/analyze' && (
              <Link to="/analyze" className="btn btn-primary" style={{ padding: '7px 13px' }}>
                <ScanSearch size={15} />
                Analyze Window
              </Link>
            )}

            <button
              type="button"
              className="btn btn-icon"
              onClick={onToggleTheme}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        </header>

        <main className="lab-content">{children}</main>
      </div>
    </div>
  );
}
