import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { MotionConfig } from 'motion/react';
import { AppShell } from '../components/AppShell';
import { AnalyzeWindowPage } from '../features/analyze-window/AnalyzeWindowPage';
import { DashboardPage } from '../features/dashboard/DashboardPage';
import { EvaluationPage } from '../features/evaluation/EvaluationPage';
import { HistoryPage } from '../features/history/HistoryPage';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useTheme } from '../hooks/useTheme';

export function App() {
  const { theme, toggleTheme } = useTheme();
  const healthState = useBackendHealth();

  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <AppShell healthState={healthState} theme={theme} onToggleTheme={toggleTheme}>
          <Routes>
            <Route path="/" element={<DashboardPage theme={theme} />} />
            <Route path="/analyze" element={<AnalyzeWindowPage theme={theme} />} />
            <Route path="/evaluation" element={<EvaluationPage theme={theme} />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppShell>
      </BrowserRouter>
    </MotionConfig>
  );
}
