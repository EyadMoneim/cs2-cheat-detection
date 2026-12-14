import { useCallback, useEffect, useState } from 'react';
import { apiClient, ApiClientError } from '../api/client';
import type { HealthResponse } from '../schemas/api';

export type ConnectionState = 'checking' | 'online' | 'offline';

export interface BackendHealthState {
  connection: ConnectionState;
  health: HealthResponse | null;
  error: string | null;
  latencyMs: number | null;
  lastCheckedAt: string | null;
  refresh: () => void;
}

export function useBackendHealth(): BackendHealthState {
  const [connection, setConnection] = useState<ConnectionState>('checking');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);

  const checkHealth = useCallback(async (signal?: AbortSignal) => {
    setConnection((prev) => (prev === 'online' ? 'online' : 'checking'));
    const start = performance.now();
    try {
      const data = await apiClient.getHealth(signal);
      if (signal?.aborted) return;
      setHealth(data);
      setError(null);
      setLatencyMs(Math.round(performance.now() - start));
      setConnection(data.status === 'ok' ? 'online' : 'offline');
      setLastCheckedAt(new Date().toISOString());
    } catch (err) {
      if (signal?.aborted) return;
      const msg =
        err instanceof ApiClientError
          ? err.message
          : 'Could not reach the FastAPI backend.';
      setError(msg);
      setHealth(null);
      setLatencyMs(null);
      setConnection('offline');
      setLastCheckedAt(new Date().toISOString());
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkHealth(controller.signal);
    const interval = window.setInterval(() => {
      void checkHealth();
    }, 30_000);
    return () => {
      controller.abort();
      window.clearInterval(interval);
    };
  }, [checkHealth]);

  const refresh = useCallback(() => {
    setConnection('checking');
    void checkHealth();
  }, [checkHealth]);

  return { connection, health, error, latencyMs, lastCheckedAt, refresh };
}
