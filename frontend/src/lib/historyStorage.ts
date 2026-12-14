import type { AnalysisHistoryEntry, PredictResponse } from '../schemas/api';

const STORAGE_KEY = 'cs2_intelligence_lab_history_v1';
const MAX_ENTRIES = 100;

export interface StorageReadResult {
  entries: AnalysisHistoryEntry[];
  storageError: string | null;
}

export function readHistory(): StorageReadResult {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { entries: [], storageError: null };
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return { entries: [], storageError: null };
    }
    return { entries: parsed as AnalysisHistoryEntry[], storageError: null };
  } catch {
    return {
      entries: [],
      storageError:
        'Browser localStorage is unavailable or blocked. History will not persist across reloads.',
    };
  }
}

export function appendHistoryFromPrediction(result: PredictResponse): {
  entries: AnalysisHistoryEntry[];
  storageError: string | null;
} {
  const entry: AnalysisHistoryEntry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    timestamp: new Date().toISOString(),
    filename: result.filename,
    file_size_bytes: result.file_size_bytes,
    prediction: result.prediction,
    predicted_label: result.predicted_label,
    score_value: result.score.value,
    score_type: result.score.score_type,
    score_unit_label: result.score.unit_label,
    model_id: result.model_provenance.model_id,
    model_display_name: result.model_provenance.display_name,
    model_role: result.model_provenance.role,
    artifact_sha256_prefix: result.model_provenance.artifact_sha256_prefix,
    detected_map: result.window_summary.detected_map,
    inference_time_ms: result.inference_time_ms,
  };

  const current = readHistory();
  const next = [entry, ...current.entries].slice(0, MAX_ENTRIES);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    return { entries: next, storageError: null };
  } catch {
    return {
      entries: next,
      storageError:
        'Could not save analysis summary to localStorage (storage quota exceeded or disabled).',
    };
  }
}

export function removeHistoryEntry(id: string): StorageReadResult {
  const current = readHistory();
  const next = current.entries.filter((item) => item.id !== id);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    return { entries: next, storageError: null };
  } catch {
    return {
      entries: next,
      storageError: 'Unable to update browser localStorage.',
    };
  }
}

export function clearHistory(): { storageError: string | null } {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
    return { storageError: null };
  } catch {
    return { storageError: 'Unable to clear browser localStorage.' };
  }
}
