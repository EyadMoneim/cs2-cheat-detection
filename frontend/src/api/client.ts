import type {
  ApiErrorBody,
  DashboardOverviewResponse,
  EvaluationModelsResponse,
  HealthResponse,
  ModelEvaluationDetailResponse,
  ModelsListResponse,
  PredictResponse,
  ValidateWindowResponse,
} from '../schemas/api';

const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() ?? '';
export const API_BASE_URL = (rawBaseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '');

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;
  readonly isNetworkError: boolean;

  constructor(
    message: string,
    options: {
      status?: number;
      code?: string;
      details?: Record<string, unknown>;
      isNetworkError?: boolean;
    } = {},
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = options.status ?? 0;
    this.code = options.code ?? 'API_ERROR';
    this.details = options.details ?? {};
    this.isNetworkError = options.isNetworkError ?? false;
  }
}

export function resolveApiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE_URL}${normalized}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(resolveApiUrl(path), {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch {
    throw new ApiClientError(
      'Unable to reach the local FastAPI backend. Ensure uvicorn and your Cloudflare Tunnel (if remote) are running.',
      { code: 'BACKEND_UNREACHABLE', isNetworkError: true },
    );
  }

  let body: unknown = null;
  const contentType = response.headers.get('content-type') ?? '';
  if (contentType.includes('application/json')) {
    try {
      body = await response.json();
    } catch {
      body = null;
    }
  }

  if (!response.ok) {
    const structured =
      body && typeof body === 'object' && 'error' in body
        ? ((body as { error: ApiErrorBody }).error ?? null)
        : null;
    if (structured) {
      throw new ApiClientError(structured.message, {
        status: response.status,
        code: structured.code,
        details: structured.details ?? {},
      });
    }
    throw new ApiClientError(
      `Backend returned HTTP ${response.status} (${response.statusText || 'Request failed'}).`,
      { status: response.status, code: `HTTP_${response.status}` },
    );
  }

  return body as T;
}

export const apiClient = {
  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health', { signal });
  },

  getModels(signal?: AbortSignal): Promise<ModelsListResponse> {
    return requestJson<ModelsListResponse>('/api/models', { signal });
  },

  getDashboardOverview(signal?: AbortSignal): Promise<DashboardOverviewResponse> {
    return requestJson<DashboardOverviewResponse>('/api/dashboard/overview', { signal });
  },

  getEvaluationModels(signal?: AbortSignal): Promise<EvaluationModelsResponse> {
    return requestJson<EvaluationModelsResponse>('/api/evaluation/models', { signal });
  },

  getModelEvaluation(modelId: string, signal?: AbortSignal): Promise<ModelEvaluationDetailResponse> {
    return requestJson<ModelEvaluationDetailResponse>(
      `/api/evaluation/${encodeURIComponent(modelId)}`,
      { signal },
    );
  },

  validateWindow(file: File): Promise<ValidateWindowResponse> {
    const form = new FormData();
    form.append('file', file);
    return requestJson<ValidateWindowResponse>('/api/validate-window', {
      method: 'POST',
      body: form,
    });
  },

  predictWindow(file: File, modelId: string): Promise<PredictResponse> {
    const form = new FormData();
    form.append('file', file);
    form.append('model_id', modelId);
    return requestJson<PredictResponse>('/api/predict', {
      method: 'POST',
      body: form,
    });
  },
};
