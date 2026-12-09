import type {
  CreateJobPayload,
  DocMode,
  GpuStatus,
  IssueRecord,
  JobRecord,
  McpConfigResponse,
  ModelsResponse,
  PapersResponse,
  StudioSettings,
  SystemPaths,
} from './types';

declare global {
  interface Window {
    go?: {
      main?: {
        App?: {
          GetBackendURL?(): Promise<string>;
          GetBackendToken?(): Promise<string>;
          PickModelFile?(): Promise<string>;
          PickFolder?(): Promise<string>;
          OpenFile?(path: string): Promise<void>;
          RevealInFolder?(path: string): Promise<void>;
        };
      };
    };
  }
}

const TOKEN_SESSION_KEY = 'hs.token';
let baseUrl = 'http://127.0.0.1:8795';
let authToken = '';

/** Resolve the backend URL and optional auth token from the desktop shell (or browser query string). */
export async function initBackendUrl(): Promise<string> {
  try {
    const fn = window.go?.main?.App?.GetBackendURL;
    if (fn) {
      const u = await fn();
      if (u) baseUrl = u.replace(/\/+$/, '');
    }
    const tokFn = window.go?.main?.App?.GetBackendToken;
    if (tokFn) {
      const tok = await tokFn();
      if (tok) authToken = tok.trim();
    }
  } catch {
    // browser dev mode: keep the default
  }
  if (!authToken) {
    try {
      const params = new URLSearchParams(window.location.search);
      const qTok = (params.get('token') ?? '').trim();
      if (qTok) {
        authToken = qTok;
        sessionStorage.setItem(TOKEN_SESSION_KEY, qTok);
        params.delete('token');
        const qs = params.toString();
        const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ''}${window.location.hash}`;
        window.history.replaceState(null, '', nextUrl);
      } else {
        authToken = (sessionStorage.getItem(TOKEN_SESSION_KEY) ?? '').trim();
      }
    } catch {
      // sessionStorage may be unavailable
    }
  }
  return baseUrl;
}

export function getBaseUrl(): string {
  return baseUrl;
}

export function getAuthToken(): string {
  return authToken;
}

/** Append the optional studio token to URLs consumed by EventSource, <img>, or window.open. */
export function withAuthQuery(url: string): string {
  if (!url || !authToken) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}token=${encodeURIComponent(authToken)}`;
}

/** Absolute URL for a backend-relative path such as `/api/jobs/<id>/pages/1`. */
export function assetUrl(relPath: string): string {
  if (!relPath) return '';
  if (/^https?:\/\//.test(relPath)) return withAuthQuery(relPath);
  return withAuthQuery(`${baseUrl}${relPath.startsWith('/') ? '' : '/'}${relPath}`);
}

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const authHeaders: Record<string, string> = authToken ? { 'X-Skripta-Token': authToken } : {};
  try {
    res = await fetch(`${baseUrl}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...authHeaders, ...(init?.headers ?? {}) },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError('network', 0);
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const j = await res.json();
      if (j?.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
    } catch {
      // keep status text
    }
    throw new ApiError(msg, res.status);
  }
  return (await res.json()) as T;
}

const post = (body: unknown = {}): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });

export const api = {
  health: () => req<{ ok: boolean; port: number; version: string; active_job_id: string | null }>('/api/health'),

  getGpu: () => req<GpuStatus>('/api/gpu'),
  unloadGpu: () => req<{ unloaded: boolean; freed_models?: string[]; reason?: string; gpu?: GpuStatus }>('/api/gpu/unload', post()),
  preloadGpu: (kind: DocMode) => req<{ ok: boolean; gpu: GpuStatus }>(`/api/gpu/preload?kind=${kind}`, post()),

  listModels: () => req<ModelsResponse>('/api/models'),
  selectModel: (kind: DocMode, model_id: string) => req<ModelsResponse>('/api/models/select', post({ kind, model_id })),
  importModel: (path: string, kind: DocMode) =>
    req<{ ok: boolean; imported_path: string; name: string; models: ModelsResponse }>('/api/models/import', post({ path, kind })),

  getSettings: () => req<StudioSettings>('/api/settings'),
  updateSettings: (patch: Partial<StudioSettings>) => req<StudioSettings>('/api/settings', { method: 'PUT', body: JSON.stringify(patch) }),

  listPapers: () => req<PapersResponse>('/api/papers'),
  paperPreviewUrl: (paperId: string, width = 360) =>
    withAuthQuery(`${baseUrl}/api/papers/${encodeURIComponent(paperId)}/preview?width=${width}`),

  createJob: (payload: CreateJobPayload) => req<JobRecord>('/api/jobs', post(payload)),
  listJobs: (
    q = '',
    status = '',
    limit = 60,
    opts?: { offset?: number; source?: string; has_issues?: boolean },
  ) => {
    const sp = new URLSearchParams({ limit: String(limit) });
    if (q) sp.set('q', q);
    if (status) sp.set('status', status);
    if (opts?.offset) sp.set('offset', String(opts.offset));
    if (opts?.source) sp.set('source', opts.source);
    if (opts?.has_issues) sp.set('has_issues', 'true');
    return req<JobRecord[]>(`/api/jobs?${sp.toString()}`);
  },
  getJob: (id: string, signal?: AbortSignal) =>
    req<JobRecord>(`/api/jobs/${encodeURIComponent(id)}`, signal ? { signal } : undefined),
  deleteJob: (id: string) => req<{ ok: boolean }>(`/api/jobs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  cancelJob: (id: string) => req<{ ok: boolean }>(`/api/jobs/${encodeURIComponent(id)}/cancel`, post()),
  copyToDownloads: (id: string) => req<{ ok: boolean; path: string }>(`/api/jobs/${encodeURIComponent(id)}/copy-downloads`, post()),

  createIssue: (body: {
    job_id: string;
    page_num: number;
    strokes: number[][][];
    bbox: [number, number, number, number];
    note: string;
    category: string;
  }) => req<IssueRecord>('/api/issues', post(body)),
  listIssues: (status = '', jobId = '') => {
    const sp = new URLSearchParams();
    if (status) sp.set('status', status);
    if (jobId) sp.set('job_id', jobId);
    const qs = sp.toString();
    return req<IssueRecord[]>(`/api/issues${qs ? `?${qs}` : ''}`);
  },
  updateIssue: (id: number, patch: { note?: string; category?: string; status?: string; resolution_note?: string }) =>
    req<IssueRecord>(`/api/issues/${id}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteIssue: (id: number) => req<{ ok: boolean }>(`/api/issues/${id}`, { method: 'DELETE' }),

  getMcpConfig: () => req<McpConfigResponse>('/api/mcp/config'),
  getSystemPaths: () => req<SystemPaths>('/api/system/paths'),

  revealPath: async (path: string) => {
    const fn = window.go?.main?.App?.RevealInFolder;
    if (fn) {
      await fn(path);
      return;
    }
    await req<{ ok: boolean }>('/api/system/reveal', post({ path }));
  },
  openFile: async (path: string, fallbackUrl?: string) => {
    const fn = window.go?.main?.App?.OpenFile;
    if (fn && path) {
      await fn(path);
      return;
    }
    if (fallbackUrl) window.open(assetUrl(fallbackUrl), '_blank');
  },
  pickModelFile: async (): Promise<string> => {
    const fn = window.go?.main?.App?.PickModelFile;
    return fn ? await fn() : '';
  },
  pickFolder: async (): Promise<string> => {
    const fn = window.go?.main?.App?.PickFolder;
    return fn ? await fn() : '';
  },
};
