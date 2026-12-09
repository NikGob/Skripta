import { useEffect, useRef, useSyncExternalStore } from 'react';
import { getBaseUrl, withAuthQuery } from '../api/client';
import type { DocMode, GpuStatus, IssueRecord, JobRecord, LiveProgressEvent } from '../api/types';

/* --------------------------------------------------------------------------
   Tiny external stores (kept outside React so 2-second GPU ticks and live
   preview frames re-render only the components that subscribe to them).
   -------------------------------------------------------------------------- */

type Listener = () => void;

function createStore<T>(initial: T) {
  let value = initial;
  const listeners = new Set<Listener>();
  return {
    get: () => value,
    set: (next: T) => {
      if (Object.is(next, value)) return;
      value = next;
      listeners.forEach((l) => l());
    },
    update: (fn: (prev: T) => T) => {
      const next = fn(value);
      if (Object.is(next, value)) return;
      value = next;
      listeners.forEach((l) => l());
    },
    subscribe: (l: Listener) => {
      listeners.add(l);
      return () => {
        listeners.delete(l);
      };
    },
  };
}

export type ConnectionState = 'connecting' | 'online' | 'offline';

export interface LiveState {
  activeJobId: string | null;
  title: string;
  mode: DocMode | null;
  progress: Omit<LiveProgressEvent, 'preview_jpg_b64'> | null;
  /** data: URI of the most recent JPEG frame (kept across empty frames). */
  frame: string;
  /** Monotonic counter, bumps on every new frame. */
  frameSeq: number;
  queued: string[];
}

const initialLive: LiveState = {
  activeJobId: null,
  title: '',
  mode: null,
  progress: null,
  frame: '',
  frameSeq: 0,
  queued: [],
};

export const gpuStore = createStore<GpuStatus | null>(null);
export const liveStore = createStore<LiveState>(initialLive);
export const connStore = createStore<ConnectionState>('connecting');

export function setGpu(gpu: GpuStatus | null | undefined) {
  if (gpu) gpuStore.set(gpu);
}

/* --------------------------------------------------------------------------
   Discrete events bus (job lifecycle, issues, reconnects)
   -------------------------------------------------------------------------- */

export type StudioEvent =
  | { type: 'connected' }
  | { type: 'job_queued'; job: JobRecord }
  | { type: 'job_started'; job_id: string; title: string; mode: DocMode }
  | { type: 'job_done'; job_id: string; job: JobRecord }
  | { type: 'job_failed'; job_id: string; error: string }
  | { type: 'job_cancelled'; job_id: string }
  | { type: 'issue_created'; issue: IssueRecord };

const eventListeners = new Set<(ev: StudioEvent) => void>();

function emit(ev: StudioEvent) {
  eventListeners.forEach((l) => {
    try {
      l(ev);
    } catch (err) {
      console.error(err);
    }
  });
}

export function subscribeStudioEvents(cb: (ev: StudioEvent) => void): () => void {
  eventListeners.add(cb);
  return () => {
    eventListeners.delete(cb);
  };
}

/* --------------------------------------------------------------------------
   EventSource with manual reconnect
   -------------------------------------------------------------------------- */

const RECONNECT_MS = 2500;
let es: EventSource | null = null;
let reconnectTimer: number | undefined;
let started = false;

function parse<T>(e: Event): T | null {
  try {
    return JSON.parse((e as MessageEvent<string>).data) as T;
  } catch {
    return null;
  }
}

function applyProgress(p: LiveProgressEvent) {
  liveStore.update((s) => {
    const { preview_jpg_b64, ...rest } = p;
    const hasFrame = typeof preview_jpg_b64 === 'string' && preview_jpg_b64.length > 0;
    const sameJob = s.activeJobId === p.job_id;
    return {
      ...s,
      activeJobId: p.job_id,
      queued: s.queued.filter((id) => id !== p.job_id),
      progress: rest,
      frame: hasFrame ? `data:image/jpeg;base64,${preview_jpg_b64}` : sameJob ? s.frame : '',
      frameSeq: hasFrame ? s.frameSeq + 1 : s.frameSeq,
    };
  });
}

function finishJob(jobId: string) {
  liveStore.update((s) => {
    const queued = s.queued.filter((id) => id !== jobId);
    if (s.activeJobId !== jobId) return { ...s, queued };
    return { ...initialLive, queued, frameSeq: s.frameSeq };
  });
}

function connect() {
  window.clearTimeout(reconnectTimer);
  if (es) {
    es.close();
    es = null;
  }
  let source: EventSource;
  try {
    source = new EventSource(withAuthQuery(`${getBaseUrl()}/api/events`));
  } catch {
    connStore.set('offline');
    reconnectTimer = window.setTimeout(connect, RECONNECT_MS);
    return;
  }
  es = source;

  source.onopen = () => {
    connStore.set('online');
  };

  source.onerror = () => {
    // The browser may give up (readyState CLOSED) on HTTP errors; always reconnect ourselves.
    source.close();
    if (es === source) es = null;
    connStore.set(connStore.get() === 'online' ? 'offline' : connStore.get() === 'connecting' ? 'connecting' : 'offline');
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(() => {
      if (connStore.get() === 'connecting') connStore.set('offline');
      connect();
    }, RECONNECT_MS);
  };

  source.addEventListener('init', (e) => {
    const d = parse<{
      gpu: GpuStatus;
      active_job_id: string | null;
      latest_live?: { event?: string; data?: unknown; ts?: number } | null;
    }>(e);
    if (!d) return;
    connStore.set('online');
    setGpu(d.gpu);
    const activeId = d.active_job_id ?? null;
    liveStore.update((s) => {
      if (!activeId) return { ...initialLive, queued: s.queued, frameSeq: s.frameSeq };
      if (s.activeJobId === activeId) return s;
      return { ...initialLive, queued: s.queued.filter((id) => id !== activeId), activeJobId: activeId, frameSeq: s.frameSeq };
    });
    const ll = d.latest_live;
    const data = ll?.data as Partial<LiveProgressEvent> | undefined;
    if (activeId && ll?.event === 'job_progress' && data && data.job_id === activeId) {
      applyProgress(data as LiveProgressEvent);
    }
    emit({ type: 'connected' });
  });

  source.addEventListener('gpu_stats', (e) => {
    const d = parse<GpuStatus>(e);
    if (d) setGpu(d);
  });

  source.addEventListener('job_queued', (e) => {
    const d = parse<{ job: JobRecord }>(e);
    if (!d?.job) return;
    liveStore.update((s) =>
      s.queued.includes(d.job.id) || s.activeJobId === d.job.id ? s : { ...s, queued: [...s.queued, d.job.id] },
    );
    emit({ type: 'job_queued', job: d.job });
  });

  source.addEventListener('job_started', (e) => {
    const d = parse<{ job_id: string; title: string; mode: DocMode }>(e);
    if (!d) return;
    liveStore.update((s) => ({
      ...initialLive,
      frameSeq: s.frameSeq,
      activeJobId: d.job_id,
      title: d.title ?? '',
      mode: d.mode ?? null,
      queued: s.queued.filter((id) => id !== d.job_id),
    }));
    emit({ type: 'job_started', job_id: d.job_id, title: d.title, mode: d.mode });
  });

  source.addEventListener('job_progress', (e) => {
    const d = parse<LiveProgressEvent>(e);
    if (d?.job_id) applyProgress(d);
  });

  source.addEventListener('job_done', (e) => {
    const d = parse<{ job_id: string; job: JobRecord }>(e);
    if (!d) return;
    finishJob(d.job_id);
    emit({ type: 'job_done', job_id: d.job_id, job: d.job });
  });

  source.addEventListener('job_failed', (e) => {
    const d = parse<{ job_id: string; error: string }>(e);
    if (!d) return;
    finishJob(d.job_id);
    emit({ type: 'job_failed', job_id: d.job_id, error: d.error });
  });

  source.addEventListener('job_cancelled', (e) => {
    const d = parse<{ job_id: string }>(e);
    if (!d) return;
    finishJob(d.job_id);
    emit({ type: 'job_cancelled', job_id: d.job_id });
  });

  source.addEventListener('issue_created', (e) => {
    const d = parse<{ issue: IssueRecord }>(e);
    if (d?.issue) emit({ type: 'issue_created', issue: d.issue });
  });
}

/** Idempotent: safe to call from StrictMode double effects. */
export function startStudioEvents() {
  if (started) return;
  started = true;
  connect();
}

/* --------------------------------------------------------------------------
   Hooks
   -------------------------------------------------------------------------- */

export function useGpu(): GpuStatus | null {
  return useSyncExternalStore(gpuStore.subscribe, gpuStore.get);
}

export function useLive(): LiveState {
  return useSyncExternalStore(liveStore.subscribe, liveStore.get);
}

/** Re-renders only when the active job id changes (not on every frame). */
export function useActiveJobId(): string | null {
  return useSyncExternalStore(liveStore.subscribe, () => liveStore.get().activeJobId);
}

export function useQueuedCount(): number {
  return useSyncExternalStore(liveStore.subscribe, () => liveStore.get().queued.length);
}

export function useConnection(): ConnectionState {
  return useSyncExternalStore(connStore.subscribe, connStore.get);
}

/** Subscribe to discrete studio events with an always-fresh callback. */
export function useStudioEvent(cb: (ev: StudioEvent) => void) {
  const ref = useRef(cb);
  ref.current = cb;
  useEffect(() => subscribeStudioEvents((ev) => ref.current(ev)), []);
}
