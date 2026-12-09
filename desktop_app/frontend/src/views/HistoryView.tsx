import { useCallback, useEffect, useRef, useState } from 'react';
import { Bot, Clock, FileStack, History as HistoryIcon, LoaderCircle, MessageSquareWarning, MonitorSmartphone, Search, Trash2, Upload } from 'lucide-react';
import { api } from '../api/client';
import type { JobRecord } from '../api/types';
import { SheetViewer } from '../components/SheetViewer';
import { Empty, Segmented, useConfirm, useSnackbar } from '../components/ui';
import { useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import { docLangLabel, engineLabel, errorText, fmtDate, fmtDuration, jobTitle, modeLabel, paperLabel, penLabel, statusLabel } from '../lib/labels';

type Filter = 'all' | 'done' | 'mcp' | 'issues';
const PAGE_SIZE = 60;
const RELOAD_CHUNK = 500;

function filterQuery(filter: Filter) {
  return {
    status: filter === 'done' ? 'done' : '',
    source: filter === 'mcp' ? 'mcp' : '',
    has_issues: filter === 'issues',
  };
}

export function HistoryView({
  focusJobId,
  onFocusConsumed,
  onLoadToComposer,
}: {
  focusJobId: string | null;
  onFocusConsumed: () => void;
  onLoadToComposer: (job: JobRecord) => void;
}) {
  const { t, tn } = useI18n();
  const snack = useSnackbar();
  const [q, setQ] = useState('');
  const [debouncedQ, setDebouncedQ] = useState('');
  const [filter, setFilter] = useState<Filter>('all');
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(focusJobId);
  const [selected, setSelected] = useState<JobRecord | null>(null);
  const { armed, arm, reset } = useConfirm();
  const listReqRef = useRef(0);
  const loadMoreReqRef = useRef(0);
  const loadedLimitRef = useRef(PAGE_SIZE);
  const detailReqRef = useRef(0);
  const detailAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const t = window.setTimeout(() => setDebouncedQ(q.trim()), 280);
    return () => window.clearTimeout(t);
  }, [q]);

  const reload = useCallback(
    async (resetLimit = false) => {
      const reqId = ++listReqRef.current;
      loadMoreReqRef.current += 1;
      setLoadingMore(false);
      const target = resetLimit ? PAGE_SIZE : Math.max(PAGE_SIZE, loadedLimitRef.current);
      if (resetLimit) loadedLimitRef.current = PAGE_SIZE;
      const fq = filterQuery(filter);
      try {
        const collected: JobRecord[] = [];
        const seen = new Set<string>();
        let offset = 0;
        let more = false;
        while (collected.length < target) {
          const remaining = target - collected.length;
          const chunk = Math.min(RELOAD_CHUNK, remaining);
          const xs = await api.listJobs(debouncedQ, fq.status, chunk + 1, {
            offset,
            source: fq.source,
            has_issues: fq.has_issues,
          });
          if (reqId !== listReqRef.current) return;
          more = xs.length > chunk;
          const batch = xs.slice(0, chunk);
          for (const item of batch) {
            if (!seen.has(item.id)) {
              seen.add(item.id);
              collected.push(item);
            }
          }
          if (!more || batch.length === 0) break;
          offset += batch.length;
        }
        if (reqId !== listReqRef.current) return;
        setHasMore(more);
        setJobs(collected);
        setLoading(false);
      } catch {
        if (reqId === listReqRef.current) setLoading(false);
      }
    },
    [debouncedQ, filter],
  );

  useEffect(() => {
    setLoading(true);
    void reload(true);
  }, [reload]);

  const loadMore = useCallback(async () => {
    if (loadingMore || !hasMore) return;
    setLoadingMore(true);
    const reqId = listReqRef.current;
    const loadId = ++loadMoreReqRef.current;
    const fq = filterQuery(filter);
    try {
      const xs = await api.listJobs(debouncedQ, fq.status, PAGE_SIZE + 1, {
        offset: jobs.length,
        source: fq.source,
        has_issues: fq.has_issues,
      });
      if (reqId !== listReqRef.current || loadId !== loadMoreReqRef.current) return;
      const page = xs.slice(0, PAGE_SIZE);
      setHasMore(xs.length > PAGE_SIZE);
      setJobs((prev) => {
        const seen = new Set(prev.map((j) => j.id));
        const merged = [...prev, ...page.filter((j) => !seen.has(j.id))];
        loadedLimitRef.current = Math.max(PAGE_SIZE, merged.length);
        return merged;
      });
    } finally {
      if (loadId === loadMoreReqRef.current) setLoadingMore(false);
    }
  }, [loadingMore, hasMore, filter, debouncedQ, jobs.length]);

  useEffect(() => {
    if (focusJobId) {
      setSelectedId(focusJobId);
      onFocusConsumed();
    }
  }, [focusJobId, onFocusConsumed]);

  useEffect(() => {
    if (!selectedId && jobs[0]) setSelectedId(jobs[0].id);
  }, [jobs, selectedId]);

  const loadSelected = useCallback((id: string | null) => {
    detailAbortRef.current?.abort();
    if (!id) {
      detailAbortRef.current = null;
      setSelected(null);
      return;
    }
    const controller = new AbortController();
    detailAbortRef.current = controller;
    const reqId = ++detailReqRef.current;
    api
      .getJob(id, controller.signal)
      .then((job) => {
        if (reqId === detailReqRef.current && !controller.signal.aborted) {
          setSelected(job);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (reqId === detailReqRef.current) setSelected(null);
      });
  }, []);

  useEffect(() => {
    loadSelected(selectedId);
    return () => {
      detailAbortRef.current?.abort();
    };
  }, [selectedId, loadSelected]);

  useStudioEvent((ev) => {
    if (ev.type === 'connected' || ev.type === 'job_queued' || ev.type === 'job_done' || ev.type === 'job_failed' || ev.type === 'job_cancelled' || ev.type === 'job_started') {
      reload();
      if ('job_id' in ev && ev.job_id === selectedId) loadSelected(selectedId);
    }
    if (ev.type === 'issue_created') {
      if (filter === 'issues') {
        reload();
      } else {
        setJobs((xs) => xs.map((j) => (j.id === ev.issue.job_id ? { ...j, issue_count: (j.issue_count ?? 0) + 1 } : j)));
      }
    }
  });

  const remove = async (job: JobRecord) => {
    if (armed !== job.id) {
      arm(job.id);
      return;
    }
    reset();
    try {
      await api.deleteJob(job.id);
      setJobs((xs) => xs.filter((j) => j.id !== job.id));
      if (selectedId === job.id) {
        setSelectedId(null);
        setSelected(null);
      }
      snack.show(t('history.deleted'));
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };

  const busy = (j: JobRecord) => j.status === 'running' || j.status === 'queued';

  return (
    <div className="history">
      <aside className="history-list">
        <div className="history-filters">
          <div className="row">
            <h1 className="t-headline">{t('history.title')}</h1>
            <span className="badge">{hasMore ? `${jobs.length}+` : jobs.length}</span>
          </div>
          <div className="input-wrap">
            <Search size={18} />
            <input className="input" placeholder={t('history.search')} value={q} onChange={(e) => setQ(e.target.value)} />
          </div>
          <Segmented<Filter>
            size="sm"
            block
            value={filter}
            onChange={setFilter}
            options={[
              { value: 'all', label: t('history.all') },
              { value: 'done', label: t('history.done') },
              { value: 'mcp', label: t('history.mcp'), title: t('history.mcpTip') },
              { value: 'issues', label: t('history.issues'), title: t('history.issuesTip') },
            ]}
          />
        </div>
        <div className="history-items">
          {loading ? (
            <div className="empty">
              <div className="m3-loader sm" />
            </div>
          ) : jobs.length === 0 ? (
            <Empty icon={<HistoryIcon size={28} />} title={t('history.emptyTitle')}>
              {debouncedQ ? t('history.emptyQuery') : t('history.emptyText')}
            </Empty>
          ) : (
            <>
              {jobs.map((j) => (
              <div
                key={j.id}
                className={`job-card ${j.id === selectedId ? 'active' : ''}`}
                onClick={() => setSelectedId(j.id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === 'Enter' && setSelectedId(j.id)}
              >
                <div className="row" style={{ paddingRight: 30 }}>
                  <span className="jc-title ellipsis">{jobTitle(j)}</span>
                </div>
                <div className="row wrap" style={{ gap: 4 }}>
                  <span className={`badge ${j.source === 'mcp' ? 'tertiary' : 'secondary'}`}>
                    {j.source === 'mcp' ? <Bot size={12} /> : <MonitorSmartphone size={12} />}
                    {j.source === 'mcp' ? 'MCP' : 'UI'}
                  </span>
                  <span className={`badge ${j.mode === 'stem' ? 'tertiary' : 'primary'}`}>{modeLabel(j.mode)}</span>
                  {j.status !== 'done' && (
                    <span className={`badge ${j.status === 'failed' ? 'error' : j.status === 'cancelled' ? '' : 'warning'}`}>
                      {busy(j) && <LoaderCircle size={11} className="spin" />}
                      {statusLabel(j.status)}
                    </span>
                  )}
                  {(j.issue_count ?? 0) > 0 && (
                    <span className="badge error">
                      <MessageSquareWarning size={12} />
                      {j.issue_count}
                    </span>
                  )}
                </div>
                <div className="jc-meta">
                  <span className="row" style={{ gap: 4 }}>
                    <FileStack size={12} />
                    {j.page_count} {tn('unit.sheet', j.page_count)}
                  </span>
                  <span className="row" style={{ gap: 4 }}>
                    <Clock size={12} />
                    {fmtDuration(j.duration_sec)}
                  </span>
                  <span>{fmtDate(j.created_at)}</span>
                </div>
                {!busy(j) && (
                  <button
                    className={`icon-btn sm danger jc-del ${armed === j.id ? 'confirm selected' : ''}`}
                    style={armed === j.id ? { background: 'var(--md-error)', color: 'var(--md-on-error)' } : undefined}
                    title={armed === j.id ? t('common.clickAgainToDelete') : t('history.deleteTip')}
                    onClick={(e) => {
                      e.stopPropagation();
                      void remove(j);
                    }}
                  >
                    <Trash2 size={15} />
                  </button>
                )}
              </div>
              ))}
              {hasMore && (
                <button
                  className="btn sm tonal"
                  style={{ width: '100%', justifyContent: 'center', marginTop: 6 }}
                  onClick={() => void loadMore()}
                  disabled={loadingMore}
                >
                  {loadingMore && <LoaderCircle size={15} className="spin" />}
                  {t('history.loadMore')}
                </button>
              )}
            </>
          )}
        </div>
      </aside>

      <section className="history-detail">
        {selected ? (
          <>
            <div className="detail-head">
              <div className="row" style={{ alignItems: 'flex-start' }}>
                <div className="col" style={{ gap: 2, flex: 1 }}>
                  <span className="t-overline">
                    {selected.source === 'mcp' ? t('history.byMcp') : t('history.byUi')} · {fmtDate(selected.created_at)}
                  </span>
                  <h2 className="t-headline ellipsis">{jobTitle(selected)}</h2>
                </div>
                <button className="btn tonal" onClick={() => onLoadToComposer(selected)} title={t('history.loadTip')}>
                  <Upload size={17} />
                  {t('history.loadToComposer')}
                </button>
              </div>
              <div className="meta-grid">
                <span>
                  {t('history.mode')}: <b>{modeLabel(selected.mode)}</b>
                </span>
                <span>
                  {t('history.engine')}: <b>{engineLabel(selected.engine)}</b>
                </span>
                <span>
                  {t('history.paper')}: <b>{paperLabel(selected.paper)}</b>
                  {selected.use_scanned_paper ? t('paper.scannedShort') : ''}
                </span>
                <span>
                  {t('history.pen')}: <b>{penLabel(selected.pen)}</b>
                </span>
                <span>
                  {t('history.language')}: <b>{docLangLabel(selected.language)}</b>
                </span>
                {selected.show_header && selected.author && (
                  <span>
                    {t('history.author')}: <b>{selected.author}</b>
                  </span>
                )}
                {selected.show_header && selected.topic && (
                  <span>
                    {t('history.topic')}: <b>{selected.topic}</b>
                  </span>
                )}
                <span>
                  {t('history.seed')}: <b className="mono">{selected.seed}</b>
                </span>
                <span>
                  {t('history.duration')}: <b>{fmtDuration(selected.duration_sec)}</b>
                </span>
                {(selected.model_text || selected.model_stem) && (
                  <span className="ellipsis" style={{ maxWidth: '100%' }}>
                    {t('history.model')}: <b className="mono">{[selected.model_text, selected.model_stem].filter(Boolean).join(' + ')}</b>
                  </span>
                )}
              </div>
            </div>
            <div className="detail-viewer">
              <div className="stage stage-dots">
                <SheetViewer job={selected} />
              </div>
            </div>
          </>
        ) : (
          <Empty icon={<FileStack size={30} />} title={t('history.selectTitle')}>
            {t('history.selectText')}
          </Empty>
        )}
      </section>
    </div>
  );
}
