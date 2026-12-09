import { useCallback, useEffect, useState } from 'react';
import { Check, CircleCheck, EyeOff, ExternalLink, ImageOff, LoaderCircle, MessageSquareWarning, Trash2, Undo2, X } from 'lucide-react';
import { api, assetUrl } from '../api/client';
import type { IssueRecord } from '../api/types';
import { Empty, Segmented, useConfirm, useSnackbar } from '../components/ui';
import { useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import type { MessageKey } from '../i18n';
import { categoryLabel, errorText, fmtDate } from '../lib/labels';

type Filter = 'open' | 'fixed' | 'ignored' | 'all';

export function IssuesView({ onOpenJob, onCountsChanged }: { onOpenJob: (jobId: string) => void; onCountsChanged: () => void }) {
  const { t } = useI18n();
  const snack = useSnackbar();
  const [filter, setFilter] = useState<Filter>('open');
  const [issues, setIssues] = useState<IssueRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [resolving, setResolving] = useState<number | null>(null);
  const [resolution, setResolution] = useState('');
  const [busyId, setBusyId] = useState<number | null>(null);
  const { armed, arm, reset } = useConfirm();

  const reload = useCallback(() => {
    api
      .listIssues(filter === 'all' ? '' : filter)
      .then((xs) => {
        setIssues(xs);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, [filter]);

  useEffect(() => {
    setLoading(true);
    reload();
  }, [reload]);

  useStudioEvent((ev) => {
    if (ev.type === 'issue_created' && (filter === 'open' || filter === 'all')) {
      setIssues((xs) => (xs.some((x) => x.id === ev.issue.id) ? xs : [ev.issue, ...xs]));
    }
    if (ev.type === 'connected') reload();
  });

  const update = async (iss: IssueRecord, patch: { status: string; resolution_note?: string }, msg: MessageKey) => {
    setBusyId(iss.id);
    try {
      const next = await api.updateIssue(iss.id, patch);
      setIssues((xs) =>
        filter === 'all' || filter === next.status ? xs.map((x) => (x.id === iss.id ? next : x)) : xs.filter((x) => x.id !== iss.id),
      );
      setResolving(null);
      setResolution('');
      snack.show(t(msg), 'success');
      onCountsChanged();
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setBusyId(null);
    }
  };

  const remove = async (iss: IssueRecord) => {
    if (armed !== iss.id) {
      arm(iss.id);
      return;
    }
    reset();
    try {
      await api.deleteIssue(iss.id);
      setIssues((xs) => xs.filter((x) => x.id !== iss.id));
      snack.show(t('issues.deleted'));
      onCountsChanged();
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };

  return (
    <>
      <div className="view-header">
        <div className="col" style={{ gap: 2 }}>
          <span className="t-overline">{t('issues.overline')}</span>
          <div className="row">
            <h1 className="t-display">{t('issues.title')}</h1>
            <span className="badge primary" style={{ height: 26, fontSize: 13, padding: '0 10px' }}>
              {issues.length}
            </span>
          </div>
        </div>
        <span className="spacer" />
        <Segmented<Filter>
          value={filter}
          onChange={setFilter}
          options={[
            { value: 'open', label: t('issues.open') },
            { value: 'fixed', label: t('issues.fixed') },
            { value: 'ignored', label: t('issues.ignored') },
            { value: 'all', label: t('issues.all') },
          ]}
        />
      </div>
      <div className="view-body">
        {loading ? (
          <div className="empty">
            <div className="m3-loader" />
          </div>
        ) : issues.length === 0 ? (
          <Empty icon={<MessageSquareWarning size={30} />} title={filter === 'open' ? t('issues.noOpen') : t('issues.empty')}>
            {t('issues.emptyText')}
          </Empty>
        ) : (
          <div className="issues-grid">
            {issues.map((iss, i) => (
              <article key={iss.id} className="issue-card" style={{ animationDelay: `${Math.min(i, 12) * 30}ms` }}>
                <div className="issue-crop">
                  {iss.crop_url ? (
                    <img src={assetUrl(iss.crop_url)} alt={t('issues.cropAlt')} loading="lazy" />
                  ) : (
                    <ImageOff size={28} className="muted" />
                  )}
                  <span className={`badge ${iss.status === 'fixed' ? 'success' : iss.status === 'ignored' ? '' : 'error'}`}>
                    {iss.status === 'fixed' ? <CircleCheck size={12} /> : iss.status === 'ignored' ? <EyeOff size={12} /> : <MessageSquareWarning size={12} />}
                    {categoryLabel(iss.category)}
                  </span>
                </div>
                <div className="issue-body">
                  <div className="issue-note">{iss.note || <span className="muted">{t('issues.noNote')}</span>}</div>
                  <div className="issue-meta">
                    <span className="ellipsis">
                      {iss.job_title || t('issues.document')} · {t('issues.sheet', { n: iss.page_num })}
                    </span>
                    {iss.model_name && <span className="ellipsis mono" style={{ fontSize: 11 }}>{iss.model_name}</span>}
                    <span>{fmtDate(iss.created_at)}</span>
                  </div>
                  {iss.status === 'fixed' && iss.resolution_note && <div className="resolution">{iss.resolution_note}</div>}

                  {resolving === iss.id ? (
                    <div className="col" style={{ gap: 6, marginTop: 'auto' }}>
                      <input
                        className="input sm"
                        autoFocus
                        placeholder={t('issues.resolutionPh')}
                        value={resolution}
                        onChange={(e) => setResolution(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void update(iss, { status: 'fixed', resolution_note: resolution.trim() }, 'issues.markedFixed');
                          if (e.key === 'Escape') setResolving(null);
                        }}
                      />
                      <div className="row" style={{ justifyContent: 'flex-end' }}>
                        <button className="btn sm text" onClick={() => setResolving(null)}>
                          <X size={15} />
                          {t('common.cancel')}
                        </button>
                        <button
                          className="btn sm filled"
                          disabled={busyId === iss.id}
                          onClick={() => update(iss, { status: 'fixed', resolution_note: resolution.trim() }, 'issues.markedFixed')}
                        >
                          {busyId === iss.id ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />}
                          {t('common.done')}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="issue-actions">
                      <button className="btn sm text" onClick={() => onOpenJob(iss.job_id)}>
                        <ExternalLink size={15} />
                        {t('issues.openDoc')}
                      </button>
                      <span className="spacer" />
                      {iss.status !== 'open' ? (
                        <button className="btn sm tonal" disabled={busyId === iss.id} onClick={() => update(iss, { status: 'open' }, 'issues.reopened')}>
                          <Undo2 size={15} />
                          {t('issues.reopen')}
                        </button>
                      ) : (
                        <>
                          <button
                            className="icon-btn sm"
                            title={t('issues.ignore')}
                            disabled={busyId === iss.id}
                            onClick={() => update(iss, { status: 'ignored' }, 'issues.markedIgnored')}
                          >
                            <EyeOff size={15} />
                          </button>
                          <button
                            className="btn sm tonal"
                            onClick={() => {
                              setResolving(iss.id);
                              setResolution('');
                            }}
                          >
                            <Check size={15} />
                            {t('issues.markFixed')}
                          </button>
                        </>
                      )}
                      <button
                        className="icon-btn sm danger"
                        style={armed === iss.id ? { background: 'var(--md-error)', color: 'var(--md-on-error)', borderRadius: 12 } : undefined}
                        title={armed === iss.id ? t('common.clickAgainToDelete') : t('common.delete')}
                        onClick={() => remove(iss)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </>
  );
}
