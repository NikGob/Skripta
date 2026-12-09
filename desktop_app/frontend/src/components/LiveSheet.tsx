import { useState } from 'react';
import { Ban, Clock, Hourglass, Layers, LoaderCircle } from 'lucide-react';
import { api } from '../api/client';
import { useLive } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import { errorText, fmtClock, stageLabel } from '../lib/labels';
import { Progress, useSnackbar } from './ui';

const SKELETON_WIDTHS = [62, 88, 94, 79, 91, 70, 96, 84, 58, 90, 76, 87, 66];

export function LiveSheet() {
  const { t } = useI18n();
  const live = useLive();
  const snack = useSnackbar();
  const [cancelling, setCancelling] = useState(false);
  const p = live.progress;
  const pct = p?.pct ?? 2;

  const cancel = async () => {
    if (!live.activeJobId) return;
    setCancelling(true);
    try {
      await api.cancelJob(live.activeJobId);
      snack.show(t('live.cancelRequested'));
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setCancelling(false);
    }
  };

  return (
    <div className="live">
      <div className="live-paper-wrap">
        {live.frame ? (
          <img key={p?.page_num ?? 0} className="live-paper" src={live.frame} alt={t('live.alt')} draggable={false} />
        ) : (
          <div className="skeleton-paper" aria-hidden>
            {SKELETON_WIDTHS.map((w, i) => (
              <div key={i} className="skeleton-line" style={{ width: `${w}%`, animationDelay: `${i * 0.08}s` }} />
            ))}
            <div className="skeleton-center">
              <div className="skeleton-chip">
                <div className="m3-loader" />
                <span>{t('live.loadingWeights')}</span>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="live-status">
        <div className="row">
          <div className="col" style={{ gap: 2, flex: 1 }}>
            <span className="t-overline">{live.title || t('live.title')}</span>
            <span className="live-stage-name">{stageLabel(p?.stage ?? 'loading_model')}</span>
          </div>
          <span className="live-pct">{Math.round(pct)}%</span>
          <button className="btn danger sm" onClick={cancel} disabled={cancelling}>
            {cancelling ? <LoaderCircle size={16} className="spin" /> : <Ban size={16} />}
            {t('live.cancel')}
          </button>
        </div>
        <Progress value={pct} indeterminate={!p} />
        {p?.current_text && <div className="live-line ellipsis">{p.current_text}</div>}
        <div className="live-meta">
          <span className="row" style={{ gap: 6 }}>
            <Layers size={14} /> {t('live.sheet')} <b>{p?.page_num ?? 1}</b>
            {p && p.total_pages_so_far > 1 && <span>{t('live.of', { n: p.total_pages_so_far })}</span>}
          </span>
          <span className="row" style={{ gap: 6 }}>
            <Clock size={14} /> {t('live.elapsed')} <b className="mono">{fmtClock(p?.elapsed_sec)}</b>
          </span>
          <span className="row" style={{ gap: 6 }}>
            <Hourglass size={14} /> {t('live.remaining')} <b className="mono">{p?.eta_sec != null ? `≈ ${fmtClock(p.eta_sec)}` : t('live.estimating')}</b>
          </span>
          {live.queued.length > 0 && <span className="badge secondary">{t('live.queued', { n: live.queued.length })}</span>}
        </div>
      </div>
    </div>
  );
}
