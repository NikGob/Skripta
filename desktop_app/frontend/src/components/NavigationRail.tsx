import { useState } from 'react';
import type { MouseEvent } from 'react';
import { Cpu, History, LoaderCircle, MessageSquareWarning, PenLine, PowerOff, Settings2, Signature } from 'lucide-react';
import { api } from '../api/client';
import { setGpu, useActiveJobId, useConnection, useGpu } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import type { Lang, MessageKey } from '../i18n';
import { errorText, fmtGb } from '../lib/labels';
import { Progress, useSnackbar } from './ui';

export type Tab = 'composer' | 'history' | 'issues' | 'gpu' | 'settings';

const ITEMS: { id: Tab; label: MessageKey; icon: typeof PenLine }[] = [
  { id: 'composer', label: 'nav.composer', icon: PenLine },
  { id: 'history', label: 'nav.history', icon: History },
  { id: 'issues', label: 'nav.issues', icon: MessageSquareWarning },
  { id: 'gpu', label: 'nav.gpu', icon: Cpu },
  { id: 'settings', label: 'nav.settings', icon: Settings2 },
];

export function NavigationRail({
  tab,
  onTab,
  openIssues,
  onLanguage,
}: {
  tab: Tab;
  onTab: (t: Tab) => void;
  openIssues: number;
  onLanguage: (lang: Lang) => void;
}) {
  const { t, lang } = useI18n();
  const conn = useConnection();
  const activeJob = useActiveJobId();
  return (
    <nav className="rail" aria-label={t('nav.sections')}>
      <div className="rail-logo" title={t(conn === 'online' ? 'conn.online' : conn === 'connecting' ? 'conn.connecting' : 'conn.offline')}>
        <Signature size={26} />
        <span className={`rail-conn ${conn}`} />
      </div>
      {ITEMS.map((it) => {
        const Icon = it.icon;
        const active = tab === it.id;
        return (
          <button key={it.id} className={`rail-item ${active ? 'active' : ''}`} onClick={() => onTab(it.id)} aria-current={active ? 'page' : undefined}>
            <span className="rail-pill">
              <Icon size={22} strokeWidth={active ? 2.3 : 1.9} />
              {it.id === 'issues' && openIssues > 0 && <span className="rail-badge">{openIssues > 99 ? '99+' : openIssues}</span>}
              {it.id === 'composer' && activeJob && (
                <span className="rail-badge" style={{ background: 'var(--md-primary)', color: 'var(--md-on-primary)', minWidth: 10, height: 10, padding: 0, top: 4, right: 12 }} />
              )}
            </span>
            <span>{t(it.label)}</span>
          </button>
        );
      })}
      <div className="rail-lang" role="radiogroup" aria-label={t('nav.language')} title={t('nav.language')}>
        {(['en', 'ru'] as Lang[]).map((l) => (
          <button key={l} type="button" role="radio" aria-checked={lang === l} className={`rail-lang-btn ${lang === l ? 'active' : ''}`} onClick={() => onLanguage(l)}>
            {l.toUpperCase()}
          </button>
        ))}
      </div>
      <GpuWidget onOpen={() => onTab('gpu')} />
    </nav>
  );
}

function GpuWidget({ onOpen }: { onOpen: () => void }) {
  const { t } = useI18n();
  const gpu = useGpu();
  const snack = useSnackbar();
  const [busy, setBusy] = useState(false);

  const total = gpu?.vram_total_mb || 0;
  const used = gpu?.vram_used_mb ?? 0;
  const pct = total ? (used / total) * 100 : 0;
  const loaded = gpu?.loaded_models ?? [];
  const shortName = (gpu?.name || t('gpu.unknown'))
    .replace(/NVIDIA\s*/i, '')
    .replace(/GeForce\s*/i, '')
    .replace(/Laptop GPU/i, '')
    .trim();

  const unload = async (e: MouseEvent) => {
    e.stopPropagation();
    setBusy(true);
    try {
      const r = await api.unloadGpu();
      if (r.gpu) setGpu(r.gpu);
      snack.show(r.unloaded ? t('gw.unloaded') : t('gw.nothing'), r.unloaded ? 'success' : 'info');
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="gpu-widget" onClick={onOpen} role="button" tabIndex={0} title={t('gw.open')}>
      <div className="gw-name ellipsis">{gpu ? (gpu.available ? shortName : t('gw.noGpu')) : t('gw.gpu')}</div>
      <Progress value={pct} thin tone={pct > 92 ? 'hot' : pct > 78 ? 'warn' : undefined} />
      <div className="gw-vram mono">
        {fmtGb(used)}/{fmtGb(total)}
        <span className="muted" style={{ fontFamily: 'var(--font-ui)' }}> {t('gw.gb')}</span>
      </div>
      <div className="gw-stats mono">
        <span>{Math.round(gpu?.util_pct ?? 0)}%</span>
        <span>{Math.round(gpu?.temp_c ?? 0)}°</span>
      </div>
      <div className="gw-models" title={loaded.map((m) => m.name).join('\n') || t('gw.noModels')}>
        <span className={`dot ${gpu?.busy ? 'busy' : loaded.length ? 'on' : ''}`} />
        {loaded.length ? t('gw.inVram', { n: loaded.length }) : t('gw.empty')}
      </div>
      {loaded.length > 0 && (
        <button className="gw-unload" onClick={unload} disabled={busy || !!gpu?.busy} title={t('gw.unload')}>
          {busy ? <LoaderCircle size={16} className="spin" /> : <PowerOff size={15} />}
        </button>
      )}
    </div>
  );
}
