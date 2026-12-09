import { useCallback, useEffect, useState } from 'react';
import {
  BookOpen,
  Calculator,
  Check,
  Cpu,
  FileUp,
  Flame,
  Gauge,
  HardDrive,
  LoaderCircle,
  MemoryStick,
  PowerOff,
  RefreshCw,
  Thermometer,
  Timer,
  Zap,
} from 'lucide-react';
import { api } from '../api/client';
import type { DocMode, ModelCheckpoint, ModelsResponse, StudioSettings } from '../api/types';
import { Empty, Progress, Segmented, useSnackbar } from '../components/ui';
import { setGpu, useGpu, useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import { AUTO_UNLOAD_MINUTES, autoUnloadLabel, errorText, fmtDay, fmtDuration, fmtGb, fmtMb } from '../lib/labels';

type Kind = DocMode;
const isNative = () => !!window.go?.main?.App;

function Ring({ value }: { value: number }) {
  const { t } = useI18n();
  const v = Math.max(0, Math.min(100, value));
  const r = 42;
  const c = 2 * Math.PI * r;
  const arc = c * 0.75; // 270° gauge
  return (
    <div className="gauge">
      <svg viewBox="0 0 100 100">
        <circle className="g-track" cx="50" cy="50" r={r} fill="none" strokeWidth="9" strokeLinecap="round" strokeDasharray={`${arc} ${c}`} />
        <circle className="g-bar" cx="50" cy="50" r={r} fill="none" strokeWidth="9" strokeLinecap="round" strokeDasharray={`${Math.max(0.001, (arc * v) / 100)} ${c}`} />
      </svg>
      <div className="g-center">
        <span className="g-value">{Math.round(v)}<span style={{ fontSize: '0.5em', fontWeight: 600 }}>%</span></span>
        <span className="t-label">{t('gpu.load')}</span>
      </div>
    </div>
  );
}

export function GpuModelsView({
  settings,
  onSettings,
}: {
  settings: StudioSettings | null;
  onSettings: (patch: Partial<StudioSettings>) => void;
}) {
  const { t } = useI18n();
  const gpu = useGpu();
  const snack = useSnackbar();
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [unloading, setUnloading] = useState(false);
  const [preloading, setPreloading] = useState<Kind | null>(null);
  const [selecting, setSelecting] = useState<string | null>(null);
  const [importKind, setImportKind] = useState<Kind>('text');
  const [importPath, setImportPath] = useState('');
  const [importing, setImporting] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);

  const loadModels = useCallback(() => {
    api.listModels().then(setModels).catch(() => undefined);
  }, []);

  useStudioEvent((ev) => {
    if (ev.type === 'connected' || ev.type === 'job_done') loadModels();
  });

  // Refresh "in VRAM" badges when the loaded set changes.
  const loadedKey = (gpu?.loaded_models ?? []).map((m) => m.path).join('|');
  useEffect(() => {
    loadModels();
  }, [loadedKey, loadModels]);

  const total = gpu?.vram_total_mb || 0;
  const used = gpu?.vram_used_mb ?? 0;
  const vramPct = total ? (used / total) * 100 : 0;
  const loaded = gpu?.loaded_models ?? [];

  const unload = async () => {
    setUnloading(true);
    try {
      const r = await api.unloadGpu();
      if (r.gpu) setGpu(r.gpu);
      snack.show(
        r.unloaded ? (r.freed_models?.length ? t('gpu.freedList', { list: r.freed_models.join(', ') }) : t('gpu.freed')) : t('gw.nothing'),
        r.unloaded ? 'success' : 'info',
      );
      loadModels();
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setUnloading(false);
    }
  };

  const preload = async (kind: Kind) => {
    setPreloading(kind);
    try {
      const r = await api.preloadGpu(kind);
      setGpu(r.gpu);
      snack.show(kind === 'text' ? t('gpu.loadedText') : t('gpu.loadedStem'), 'success');
      loadModels();
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setPreloading(null);
    }
  };

  const select = async (m: ModelCheckpoint) => {
    setSelecting(m.id);
    try {
      setModels(await api.selectModel(m.kind, m.id));
      snack.show(t('gpu.active', { name: m.name }), 'success');
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setSelecting(null);
    }
  };

  const doImport = async (path: string) => {
    if (!path.trim()) return;
    setImporting(true);
    try {
      const r = await api.importModel(path.trim(), importKind);
      setModels(r.models);
      setImportPath('');
      setShowPathInput(false);
      snack.show(t('gpu.imported', { name: r.name }), 'success');
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setImporting(false);
    }
  };

  const startImport = async () => {
    if (isNative()) {
      try {
        const p = await api.pickModelFile();
        if (p) await doImport(p);
      } catch (err) {
        snack.show(errorText(err), 'error');
      }
    } else {
      setShowPathInput(true);
    }
  };

  const section = (kind: Kind) => {
    const list = models?.[kind] ?? [];
    return (
      <div className="col" style={{ gap: 10 }}>
        <div className="row">
          {kind === 'text' ? <BookOpen size={18} style={{ color: 'var(--md-primary)' }} /> : <Calculator size={18} style={{ color: 'var(--md-primary)' }} />}
          <span className="t-title">{kind === 'text' ? t('gpu.sectionText') : t('gpu.sectionStem')}</span>
          <span className="badge">{list.length}</span>
        </div>
        {list.length === 0 ? (
          <div className="card" style={{ padding: 16 }}>
            <span className="muted">{t('gpu.noCheckpoints', { dir: models?.models_dir || 'models' })} {t('gpu.draftNote')}</span>
          </div>
        ) : (
          <div className="models-grid">
            {list.map((m) => (
              <div key={m.id} className={`model-card ${m.active ? 'active' : ''}`}>
                <div className="row" style={{ alignItems: 'flex-start' }}>
                  <span className="model-ver">{m.kind === 'stem' ? 'Σ' : 'Aa'}</span>
                  <div className="col" style={{ gap: 2, flex: 1 }}>
                    <span className="ellipsis" style={{ fontWeight: 650 }} title={m.name}>
                      {m.name}
                    </span>
                    <span className="mono muted" style={{ fontSize: 11.5 }}>
                      {fmtMb(m.size_mb)} · {fmtDay(m.modified_at)}
                    </span>
                  </div>
                </div>
                <div className="row wrap" style={{ gap: 4 }}>
                  {m.active && (
                    <span className="badge primary">
                      <Check size={12} />
                      {t('gpu.badgeActive')}
                    </span>
                  )}
                  {m.loaded && (
                    <span className="badge success">
                      <MemoryStick size={12} />
                      {t('gpu.badgeVram')}
                    </span>
                  )}
                  {m.folder && (
                    <span className="badge ellipsis" style={{ maxWidth: 140 }} title={m.folder}>
                      {m.folder}
                    </span>
                  )}
                  <span className="spacer" />
                  {!m.active && (
                    <button className="btn sm tonal" onClick={() => select(m)} disabled={selecting === m.id}>
                      {selecting === m.id ? <LoaderCircle size={14} className="spin" /> : null}
                      {t('gpu.select')}
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <div className="view-header">
        <div className="col" style={{ gap: 2 }}>
          <span className="t-overline">{t('gpu.overline')}</span>
          <h1 className="t-display">{t('gpu.title')}</h1>
        </div>
        <span className="spacer" />
        {gpu && (
          <span className={`status-pill ${gpu.available ? '' : 'off'}`}>
            <span className={`dot ${gpu.busy ? 'busy' : gpu.available ? 'on' : ''}`} />
            {gpu.available ? (gpu.busy ? t('gpu.generating') : t('gpu.ready')) : t('gpu.notFound')}
          </span>
        )}
      </div>
      <div className="view-body">
        <div className="gpu-layout">
          {/* live GPU card */}
          <div className="card">
            <div className="card-title">
              <Cpu size={20} />
              <span className="t-title ellipsis">{gpu?.name || t('gpu.unknown')}</span>
            </div>
            <div className="gpu-hero">
              <Ring value={gpu?.util_pct ?? 0} />
              <div className="col" style={{ gap: 12 }}>
                <div className="col" style={{ gap: 6 }}>
                  <div className="row">
                    <MemoryStick size={16} className="muted" />
                    <span className="t-label">{t('gpu.vram')}</span>
                    <span className="spacer" />
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {fmtGb(used)} / {fmtGb(total)} {t('gw.gb')}
                    </span>
                  </div>
                  <Progress value={vramPct} tone={vramPct > 92 ? 'hot' : vramPct > 78 ? 'warn' : undefined} />
                  <span className="mono muted" style={{ fontSize: 11.5 }}>
                    {gpu?.torch_loaded
                      ? t('gpu.vramDetail', {
                          used: Math.round(used),
                          total: Math.round(total),
                          torch: Math.round(gpu?.torch_vram_mb ?? 0),
                          reserved: Math.round(gpu?.torch_reserved_mb ?? 0),
                        })
                      : t('gpu.torchIdle')}
                  </span>
                </div>
                <div className="metrics">
                  <div className="metric">
                    <span className="m-label">
                      <Thermometer size={14} />
                      {t('gpu.temp')}
                    </span>
                    <span className="m-value" style={{ color: (gpu?.temp_c ?? 0) > 80 ? 'var(--md-error)' : undefined }}>
                      {Math.round(gpu?.temp_c ?? 0)}°C
                    </span>
                  </div>
                  <div className="metric">
                    <span className="m-label">
                      <Zap size={14} />
                      {t('gpu.power')}
                    </span>
                    <span className="m-value">{t('gpu.powerW', { v: Math.round(gpu?.power_w ?? 0) })}</span>
                  </div>
                  <div className="metric">
                    <span className="m-label">
                      <Timer size={14} />
                      {t('gpu.idle')}
                    </span>
                    <span className="m-value">{gpu?.busy ? '—' : fmtDuration(gpu?.idle_seconds ?? 0)}</span>
                    {gpu?.pid ? <span className="m-sub">PID {gpu.pid}</span> : null}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* VRAM residency */}
          <div className="col" style={{ gap: 12 }}>
            <div className={`vram-box ${loaded.length ? '' : 'empty-state'}`}>
              <div className="row">
                <HardDrive size={20} />
                <span className="t-title">{t('gpu.inVramNow')}</span>
              </div>
              {loaded.length === 0 ? (
                <span className="muted">{t('gpu.vramFree')}</span>
              ) : (
                <div className="col" style={{ gap: 6 }}>
                  {loaded.map((m) => (
                    <div key={m.path} className="loaded-model">
                      <span className="badge primary" style={{ background: 'var(--md-primary)', color: 'var(--md-on-primary)' }}>
                        {m.kind === 'stem' ? t('mode.stem') : t('mode.text')}
                      </span>
                      <span className="ellipsis mono" style={{ fontSize: 12.5 }} title={m.path}>
                        {m.name}
                      </span>
                    </div>
                  ))}
                </div>
              )}
              <button className="btn lg danger block" onClick={unload} disabled={unloading || loaded.length === 0 || !!gpu?.busy}>
                {unloading ? <LoaderCircle size={20} className="spin" /> : <PowerOff size={20} />}
                {t('gpu.unload')}
              </button>
              {gpu?.busy && loaded.length > 0 && <span className="t-body-s">{t('gpu.unloadAfter')}</span>}
            </div>

            <div className="card">
              <div className="card-title">
                <Flame size={20} />
                <span className="t-title">{t('gpu.warmup')}</span>
              </div>
              <div className="row wrap" style={{ gap: 8, marginBottom: 14 }}>
                <button className="btn tonal" onClick={() => preload('text')} disabled={!!preloading || !!gpu?.busy}>
                  {preloading === 'text' ? <LoaderCircle size={17} className="spin" /> : <BookOpen size={17} />}
                  {t('gpu.loadText')}
                </button>
                <button className="btn tonal" onClick={() => preload('stem')} disabled={!!preloading || !!gpu?.busy}>
                  {preloading === 'stem' ? <LoaderCircle size={17} className="spin" /> : <Calculator size={17} />}
                  {t('gpu.loadStem')}
                </button>
              </div>
              <div className="col" style={{ gap: 6 }}>
                <span className="t-label row" style={{ gap: 6 }}>
                  <Gauge size={14} />
                  {t('gpu.autoUnload')}
                </span>
                <Segmented<number>
                  block
                  value={settings?.auto_unload_minutes ?? 15}
                  onChange={(v) => onSettings({ auto_unload_minutes: v })}
                  options={AUTO_UNLOAD_MINUTES.map((v) => ({ value: v, label: autoUnloadLabel(v) }))}
                />
              </div>
            </div>
          </div>
        </div>

        {/* model manager */}
        <div className="card" style={{ marginTop: 16, background: 'transparent', padding: '20px 0 0' }}>
          <div className="row wrap" style={{ marginBottom: 14 }}>
            <h2 className="t-headline">{t('gpu.manager')}</h2>
            <button className="icon-btn sm" onClick={loadModels} title={t('gpu.refreshList')}>
              <RefreshCw size={16} />
            </button>
            <span className="spacer" />
            <Segmented<Kind>
              size="sm"
              value={importKind}
              onChange={setImportKind}
              options={[
                { value: 'text', label: t('mode.text') },
                { value: 'stem', label: t('mode.stem') },
              ]}
            />
            <button className="btn filled" onClick={startImport} disabled={importing}>
              {importing ? <LoaderCircle size={17} className="spin" /> : <FileUp size={17} />}
              {t('gpu.import')}
            </button>
          </div>
          {showPathInput && (
            <div className="section" style={{ marginBottom: 14 }}>
              <span className="t-label">{t('gpu.importPath', { kind: importKind === 'text' ? t('mode.text') : t('mode.stem') })}</span>
              <div className="row">
                <input
                  className="input mono"
                  autoFocus
                  placeholder={t('gpu.importPathPh')}
                  value={importPath}
                  onChange={(e) => setImportPath(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && void doImport(importPath)}
                />
                <button className="btn tonal" onClick={() => setShowPathInput(false)}>
                  {t('common.cancel')}
                </button>
                <button className="btn filled" onClick={() => doImport(importPath)} disabled={importing || !importPath.trim()}>
                  {t('gpu.importBtn')}
                </button>
              </div>
            </div>
          )}
          {models ? (
            <div className="col" style={{ gap: 22 }}>
              {section('text')}
              {section('stem')}
            </div>
          ) : (
            <Empty icon={<LoaderCircle size={28} className="spin" />} title={t('gpu.searching')} />
          )}
        </div>
      </div>
    </>
  );
}
