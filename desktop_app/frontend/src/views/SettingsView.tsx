import { useEffect, useState } from 'react';
import {
  Check,
  Copy,
  FolderOpen,
  HardDrive,
  Languages,
  Moon,
  Palette,
  Plug,
  ScanText,
  Server,
  SlidersHorizontal,
  Sun,
  Wrench,
} from 'lucide-react';
import { api, getBaseUrl } from '../api/client';
import type { DocLanguage, McpConfigResponse, PaperId, StudioSettings, SystemPaths } from '../api/types';
import { RichText, Segmented, SwitchRow, copyText, useSnackbar } from '../components/ui';
import { useConnection, useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import type { Lang, MessageKey } from '../i18n';
import { ACCENTS, BUILTIN_PAPERS, PEN_IDS, errorText, paperLabel, penColor, penLabel } from '../lib/labels';
import type { Accent, Mode, ThemeMode } from '../lib/labels';

const PATH_ROWS: { key: keyof SystemPaths; label: MessageKey }[] = [
  { key: 'data_dir', label: 'settings.pathData' },
  { key: 'models_dir', label: 'settings.pathModels' },
  { key: 'templates_dir', label: 'settings.pathTemplates' },
  { key: 'scanned_paper_dir', label: 'settings.pathScanned' },
  { key: 'styles_dir', label: 'settings.pathStyles' },
  { key: 'glyph_bank_dir', label: 'settings.pathGlyphs' },
];

export function SettingsView({
  settings,
  onSettings,
  onLanguage,
}: {
  settings: StudioSettings | null;
  onSettings: (patch: Partial<StudioSettings>) => void;
  onLanguage: (lang: Lang) => void;
}) {
  const { t, lang } = useI18n();
  const snack = useSnackbar();
  const conn = useConnection();
  const [cfg, setCfg] = useState<McpConfigResponse | null>(null);
  const [paths, setPaths] = useState<SystemPaths | null>(null);
  const [port, setPort] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [author, setAuthor] = useState(settings?.default_author ?? '');
  const [dir, setDir] = useState(settings?.downloads_dir ?? '');
  const [trocrModel, setTrocrModel] = useState(settings?.trocr_model_id ?? '');

  const load = () => {
    api.getMcpConfig().then(setCfg).catch(() => undefined);
    api.getSystemPaths().then(setPaths).catch(() => undefined);
    api
      .health()
      .then((h) => setPort(h.port))
      .catch(() => setPort(null));
  };

  useEffect(load, []);
  useStudioEvent((ev) => {
    if (ev.type === 'connected') load();
  });

  useEffect(() => {
    if (!settings) return;
    setAuthor(settings.default_author);
    setDir(settings.downloads_dir);
    setTrocrModel(settings.trocr_model_id);
  }, [settings?.default_author, settings?.downloads_dir, settings?.trocr_model_id]); // eslint-disable-line react-hooks/exhaustive-deps

  const copy = async () => {
    if (!cfg) return;
    const ok = await copyText(cfg.config_json);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
      snack.show(t('settings.copiedSnack'), 'success');
    } else snack.show(t('settings.copyFailed'), 'error');
  };

  const pickDir = async () => {
    try {
      const p = await api.pickFolder();
      if (p) {
        setDir(p);
        onSettings({ downloads_dir: p });
      }
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };

  const reveal = async (path: string) => {
    try {
      await api.revealPath(path);
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };

  const native = !!window.go?.main?.App;
  const online = conn === 'online';
  const shownPort =
    port ??
    (() => {
      try {
        return Number(new URL(getBaseUrl()).port) || null;
      } catch {
        return null;
      }
    })();

  return (
    <>
      <div className="view-header">
        <div className="col" style={{ gap: 2 }}>
          <span className="t-overline">{t('settings.overline')}</span>
          <h1 className="t-display">{t('settings.title')}</h1>
        </div>
        <span className="spacer" />
        <span className={`status-pill ${online ? '' : 'off'}`}>
          <span className={`dot ${online ? 'on' : ''}`} />
          {online ? t('settings.onlinePort', { port: shownPort ?? '—' }) : t('settings.offline')}
        </span>
      </div>
      <div className="view-body">
        <div className="settings-layout">
          {/* ---------------- MCP ---------------- */}
          <div className="col" style={{ gap: 16 }}>
            <div className="card">
              <div className="card-title">
                <Server size={20} />
                <span className="t-title">{t('settings.mcpServer')}</span>
                <span className="spacer" />
                {cfg && <span className="badge primary mono">{cfg.server_name}</span>}
              </div>
              <p className="muted" style={{ margin: '0 0 14px', fontSize: 13 }}>
                {t('settings.mcpIntro')}
              </p>
              <div className="t-label row" style={{ gap: 6, marginBottom: 8 }}>
                <Wrench size={14} />
                {t('settings.tools', { n: cfg?.tools.length ?? 0 })}
              </div>
              <div className="tool-list">
                {(cfg?.tools ?? []).map((tool) => (
                  <div key={tool.name} className="tool-item">
                    <code>{tool.name}</code>
                    <p>{lang === 'ru' ? tool.desc_ru : tool.desc_en}</p>
                  </div>
                ))}
                {!cfg && <span className="muted">{t('settings.toolsLoading')}</span>}
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <Plug size={20} />
                <span className="t-title">{t('settings.config')}</span>
                <span className="spacer" />
                <button className="btn sm filled" onClick={copy} disabled={!cfg}>
                  {copied ? <Check size={15} /> : <Copy size={15} />}
                  {copied ? t('settings.copied') : t('settings.copy')}
                </button>
              </div>
              <div className="code-block">
                <pre>{cfg?.config_json ?? t('settings.configPending')}</pre>
              </div>
              <ol className="steps" style={{ marginTop: 14 }}>
                <li>
                  <RichText text={t('settings.step1')} />
                </li>
                <li>
                  <RichText text={t('settings.step2')} />
                </li>
                <li>
                  <RichText text={t('settings.step3')} />
                </li>
                <li>
                  <RichText text={t('settings.step4')} />
                </li>
              </ol>
              {cfg && (
                <div className="meta-grid" style={{ marginTop: 12 }}>
                  <span className="ellipsis" style={{ maxWidth: '100%' }}>
                    {t('settings.python')}: <b className="mono">{cfg.python_exe}</b>
                  </span>
                  <span className="ellipsis" style={{ maxWidth: '100%' }}>
                    {t('settings.script')}: <b className="mono">{cfg.mcp_script}</b>
                  </span>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-title">
                <HardDrive size={20} />
                <span className="t-title">{t('settings.paths')}</span>
              </div>
              <div className="path-list">
                {PATH_ROWS.map((r) => (
                  <PathRow key={r.key} label={t(r.label)} path={paths?.[r.key] ?? ''} onReveal={reveal} revealTip={t('common.reveal')} />
                ))}
              </div>
            </div>
          </div>

          {/* ---------------- Settings ---------------- */}
          <div className="col" style={{ gap: 16 }}>
            <div className="card">
              <div className="card-title">
                <Languages size={20} />
                <span className="t-title">{t('settings.language')}</span>
              </div>
              <div className="col" style={{ gap: 6 }}>
                <span className="t-label">{t('settings.languageSub')}</span>
                <Segmented<Lang>
                  block
                  value={lang}
                  onChange={onLanguage}
                  options={[
                    { value: 'en', label: 'English' },
                    { value: 'ru', label: 'Русский' },
                  ]}
                />
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <SlidersHorizontal size={20} />
                <span className="t-title">{t('settings.defaults')}</span>
              </div>
              <div className="col" style={{ gap: 12 }}>
                <div className="field">
                  <label>{t('settings.author')}</label>
                  <input
                    className="input"
                    value={author}
                    placeholder={t('settings.authorPh')}
                    onChange={(e) => setAuthor(e.target.value)}
                    onBlur={() => author !== settings?.default_author && onSettings({ default_author: author.trim() })}
                  />
                </div>
                <div className="field">
                  <label>{t('settings.exportDir')}</label>
                  <div className="row">
                    <input
                      className="input mono"
                      style={{ fontSize: 12.5 }}
                      value={dir}
                      placeholder={t('settings.exportDirPh')}
                      onChange={(e) => setDir(e.target.value)}
                      onBlur={() => dir !== settings?.downloads_dir && onSettings({ downloads_dir: dir.trim() })}
                    />
                    {native && (
                      <button className="btn tonal" onClick={pickDir}>
                        <FolderOpen size={17} />
                        {t('common.choose')}
                      </button>
                    )}
                  </div>
                </div>
                <div className="field">
                  <label>{t('settings.mode')}</label>
                  <Segmented<Mode>
                    block
                    size="sm"
                    value={settings?.default_mode ?? 'text'}
                    onChange={(v) => onSettings({ default_mode: v })}
                    options={[
                      { value: 'text', label: t('mode.text') },
                      { value: 'stem', label: t('mode.stem') },
                    ]}
                  />
                </div>
                <div className="field">
                  <label>{t('settings.paper')}</label>
                  <Segmented<PaperId>
                    block
                    size="sm"
                    value={settings?.default_paper ?? 'lined'}
                    onChange={(v) => onSettings({ default_paper: v })}
                    options={BUILTIN_PAPERS.map((id) => ({ value: id, label: paperLabel(id) }))}
                  />
                </div>
                <div className="field">
                  <label>{t('settings.pen')}</label>
                  <Segmented
                    block
                    size="sm"
                    value={settings?.default_pen ?? 'dark_blue'}
                    onChange={(v) => onSettings({ default_pen: v })}
                    options={PEN_IDS.map((id) => ({
                      value: id,
                      label: penLabel(id),
                      icon: <span className="pen-dot" style={{ background: penColor(id), width: 10, height: 10 }} />,
                    }))}
                  />
                </div>
                <div className="field">
                  <label>{t('settings.docLang')}</label>
                  <Segmented<DocLanguage>
                    block
                    size="sm"
                    value={settings?.default_language ?? 'auto'}
                    onChange={(v) => onSettings({ default_language: v })}
                    options={[
                      { value: 'auto', label: t('doclang.auto') },
                      { value: 'en', label: t('doclang.en') },
                      { value: 'ru', label: t('doclang.ru') },
                    ]}
                  />
                </div>
                <SwitchRow
                  on={settings?.auto_copy_downloads ?? false}
                  onChange={(v) => onSettings({ auto_copy_downloads: v })}
                  title={t('settings.autoCopy')}
                  subtitle={t('settings.autoCopySub')}
                />
                <SwitchRow
                  on={settings?.default_show_header ?? false}
                  onChange={(v) => onSettings({ default_show_header: v })}
                  title={t('settings.header')}
                />
                <SwitchRow
                  on={settings?.default_use_scanned_paper ?? false}
                  onChange={(v) => onSettings({ default_use_scanned_paper: v })}
                  title={t('settings.scanned')}
                />
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <ScanText size={20} />
                <span className="t-title">{t('settings.ocr')}</span>
              </div>
              <div className="col" style={{ gap: 12 }}>
                <SwitchRow
                  on={settings?.trocr_enabled ?? true}
                  onChange={(v) => onSettings({ trocr_enabled: v })}
                  title={t('settings.trocr')}
                  subtitle={t('settings.trocrSub')}
                />
                <div className="field">
                  <label>{t('settings.trocrModel')}</label>
                  <input
                    className="input mono"
                    style={{ fontSize: 12.5 }}
                    value={trocrModel}
                    disabled={!(settings?.trocr_enabled ?? true)}
                    placeholder={t('settings.trocrModelPh')}
                    onChange={(e) => setTrocrModel(e.target.value)}
                    onBlur={() => trocrModel !== settings?.trocr_model_id && onSettings({ trocr_model_id: trocrModel.trim() })}
                  />
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <Palette size={20} />
                <span className="t-title">{t('settings.appearance')}</span>
              </div>
              <div className="col" style={{ gap: 16 }}>
                <Segmented<ThemeMode>
                  block
                  value={settings?.theme_mode ?? 'light'}
                  onChange={(v) => onSettings({ theme_mode: v })}
                  options={[
                    { value: 'light', label: t('theme.light'), icon: <Sun size={16} /> },
                    { value: 'dark', label: t('theme.dark'), icon: <Moon size={16} /> },
                  ]}
                />
                <div className="swatches">
                  {ACCENTS.map((a) => {
                    const active = (settings?.theme_accent ?? 'indigo') === a.id;
                    return (
                      <button key={a.id} className={`swatch ${active ? 'active' : ''}`} onClick={() => onSettings({ theme_accent: a.id as Accent })}>
                        <span className="sw" style={{ background: a.light }}>
                          <span className="half" style={{ background: a.dark }} />
                          <Check size={22} strokeWidth={3} style={{ color: '#fff', filter: 'drop-shadow(0 1px 2px rgba(0,0,0,.4))' }} />
                        </span>
                        {t(`accent.${a.id}` as MessageKey)}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}

function PathRow({ label, path, onReveal, revealTip }: { label: string; path: string; onReveal: (p: string) => void; revealTip: string }) {
  return (
    <>
      <span className="muted">{label}</span>
      <span className="mono" title={path}>
        {path || '—'}
      </span>
      <button className="icon-btn sm" disabled={!path} onClick={() => onReveal(path)} title={revealTip}>
        <FolderOpen size={15} />
      </button>
    </>
  );
}
