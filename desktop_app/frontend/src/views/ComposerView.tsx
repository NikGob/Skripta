import { useCallback, useEffect, useRef, useState } from 'react';
import type { CSSProperties, Dispatch, SetStateAction } from 'react';
import {
  Ban,
  BookOpen,
  Calculator,
  ChevronDown,
  Dices,
  Download,
  FileText,
  Heading,
  LoaderCircle,
  ScanLine,
  Sigma,
  SlidersHorizontal,
  Sparkles,
  Table2,
  Wand2,
} from 'lucide-react';
import { api } from '../api/client';
import type { DocLanguage, EngineKind, JobRecord, PapersResponse } from '../api/types';
import { LiveSheet } from '../components/LiveSheet';
import { SheetViewer } from '../components/SheetViewer';
import { Chip, Empty, Segmented, SwitchRow, useSnackbar } from '../components/ui';
import { liveStore, useActiveJobId, useQueuedCount, useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import type { Lang, MessageKey } from '../i18n';
import type { Draft } from '../lib/draft';
import {
  BUILTIN_PAPERS,
  PEN_IDS,
  countWords,
  errorText,
  estimateSheets,
  jobTitle,
  modeLabel,
  paperLabel,
  penColor,
  penLabel,
  randomSeed,
} from '../lib/labels';
import type { Mode } from '../lib/labels';

type GlyphKind = 'single' | 'double' | 'dashed' | 'wavy' | 'dashdot' | 'circle' | 'top';
type MarkId = 'u1' | 'u2' | 'dash' | 'wave' | 'dot' | 'circle' | 'top';

/** Markup tags: English names and their Russian aliases (both are understood by the engine). */
const MARKS: { id: MarkId; ru: string; glyph: GlyphKind; hue: string; ph: MessageKey }[] = [
  { id: 'u1', ru: 'подл', glyph: 'single', hue: '#3567e8', ph: 'mk.phWord' },
  { id: 'u2', ru: 'сказ', glyph: 'double', hue: '#d23f57', ph: 'mk.phWord' },
  { id: 'dash', ru: 'доп', glyph: 'dashed', hue: '#1f9a66', ph: 'mk.phPhrase' },
  { id: 'wave', ru: 'опр', glyph: 'wavy', hue: '#9a4fd3', ph: 'mk.phWord' },
  { id: 'dot', ru: 'обст', glyph: 'dashdot', hue: '#d4800f', ph: 'mk.phPhrase' },
  { id: 'circle', ru: 'круг', glyph: 'circle', hue: '#5d6b7e', ph: 'mk.phCircle' },
  { id: 'top', ru: 'над', glyph: 'top', hue: '#2f8f9d', ph: 'mk.phWord' },
];

const markTag = (id: MarkId, lang: Lang) => (lang === 'ru' ? (MARKS.find((m) => m.id === id)?.ru ?? id) : id);

/** Tiny line sample that mirrors how the mark is drawn on the sheet. */
function SynGlyph({ kind }: { kind: GlyphKind }) {
  const common = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round' as const };
  return (
    <svg className="syn-glyph" width="26" height="14" viewBox="0 0 26 14" aria-hidden>
      {kind === 'single' && <line x1="2" y1="10" x2="24" y2="10" {...common} />}
      {kind === 'double' && (
        <>
          <line x1="2" y1="7.5" x2="24" y2="7.5" {...common} />
          <line x1="2" y1="11.5" x2="24" y2="11.5" {...common} />
        </>
      )}
      {kind === 'dashed' && <line x1="2" y1="10" x2="24" y2="10" {...common} strokeDasharray="4 3.2" />}
      {kind === 'wavy' && <path d="M2 10 q2.75 -4 5.5 0 t5.5 0 t5.5 0 t5.5 0" {...common} />}
      {kind === 'dashdot' && <line x1="2" y1="10" x2="24" y2="10" {...common} strokeDasharray="5 2.6 0.1 2.6" />}
      {kind === 'circle' && <ellipse cx="13" cy="7" rx="8" ry="5.2" {...common} />}
      {kind === 'top' && (
        <>
          <path d="M8 6 l2 -4 l2 4 M8.8 4.4 h2.4" {...common} strokeWidth={1.4} />
          <line x1="3" y1="11" x2="23" y2="11" {...common} strokeDasharray="1 2.2" />
        </>
      )}
    </svg>
  );
}

const GIVEN_SNIPPET: Record<Lang, string> = {
  en: '::given\nm = 2 kg\n::find\nF — ?\n::solution\nF = m·g = 2 · 9.8 = 19.6 N\n::end\n',
  ru: '::dano\nm = 2 кг\n::naiti\nF — ?\n::reshenie\nF = m·g = 2 · 9,8 = 19,6 Н\n::end\n',
};

type PresetId = 'letter' | 'notes' | 'parse' | 'math' | 'physics';

const PRESETS: { id: PresetId; label: MessageKey; mode: Mode; paper: string; text: Record<Lang, string> }[] = [
  {
    id: 'letter',
    label: 'composer.presetLetter',
    mode: 'text',
    paper: 'lined',
    text: {
      en: 'Dear Sam,\n\nThank you for the postcard from the coast — it is pinned above my desk now. The weather here has finally turned, and the garden is full of late apples.\n\nWrite back soon,\nAlex',
      ru: 'Привет, Саша!\n\nСпасибо за открытку с моря — она теперь висит над моим столом. У нас наконец потеплело, а в саду поспели поздние яблоки.\n\nПиши скорее,\nМиша',
    },
  },
  {
    id: 'notes',
    label: 'composer.presetNotes',
    mode: 'text',
    paper: 'lined',
    text: {
      en: '# Photosynthesis\nPlants turn light energy into chemical energy stored in glucose.\nIt happens in chloroplasts, mainly in the leaves.\nInputs: water, carbon dioxide and light. Output: glucose and oxygen.',
      ru: '# Фотосинтез\nРастения превращают энергию света в химическую энергию глюкозы.\nПроцесс идёт в хлоропластах, в основном в листьях.\nНа входе вода, углекислый газ и свет, на выходе глюкоза и кислород.',
    },
  },
  {
    id: 'parse',
    label: 'composer.presetParse',
    mode: 'text',
    paper: 'lined',
    text: {
      en: '[u1:The old lighthouse|noun] [u2:guided] [dash:the ships] [dot:through the storm].\n[wave:Bright] [u1:stars] [u2:shone] [dot:above the bay].',
      ru: '[опр:Старый] [подл:маяк|сущ.] [сказ:освещал] [доп:путь кораблям] [обст:во время шторма].\nНад заливом [сказ:сияли] [опр:яркие] [подл:звёзды].',
    },
  },
  {
    id: 'math',
    label: 'composer.presetMath',
    mode: 'stem',
    paper: 'grid',
    text: {
      en: 'Solve the equation $x^2 - 5x + 6 = 0$.\n$D = 25 - 24 = 1$\n$x_1 = \\frac{5 + 1}{2} = 3$, $x_2 = \\frac{5 - 1}{2} = 2$\nAnswer: $x = 2$ or $x = 3$.',
      ru: 'Решите уравнение $x^2 - 5x + 6 = 0$.\n$D = 25 - 24 = 1$\n$x_1 = \\frac{5 + 1}{2} = 3$, $x_2 = \\frac{5 - 1}{2} = 2$\nОтвет: $x = 2$ или $x = 3$.',
    },
  },
  {
    id: 'physics',
    label: 'composer.presetPhysics',
    mode: 'stem',
    paper: 'grid',
    text: {
      en: 'A 2 kg body falls freely. Find the force of gravity.\n' + GIVEN_SNIPPET.en + 'Answer: 19.6 N.',
      ru: 'Тело массой 2 кг свободно падает. Найдите силу тяжести.\n' + GIVEN_SNIPPET.ru + 'Ответ: 19,6 Н.',
    },
  },
];

export function ComposerView({
  draft,
  setDraft,
  viewJob,
  setViewJob,
  onJobSubmitted,
}: {
  draft: Draft;
  setDraft: Dispatch<SetStateAction<Draft>>;
  viewJob: JobRecord | null;
  setViewJob: (j: JobRecord | null) => void;
  onJobSubmitted: (jobId: string) => void;
}) {
  const { t, tn, lang } = useI18n();
  const snack = useSnackbar();
  const activeId = useActiveJobId();
  const queued = useQueuedCount();
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const [papers, setPapers] = useState<PapersResponse | null>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);

  const patch = useCallback((p: Partial<Draft>) => setDraft((d) => ({ ...d, ...p })), [setDraft]);

  /* ---------- papers and the latest finished job ---------- */
  const loadPapers = useCallback(() => {
    api.listPapers().then(setPapers).catch(() => undefined);
  }, []);

  const loadLatest = useCallback(() => {
    api
      .listJobs('', 'done', 1)
      .then((xs) => {
        if (xs[0]) setViewJob(xs[0]);
      })
      .catch(() => undefined);
  }, [setViewJob]);

  useEffect(() => {
    loadPapers();
    if (!viewJob) loadLatest();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useStudioEvent((ev) => {
    if (ev.type === 'connected') {
      loadPapers();
      if (!viewJob) loadLatest();
    }
  });

  /* ---------- form helpers ---------- */
  const setMode = (mode: Mode) => {
    setDraft((d) => {
      const next: Draft = { ...d, mode };
      if (mode === 'stem' && d.paper === 'lined') next.paper = 'grid';
      if (mode === 'text' && d.paper === 'grid') next.paper = 'lined';
      return next;
    });
  };

  const insert = (snippet: string, selectFrom?: number, selectLen?: number) => {
    const ta = textRef.current;
    const text = draft.text_body;
    const start = ta ? ta.selectionStart : text.length;
    const end = ta ? ta.selectionEnd : text.length;
    const before = text.slice(0, start);
    const needsNl = snippet.endsWith('\n') && before.length > 0 && !before.endsWith('\n');
    const ins = (needsNl ? '\n' : '') + snippet;
    patch({ text_body: before + ins + text.slice(end) });
    requestAnimationFrame(() => {
      const el = textRef.current;
      if (!el) return;
      el.focus();
      const base = start + (needsNl ? 1 : 0);
      if (selectFrom != null && selectLen != null) el.setSelectionRange(base + selectFrom, base + selectFrom + selectLen);
      else el.setSelectionRange(base + snippet.length, base + snippet.length);
    });
  };

  const insertFormula = () => {
    const ph = t('composer.formulaPh');
    insert(`$${ph}$`, 1, ph.length);
  };
  const insertHeading = () => {
    const ph = t('composer.headingPh');
    insert(`# ${ph}\n`, 2, ph.length);
  };
  const insertGiven = () => insert(GIVEN_SNIPPET[lang]);

  const wrapMarkup = (id: MarkId, placeholder: string) => {
    const tag = markTag(id, lang);
    const ta = textRef.current;
    const text = draft.text_body;
    const start = ta ? ta.selectionStart : text.length;
    const end = ta ? ta.selectionEnd : text.length;
    const selected = text.slice(start, end).trim();
    const inner = selected || placeholder;
    const label = id === 'top' ? `|${t('mk.phLabel')}` : '';
    const wrapped = `[${tag}:${inner}${label}]`;
    patch({ text_body: text.slice(0, start) + wrapped + text.slice(end) });
    requestAnimationFrame(() => {
      const el = textRef.current;
      if (!el) return;
      el.focus();
      if (id === 'top') {
        const lStart = start + tag.length + 2 + inner.length + 1;
        el.setSelectionRange(lStart, lStart + t('mk.phLabel').length);
      } else if (selected) {
        el.setSelectionRange(start + wrapped.length, start + wrapped.length);
      } else {
        const pStart = start + tag.length + 2;
        el.setSelectionRange(pStart, pStart + placeholder.length);
      }
    });
  };

  const applyPreset = (id: PresetId) => {
    const p = PRESETS.find((x) => x.id === id);
    if (!p) return;
    setDraft((d) => ({ ...d, mode: p.mode, paper: p.paper, text_body: p.text[lang] }));
    snack.show(t('composer.presetApplied'));
  };

  const words = countWords(draft.text_body);
  const sheets = estimateSheets(draft.text_body);
  const paperIds = [...(papers?.builtin.map((p) => p.id) ?? BUILTIN_PAPERS), ...(papers?.custom.map((p) => p.id) ?? [])];
  const scannedAvailable = papers?.scanned_available ?? false;

  /* ---------- submit / cancel ---------- */
  const generate = async () => {
    if (!draft.text_body.trim()) {
      snack.show(t('composer.emptyText'), 'error');
      textRef.current?.focus();
      return;
    }
    setSubmitting(true);
    try {
      const job = await api.createJob({
        ...draft,
        title: draft.title.trim() || undefined,
        use_scanned_paper: draft.use_scanned_paper && scannedAvailable,
        source: 'ui',
      });
      onJobSubmitted(job.id);
      const current = liveStore.get().activeJobId;
      snack.show(current && current !== job.id ? t('composer.queuedSnack') : t('composer.startedSnack'), 'success');
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    if (!activeId) return;
    setCancelling(true);
    try {
      await api.cancelJob(activeId);
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setCancelling(false);
    }
  };

  const tab = panelOpen ? 0 : -1;

  return (
    <div className="ctor">
      {/* ---------------- left: form ---------------- */}
      <div className="ctor-form">
        <div className="ctor-head">
          <h1 className="t-headline">{t('composer.heading')}</h1>
        </div>

        <Segmented<Mode>
          block
          value={draft.mode}
          onChange={setMode}
          options={[
            { value: 'text', label: <>{t('mode.textLong')}<span className="seg-extra">{t('mode.textExtra')}</span></>, icon: <BookOpen size={17} /> },
            { value: 'stem', label: <>{t('mode.stemLong')}<span className="seg-extra">{t('mode.stemExtra')}</span></>, icon: <Calculator size={17} /> },
          ]}
        />

        <section className="section compact">
          <div className="field">
            <label>{t('composer.title')}</label>
            <input className="input sm" placeholder={t('composer.titlePh')} value={draft.title} onChange={(e) => patch({ title: e.target.value })} />
          </div>
        </section>

        {/* ---------- document text: grows to fill the remaining height ---------- */}
        <section className="section text-section">
          <div className="section-head">
            <span className="t-label">{t('composer.text')}</span>
            <span className="spacer" />
            <div className="text-tools">
              <button className="btn sm tonal" onClick={insertHeading} title={t('composer.headingTip')}>
                <Heading size={15} />
                {t('composer.heading2')}
              </button>
              <button className="btn sm tonal" onClick={insertFormula} title={t('composer.formulaTip')}>
                <Sigma size={15} />
                {t('composer.formula')}
              </button>
              <button className="btn sm tonal" onClick={insertGiven} title={t('composer.givenTip')}>
                <Table2 size={15} />
                {t('composer.givenBlock')}
              </button>
            </div>
          </div>
          {draft.mode === 'text' && (
            <div className="syn-chips" role="toolbar" aria-label={t('composer.markup')}>
              {MARKS.map((m) => {
                const tag = markTag(m.id, lang);
                return (
                  <button
                    key={m.id}
                    type="button"
                    className="syn-chip"
                    style={{ '--syn': m.hue } as CSSProperties}
                    onClick={() => wrapMarkup(m.id, t(m.ph))}
                    title={t(`mk.${m.id}Tip` as MessageKey, { tag })}
                  >
                    <SynGlyph kind={m.glyph} />
                    <span>{t(`mk.${m.id}` as MessageKey)}</span>
                  </button>
                );
              })}
            </div>
          )}
          <textarea
            ref={textRef}
            className="textarea grow"
            spellCheck
            lang={draft.language === 'auto' ? lang : draft.language}
            placeholder={draft.mode === 'stem' ? t('composer.phStem') : t('composer.phText')}
            value={draft.text_body}
            onChange={(e) => patch({ text_body: e.target.value })}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                void generate();
              }
            }}
          />
          <div className="text-meta">
            <span>
              {words} {tn('unit.word', words)}
            </span>
            <span>{t('composer.approxSheets', { n: sheets, unit: tn('unit.sheet', sheets) })}</span>
            <span className="spacer" />
            <span>{t('composer.shortcut')}</span>
          </div>
        </section>

        {/* ---------- collapsible header, paper and presets ---------- */}
        <section className={`params ${panelOpen ? 'open' : ''}`}>
          <button type="button" className="params-summary" onClick={() => setPanelOpen((v) => !v)} aria-expanded={panelOpen} title={t('composer.panelTip')}>
            <SlidersHorizontal size={17} className="params-icon" />
            <span className="params-pills">
              <span className="params-pill">{t('composer.panel')}</span>
              <span className="params-pill">{draft.show_header ? draft.author.trim() || draft.topic.trim() || t('composer.showHeader') : t('composer.noHeader')}</span>
              <span className="params-pill">
                {paperLabel(draft.paper)}
                {draft.use_scanned_paper && scannedAvailable ? t('paper.scannedShort') : ''}
              </span>
              <span className="params-pill">
                <span className="pen-dot" style={{ background: penColor(draft.pen), width: 10, height: 10 }} />
                {penLabel(draft.pen)}
              </span>
              {draft.engine === 'draft' && <span className="params-pill warn">{t('engine.draft')}</span>}
            </span>
            <span className="params-toggle">
              {panelOpen ? t('composer.collapse') : t('composer.edit')}
              <ChevronDown size={16} />
            </span>
          </button>
          <div className="params-body" aria-hidden={!panelOpen}>
            <div className="params-inner">
              {/* header */}
              <SwitchRow
                on={draft.show_header}
                onChange={(v) => patch({ show_header: v })}
                title={t('composer.showHeader')}
                subtitle={t('composer.showHeaderSub')}
              />
              {draft.show_header && (
                <>
                  <div className="grid-fields">
                    <div className="field">
                      <label>{t('composer.author')}</label>
                      <input className="input sm" placeholder={t('composer.authorPh')} value={draft.author} onChange={(e) => patch({ author: e.target.value })} tabIndex={tab} />
                    </div>
                    <div className="field">
                      <label>{t('composer.topic')}</label>
                      <input className="input sm" placeholder={t('composer.topicPh')} value={draft.topic} onChange={(e) => patch({ topic: e.target.value })} tabIndex={tab} />
                    </div>
                  </div>
                  <div className="grid-fields three">
                    <div className="field">
                      <label>{t('composer.subtitle')}</label>
                      <input className="input sm" placeholder={t('composer.subtitlePh')} value={draft.subtitle} onChange={(e) => patch({ subtitle: e.target.value })} tabIndex={tab} />
                    </div>
                    <div className="field">
                      <label>{t('composer.tag')}</label>
                      <input className="input sm" placeholder={t('composer.tagPh')} value={draft.tag} onChange={(e) => patch({ tag: e.target.value })} tabIndex={tab} />
                    </div>
                    <div className="field">
                      <label>{t('composer.date')}</label>
                      <input className="input sm" placeholder={t('composer.datePh')} value={draft.date_str} onChange={(e) => patch({ date_str: e.target.value })} tabIndex={tab} />
                    </div>
                  </div>
                </>
              )}

              {/* paper */}
              <span className="t-label">{t('paper.title')}</span>
              <div className="paper-picker" role="radiogroup" aria-label={t('paper.title')}>
                {paperIds.map((id) => (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={draft.paper === id}
                    className={`paper-opt ${draft.paper === id ? 'active' : ''}`}
                    onClick={() => patch({ paper: id })}
                    tabIndex={tab}
                    title={paperLabel(id)}
                  >
                    {panelOpen && <img src={api.paperPreviewUrl(id, 160)} alt="" loading="lazy" draggable={false} />}
                    <span>{paperLabel(id)}</span>
                  </button>
                ))}
              </div>
              <SwitchRow
                on={draft.use_scanned_paper && scannedAvailable}
                onChange={(v) => scannedAvailable && patch({ use_scanned_paper: v })}
                title={t('paper.scanned')}
                subtitle={scannedAvailable ? t('paper.scannedSub') : t('paper.scannedMissing')}
                icon={<ScanLine size={20} style={{ color: 'var(--md-primary)', flex: 'none' }} />}
              />

              {/* pen, language, engine, seed */}
              <div className="chips">
                {PEN_IDS.map((id) => (
                  <Chip key={id} small active={draft.pen === id} onClick={() => patch({ pen: id })}>
                    <span className="pen-dot" style={{ background: penColor(id) }} />
                    {penLabel(id)}
                  </Chip>
                ))}
              </div>
              <div className="grid-fields">
                <div className="field">
                  <label>{t('doclang.title')}</label>
                  <Segmented<DocLanguage>
                    block
                    size="sm"
                    value={draft.language}
                    onChange={(v) => patch({ language: v })}
                    options={[
                      { value: 'auto', label: t('doclang.auto') },
                      { value: 'en', label: 'EN' },
                      { value: 'ru', label: 'RU' },
                    ]}
                  />
                </div>
                <div className="field">
                  <label>{t('engine.title')}</label>
                  <Segmented<EngineKind>
                    block
                    size="sm"
                    value={draft.engine}
                    onChange={(v) => patch({ engine: v })}
                    options={[
                      { value: 'emuru', label: t('engine.emuru'), title: t('engine.emuruTip') },
                      { value: 'draft', label: t('engine.draft'), title: t('engine.draftTip') },
                    ]}
                  />
                </div>
              </div>
              <div className="field">
                <label>{t('composer.seed')}</label>
                <div className="seed-row" style={{ maxWidth: 220 }}>
                  <input
                    className="input sm mono"
                    aria-label={t('composer.seed')}
                    title={t('composer.seedTip')}
                    value={draft.seed}
                    inputMode="numeric"
                    tabIndex={tab}
                    onChange={(e) => patch({ seed: Number(e.target.value.replace(/\D/g, '').slice(0, 9)) || 0 })}
                  />
                  <button className="icon-btn sm tonal" onClick={() => patch({ seed: randomSeed() })} title={t('composer.randomSeed')} tabIndex={tab}>
                    <Dices size={17} />
                  </button>
                </div>
              </div>

              {/* presets */}
              <span className="t-label row" style={{ gap: 6 }} title={t('composer.presetsHint')}>
                <Wand2 size={14} />
                {t('composer.presets')}
              </span>
              <div className="chips">
                {PRESETS.map((p) => (
                  <Chip key={p.id} small onClick={() => applyPreset(p.id)} title={t('composer.presetsHint')}>
                    {p.mode === 'stem' ? <Calculator size={13} /> : <BookOpen size={13} />}
                    {t(p.label)}
                  </Chip>
                ))}
              </div>
            </div>
          </div>
        </section>

        <div className="ctor-actions">
          {activeId && (
            <div className="queue-strip">
              <LoaderCircle size={16} className="spin" />
              <span style={{ flex: 1 }}>{queued > 0 ? t('composer.runningQueued', { n: queued }) : t('composer.running')}</span>
              <button className="btn sm danger" onClick={cancel} disabled={cancelling}>
                {cancelling ? <LoaderCircle size={15} className="spin" /> : <Ban size={15} />}
                {t('live.cancel')}
              </button>
            </div>
          )}
          <div className="row" style={{ gap: 10 }}>
            <Chip active={draft.copy_to_downloads} onClick={() => patch({ copy_to_downloads: !draft.copy_to_downloads })} title={t('composer.toDownloadsTip')}>
              <Download size={15} />
              {t('composer.toDownloads')}
            </Chip>
            <button className="btn xl filled" style={{ flex: 1 }} onClick={generate} disabled={submitting}>
              {submitting ? <LoaderCircle size={22} className="spin" /> : <Sparkles size={22} />}
              {activeId ? t('composer.addToQueue') : t('composer.generate')}
            </button>
          </div>
        </div>
      </div>

      {/* ---------------- right: live sheet / viewer ---------------- */}
      <div className="ctor-stage">
        <div className="stage stage-dots">
          {activeId ? (
            <LiveSheet />
          ) : viewJob ? (
            <SheetViewer
              job={viewJob}
              headerExtra={
                <span className="row" style={{ gap: 6, minWidth: 0, flex: '0 1 auto' }}>
                  <span className={`badge ${viewJob.mode === 'stem' ? 'tertiary' : 'primary'}`}>{modeLabel(viewJob.mode)}</span>
                  <span className="ellipsis t-body-s" style={{ fontWeight: 600, maxWidth: 200 }} title={jobTitle(viewJob)}>
                    {jobTitle(viewJob)}
                  </span>
                </span>
              }
            />
          ) : (
            <Empty icon={<FileText size={30} />} title={t('composer.emptyStageTitle')}>
              {t('composer.emptyStageText')}
            </Empty>
          )}
        </div>
      </div>
    </div>
  );
}
