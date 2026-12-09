import type { DocLanguage, DocMode, EngineKind, JobRecord, PaperId, PenColor, StudioSettings } from '../api/types';
import { getLang, t } from '../i18n';
import type { MessageKey } from '../i18n';

export type Mode = DocMode;
export type Pen = PenColor;
export type ThemeMode = StudioSettings['theme_mode'];
export type Accent = StudioSettings['theme_accent'];

export const BUILTIN_PAPERS: PaperId[] = ['lined', 'grid', 'dotgrid', 'blank', 'oblique'];

export function modeLabel(mode: Mode | string): string {
  return mode === 'stem' ? t('mode.stem') : t('mode.text');
}

export function engineLabel(engine: EngineKind | string | undefined): string {
  return engine === 'draft' ? t('engine.draft') : t('engine.emuru');
}

export function docLangLabel(lang: DocLanguage | string | undefined): string {
  if (lang === 'en') return t('doclang.en');
  if (lang === 'ru') return t('doclang.ru');
  return t('doclang.auto');
}

export function paperLabel(id: PaperId | string): string {
  if (BUILTIN_PAPERS.includes(id)) return t(`paper.${id}` as MessageKey);
  if (id.startsWith('custom:')) return t('paper.custom', { name: id.slice(7).replace(/\.[a-z0-9]+$/i, '') });
  return id;
}

export const PEN_IDS: Pen[] = ['black', 'dark_blue', 'blue'];

export function penColor(id: Pen | string): string {
  return `var(--pen-${id})`;
}

export function penLabel(id: Pen | string): string {
  return PEN_IDS.includes(id as Pen) ? t(`pen.${id}` as MessageKey) : id;
}

export const ISSUE_CATEGORY_IDS = ['letter', 'ink', 'layout', 'spelling', 'other'] as const;

export function categoryLabel(id: string): string {
  return (ISSUE_CATEGORY_IDS as readonly string[]).includes(id) ? t(`cat.${id}` as MessageKey) : id;
}

const STAGES = ['queued', 'loading_model', 'rendering', 'header', 'compositing', 'done', 'failed', 'cancelled'];

export function stageLabel(stage: string | undefined | null): string {
  if (!stage) return t('stage.preparing');
  return STAGES.includes(stage) ? t(`stage.${stage}` as MessageKey) : stage;
}

export function statusLabel(status: string): string {
  return ['queued', 'running', 'done', 'failed', 'cancelled'].includes(status) ? t(`status.${status}` as MessageKey) : status;
}

export const ACCENTS: { id: Accent; light: string; dark: string }[] = [
  { id: 'indigo', light: '#4355b9', dark: '#dee0ff' },
  { id: 'emerald', light: '#006c4c', dark: '#89f8c7' },
  { id: 'terracotta', light: '#9c4323', dark: '#ffdbcf' },
  { id: 'plum', light: '#8b418f', dark: '#ffd6fb' },
];

export const AUTO_UNLOAD_MINUTES = [0, 5, 15, 30];

export function autoUnloadLabel(v: number): string {
  return v === 0 ? t('unload.off') : t('unload.min', { n: v });
}

/* ---------- formatting ---------- */

export function fmtDuration(sec: number | null | undefined): string {
  if (sec == null || !isFinite(sec) || sec < 0) return '—';
  const s = Math.round(sec);
  if (s < 60) return t('dur.s', { s });
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m < 60) return r ? t('dur.ms', { m, s: r }) : t('dur.m', { m });
  return t('dur.hm', { h: Math.floor(m / 60), m: m % 60 });
}

export function fmtClock(sec: number | null | undefined): string {
  if (sec == null || !isFinite(sec) || sec < 0) return '—:—';
  const s = Math.round(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

const formatters = new Map<string, Intl.DateTimeFormat>();

function formatter(kind: 'dt' | 'day'): Intl.DateTimeFormat {
  const locale = getLang() === 'ru' ? 'ru-RU' : 'en-GB';
  const key = `${locale}|${kind}`;
  let f = formatters.get(key);
  if (!f) {
    f =
      kind === 'dt'
        ? new Intl.DateTimeFormat(locale, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
        : new Intl.DateTimeFormat(locale, { day: 'numeric', month: 'short', year: 'numeric' });
    formatters.set(key, f);
  }
  return f;
}

const toMs = (ts: number) => (ts > 1e12 ? ts : ts * 1000);

export function fmtDate(ts: number | null | undefined): string {
  return ts ? formatter('dt').format(new Date(toMs(ts))) : '—';
}

export function fmtDay(ts: number | null | undefined): string {
  return ts ? formatter('day').format(new Date(toMs(ts))) : '—';
}

export function fmtGb(mb: number | null | undefined): string {
  return ((mb ?? 0) / 1024).toFixed(1);
}

export function fmtMb(mb: number | null | undefined): string {
  const v = mb ?? 0;
  return v >= 1024 ? t('size.gb', { v: (v / 1024).toFixed(2) }) : t('size.mb', { v: Math.round(v) });
}

export function todayStr(): string {
  const d = new Date();
  return `${String(d.getDate()).padStart(2, '0')}.${String(d.getMonth() + 1).padStart(2, '0')}.${d.getFullYear()}`;
}

export function randomSeed(): number {
  return Math.floor(Math.random() * 900000) + 100000;
}

const BLOCK_DIRECTIVE = /^::(given|find|solution|end|dano|naiti|reshenie)\s*$/i;

export function countWords(text: string): number {
  const m = text
    .split('\n')
    .filter((l) => !BLOCK_DIRECTIVE.test(l.trim()))
    .join('\n')
    .replace(/\[[^\]:|]+:([^\]|]*)(\|[^\]]*)?\]/g, '$1')
    .match(/[\p{L}\p{N}]+(?:[-'][\p{L}\p{N}]+)*/gu);
  return m ? m.length : 0;
}

/** Rough estimate of resulting sheets: ~46 chars per handwritten line, ~22 lines per sheet. */
export function estimateSheets(text: string): number {
  let total = 0;
  for (const raw of text.split('\n')) {
    const l = raw.trim();
    if (!l) {
      total += 0.6;
      continue;
    }
    if (BLOCK_DIRECTIVE.test(l)) continue;
    const hasMath = /\$[^$]+\$/.test(l);
    total += Math.max(1, Math.ceil(l.length / 46)) * (hasMath ? 1.4 : 1);
  }
  if (total === 0) return 0;
  return Math.max(1, Math.ceil(total / 22));
}

export function jobTitle(job: Pick<JobRecord, 'title' | 'topic'>): string {
  return job.title || job.topic || t('common.untitled');
}

export function errorText(e: unknown): string {
  if (e instanceof Error) {
    if (e.message === 'network' || /Failed to fetch|NetworkError|Load failed/i.test(e.message)) return t('common.backendDown');
    return e.message;
  }
  return String(e);
}
