import type { CreateJobPayload, JobRecord, StudioSettings } from '../api/types';
import { randomSeed, todayStr } from './labels';

export type Draft = CreateJobPayload & { title: string; engine: NonNullable<CreateJobPayload['engine']>; copy_to_downloads: boolean };

const DRAFT_KEY = 'hs.draft';

export function emptyDraft(s?: StudioSettings | null): Draft {
  return {
    title: '',
    mode: s?.default_mode ?? 'text',
    engine: 'emuru',
    paper: s?.default_paper ?? 'lined',
    use_scanned_paper: s?.default_use_scanned_paper ?? false,
    pen: s?.default_pen ?? 'dark_blue',
    language: s?.default_language ?? 'auto',
    show_header: s?.default_show_header ?? false,
    author: s?.default_author ?? '',
    topic: '',
    subtitle: '',
    tag: '',
    date_str: todayStr(),
    text_body: '',
    seed: randomSeed(),
    copy_to_downloads: s?.auto_copy_downloads ?? false,
  };
}

export function draftFromJob(job: JobRecord, prev: Draft): Draft {
  return {
    ...prev,
    title: job.title,
    mode: job.mode,
    engine: job.engine ?? 'emuru',
    paper: job.paper,
    use_scanned_paper: job.use_scanned_paper,
    pen: job.pen,
    language: job.language ?? 'auto',
    show_header: job.show_header,
    author: job.author,
    topic: job.topic,
    subtitle: job.subtitle,
    tag: job.tag,
    date_str: job.date_str || prev.date_str,
    text_body: job.text_body,
    seed: job.seed,
  };
}

/** Restore the autosaved draft (text and options survive restarts). */
export function loadSavedDraft(): Partial<Draft> | null {
  try {
    const raw = localStorage.getItem(DRAFT_KEY);
    return raw ? (JSON.parse(raw) as Partial<Draft>) : null;
  } catch {
    return null;
  }
}

export function saveDraft(d: Draft): void {
  try {
    localStorage.setItem(DRAFT_KEY, JSON.stringify(d));
  } catch {
    // storage may be unavailable
  }
}
