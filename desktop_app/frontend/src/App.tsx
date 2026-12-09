import { useCallback, useEffect, useRef, useState } from 'react';
import type { SetStateAction } from 'react';
import { api } from './api/client';
import type { JobRecord, StudioSettings } from './api/types';
import { NavigationRail } from './components/NavigationRail';
import type { Tab } from './components/NavigationRail';
import { SnackbarProvider, useSnackbar } from './components/ui';
import { startStudioEvents, useStudioEvent } from './hooks/useStudioEvents';
import { I18nProvider, getLang, setLang, useI18n } from './i18n';
import type { Lang } from './i18n';
import { draftFromJob, emptyDraft, loadSavedDraft, saveDraft } from './lib/draft';
import type { Draft } from './lib/draft';
import { errorText, fmtDuration } from './lib/labels';
import { ComposerView } from './views/ComposerView';
import { GpuModelsView } from './views/GpuModelsView';
import { HistoryView } from './views/HistoryView';
import { IssuesView } from './views/IssuesView';
import { SettingsView } from './views/SettingsView';

const THEME_KEY = 'hs.theme';
const TABS: Tab[] = ['composer', 'history', 'issues', 'gpu', 'settings'];

export function applyTheme(mode: StudioSettings['theme_mode'], accent: StudioSettings['theme_accent']) {
  const el = document.documentElement;
  el.dataset.theme = mode;
  el.dataset.accent = accent;
  try {
    localStorage.setItem(THEME_KEY, JSON.stringify({ mode, accent }));
  } catch {
    // storage may be unavailable
  }
}

export function restoreTheme() {
  let mode: StudioSettings['theme_mode'] = 'light';
  let accent: StudioSettings['theme_accent'] = 'indigo';
  try {
    const raw = localStorage.getItem(THEME_KEY);
    if (raw) {
      const t = JSON.parse(raw) as { mode?: string; accent?: string };
      if (t.mode === 'dark' || t.mode === 'light') mode = t.mode;
      if (t.accent === 'indigo' || t.accent === 'emerald' || t.accent === 'terracotta' || t.accent === 'plum') accent = t.accent;
    } else if (window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
      mode = 'dark';
    }
  } catch {
    // ignore
  }
  document.documentElement.dataset.theme = mode;
  document.documentElement.dataset.accent = accent;
}

function Studio() {
  const { t, tn } = useI18n();
  const snack = useSnackbar();
  const [tab, setTab] = useState<Tab>('composer');
  const [settings, setSettings] = useState<StudioSettings | null>(null);
  const initialSavedDraftRef = useRef<Partial<Draft> | null | undefined>(undefined);
  if (initialSavedDraftRef.current === undefined) {
    initialSavedDraftRef.current = loadSavedDraft();
  }
  const [draft, setDraftRaw] = useState<Draft>(() => ({ ...emptyDraft(), ...(initialSavedDraftRef.current ?? {}) }));
  const [viewJob, setViewJob] = useState<JobRecord | null>(null);
  const [historyFocus, setHistoryFocus] = useState<string | null>(null);
  const [openIssues, setOpenIssues] = useState(0);
  const draftSeeded = useRef(false);
  const touchedDraftKeys = useRef<Set<keyof Draft>>(new Set());
  const myJobsRef = useRef<Set<string>>(new Set());

  const setDraft = useCallback((action: SetStateAction<Draft>) => {
    setDraftRaw((prev) => {
      const next = typeof action === 'function' ? action(prev) : action;
      for (const k of Object.keys(next) as (keyof Draft)[]) {
        if (next[k] !== prev[k]) touchedDraftKeys.current.add(k);
      }
      return next;
    });
  }, []);

  const trackSubmittedJob = useCallback((jobId: string) => {
    myJobsRef.current.add(jobId);
  }, []);

  useEffect(() => {
    startStudioEvents();
  }, []);

  /* ---------- settings (retry while the backend is starting) ---------- */
  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const load = () => {
      api
        .getSettings()
        .then((s) => {
          if (!alive) return;
          setSettings(s);
          applyTheme(s.theme_mode, s.theme_accent);
          if (s.ui_language === 'en' || s.ui_language === 'ru') setLang(s.ui_language);
          if (!draftSeeded.current) {
            draftSeeded.current = true;
            const saved = initialSavedDraftRef.current;
            setDraftRaw((d) => {
              const base = emptyDraft(s);
              const merged = { ...d };
              for (const k of Object.keys(base) as (keyof Draft)[]) {
                if (k === 'seed') continue;
                const hadSaved = saved != null && Object.prototype.hasOwnProperty.call(saved, k) && saved[k] !== undefined;
                if (!hadSaved && !touchedDraftKeys.current.has(k)) {
                  (merged as Record<string, unknown>)[k] = base[k];
                }
              }
              return merged;
            });
          }
        })
        .catch(() => {
          if (alive) timer = window.setTimeout(load, 2500);
        });
    };
    load();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, []);

  const updateSettings = useCallback(
    (patch: Partial<StudioSettings>) => {
      setSettings((prev) => (prev ? { ...prev, ...patch } : prev));
      if (patch.theme_mode || patch.theme_accent) {
        const el = document.documentElement;
        applyTheme(patch.theme_mode ?? (el.dataset.theme as StudioSettings['theme_mode']), patch.theme_accent ?? (el.dataset.accent as StudioSettings['theme_accent']));
      }
      if (patch.auto_copy_downloads !== undefined) setDraft((d) => ({ ...d, copy_to_downloads: !!patch.auto_copy_downloads }));
      api
        .updateSettings(patch)
        .then((s) => setSettings(s))
        .catch((err) => snack.show(t('common.settingsNotSaved', { error: errorText(err) }), 'error'));
    },
    [snack],
  );

  const changeLanguage = useCallback(
    (lang: Lang) => {
      if (lang === getLang()) return;
      setLang(lang);
      updateSettings({ ui_language: lang });
    },
    [updateSettings],
  );

  /* ---------- autosave the draft ---------- */
  useEffect(() => {
    if (!draftSeeded.current && initialSavedDraftRef.current == null && touchedDraftKeys.current.size === 0) {
      return;
    }
    const id = window.setTimeout(() => saveDraft(draft), 400);
    return () => window.clearTimeout(id);
  }, [draft]);

  /* ---------- open issues badge & background job lifecycle ---------- */
  const refreshIssueCount = useCallback(() => {
    api
      .listIssues('open')
      .then((xs) => setOpenIssues(xs.length))
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    refreshIssueCount();
  }, [refreshIssueCount]);

  useStudioEvent((ev) => {
    if (ev.type === 'issue_created' || ev.type === 'connected') refreshIssueCount();
    switch (ev.type) {
      case 'connected':
        if (myJobsRef.current.size > 0) {
          for (const jid of Array.from(myJobsRef.current)) {
            api
              .getJob(jid)
              .then((job) => {
                if (!myJobsRef.current.has(jid)) return;
                if (job.status === 'done') {
                  setViewJob(job);
                  const n = job.page_count;
                  snack.show(t('composer.doneSnack', { n, unit: tn('unit.sheet', n), time: fmtDuration(job.duration_sec) }), 'success');
                  myJobsRef.current.delete(jid);
                } else if (job.status === 'failed') {
                  snack.show(t('composer.failedSnack', { error: job.error_msg || '' }), 'error');
                  myJobsRef.current.delete(jid);
                } else if (job.status === 'cancelled') {
                  snack.show(t('composer.cancelledSnack'));
                  myJobsRef.current.delete(jid);
                }
              })
              .catch(() => undefined);
          }
        }
        break;
      case 'job_done':
        setViewJob(ev.job);
        if (myJobsRef.current.has(ev.job_id)) {
          const n = ev.job.page_count;
          snack.show(t('composer.doneSnack', { n, unit: tn('unit.sheet', n), time: fmtDuration(ev.job.duration_sec) }), 'success');
        }
        myJobsRef.current.delete(ev.job_id);
        break;
      case 'job_failed':
        if (myJobsRef.current.has(ev.job_id)) snack.show(t('composer.failedSnack', { error: ev.error }), 'error');
        myJobsRef.current.delete(ev.job_id);
        break;
      case 'job_cancelled':
        if (myJobsRef.current.has(ev.job_id)) snack.show(t('composer.cancelledSnack'));
        myJobsRef.current.delete(ev.job_id);
        break;
      default:
        break;
    }
  });

  /* ---------- Ctrl+1..5 switches sections ---------- */
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const n = Number(e.key);
      if (n >= 1 && n <= TABS.length) {
        e.preventDefault();
        setTab(TABS[n - 1]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const loadToComposer = useCallback(
    (job: JobRecord) => {
      setDraft((d) => draftFromJob(job, d));
      setTab('composer');
      snack.show(t('common.loadedToComposer'), 'success');
    },
    [snack],
  );

  const openJob = useCallback((jobId: string) => {
    setHistoryFocus(jobId);
    setTab('history');
  }, []);

  const consumeFocus = useCallback(() => setHistoryFocus(null), []);

  return (
    <div className="app">
      <NavigationRail tab={tab} onTab={setTab} openIssues={openIssues} onLanguage={changeLanguage} />
      <main className="main">
        <div className="view" key={tab}>
          {tab === 'composer' && (
            <ComposerView
              draft={draft}
              setDraft={setDraft}
              viewJob={viewJob}
              setViewJob={setViewJob}
              onJobSubmitted={trackSubmittedJob}
            />
          )}
          {tab === 'history' && <HistoryView focusJobId={historyFocus} onFocusConsumed={consumeFocus} onLoadToComposer={loadToComposer} />}
          {tab === 'issues' && <IssuesView onOpenJob={openJob} onCountsChanged={refreshIssueCount} />}
          {tab === 'gpu' && <GpuModelsView settings={settings} onSettings={updateSettings} />}
          {tab === 'settings' && <SettingsView settings={settings} onSettings={updateSettings} onLanguage={changeLanguage} />}
        </div>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <I18nProvider>
      <SnackbarProvider>
        <Studio />
      </SnackbarProvider>
    </I18nProvider>
  );
}
