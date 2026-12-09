import { useEffect, useSyncExternalStore } from 'react';
import type { ReactNode } from 'react';
import en from './en';
import type { MessageKey } from './en';
import ru from './ru';

export type Lang = 'en' | 'ru';
export type { MessageKey };
export type Vars = Record<string, string | number>;

const DICTS: Record<Lang, Record<MessageKey, string>> = { en, ru };
const LANG_KEY = 'hs.lang';

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved === 'en' || saved === 'ru') return saved;
  } catch {
    // storage may be unavailable
  }
  return typeof navigator !== 'undefined' && /^ru\b/i.test(navigator.language) ? 'ru' : 'en';
}

let current: Lang = initialLang();
const listeners = new Set<() => void>();

export function getLang(): Lang {
  return current;
}

export function setLang(lang: Lang): void {
  if (lang !== 'en' && lang !== 'ru') return;
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // ignore
  }
  if (lang === current) return;
  current = lang;
  document.documentElement.lang = lang;
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => {
    listeners.delete(l);
  };
}

/** Translate `key` in the current language, replacing `{name}` placeholders with `vars`. */
export function t(key: MessageKey, vars?: Vars): string {
  const raw = DICTS[current][key] ?? DICTS.en[key] ?? key;
  if (!vars) return raw;
  return raw.replace(/\{(\w+)\}/g, (m, name: string) => (name in vars ? String(vars[name]) : m));
}

/** Plural form for unit keys with `_one` / `_few` / `_many` suffixes (e.g. `unit.sheet`). */
export function tn(base: 'unit.sheet' | 'unit.word' | 'unit.stroke', n: number): string {
  let form: 'one' | 'few' | 'many';
  if (current === 'ru') {
    const a = Math.abs(n) % 100;
    const b = a % 10;
    form = a > 10 && a < 20 ? 'many' : b === 1 ? 'one' : b > 1 && b < 5 ? 'few' : 'many';
  } else {
    form = Math.abs(n) === 1 ? 'one' : 'many';
  }
  return t(`${base}_${form}` as MessageKey);
}

/** Subscribe a component to language changes. */
export function useI18n() {
  const lang = useSyncExternalStore(subscribe, getLang);
  return { lang, setLang, t, tn };
}

/** Keeps `<html lang>` in sync; the language itself lives in a tiny external store. */
export function I18nProvider({ children }: { children: ReactNode }) {
  const { lang } = useI18n();
  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);
  return <>{children}</>;
}
