import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { CircleCheck, TriangleAlert, X } from 'lucide-react';
import { t } from '../i18n';

/* ---------- Snackbar ---------- */

type SnackKind = 'info' | 'success' | 'error';
interface Snack {
  id: number;
  text: string;
  kind: SnackKind;
}
interface SnackApi {
  show: (text: string, kind?: SnackKind) => void;
}

const SnackCtx = createContext<SnackApi>({ show: () => undefined });

export function SnackbarProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Snack[]>([]);
  const seq = useRef(0);

  const dismiss = useCallback((id: number) => {
    setItems((xs) => xs.filter((x) => x.id !== id));
  }, []);

  const show = useCallback(
    (text: string, kind: SnackKind = 'info') => {
      const id = ++seq.current;
      setItems((xs) => [...xs.slice(-2), { id, text, kind }]);
      window.setTimeout(() => dismiss(id), kind === 'error' ? 6500 : 4000);
    },
    [dismiss],
  );

  const api = useMemo(() => ({ show }), [show]);

  return (
    <SnackCtx.Provider value={api}>
      {children}
      <div className="snackbar-host" role="status" aria-live="polite">
        {items.map((s) => (
          <div key={s.id} className={`snackbar ${s.kind === 'error' ? 'error' : ''}`}>
            {s.kind === 'success' && <CircleCheck size={18} />}
            {s.kind === 'error' && <TriangleAlert size={18} />}
            <span style={{ flex: 1 }}>{s.text}</span>
            <button className="icon-btn sm" onClick={() => dismiss(s.id)} aria-label={t('common.close')}>
              <X size={16} />
            </button>
          </div>
        ))}
      </div>
    </SnackCtx.Provider>
  );
}

export function useSnackbar(): SnackApi {
  return useContext(SnackCtx);
}

/* ---------- Segmented buttons ---------- */

export interface SegOption<T extends string | number> {
  value: T;
  label: ReactNode;
  icon?: ReactNode;
  title?: string;
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  size,
  block,
}: {
  options: SegOption<T>[];
  value: T;
  onChange: (v: T) => void;
  size?: 'sm' | 'lg';
  block?: boolean;
}) {
  return (
    <div className={`seg ${size ?? ''} ${block ? 'block' : ''}`} role="radiogroup">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          title={o.title}
          className={`seg-btn ${o.value === value ? 'active' : ''}`}
          onClick={() => onChange(o.value)}
        >
          {o.icon}
          <span>{o.label}</span>
        </button>
      ))}
    </div>
  );
}

/* ---------- Chip ---------- */

export function Chip({
  active,
  onClick,
  children,
  small,
  title,
}: {
  active?: boolean;
  onClick?: () => void;
  children: ReactNode;
  small?: boolean;
  title?: string;
}) {
  return (
    <button type="button" title={title} className={`chip ${active ? 'active' : ''} ${small ? 'sm' : ''}`} onClick={onClick}>
      {children}
    </button>
  );
}

/* ---------- Switch ---------- */

export function Switch({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label?: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      className={`switch ${on ? 'on' : ''}`}
      onClick={(e) => {
        e.stopPropagation();
        onChange(!on);
      }}
    >
      <span className="thumb">
        {on && (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M5 12.5l4.5 4.5L19 7.5" />
          </svg>
        )}
      </span>
    </button>
  );
}

export function SwitchRow({
  on,
  onChange,
  title,
  subtitle,
  icon,
}: {
  on: boolean;
  onChange: (v: boolean) => void;
  title: string;
  subtitle?: string;
  icon?: ReactNode;
}) {
  return (
    <div className="switch-row" onClick={() => onChange(!on)} role="presentation">
      {icon}
      <div className="sr-text">
        <div className="sr-title">{title}</div>
        {subtitle && <div className="sr-sub">{subtitle}</div>}
      </div>
      <Switch on={on} onChange={onChange} label={title} />
    </div>
  );
}

/* ---------- Progress ---------- */

export function Progress({
  value,
  thin,
  tone,
  indeterminate,
}: {
  value: number;
  thin?: boolean;
  tone?: 'warn' | 'hot';
  indeterminate?: boolean;
}) {
  const v = Math.max(0, Math.min(100, value));
  return (
    <div
      className={`progress ${thin ? 'thin' : ''} ${tone ?? ''} ${indeterminate ? 'indeterminate' : ''}`}
      role="progressbar"
      aria-valuenow={Math.round(v)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <div className="bar" style={{ width: `${v}%` }} />
    </div>
  );
}

/* ---------- Empty ---------- */

export function Empty({ icon, title, children }: { icon: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <div className="empty-icon">{icon}</div>
      <div className="t-title" style={{ color: 'var(--md-on-surface)' }}>
        {title}
      </div>
      {children && <div style={{ maxWidth: 380, fontSize: 13 }}>{children}</div>}
    </div>
  );
}

/* ---------- Two-step confirm button ---------- */

export function useConfirm(timeoutMs = 2600) {
  const [armed, setArmed] = useState<string | number | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const arm = useCallback(
    (key: string | number) => {
      setArmed(key);
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setArmed(null), timeoutMs);
    },
    [timeoutMs],
  );
  const reset = useCallback(() => {
    window.clearTimeout(timer.current);
    setArmed(null);
  }, []);
  return { armed, arm, reset };
}

/* ---------- Clipboard ---------- */

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }
}

/* ---------- Rich text: renders <b>…</b> from translated strings without raw HTML ---------- */

export function RichText({ text }: { text: string }) {
  const parts = text.split(/(<b>.*?<\/b>)/g).filter(Boolean);
  return (
    <>
      {parts.map((p, i) => (p.startsWith('<b>') ? <b key={i}>{p.slice(3, -4)}</b> : <span key={i}>{p}</span>))}
    </>
  );
}
