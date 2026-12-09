import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, ReactNode } from 'react';
import {
  Check,
  Download,
  Eye,
  EyeOff,
  FileText,
  FolderOpen,
  ImageOff,
  LoaderCircle,
  Maximize,
  Pencil,
  RotateCcw,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api, assetUrl } from '../api/client';
import type { IssueRecord, JobRecord } from '../api/types';
import { useStudioEvent } from '../hooks/useStudioEvents';
import { useI18n } from '../i18n';
import { ISSUE_CATEGORY_IDS, categoryLabel, errorText } from '../lib/labels';
import { Chip, Empty, useSnackbar } from './ui';

type Zoom = 'fit' | number;
type Pt = [number, number];
type PagePencilDraft = { strokes: Pt[][]; note: string; category: string; panelOpen: boolean };

const PRESETS: number[] = [0.75, 1, 1.5, 2, 3, 4];
const MIN_ZOOM = 0.3;
const MAX_ZOOM = 5;
const MIN_STEP = 0.0018; // minimal normalized distance between recorded points

function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v));
}
function round5(v: number) {
  return Math.round(v * 100000) / 100000;
}

export function SheetViewer({ job, headerExtra }: { job: JobRecord; headerExtra?: ReactNode }) {
  const { t, tn } = useI18n();
  const snack = useSnackbar();
  const pages = job.pages ?? [];

  const [pageIdx, setPageIdx] = useState(0);
  const [zoom, setZoom] = useState<Zoom>('fit');
  const [zoomMenu, setZoomMenu] = useState(false);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const [loaded, setLoaded] = useState(false);
  const [imgError, setImgError] = useState(false);

  const [pencil, setPencil] = useState(false);
  const [strokeCount, setStrokeCount] = useState(0);
  const [panelOpen, setPanelOpen] = useState(false);
  const [category, setCategory] = useState('letter');
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);

  const [issues, setIssues] = useState<IssueRecord[]>([]);
  const [showMarkers, setShowMarkers] = useState(true);
  const [spacePan, setSpacePan] = useState(false);
  const [panning, setPanning] = useState(false);

  const scrollRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const strokesRef = useRef<Pt[][]>([]);
  const currentRef = useRef<Pt[] | null>(null);
  const rafRef = useRef<number>(0);
  const anchorRef = useRef<{ u: number; v: number; mx: number; my: number } | null>(null);
  const panRef = useRef<{ id: number; startX: number; startY: number; scrollLeft: number; scrollTop: number; moved: boolean } | null>(null);
  const pageDraftsRef = useRef<Map<number, PagePencilDraft>>(new Map());
  const activePageRef = useRef<number>(0);
  const noteRef = useRef(note);
  const categoryRef = useRef(category);
  const panelOpenRef = useRef(panelOpen);
  noteRef.current = note;
  categoryRef.current = category;
  panelOpenRef.current = panelOpen;

  /* ---------- reset on job / page change ---------- */
  const clearCanvasOnly = useCallback(() => {
    strokesRef.current = [];
    currentRef.current = null;
    setStrokeCount(0);
    setPanelOpen(false);
    setNote('');
    const c = canvasRef.current;
    if (c) c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
  }, []);

  const clearStrokes = useCallback(() => {
    pageDraftsRef.current.delete(activePageRef.current);
    clearCanvasOnly();
  }, [clearCanvasOnly]);

  const switchPage = useCallback((nextIdx: number) => {
    const prevIdx = activePageRef.current;
    if (nextIdx === prevIdx) return;
    if (strokesRef.current.length > 0) {
      pageDraftsRef.current.set(prevIdx, {
        strokes: strokesRef.current.map((s) => [...s]),
        note: noteRef.current,
        category: categoryRef.current,
        panelOpen: panelOpenRef.current,
      });
    } else {
      pageDraftsRef.current.delete(prevIdx);
    }
    setPageIdx(nextIdx);
  }, []);

  useEffect(() => {
    pageDraftsRef.current.clear();
    activePageRef.current = 0;
    setPageIdx(0);
    setZoom('fit');
    clearCanvasOnly();
  }, [job.id, clearCanvasOnly]);

  useEffect(() => {
    if (pageIdx > 0 && pageIdx >= pages.length) switchPage(Math.max(0, pages.length - 1));
  }, [pages.length, pageIdx, switchPage]);

  /* ---------- issues for this job ---------- */
  useEffect(() => {
    let alive = true;
    setIssues(job.issues ?? []);
    api
      .listIssues('', job.id)
      .then((xs) => alive && setIssues(xs))
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [job.id]);

  useStudioEvent((ev) => {
    if (ev.type === 'issue_created' && ev.issue.job_id === job.id) {
      setIssues((xs) => (xs.some((x) => x.id === ev.issue.id) ? xs : [ev.issue, ...xs]));
    }
  });

  const pageIssues = useMemo(
    () => issues.filter((i) => i.page_num === pageIdx + 1 && i.status !== 'ignored'),
    [issues, pageIdx],
  );

  /* ---------- container size ---------- */
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setBox({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  const aspect = natural ? natural.h / natural.w : 1.4142;
  const availW = Math.max(220, box.w - 48);
  const availH = Math.max(220, box.h - 24 - 96);
  const fitWidth = Math.min(availW, availH / aspect);
  const baseWidth = availW; // 100% == fit to width
  const width = zoom === 'fit' ? fitWidth : baseWidth * zoom;
  const effZoom = width / baseWidth;

  const zoomRef = useRef({ effZoom, width, pending: effZoom });
  zoomRef.current.effZoom = effZoom;
  zoomRef.current.width = width;
  zoomRef.current.pending = effZoom;

  const captureAnchor = useCallback((clientX?: number, clientY?: number) => {
    const el = scrollRef.current;
    const frame = frameRef.current;
    if (!el || !frame) return;
    const sr = el.getBoundingClientRect();
    const fr = frame.getBoundingClientRect();
    const cx = clientX ?? sr.left + sr.width / 2;
    const cy = clientY ?? sr.top + sr.height / 2;
    anchorRef.current = {
      u: (cx - fr.left) / Math.max(1, fr.width),
      v: (cy - fr.top) / Math.max(1, fr.height),
      mx: cx - sr.left,
      my: cy - sr.top,
    };
  }, []);

  const applyZoom = useCallback(
    (next: Zoom, clientX?: number, clientY?: number) => {
      if (next === 'fit') {
        anchorRef.current = null;
        setZoom('fit');
        requestAnimationFrame(() => {
          const el = scrollRef.current;
          if (el) {
            el.scrollLeft = 0;
            el.scrollTop = 0;
          }
        });
        return;
      }
      const clamped = Math.round(clamp(next, MIN_ZOOM, MAX_ZOOM) * 1000) / 1000;
      if (Math.abs(clamped - zoomRef.current.effZoom) < 0.0005) return;
      captureAnchor(clientX, clientY);
      zoomRef.current.pending = clamped;
      setZoom(clamped);
    },
    [captureAnchor],
  );

  /* keep the exact sheet point (u, v) glued to screen position (mx, my) after zoom */
  useLayoutEffect(() => {
    const a = anchorRef.current;
    const el = scrollRef.current;
    const frame = frameRef.current;
    if (!a || !el || !frame) return;
    anchorRef.current = null;
    const sr = el.getBoundingClientRect();
    const fr = frame.getBoundingClientRect();
    const curX = fr.left + a.u * fr.width;
    const curY = fr.top + a.v * fr.height;
    el.scrollLeft += curX - (sr.left + a.mx);
    el.scrollTop += curY - (sr.top + a.my);
  }, [width]);

  /* ---------- non-passive Ctrl+wheel zoom anchored to cursor ---------- */
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0022);
      const next = clamp(zoomRef.current.pending * factor, MIN_ZOOM, MAX_ZOOM);
      const rounded = Math.round(next * 1000) / 1000;
      if (Math.abs(rounded - zoomRef.current.pending) < 0.0005) return;
      captureAnchor(e.clientX, e.clientY);
      zoomRef.current.pending = rounded;
      setZoom(rounded);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [captureAnchor]);

  /* ---------- Space key temporary hand-pan (works even in pencil mode) ---------- */
  useEffect(() => {
    const isTyping = (t: EventTarget | null) =>
      t instanceof HTMLElement && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !e.repeat && !isTyping(e.target)) {
        e.preventDefault();
        setSpacePan(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpacePan(false);
    };
    const onBlur = () => setSpacePan(false);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  const stepZoom = (dir: 1 | -1) => {
    const cur = effZoom;
    const steps = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5];
    const next = dir > 0 ? steps.find((s) => s > cur + 0.01) ?? MAX_ZOOM : [...steps].reverse().find((s) => s < cur - 0.01) ?? 0.5;
    applyZoom(next);
  };

  /* ---------- drag-to-pan on scroll container ---------- */
  const onScrollPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const el = scrollRef.current;
    if (!el) return;
    const canLeftPan = (!pencil || spacePan) && e.button === 0;
    const canMiddlePan = e.button === 1;
    if (!canLeftPan && !canMiddlePan) return;
    if (e.target instanceof HTMLElement && e.target.closest('button, input, .badge')) return;
    if (canMiddlePan) e.preventDefault();
    panRef.current = {
      id: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      scrollLeft: el.scrollLeft,
      scrollTop: el.scrollTop,
      moved: false,
    };
    el.setPointerCapture(e.pointerId);
    setPanning(true);
  };

  const onScrollPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const p = panRef.current;
    const el = scrollRef.current;
    if (!p || !el || p.id !== e.pointerId) return;
    const dx = e.clientX - p.startX;
    const dy = e.clientY - p.startY;
    if (!p.moved && Math.hypot(dx, dy) > 3) p.moved = true;
    el.scrollLeft = p.scrollLeft - dx;
    el.scrollTop = p.scrollTop - dy;
  };

  const endPan = (e: ReactPointerEvent<HTMLDivElement>) => {
    const p = panRef.current;
    const el = scrollRef.current;
    if (!p || p.id !== e.pointerId) return;
    panRef.current = null;
    if (el && el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
    setPanning(false);
  };

  const onSheetDoubleClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (pencil || spacePan) return;
    if (e.target instanceof HTMLElement && e.target.closest('button, .badge')) return;
    if (zoom === 'fit' || effZoom < 1.35) applyZoom(2.2, e.clientX, e.clientY);
    else applyZoom('fit');
  };

  /* ---------- canvas drawing ---------- */
  const redraw = useCallback(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.width / dpr;
    const h = c.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(255, 82, 82, 0.62)';
    ctx.shadowColor = 'rgba(229, 72, 77, 0.35)';
    ctx.shadowBlur = 6;
    ctx.lineWidth = Math.max(3, w * 0.0055);
    for (const s of strokesRef.current) {
      if (!s.length) continue;
      ctx.beginPath();
      ctx.moveTo(s[0][0] * w, s[0][1] * h);
      if (s.length === 1) ctx.lineTo(s[0][0] * w + 0.01, s[0][1] * h + 0.01);
      for (let i = 1; i < s.length; i++) ctx.lineTo(s[i][0] * w, s[i][1] * h);
      ctx.stroke();
    }
  }, []);

  const scheduleRedraw = useCallback(() => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      redraw();
    });
  }, [redraw]);

  useEffect(() => () => cancelAnimationFrame(rafRef.current), []);

  useEffect(() => {
    activePageRef.current = pageIdx;
    setLoaded(false);
    setImgError(false);
    const saved = pageDraftsRef.current.get(pageIdx);
    if (saved && saved.strokes.length > 0) {
      strokesRef.current = saved.strokes.map((s) => [...s]);
      currentRef.current = null;
      setStrokeCount(saved.strokes.length);
      setNote(saved.note);
      setCategory(saved.category);
      setPanelOpen(saved.panelOpen);
      scheduleRedraw();
    } else {
      clearCanvasOnly();
    }
  }, [job.id, pageIdx, clearCanvasOnly, scheduleRedraw]);

  // Match the canvas backing store to the rendered image size (zoom + DPR aware).
  useLayoutEffect(() => {
    const frame = frameRef.current;
    const c = canvasRef.current;
    if (!frame || !c) return;
    const sync = () => {
      const r = frame.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const W = Math.max(1, Math.round(r.width * dpr));
      const H = Math.max(1, Math.round(r.height * dpr));
      if (c.width !== W || c.height !== H) {
        c.width = W;
        c.height = H;
      }
      redraw();
    };
    const ro = new ResizeObserver(sync);
    ro.observe(frame);
    sync();
    return () => ro.disconnect();
  }, [redraw, pages.length]);

  const toNorm = (e: ReactPointerEvent<HTMLCanvasElement>): Pt => {
    const r = e.currentTarget.getBoundingClientRect();
    return [round5(clamp((e.clientX - r.left) / r.width, 0, 1)), round5(clamp((e.clientY - r.top) / r.height, 0, 1))];
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!pencil || spacePan || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = toNorm(e);
    const stroke: Pt[] = [p];
    currentRef.current = stroke;
    strokesRef.current.push(stroke);
    setPanelOpen(false);
    scheduleRedraw();
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const cur = currentRef.current;
    if (!cur) return;
    const p = toNorm(e);
    const last = cur[cur.length - 1];
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) >= MIN_STEP) {
      cur.push(p);
      scheduleRedraw();
    }
  };

  const endStroke = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const cur = currentRef.current;
    if (!cur) return;
    currentRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (cur.length === 1) cur.push([round5(Math.min(1, cur[0][0] + 0.002)), round5(Math.min(1, cur[0][1] + 0.002))]);
    scheduleRedraw();
    setStrokeCount(strokesRef.current.length);
    setPanelOpen(true);
  };

  const undoStroke = () => {
    strokesRef.current.pop();
    setStrokeCount(strokesRef.current.length);
    if (!strokesRef.current.length) setPanelOpen(false);
    scheduleRedraw();
  };

  const saveIssue = async () => {
    const strokes = strokesRef.current.filter((s) => s.length >= 2);
    if (!strokes.length) return;
    let x0 = 1;
    let y0 = 1;
    let x1 = 0;
    let y1 = 0;
    for (const s of strokes)
      for (const [x, y] of s) {
        if (x < x0) x0 = x;
        if (y < y0) y0 = y;
        if (x > x1) x1 = x;
        if (y > y1) y1 = y;
      }
    const bbox: [number, number, number, number] = [round5(x0), round5(y0), round5(x1), round5(y1)];
    setSaving(true);
    try {
      const issue = await api.createIssue({
        job_id: job.id,
        page_num: pageIdx + 1,
        strokes: strokes.map((s) => s.map(([x, y]) => [x, y])),
        bbox,
        note: note.trim(),
        category,
      });
      setIssues((xs) => (xs.some((x) => x.id === issue.id) ? xs : [issue, ...xs]));
      setShowMarkers(true);
      clearStrokes();
      snack.show(issue.crop_url ? t('sv.savedCrop') : t('sv.saved'), 'success');
    } catch (err) {
      snack.show(errorText(err), 'error');
    } finally {
      setSaving(false);
    }
  };

  /* Escape: close panel first, then leave pencil mode */
  useEffect(() => {
    if (!pencil) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (strokesRef.current.length) clearStrokes();
      else setPencil(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [pencil, clearStrokes]);

  const togglePencil = () => {
    if (pencil) {
      pageDraftsRef.current.clear();
      clearCanvasOnly();
    }
    setPencil((v) => !v);
  };

  /* ---------- actions ---------- */
  const openPdf = async () => {
    try {
      await api.openFile(job.pdf_path, job.pdf_url);
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };
  const toDownloads = async () => {
    try {
      const r = await api.copyToDownloads(job.id);
      snack.show(t('sv.copied', { path: r.path }), 'success');
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };
  const reveal = async () => {
    try {
      await api.revealPath(job.pdf_path || job.pages_dir);
    } catch (err) {
      snack.show(errorText(err), 'error');
    }
  };

  /* ---------- render ---------- */
  const page = pages[pageIdx];
  const src = page ? assetUrl(`${page.url}?v=${encodeURIComponent(String(job.finished_at ?? job.created_at ?? ''))}`) : '';

  const zoomLabel = zoom === 'fit' ? t('sv.auto') : `${Math.round(effZoom * 100)}%`;

  return (
    <div className="viewer">
      <div className="viewer-top">
        <div className="viewer-pages">
          {pages.map((p, i) => {
            const n = issues.filter((x) => x.page_num === i + 1 && x.status === 'open').length;
            return (
              <Chip key={p.page_num} small active={i === pageIdx} onClick={() => switchPage(i)}>
                {t('sv.sheet', { n: i + 1 })}
                {n > 0 && (
                  <span className="badge error" style={{ height: 18, padding: '0 6px', marginRight: -4 }}>
                    {n}
                  </span>
                )}
              </Chip>
            );
          })}
        </div>
        {headerExtra}
        <button className="btn sm tonal" onClick={openPdf} disabled={!job.pdf_exists} title={t('sv.openPdf')}>
          <FileText size={16} />
          {t('sv.openPdf')}
        </button>
        <button className="icon-btn sm" onClick={toDownloads} disabled={!job.pdf_exists} title={t('sv.toDownloads')}>
          <Download size={18} />
        </button>
        <button className="icon-btn sm" onClick={reveal} disabled={!job.pdf_path && !job.pages_dir} title={t('common.reveal')}>
          <FolderOpen size={18} />
        </button>
      </div>

      <div
        className={`viewer-scroll ${panning ? 'panning' : !pencil || spacePan ? 'pannable' : ''}`}
        ref={scrollRef}
        onClick={() => zoomMenu && setZoomMenu(false)}
        onPointerDown={onScrollPointerDown}
        onPointerMove={onScrollPointerMove}
        onPointerUp={endPan}
        onPointerCancel={endPan}
        onDoubleClick={onSheetDoubleClick}
      >
        {pages.length === 0 ? (
          job.status === 'failed' ? (
            <Empty icon={<ImageOff size={30} />} title={t('sv.failedTitle')}>
              {job.error_msg || t('sv.noDetails')}
            </Empty>
          ) : (
            <Empty icon={<ImageOff size={30} />} title={t('sv.noPagesTitle')}>
              {t('sv.noPagesText')}
            </Empty>
          )
        ) : (
          <div className="viewer-canvas-area">
            <div ref={frameRef} className={`sheet-frame ${pencil ? 'pencil' : ''}`} style={{ width, aspectRatio: natural ? `${natural.w} / ${natural.h}` : '1 / 1.4142' }}>
              <img
                key={src}
                src={src}
                alt={t('sv.sheet', { n: pageIdx + 1 })}
                draggable={false}
                onLoad={(e) => {
                  const im = e.currentTarget;
                  setNatural({ w: im.naturalWidth || 1, h: im.naturalHeight || 1 });
                  setLoaded(true);
                }}
                onError={() => {
                  setImgError(true);
                  setLoaded(true);
                }}
              />
              {!loaded && (
                <div className="sheet-loading">
                  <div className="m3-loader sm" />
                </div>
              )}
              {imgError && (
                <div className="sheet-loading">
                  <Empty icon={<ImageOff size={28} />} title={t('sv.pageLoadFailed')} />
                </div>
              )}
              {showMarkers && pageIssues.length > 0 && (
                <>
                  <svg className="markers" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden>
                    {pageIssues.map((iss) => {
                      const [a, b, c, d] = iss.bbox;
                      const px = 0.008;
                      const py = px / aspect;
                      return (
                        <g key={iss.id}>
                          {iss.strokes?.map((s, k) => (
                            <polyline
                              key={k}
                              className="marker-stroke"
                              points={s.map((p) => `${p[0]},${p[1]}`).join(' ')}
                              vectorEffect="non-scaling-stroke"
                              strokeWidth={3}
                            />
                          ))}
                          <rect
                            className={`marker-rect ${iss.status === 'fixed' ? 'fixed' : ''}`}
                            x={Math.min(a, c) - px}
                            y={Math.min(b, d) - py}
                            width={Math.abs(c - a) + 2 * px}
                            height={Math.abs(d - b) + 2 * py}
                            rx={0.006}
                            vectorEffect="non-scaling-stroke"
                            strokeWidth={1.6}
                          />
                        </g>
                      );
                    })}
                  </svg>
                  {pageIssues.map((iss, k) => (
                    <span
                      key={iss.id}
                      className={`badge ${iss.status === 'fixed' ? 'success' : 'error'}`}
                      title={`${categoryLabel(iss.category)}${iss.note ? ` — ${iss.note}` : ''}`}
                      style={{
                        position: 'absolute',
                        left: `${Math.min(iss.bbox[0], iss.bbox[2]) * 100}%`,
                        top: `${Math.min(iss.bbox[1], iss.bbox[3]) * 100}%`,
                        transform: 'translate(-60%, -130%)',
                        height: 20,
                        boxShadow: 'var(--shadow-1)',
                        pointerEvents: 'auto',
                        cursor: 'help',
                      }}
                    >
                      {k + 1} · {categoryLabel(iss.category)}
                    </span>
                  ))}
                </>
              )}
              <canvas
                ref={canvasRef}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={endStroke}
                onPointerCancel={endStroke}
                onContextMenu={(e) => pencil && e.preventDefault()}
              />
            </div>
          </div>
        )}
      </div>

      {pencil && !panelOpen && strokeCount === 0 && (
        <div className="pencil-hint">{t('sv.pencilHint')}</div>
      )}

      {panelOpen && strokeCount > 0 && (
        <div className="issue-panel" role="dialog" aria-label={t('sv.newIssue')}>
          <div className="row">
            <span className="t-title">{t('sv.newIssue')}</span>
            <span className="badge">{t('sv.sheet', { n: pageIdx + 1 })}</span>
            <span className="spacer" />
            <button className="icon-btn sm" onClick={undoStroke} title={t('sv.undoStroke')}>
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="chips">
            {ISSUE_CATEGORY_IDS.map((id) => (
              <Chip key={id} small active={category === id} onClick={() => setCategory(id)}>
                {category === id && <Check size={14} />}
                {categoryLabel(id)}
              </Chip>
            ))}
          </div>
          <input
            className="input sm"
            autoFocus
            placeholder={t('sv.notePh')}
            value={note}
            maxLength={300}
            onChange={(e) => setNote(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !saving) void saveIssue();
            }}
          />
          <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <span className="muted t-body-s" style={{ whiteSpace: 'nowrap' }}>
              {strokeCount} {tn('unit.stroke', strokeCount)}
            </span>
            <div className="row" style={{ gap: 6, marginLeft: 'auto' }}>
              <button className="btn sm text" onClick={clearStrokes} disabled={saving}>
                <X size={16} />
                {t('sv.reset')}
              </button>
              <button className="btn sm filled" onClick={saveIssue} disabled={saving}>
                {saving ? <LoaderCircle size={16} className="spin" /> : <Check size={16} />}
                {t('sv.saveIssue')}
              </button>
            </div>
          </div>
        </div>
      )}

      {pages.length > 0 && (
        <div className="floating-bar">
          <button className="icon-btn sm" onClick={() => stepZoom(-1)} title={t('sv.zoomOut')}>
            <ZoomOut size={18} />
          </button>
          <div style={{ position: 'relative' }}>
            <button className="btn sm text zoom-label" onClick={() => setZoomMenu((v) => !v)} title={t('sv.zoom')}>
              {zoomLabel}
            </button>
            {zoomMenu && (
              <div
                className="card high"
                style={{
                  position: 'absolute',
                  bottom: 46,
                  left: '50%',
                  transform: 'translateX(-50%)',
                  padding: 6,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 2,
                  boxShadow: 'var(--shadow-3)',
                  borderRadius: 18,
                  animation: 'panel-in var(--dur-m) var(--ease-spring)',
                }}
              >
                {(['fit', ...PRESETS] as Zoom[]).map((z) => (
                  <button
                    key={String(z)}
                    className={`btn sm ${zoom === z ? 'tonal' : 'text'}`}
                    style={{ justifyContent: 'flex-start', minWidth: 96 }}
                    onClick={() => {
                      applyZoom(z);
                      setZoomMenu(false);
                    }}
                  >
                    {z === 'fit' ? t('sv.whole') : `${Math.round(z * 100)}%`}
                  </button>
                ))}
              </div>
            )}
          </div>
          <button className="icon-btn sm" onClick={() => stepZoom(1)} title={t('sv.zoomIn')}>
            <ZoomIn size={18} />
          </button>
          <button className={`icon-btn sm ${zoom === 'fit' ? 'selected' : ''}`} onClick={() => applyZoom('fit')} title={t('sv.fit')}>
            <Maximize size={16} />
          </button>
          <span className="divider" />
          <button
            className="icon-btn sm"
            onClick={() => setShowMarkers((v) => !v)}
            title={showMarkers ? t('sv.hideMarkers') : t('sv.showMarkers')}
            style={{ position: 'relative' }}
          >
            {showMarkers ? <Eye size={18} /> : <EyeOff size={18} />}
            {pageIssues.length > 0 && (
              <span
                className="rail-badge"
                style={{ top: -4, right: -4, boxShadow: '0 0 0 2px var(--md-surface-container-high)' }}
              >
                {pageIssues.length}
              </span>
            )}
          </button>
          <button className={`pencil-btn ${pencil ? 'active' : ''}`} onClick={togglePencil} title={t('sv.pencilTip')}>
            <Pencil size={18} />
            {pencil ? t('sv.drawing') : t('sv.pencil')}
          </button>
        </div>
      )}
    </div>
  );
}
