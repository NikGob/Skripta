/** Wire types of the local Skripta backend (see docs/DESKTOP_AND_MCP.md). */

export type DocMode = 'text' | 'stem';
export type BuiltinPaper = 'lined' | 'grid' | 'dotgrid' | 'blank' | 'oblique';
/** A built-in paper id or `custom:<file>`. */
export type PaperId = BuiltinPaper | string;
export type PenColor = 'black' | 'dark_blue' | 'blue';
export type UiLanguage = 'en' | 'ru';
export type DocLanguage = 'auto' | 'en' | 'ru';
export type EngineKind = 'emuru' | 'draft';
export type ThemeMode = 'light' | 'dark';
export type ThemeAccent = 'indigo' | 'emerald' | 'terracotta' | 'plum';

export interface LoadedModelInfo {
  kind: DocMode;
  name: string;
  path: string;
}

export interface GpuStatus {
  available: boolean;
  name: string;
  util_pct: number;
  vram_used_mb: number;
  vram_total_mb: number;
  temp_c: number;
  power_w: number;
  pid: number;
  loaded_models: LoadedModelInfo[];
  busy: boolean;
  torch_loaded: boolean;
  torch_vram_mb: number;
  torch_reserved_mb: number;
  idle_seconds: number;
}

export interface ModelCheckpoint {
  id: string;
  name: string;
  folder: string;
  kind: DocMode;
  size_mb: number;
  modified_at: number;
  loaded: boolean;
  active: boolean;
}

export interface ModelsResponse {
  text: ModelCheckpoint[];
  stem: ModelCheckpoint[];
  active_text: string;
  active_stem: string;
  models_dir: string;
}

export interface PaperInfo {
  id: PaperId;
  custom: boolean;
  file?: string;
}

export interface PapersResponse {
  builtin: PaperInfo[];
  custom: PaperInfo[];
  scanned_available: boolean;
  aliases: Record<string, string>;
}

export interface PageRef {
  page_num: number;
  filename: string;
  path: string;
  url: string;
}

export interface IssueRecord {
  id: number;
  job_id: string;
  job_title?: string;
  page_num: number;
  strokes: number[][][];
  bbox: [number, number, number, number];
  crop_path: string;
  crop_url: string;
  note: string;
  category: 'letter' | 'ink' | 'layout' | 'spelling' | 'other' | string;
  model_name: string;
  status: 'open' | 'fixed' | 'ignored' | string;
  resolution_note: string;
  created_at: number;
}

export interface JobRecord {
  id: string;
  title: string;
  source: 'ui' | 'mcp' | string;
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | string;
  mode: DocMode;
  engine: EngineKind;
  paper: PaperId;
  use_scanned_paper: boolean;
  pen: PenColor;
  language: DocLanguage;
  show_header: boolean;
  author: string;
  topic: string;
  subtitle: string;
  tag: string;
  date_str: string;
  text_body: string;
  seed: number;
  model_text: string;
  model_stem: string;
  pdf_path: string;
  pdf_exists: boolean;
  pdf_url: string;
  pages_dir: string;
  page_count: number;
  pages: PageRef[];
  progress_pct: number;
  current_stage: string;
  current_line: string;
  error_msg: string;
  downloads_copy_path: string;
  issue_count: number;
  issues?: IssueRecord[];
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  duration_sec?: number | null;
}

export interface LiveProgressEvent {
  job_id: string;
  stage: string;
  pct: number;
  page_num: number;
  total_pages_so_far: number;
  current_text: string;
  elapsed_sec?: number;
  eta_sec?: number | null;
  preview_jpg_b64?: string;
}

export interface StudioSettings {
  ui_language: UiLanguage;
  theme_mode: ThemeMode;
  theme_accent: ThemeAccent;
  default_author: string;
  default_pen: PenColor;
  default_paper: PaperId;
  default_mode: DocMode;
  default_language: DocLanguage;
  default_show_header: boolean;
  default_use_scanned_paper: boolean;
  auto_copy_downloads: boolean;
  auto_unload_minutes: number;
  downloads_dir: string;
  active_text_model: string;
  active_stem_model: string;
  trocr_enabled: boolean;
  trocr_model_id: string;
}

export interface McpTool {
  name: string;
  desc_en: string;
  desc_ru: string;
}

export interface McpConfigResponse {
  server_name: string;
  backend_url: string;
  python_exe: string;
  mcp_script: string;
  config_json: string;
  tools: McpTool[];
}

export interface SystemPaths {
  data_dir: string;
  models_dir: string;
  templates_dir: string;
  scanned_paper_dir: string;
  styles_dir: string;
  glyph_bank_dir: string;
}

export interface CreateJobPayload {
  title?: string;
  source?: string;
  mode: DocMode;
  engine?: EngineKind;
  paper: PaperId;
  use_scanned_paper: boolean;
  pen: PenColor;
  language: DocLanguage;
  show_header: boolean;
  author: string;
  topic: string;
  subtitle: string;
  tag: string;
  date_str: string;
  text_body: string;
  seed: number;
  copy_to_downloads?: boolean;
}
