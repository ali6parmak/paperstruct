export type SegmentType =
  | 'title'
  | 'section_header'
  | 'text'
  | 'list_item'
  | 'table'
  | 'picture'
  | 'caption'
  | 'formula'
  | 'footnote'
  | 'page_header'
  | 'page_footer'
  | 'code'
  | 'document_index'
  | 'form'
  | 'checkbox_selected'
  | 'checkbox_unselected'
  | 'key_value_region'
  | 'other';

export interface BBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Link {
  start: number;
  end: number;
  uri?: string | null;
  target_page?: number | null;
}

export interface Segment {
  id: string;
  page: number;
  type: SegmentType;
  bbox: BBox;
  text: string;
  html?: string | null;
  latex?: string | null;
  reading_order: number;
  confidence?: number | null;
  source: string;
  raw_label?: string | null;
  text_source: 'pdf' | 'ocr' | 'none';
  level?: number | null;
  links: Link[];
}

export interface PageData {
  number: number;
  width: number;
  height: number;
  rotation: number;
  image?: string | null;
  ocr_used: boolean;
  segments: Segment[];
}

export interface AnalysisInfo {
  backend: string;
  model?: string | null;
  device?: string | null;
  duration_ms: number;
  ocr_pages: number[];
  warnings: string[];
}

export interface TocEntry {
  title: string;
  page: number;
  level: number;
}

export interface DocumentData {
  schema_version: string;
  id: string;
  filename: string;
  metadata: Record<string, unknown>;
  toc: TocEntry[];
  pages: PageData[];
  analysis?: AnalysisInfo | null;
  created_at: string;
  updated_at: string;
  page_count: number;
  title?: string | null;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  page_count: number;
  size_bytes: number;
  status: 'uploaded' | 'analyzing' | 'analyzed' | 'failed' | string;
  title?: string | null;
  created_at: string;
  updated_at: string;
  analyzed_at?: string | null;
  analysis_options?: Record<string, unknown> | null;
  analyzed: boolean;
  document_url: string;
}

export interface JobError {
  code: string;
  message: string;
  detail?: unknown;
}

export interface Job {
  id: string;
  document_id?: string | null;
  kind: 'analyze' | 'ocr' | 'translate' | string;
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
  progress: number;
  stage: string;
  message: string;
  result?: unknown;
  error?: JobError | null;
  artifact_filename?: string | null;
  artifact_media_type?: string | null;
  artifact_size_bytes?: number | null;
  artifact_url?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface AIStatus {
  provider: string;
  provider_name: string;
  remote: boolean;
  available: boolean;
  ready: boolean;
  url: string;
  models: string[];
  default_model?: string | null;
  error?: string | null;
}

export interface OcrLanguage {
  code: string;
  name: string;
  route: string;
}

export interface ModelInfo {
  name: string;
  kind: string;
  repo_id?: string | null;
  filename?: string | null;
  path?: string | null;
  cached: boolean;
  size_bytes: number;
  license: string;
  description: string;
}

export interface ServiceInfo {
  name: string;
  version: string;
  schema_version: string;
  layout_backends: ModelInfo[];
  default_layout: string;
  capabilities: {
    ocr: boolean;
    ocr_languages: OcrLanguage[];
    tables: boolean;
    table_model: boolean;
    table_model_cached: boolean;
    formulas: boolean;
    formula_models_cached: boolean;
    translation: boolean;
    assistant: boolean;
    ai_review: boolean;
  };
  device: {
    configured: string;
    onnxruntime_version?: string | null;
    onnx_providers: string[];
  };
  ai: AIStatus;
  limits: {
    max_upload_mb: number | null;
    max_pages: number | null;
    sync_page_limit: number;
  };
  ui_available: boolean;
}

export interface AnalyzePayload {
  layout: 'pp-doclayout-v4' | 'heuristic';
  ocr: 'auto' | 'always' | 'never';
  ocr_lang: string;
  tables: boolean;
  table_model: 'auto' | 'always' | 'never';
  formulas: boolean;
}

export interface ConvertRequest {
  format: 'markdown' | 'html' | 'json' | 'zip';
  toc?: boolean;
  embed_images?: boolean;
  include_page_furniture?: boolean;
  image_dpi?: number;
}

export interface Citation {
  page: number;
  segment_id: string;
  type: string;
  quote: string;
  score?: number | null;
}

export interface ChatEvent {
  type: 'meta' | 'token' | 'citations' | 'done' | 'error';
  content?: string;
  model?: string;
  grounded?: boolean;
  citations?: Citation[];
  error?: { code: string; message: string; detail?: unknown };
}

export interface ChatResult {
  answer: string;
  citations: Citation[];
  model?: string | null;
  grounded: boolean;
}

export interface ReviewSuggestion {
  segment_id: string;
  page: number;
  action: string;
  reason: string;
  current_text: string;
  proposed_text?: string | null;
}

export interface ReviewResult {
  model: string;
  suggestions: ReviewSuggestion[];
  cached: boolean;
}

export interface TranslationSummary {
  id: string;
  document_id: string;
  target_lang: string;
  language_name: string;
  model: string;
  created_at: string;
}

export interface TranslationResult {
  translation_id?: string | null;
  created_at?: string | null;
  target_lang: string;
  language_name: string;
  model: string;
  markdown: string;
  html: string;
  document: DocumentData;
}

export type ToastTone = 'info' | 'success' | 'error';
export type Notify = (message: string, tone?: ToastTone) => void;

export const ALL_SEGMENT_TYPES: SegmentType[] = [
  'title',
  'section_header',
  'text',
  'list_item',
  'table',
  'picture',
  'caption',
  'formula',
  'footnote',
  'page_header',
  'page_footer',
  'code',
  'document_index',
  'form',
  'checkbox_selected',
  'checkbox_unselected',
  'key_value_region',
  'other',
];
