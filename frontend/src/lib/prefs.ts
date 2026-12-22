import type { AnalyzePayload } from './types';

const STORAGE_KEY = 'paperstruct:analyze-options';

export const DEFAULT_ANALYZE_OPTIONS: AnalyzePayload = {
  layout: 'pp-doclayout-v4',
  ocr: 'auto',
  ocr_lang: 'auto',
  tables: true,
  table_model: 'auto',
  formulas: true,
};

export function loadAnalyzeOptions(): AnalyzePayload {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_ANALYZE_OPTIONS };
    const parsed = JSON.parse(raw) as Partial<AnalyzePayload>;
    return {
      layout: parsed.layout === 'heuristic' ? 'heuristic' : 'pp-doclayout-v4',
      ocr: parsed.ocr === 'always' || parsed.ocr === 'never' ? parsed.ocr : 'auto',
      ocr_lang: typeof parsed.ocr_lang === 'string' && parsed.ocr_lang ? parsed.ocr_lang : 'auto',
      tables: parsed.tables !== false,
      table_model:
        parsed.table_model === 'always' || parsed.table_model === 'never'
          ? parsed.table_model
          : 'auto',
      formulas: parsed.formulas !== false,
    };
  } catch {
    return { ...DEFAULT_ANALYZE_OPTIONS };
  }
}

export function saveAnalyzeOptions(options: AnalyzePayload): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(options));
  } catch {
    /* storage unavailable (private mode) */
  }
}
