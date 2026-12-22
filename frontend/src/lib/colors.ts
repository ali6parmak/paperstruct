import type { SegmentType } from './types';
import { ALL_SEGMENT_TYPES } from './types';

export interface SegmentMeta {
  label: string;
  color: string;
  hint: string;
}

export const SEGMENT_META: Record<SegmentType, SegmentMeta> = {
  title: { label: 'Title', color: '#7c5cff', hint: 'Document title' },
  section_header: { label: 'Section', color: '#2f6ef0', hint: 'Section heading' },
  text: { label: 'Text', color: '#0d9b6c', hint: 'Body text' },
  list_item: { label: 'List item', color: '#0a91b5', hint: 'List entry' },
  table: { label: 'Table', color: '#d58a07', hint: 'Table with HTML cells' },
  picture: { label: 'Picture', color: '#e0468b', hint: 'Figure or chart image' },
  caption: { label: 'Caption', color: '#c13bd3', hint: 'Figure or table caption' },
  formula: { label: 'Formula', color: '#e5601f', hint: 'Mathematical formula' },
  footnote: { label: 'Footnote', color: '#70a516', hint: 'Footnote or endnote' },
  page_header: { label: 'Header', color: '#7b899b', hint: 'Running page header' },
  page_footer: { label: 'Footer', color: '#7b899b', hint: 'Running page footer' },
  code: { label: 'Code', color: '#0f9a92', hint: 'Code or pseudocode' },
  document_index: { label: 'Index', color: '#6366f1', hint: 'Table of contents / index' },
  form: { label: 'Form', color: '#8b5cf6', hint: 'Form region' },
  checkbox_selected: { label: 'Checked', color: '#9333ea', hint: 'Selected checkbox' },
  checkbox_unselected: { label: 'Checkbox', color: '#a855f7', hint: 'Unselected checkbox' },
  key_value_region: { label: 'Key/value', color: '#0284c7', hint: 'Key-value region' },
  other: { label: 'Other', color: '#7d766b', hint: 'Other region' },
};

export function segmentMeta(type: string): SegmentMeta {
  return SEGMENT_META[type as SegmentType] ?? { label: type, color: '#7d766b', hint: 'Region' };
}

export function alpha(hex: string, opacity: number): string {
  const value = Math.round(Math.max(0, Math.min(1, opacity)) * 255)
    .toString(16)
    .padStart(2, '0');
  return `${hex}${value}`;
}

export { ALL_SEGMENT_TYPES };
