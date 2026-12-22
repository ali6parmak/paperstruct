<script lang="ts">
  import Icon from './Icon.svelte';
  import { alpha, segmentMeta } from '$lib/colors';
  import type { BBox, Segment, SegmentType } from '$lib/types';
  import { ALL_SEGMENT_TYPES } from '$lib/types';

  type Props = {
    pageNumber: number;
    pageCount: number;
    pageWidth: number;
    pageHeight: number;
    segments: Segment[];
    selected: Segment | null;
    visibleTypes: Set<SegmentType>;
    editMode: boolean;
    drawing: boolean;
    onSelect: (id: string) => void;
    onToggleType: (type: SegmentType) => void;
    onSetVisible: (types: Set<SegmentType>) => void;
    onUpdate: (id: string, patch: Partial<Segment>) => void;
    onDelete: (id: string) => void;
    onReorder: (id: string, direction: 'up' | 'down') => void;
    onToggleDraw: () => void;
  };

  let {
    pageNumber,
    pageCount,
    pageWidth,
    pageHeight,
    segments,
    selected,
    visibleTypes,
    editMode,
    drawing,
    onSelect,
    onToggleType,
    onSetVisible,
    onUpdate,
    onDelete,
    onReorder,
    onToggleDraw,
  }: Props = $props();

  let ordered = $derived([...segments].sort((a, b) => a.reading_order - b.reading_order));
  let counts = $derived.by(() => {
    const map = new Map<SegmentType, number>();
    for (const segment of segments) map.set(segment.type, (map.get(segment.type) ?? 0) + 1);
    return [...map.entries()].sort((a, b) => b[1] - a[1]);
  });
  let typeSet = $derived(new Set(segments.map((segment) => segment.type)));

  function preview(segment: Segment): string {
    const text = segment.text.replace(/\s+/g, ' ').trim();
    if (text) return text;
    if (segment.latex) return segment.latex;
    if (segment.html) return 'Table HTML';
    if (segment.type === 'picture') return 'Picture region';
    return 'Empty region';
  }

  function formatNumber(value: number): number {
    return Math.round(value * 10) / 10;
  }

  function updateBBox(part: keyof BBox, raw: string) {
    if (!selected) return;
    const value = Number(raw);
    if (!Number.isFinite(value)) return;
    const bbox = { ...selected.bbox, [part]: value };
    const x0 = Math.max(0, Math.min(bbox.x0, pageWidth));
    const x1 = Math.max(0, Math.min(bbox.x1, pageWidth));
    const y0 = Math.max(0, Math.min(bbox.y0, pageHeight));
    const y1 = Math.max(0, Math.min(bbox.y1, pageHeight));
    if (x1 - x0 < 1 || y1 - y0 < 1) return;
    onUpdate(selected.id, { bbox: { x0: Math.min(x0, x1), y0: Math.min(y0, y1), x1: Math.max(x0, x1), y1: Math.max(y0, y1) } });
  }
</script>

<div class="inspector">
  <section class="panel-section legend-section">
    <div class="section-head">
      <div>
        <p class="kicker">Page {pageNumber} of {pageCount}</p>
        <h3>Region types</h3>
      </div>
      <div class="legend-actions">
        <button class="mini-link" onclick={() => onSetVisible(new Set(typeSet))}>All</button>
        <button class="mini-link" onclick={() => onSetVisible(new Set())}>None</button>
      </div>
    </div>
    {#if counts.length === 0}
      <p class="empty-note">No regions detected on this page.</p>
    {:else}
      <div class="type-chips" role="group" aria-label="Show or hide region types on the page">
        {#each counts as [type, count] (type)}
          {@const meta = segmentMeta(type)}
          {@const visible = visibleTypes.has(type)}
          <button
            class="type-chip"
            class:off={!visible}
            style={`--seg:${meta.color};--seg-soft:${alpha(meta.color, 0.13)};`}
            onclick={() => onToggleType(type)}
            aria-pressed={visible}
            title={`${meta.hint} — click to ${visible ? 'hide' : 'show'}`}
          >
            <span class="chip-dot"></span>
            <span class="chip-label">{meta.label}</span>
            <span class="chip-count">{count}</span>
          </button>
        {/each}
      </div>
    {/if}
  </section>

  <section class="panel-section list-section">
    <div class="section-head">
      <div>
        <p class="kicker">Reading order</p>
        <h3>Regions</h3>
      </div>
      <button class="btn btn-sm" class:btn-primary={drawing} onclick={onToggleDraw} title="Draw a new text region (N)">
        <Icon name={drawing ? 'x' : 'plus'} size={14} /> {drawing ? 'Cancel' : 'Draw'}
      </button>
    </div>
    {#if ordered.length === 0}
      <div class="list-empty">
        <Icon name="layers" size={20} />
        <p>No segments on this page yet. Use Draw to create a region, or re-analyze with OCR enabled for scans.</p>
      </div>
    {:else}
      <div class="segment-list" role="listbox" aria-label={`Regions on page ${pageNumber}`}>
        {#each ordered as segment, index (segment.id)}
          {@const meta = segmentMeta(segment.type)}
          {@const isSelected = selected?.id === segment.id}
          {@const hidden = !visibleTypes.has(segment.type)}
          <button
            class="segment-row"
            class:selected={isSelected}
            class:hidden-type={hidden}
            style={`--seg:${meta.color};`}
            role="option"
            aria-selected={isSelected}
            onclick={() => onSelect(segment.id)}
          >
            <span class="order-num">{segment.reading_order + 1}</span>
            <span class="row-body">
              <span class="row-top">
                <span class="row-type" style={`color:${meta.color};`}>{meta.label}</span>
                <span class="row-meta">
                  {segment.confidence != null ? `${Math.round(segment.confidence * 100)}%` : 'manual'}
                  {#if hidden}<span class="hidden-tag" title="Hidden on the page">hidden</span>{/if}
                </span>
              </span>
              <span class="row-text">{preview(segment)}</span>
            </span>
            {#if isSelected}
              <span class="row-indicator"><Icon name="chevron-right" size={14} /></span>
            {/if}
          </button>
        {/each}
      </div>
    {/if}
  </section>

  <section class="panel-section editor-section">
    {#if selected}
      {@const meta = segmentMeta(selected.type)}
      <div class="section-head">
        <div>
          <p class="kicker">Selected region · <span style={`color:${meta.color};`}>{meta.label}</span></p>
          <h3>Edit region</h3>
        </div>
        <div class="editor-actions">
          <button
            class="icon-btn sm"
            onclick={() => onReorder(selected.id, 'up')}
            disabled={selected.reading_order <= 0}
            title="Move earlier in reading order"
            aria-label="Move earlier"
          >
            <Icon name="arrow-up" size={15} />
          </button>
          <button
            class="icon-btn sm"
            onclick={() => onReorder(selected.id, 'down')}
            disabled={selected.reading_order >= ordered.length - 1}
            title="Move later in reading order"
            aria-label="Move later"
          >
            <Icon name="arrow-down" size={15} />
          </button>
          <button class="icon-btn sm danger" onclick={() => onDelete(selected.id)} title="Delete region (Delete)" aria-label="Delete region">
            <Icon name="trash" size={15} />
          </button>
        </div>
      </div>

      <div class="form-grid">
        <label class="form-row">
          <span>Type</span>
          <select
            class="select"
            value={selected.type}
            onchange={(event) => {
              const type = (event.currentTarget as HTMLSelectElement).value as SegmentType;
              const patch: Partial<Segment> = { type, raw_label: `user:${type}` };
              if (type === 'title') patch.level = 1;
              else if (type === 'section_header') patch.level = 2;
              else patch.level = null;
              onUpdate(selected.id, patch);
            }}
          >
            {#each ALL_SEGMENT_TYPES as type}
              <option value={type}>{segmentMeta(type).label} ({type})</option>
            {/each}
          </select>
        </label>

        <label class="form-row">
          <span>Text</span>
          <textarea
            class="textarea"
            rows="5"
            placeholder="Region text…"
            value={selected.text}
            oninput={(event) => onUpdate(selected.id, { text: (event.currentTarget as HTMLTextAreaElement).value, links: [] })}
          ></textarea>
        </label>

        {#if selected.type === 'formula' || selected.latex}
          <label class="form-row">
            <span>LaTeX</span>
            <input
              class="input mono"
              type="text"
              placeholder="e.g. E = mc^2"
              value={selected.latex ?? ''}
              oninput={(event) => onUpdate(selected.id, { latex: (event.currentTarget as HTMLInputElement).value })}
            />
          </label>
        {/if}

        {#if selected.type === 'table'}
          <label class="form-row">
            <span>Table HTML</span>
            <textarea
              class="textarea mono small"
              rows="4"
              placeholder="<table>…</table>"
              value={selected.html ?? ''}
              oninput={(event) => onUpdate(selected.id, { html: (event.currentTarget as HTMLTextAreaElement).value })}
            ></textarea>
          </label>
        {/if}

        <div class="form-row">
          <span>Bounding box <small>points · top-left origin</small></span>
          <div class="bbox-grid">
            {#each [['x0', 'X'], ['y0', 'Y'], ['x1', 'X2'], ['y1', 'Y2']] as [part, label] ([part])}
              <label class="bbox-field">
                <span>{label}</span>
                <input
                  class="input"
                  type="number"
                  step="0.5"
                  value={formatNumber(selected.bbox[part as keyof BBox])}
                  onchange={(event) => updateBBox(part as keyof BBox, (event.currentTarget as HTMLInputElement).value)}
                />
              </label>
            {/each}
          </div>
        </div>

        <div class="meta-row">
          <span class="meta-chip"><Icon name={selected.text_source === 'ocr' ? 'eye' : 'file'} size={12} /> {selected.text_source === 'none' ? 'no text' : `${selected.text_source.toUpperCase()} text`}</span>
          <span class="meta-chip"><Icon name="cpu" size={12} /> {selected.source}</span>
          {#if selected.confidence != null}
            <span class="meta-chip">conf. {Math.round(selected.confidence * 100)}%</span>
          {/if}
          {#if selected.links?.length}
            <span class="meta-chip"><Icon name="link" size={12} /> {selected.links.length} link{selected.links.length === 1 ? '' : 's'}</span>
          {/if}
        </div>
      </div>
    {:else}
      <div class="editor-empty">
        <span class="empty-ring"><Icon name="pencil" size={19} /></span>
        <strong>{editMode ? 'Select a region to edit' : 'Inspect any region'}</strong>
        <p>Click a box on the page or a row above to view its text, type, confidence and geometry. Turn on Edit to move, resize, relabel, reorder or delete regions.</p>
        <button class="btn btn-sm" onclick={onToggleDraw}><Icon name="plus" size={14} /> Draw new region</button>
      </div>
    {/if}
  </section>
</div>

<style>
  .inspector {
    display: flex;
    flex-direction: column;
  }
  .panel-section {
    padding: 16px 16px 17px;
    border-bottom: 1px solid var(--border);
  }
  .panel-section:last-child {
    border-bottom: 0;
  }
  .section-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 11px;
  }
  .kicker {
    margin: 0 0 2px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--faint);
  }
  h3 {
    margin: 0;
    font-size: 13.5px;
    font-weight: 680;
    letter-spacing: -0.012em;
    color: var(--ink);
  }
  .legend-actions {
    display: flex;
    align-items: center;
    gap: 2px;
    margin-top: 3px;
  }
  .mini-link {
    border: 0;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 6px;
    border-radius: 5px;
  }
  .mini-link:hover {
    color: var(--ink);
    background: var(--surface-2);
  }
  .empty-note {
    margin: 0;
    font-size: 12px;
    color: var(--muted);
  }
  .type-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .type-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 25px;
    padding: 0 7px;
    border-radius: 7px;
    border: 1px solid color-mix(in srgb, var(--seg) 28%, var(--border));
    background: var(--seg-soft);
    color: var(--ink-2);
    font-size: 11.5px;
    font-weight: 550;
    transition:
      opacity 0.14s ease,
      background 0.14s ease,
      border-color 0.14s ease;
  }
  .type-chip:hover {
    border-color: var(--seg);
  }
  .type-chip.off {
    background: transparent;
    border-color: var(--border);
    opacity: 0.5;
    text-decoration: line-through;
    text-decoration-color: var(--faint);
  }
  .type-chip.off .chip-dot {
    background: transparent;
    border-color: var(--seg);
  }
  .chip-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--seg);
    border: 1px solid var(--seg);
  }
  .chip-count {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    font-weight: 600;
  }

  .segment-list {
    display: flex;
    flex-direction: column;
    gap: 3px;
    max-height: 250px;
    overflow-y: auto;
    margin: 0 -5px;
    padding: 0 5px 2px;
  }
  .segment-row {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    width: 100%;
    text-align: left;
    padding: 7px 7px;
    border: 1px solid transparent;
    border-radius: 8px;
    background: transparent;
    color: inherit;
    transition:
      background 0.12s ease,
      border-color 0.12s ease;
  }
  .segment-row:hover {
    background: var(--surface-2);
  }
  .segment-row.selected {
    background: var(--accent-soft);
    border-color: color-mix(in srgb, var(--accent) 28%, transparent);
  }
  .segment-row.hidden-type .row-body {
    opacity: 0.55;
  }
  .order-num {
    flex: none;
    width: 20px;
    height: 20px;
    display: grid;
    place-items: center;
    border-radius: 6px;
    background: color-mix(in srgb, var(--seg) 14%, transparent);
    color: var(--seg);
    font-size: 10px;
    font-weight: 750;
    font-variant-numeric: tabular-nums;
    margin-top: 1px;
  }
  .row-body {
    min-width: 0;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .row-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .row-type {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }
  .row-meta {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    color: var(--faint);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .hidden-tag {
    color: var(--warning);
    font-weight: 650;
  }
  .row-text {
    font-size: 12px;
    line-height: 1.4;
    color: var(--ink-2);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    overflow-wrap: anywhere;
  }
  .row-indicator {
    flex: none;
    color: var(--accent);
    margin-top: 3px;
  }
  .list-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 6px;
    padding: 20px 14px;
    border: 1px dashed var(--border-strong);
    border-radius: 10px;
    color: var(--faint);
  }
  .list-empty p {
    margin: 0;
    font-size: 12px;
    line-height: 1.5;
    color: var(--muted);
  }

  .editor-actions {
    display: flex;
    align-items: center;
    gap: 1px;
  }
  .icon-btn.danger:hover:not(:disabled) {
    background: var(--danger-soft);
    color: var(--danger);
  }
  .form-grid {
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .form-row {
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ink-2);
  }
  .form-row > span {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }
  .form-row small {
    font-weight: 450;
    color: var(--faint);
    font-size: 10.5px;
  }
  .textarea {
    font-size: 12.5px;
    min-height: 86px;
  }
  .textarea.mono,
  .input.mono {
    font-family: var(--font-mono);
    font-size: 11px;
    line-height: 1.5;
  }
  .textarea.small {
    min-height: 70px;
  }
  .input {
    height: 32px;
    padding: 0 8px;
    font-size: 12.5px;
  }
  .select {
    height: 32px;
    padding: 0 28px 0 8px;
    font-size: 12.5px;
  }
  .bbox-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
  }
  .bbox-field {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 9.5px;
    font-weight: 700;
    color: var(--faint);
    letter-spacing: 0.04em;
  }
  .bbox-field .input {
    padding: 0 5px;
    font-size: 11.5px;
  }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    padding-top: 2px;
  }
  .meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 6px;
    border-radius: 6px;
    background: var(--surface-2);
    color: var(--muted);
    font-size: 10.5px;
    font-weight: 550;
  }
  .editor-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 6px;
    padding: 22px 10px 12px;
    color: var(--muted);
  }
  .empty-ring {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    border-radius: 13px;
    background: var(--surface-2);
    color: var(--muted);
    margin-bottom: 3px;
  }
  .editor-empty strong {
    font-size: 13px;
    color: var(--ink);
  }
  .editor-empty p {
    margin: 0 0 8px;
    font-size: 12px;
    line-height: 1.55;
    max-width: 300px;
  }
</style>
