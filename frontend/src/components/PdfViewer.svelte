<script lang="ts">
  import { onMount } from 'svelte';
  import * as pdfjsLib from 'pdfjs-dist';
  import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
  import Icon from './Icon.svelte';
  import { pdfUrl } from '$lib/api';
  import { alpha, segmentMeta } from '$lib/colors';
  import type { BBox, DocumentData, Segment, SegmentType } from '$lib/types';

  type Props = {
    doc: DocumentData;
    pageNumber: number;
    segments: Segment[];
    visibleTypes: Set<SegmentType>;
    selectedId: string | null;
    editMode: boolean;
    drawing: boolean;
    onSelect: (id: string | null) => void;
    onPageChange: (page: number) => void;
    onTransform: (id: string, bbox: BBox) => void;
    onDraw: (bbox: BBox) => void;
    onMutate: () => void;
    onToggleEdit: () => void;
  };

  let {
    doc,
    pageNumber,
    segments,
    visibleTypes,
    selectedId,
    editMode,
    drawing,
    onSelect,
    onPageChange,
    onTransform,
    onDraw,
    onMutate,
    onToggleEdit,
  }: Props = $props();

  type ZoomMode = 'fit-width' | 'fit-page' | 'custom';
  type Handle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';
  const HANDLES: Handle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];

  let canvasEl: HTMLCanvasElement | undefined = $state();
  let scrollEl: HTMLDivElement | undefined = $state();
  let overlayEl: HTMLDivElement | undefined = $state();

  let loadingPdf = $state(true);
  let pdfError = $state('');
  let renderError = $state('');
  let pdfReady = $state(false);
  let zoomMode = $state<ZoomMode>('fit-width');
  let fitRequest = $state(0);
  let scale = $state(1.15);
  let containerWidth = $state(0);
  let containerHeight = $state(0);
  let showOverlay = $state(true);
  let showLabels = $state(true);
  let hoveredId = $state<string | null>(null);
  let draftRect = $state<BBox | null>(null);
  let rendering = $state(false);

  let pdfDoc: any = null;
  let pdfTask: any = null;
  let renderTask: { cancel: () => void; promise: Promise<void> } | null = null;
  let destroyed = false;

  let currentPage = $derived(doc.pages.find((page) => page.number === pageNumber) ?? doc.pages[0]);
  let pageCount = $derived(doc.pages.length);
  let stageWidth = $derived(currentPage ? currentPage.width * scale : 0);
  let stageHeight = $derived(currentPage ? currentPage.height * scale : 0);
  let hoveredSegment = $derived(segments.find((segment) => segment.id === hoveredId) ?? null);
  let visibleSegments = $derived(
    showOverlay ? segments.filter((segment) => visibleTypes.has(segment.type)) : [],
  );

  function clamp(value: number, low: number, high: number): number {
    return Math.min(high, Math.max(low, value));
  }

  function fit(mode: Exclude<ZoomMode, 'custom'>): void {
    zoomMode = mode;
    fitRequest += 1;
  }

  function computeFit(): void {
    if (zoomMode === 'custom' || !currentPage || containerWidth <= 0 || containerHeight <= 0) return;
    const availableWidth = Math.max(180, containerWidth - 64);
    const availableHeight = Math.max(180, containerHeight - 64);
    let next = availableWidth / currentPage.width;
    if (zoomMode === 'fit-page') {
      next = Math.min(next, availableHeight / currentPage.height);
    }
    scale = Math.round(clamp(next, 0.25, 4) * 1000) / 1000;
  }

  $effect(() => {
    // Recompute fit on page changes, container resizes and explicit fit requests.
    void pageNumber;
    void zoomMode;
    void fitRequest;
    void containerWidth;
    void containerHeight;
    computeFit();
  });

  function zoomBy(factor: number): void {
    zoomMode = 'custom';
    scale = Math.round(clamp(scale * factor, 0.25, 4) * 1000) / 1000;
  }

  async function loadPdf(): Promise<void> {
    loadingPdf = true;
    pdfError = '';
    pdfReady = false;
    try {
      pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
      if (pdfTask) {
        try {
          await pdfTask.destroy();
        } catch {
          /* ignore */
        }
        pdfTask = null;
        pdfDoc = null;
      }
      const task = pdfjsLib.getDocument({ url: pdfUrl(doc.id) });
      pdfTask = task;
      const loaded = await task.promise;
      if (destroyed) {
        await task.destroy();
        return;
      }
      pdfDoc = loaded;
      pdfReady = true;
    } catch (error) {
      if (!destroyed) {
        pdfError = error instanceof Error ? error.message : 'Could not load the PDF.';
      }
    } finally {
      if (!destroyed) loadingPdf = false;
    }
  }

  onMount(() => {
    void loadPdf();
    const observer = new ResizeObserver(() => {
      if (!scrollEl) return;
      containerWidth = scrollEl.clientWidth;
      containerHeight = scrollEl.clientHeight;
    });
    if (scrollEl) observer.observe(scrollEl);
    return () => {
      destroyed = true;
      observer.disconnect();
      try {
        renderTask?.cancel();
      } catch {
        /* ignore */
      }
      if (pdfTask) {
        void pdfTask.destroy().catch(() => undefined);
        pdfTask = null;
      }
      pdfDoc = null;
    };
  });

  $effect(() => {
    const ready = pdfReady;
    const num = pageNumber;
    const currentScale = scale;
    const canvas = canvasEl;
    if (!ready || !canvas || !pdfDoc || !currentScale) return;
    let cancelled = false;
    let localTask: { cancel: () => void; promise: Promise<void> } | null = null;
    rendering = true;
    renderError = '';
    (async () => {
      try {
        const page = await pdfDoc.getPage(num);
        if (cancelled) return;
        const viewport = page.getViewport({ scale: currentScale });
        const dpr = Math.min(window.devicePixelRatio || 1, 2.25);
        canvas.width = Math.max(1, Math.floor(viewport.width * dpr));
        canvas.height = Math.max(1, Math.floor(viewport.height * dpr));
        const context = canvas.getContext('2d', { alpha: false });
        if (!context) return;
        const parameters: Record<string, unknown> = {
          canvas,
          canvasContext: context,
          viewport,
        };
        if (dpr !== 1) parameters.transform = [dpr, 0, 0, dpr, 0, 0];
        const task = page.render(parameters);
        localTask = task;
        renderTask = task;
        await task.promise;
      } catch (error) {
        const name = (error as { name?: string } | null)?.name;
        if (!cancelled && name !== 'RenderingCancelledException') {
          renderError = 'This page could not be rendered.';
        }
      } finally {
        if (localTask && renderTask === localTask) renderTask = null;
        if (!cancelled) rendering = false;
      }
    })();
    return () => {
      cancelled = true;
      try {
        localTask?.cancel();
      } catch {
        /* ignore */
      }
    };
  });

  $effect(() => {
    // Reset transient hover state when changing pages and scroll back to the top.
    void pageNumber;
    hoveredId = null;
    draftRect = null;
    if (scrollEl) scrollEl.scrollTop = 0;
  });

  function toPagePoint(clientX: number, clientY: number): { x: number; y: number } {
    if (!overlayEl || !currentPage) return { x: 0, y: 0 };
    const rect = overlayEl.getBoundingClientRect();
    const x = ((clientX - rect.left) / Math.max(1, rect.width)) * currentPage.width;
    const y = ((clientY - rect.top) / Math.max(1, rect.height)) * currentPage.height;
    return { x: clamp(x, 0, currentPage.width), y: clamp(y, 0, currentPage.height) };
  }

  function selectSegment(event: MouseEvent, id: string): void {
    event.stopPropagation();
    onSelect(id);
  }

  function beginMove(event: PointerEvent, segment: Segment): void {
    if (!editMode || drawing || event.button !== 0 || !currentPage) return;
    event.stopPropagation();
    event.preventDefault();
    onSelect(segment.id);
    const start = toPagePoint(event.clientX, event.clientY);
    const original = { ...segment.bbox };
    const width = original.x1 - original.x0;
    const height = original.y1 - original.y0;
    let moved = false;
    const move = (moveEvent: PointerEvent) => {
      const point = toPagePoint(moveEvent.clientX, moveEvent.clientY);
      const dx = point.x - start.x;
      const dy = point.y - start.y;
      if (!moved && Math.abs(dx) + Math.abs(dy) < 0.35) return;
      moved = true;
      const x0 = clamp(original.x0 + dx, 0, currentPage.width - width);
      const y0 = clamp(original.y0 + dy, 0, currentPage.height - height);
      onTransform(segment.id, { x0, y0, x1: x0 + width, y1: y0 + height });
    };
    const finish = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', finish);
      window.removeEventListener('pointercancel', finish);
      if (moved) onMutate();
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', finish);
    window.addEventListener('pointercancel', finish);
  }

  function beginResize(event: PointerEvent, segment: Segment, handle: Handle): void {
    if (!editMode || !currentPage || event.button !== 0) return;
    event.stopPropagation();
    event.preventDefault();
    onSelect(segment.id);
    const start = toPagePoint(event.clientX, event.clientY);
    const original = { ...segment.bbox };
    const minSize = 3;
    let changed = false;
    const move = (moveEvent: PointerEvent) => {
      const point = toPagePoint(moveEvent.clientX, moveEvent.clientY);
      const dx = point.x - start.x;
      const dy = point.y - start.y;
      let { x0, y0, x1, y1 } = original;
      if (handle.includes('w')) x0 = clamp(original.x0 + dx, 0, original.x1 - minSize);
      if (handle.includes('e')) x1 = clamp(original.x1 + dx, original.x0 + minSize, currentPage.width);
      if (handle.includes('n')) y0 = clamp(original.y0 + dy, 0, original.y1 - minSize);
      if (handle.includes('s')) y1 = clamp(original.y1 + dy, original.y0 + minSize, currentPage.height);
      if (x1 - x0 < minSize || y1 - y0 < minSize) return;
      changed = true;
      onTransform(segment.id, { x0, y0, x1, y1 });
    };
    const finish = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', finish);
      window.removeEventListener('pointercancel', finish);
      if (changed) onMutate();
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', finish);
    window.addEventListener('pointercancel', finish);
  }

  function onOverlayPointerDown(event: PointerEvent): void {
    if (event.button !== 0 || !currentPage) return;
    if (!drawing) {
      if (editMode) onSelect(null);
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const start = toPagePoint(event.clientX, event.clientY);
    draftRect = { x0: start.x, y0: start.y, x1: start.x, y1: start.y };
    const move = (moveEvent: PointerEvent) => {
      const point = toPagePoint(moveEvent.clientX, moveEvent.clientY);
      draftRect = {
        x0: Math.min(start.x, point.x),
        y0: Math.min(start.y, point.y),
        x1: Math.max(start.x, point.x),
        y1: Math.max(start.y, point.y),
      };
    };
    const finish = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', finish);
      window.removeEventListener('pointercancel', finish);
      const box = draftRect;
      draftRect = null;
      if (box && box.x1 - box.x0 >= 4 && box.y1 - box.y0 >= 4) onDraw(box);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', finish);
    window.addEventListener('pointercancel', finish);
  }

  function segmentStyle(segment: Segment): string {
    if (!currentPage) return '';
    const meta = segmentMeta(segment.type);
    const left = (segment.bbox.x0 / currentPage.width) * 100;
    const top = (segment.bbox.y0 / currentPage.height) * 100;
    const width = ((segment.bbox.x1 - segment.bbox.x0) / currentPage.width) * 100;
    const height = ((segment.bbox.y1 - segment.bbox.y0) / currentPage.height) * 100;
    return `left:${left}%;top:${top}%;width:${width}%;height:${height}%;--seg:${meta.color};--seg-soft:${alpha(meta.color, 0.14)};--seg-strong:${alpha(meta.color, 0.28)};`;
  }

  function draftStyle(box: BBox): string {
    if (!currentPage) return '';
    return `left:${(box.x0 / currentPage.width) * 100}%;top:${(box.y0 / currentPage.height) * 100}%;width:${((box.x1 - box.x0) / currentPage.width) * 100}%;height:${((box.y1 - box.y0) / currentPage.height) * 100}%;`;
  }

  function goToPage(next: number): void {
    if (next >= 1 && next <= pageCount && next !== pageNumber) onPageChange(next);
  }
</script>

<div class="viewer-pane">
  <div class="viewer-toolbar">
    <div class="tool-group">
      <button class="icon-btn sm" onclick={() => goToPage(pageNumber - 1)} disabled={pageNumber <= 1} aria-label="Previous page" title="Previous page (PageUp / ←)">
        <Icon name="chevron-left" size={17} />
      </button>
      <div class="page-pill" aria-live="polite">
        <span class="page-current">{pageNumber}</span>
        <span class="page-sep">/</span>
        <span class="page-total">{pageCount}</span>
      </div>
      <button class="icon-btn sm" onclick={() => goToPage(pageNumber + 1)} disabled={pageNumber >= pageCount} aria-label="Next page" title="Next page (PageDown / →)">
        <Icon name="chevron-right" size={17} />
      </button>
    </div>

    <div class="tool-group">
      <button class="icon-btn sm" onclick={() => zoomBy(1 / 1.15)} aria-label="Zoom out" title="Zoom out (-)">
        <Icon name="zoom-out" size={16} />
      </button>
      <button class="zoom-value" onclick={() => fit('fit-width')} title="Fit width">{Math.round(scale * 100)}%</button>
      <button class="icon-btn sm" onclick={() => zoomBy(1.15)} aria-label="Zoom in" title="Zoom in (+)">
        <Icon name="zoom-in" size={16} />
      </button>
      <span class="tool-divider"></span>
      <button class="icon-btn sm" class:active={zoomMode === 'fit-width'} onclick={() => fit('fit-width')} aria-label="Fit width" title="Fit width">
        <Icon name="maximize" size={15} />
      </button>
      <button class="icon-btn sm" class:active={zoomMode === 'fit-page'} onclick={() => fit('fit-page')} aria-label="Fit page" title="Fit page">
        <Icon name="file" size={15} />
      </button>
    </div>

    <div class="tool-group right">
      <button class="icon-btn sm" class:active={showOverlay} onclick={() => (showOverlay = !showOverlay)} aria-label="Toggle layout overlay" title="Toggle layout overlay">
        <Icon name={showOverlay ? 'eye' : 'eye-off'} size={16} />
      </button>
      <button class="icon-btn sm" class:active={showLabels} onclick={() => (showLabels = !showLabels)} aria-label="Toggle region labels" title="Show region labels">
        <Icon name="type" size={15} />
      </button>
      <span class="tool-divider"></span>
      <button class="edit-toggle" class:active={editMode} onclick={onToggleEdit} title="Edit regions (E)" aria-pressed={editMode}>
        <Icon name="pencil" size={14} />
        <span>{editMode ? 'Editing' : 'Edit'}</span>
      </button>
    </div>
  </div>

  <div class="viewer-scroll" class:editing={editMode} bind:this={scrollEl}>
    <div class="viewer-inner">
      {#if loadingPdf}
        <div class="viewer-state">
          <Icon name="loader" size={24} class="spinner" />
          <span>Loading PDF…</span>
        </div>
      {:else if pdfError}
        <div class="viewer-state error">
          <Icon name="alert" size={24} />
          <strong>Could not load the PDF</strong>
          <span>{pdfError}</span>
          <button class="btn btn-sm" onclick={() => void loadPdf()}><Icon name="refresh" size={14} /> Retry</button>
        </div>
      {:else if currentPage}
        <div
          class="page-stage"
          class:drawing-mode={drawing}
          style={`width:${stageWidth}px;height:${stageHeight}px;`}
        >
          <canvas bind:this={canvasEl} aria-label={`Page ${pageNumber} of ${pageCount}`}></canvas>
          {#if rendering && !editMode}
            <div class="render-shimmer" aria-hidden="true"></div>
          {/if}
          {#if renderError}
            <div class="render-error"><Icon name="alert" size={14} /> {renderError}</div>
          {/if}

          <div
            class="page-overlay"
            class:interactive={editMode || drawing}
            class:drawing
            bind:this={overlayEl}
            onpointerdown={onOverlayPointerDown}
          >
            {#each visibleSegments as segment (segment.id)}
              {@const meta = segmentMeta(segment.type)}
              <div
                class="seg-box"
                class:selected={selectedId === segment.id}
                class:edit={editMode}
                class:dimmed={selectedId !== null && selectedId !== segment.id}
                class:drawing-disabled={drawing}
                style={segmentStyle(segment)}
                role="button"
                aria-label={`${meta.label}: ${segment.text.slice(0, 80)}`}
                onpointerdown={(event) => beginMove(event, segment)}
                onclick={(event) => selectSegment(event, segment.id)}
                onpointerenter={() => (hoveredId = segment.id)}
                onpointerleave={() => {
                  if (hoveredId === segment.id) hoveredId = null;
                }}
              >
                {#if showLabels || selectedId === segment.id || hoveredId === segment.id}
                  <span class="seg-badge">
                    {segment.reading_order + 1}
                    <span class="seg-type">{meta.label}</span>
                  </span>
                {/if}
                {#if editMode && selectedId === segment.id}
                  {#each HANDLES as handle}
                    <button
                      type="button"
                      class={`handle handle-${handle}`}
                      aria-label={`Resize ${handle}`}
                      onpointerdown={(event) => beginResize(event, segment, handle)}
                      onclick={(event) => event.stopPropagation()}
                    ></button>
                  {/each}
                {/if}
              </div>
            {/each}
            {#if draftRect}
              <div class="draft-box" style={draftStyle(draftRect)}></div>
            {/if}
          </div>
        </div>
      {/if}
    </div>

    {#if drawing}
      <div class="drawing-hint"><Icon name="plus" size={14} /> Drag on the page to draw a new text region · <span class="kbd">Esc</span> to cancel</div>
    {:else if editMode}
      <div class="drawing-hint subtle"><Icon name="pencil" size={13} /> Drag regions to move · drag handles to resize</div>
    {/if}

    {#if hoveredSegment && !drawing}
      {@const meta = segmentMeta(hoveredSegment.type)}
      <div class="hover-bar" style={`--seg:${meta.color};`}>
        <span class="hover-dot"></span>
        <strong>{meta.label}</strong>
        <span class="hover-meta">#{hoveredSegment.reading_order + 1}{hoveredSegment.confidence != null ? ` · ${Math.round(hoveredSegment.confidence * 100)}%` : ''}{hoveredSegment.text_source !== 'none' ? ` · ${hoveredSegment.text_source.toUpperCase()}` : ''}</span>
        <span class="hover-text">{hoveredSegment.text || (hoveredSegment.html ? 'Table HTML' : hoveredSegment.latex || 'No text')}</span>
      </div>
    {/if}
  </div>
</div>

<style>
  .viewer-pane {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    height: 100%;
    background: var(--viewer-bg);
    position: relative;
  }
  .viewer-toolbar {
    flex: none;
    min-height: 46px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 6px 14px;
    background: color-mix(in srgb, var(--bg-elevated) 92%, transparent);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(10px);
    z-index: 4;
  }
  .tool-group {
    display: flex;
    align-items: center;
    gap: 3px;
    min-width: 0;
  }
  .tool-group.right {
    justify-content: flex-end;
  }
  .page-pill {
    display: inline-flex;
    align-items: baseline;
    gap: 4px;
    padding: 0 7px;
    font-variant-numeric: tabular-nums;
    font-size: 12.5px;
    color: var(--muted);
  }
  .page-current {
    font-weight: 700;
    color: var(--ink);
    font-size: 13.5px;
  }
  .page-sep {
    color: var(--faint);
  }
  .zoom-value {
    min-width: 48px;
    height: 26px;
    padding: 0 6px;
    border: 0;
    border-radius: 6px;
    background: transparent;
    color: var(--ink-2);
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .zoom-value:hover {
    background: var(--surface-2);
  }
  .tool-divider {
    width: 1px;
    height: 18px;
    margin: 0 5px;
    background: var(--border);
  }
  .edit-toggle {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    padding: 0 10px;
    border-radius: 7px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink-2);
    font-size: 12px;
    font-weight: 600;
    transition:
      background 0.15s ease,
      color 0.15s ease,
      border-color 0.15s ease;
  }
  .edit-toggle:hover {
    background: var(--surface-2);
    color: var(--ink);
  }
  .edit-toggle.active {
    background: var(--accent-soft);
    border-color: color-mix(in srgb, var(--accent) 28%, transparent);
    color: var(--accent-ink);
  }

  .viewer-scroll {
    flex: 1;
    min-height: 0;
    overflow: auto;
    position: relative;
    overscroll-behavior: contain;
  }
  .viewer-inner {
    min-height: 100%;
    padding: 30px 32px 48px;
    display: flex;
    justify-content: center;
    align-items: flex-start;
  }
  .viewer-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    padding: 80px 20px;
    font-size: 13px;
  }
  .viewer-state.error {
    color: var(--danger);
    max-width: 360px;
    text-align: center;
  }
  .viewer-state.error strong {
    color: var(--ink);
  }

  .page-stage {
    position: relative;
    flex: none;
    background: #fff;
    box-shadow: var(--page-shadow);
    border-radius: 3px;
    transition: width 0.12s ease, height 0.12s ease;
  }
  .page-stage canvas {
    display: block;
    width: 100%;
    height: 100%;
    border-radius: 2px;
    background: #fff;
  }
  .render-shimmer {
    position: absolute;
    inset: 0;
    background: linear-gradient(100deg, transparent 20%, rgba(255, 255, 255, 0.35) 50%, transparent 80%);
    background-size: 200% 100%;
    animation: shimmer 1.4s linear infinite;
    pointer-events: none;
  }
  @keyframes shimmer {
    to {
      background-position: -200% 0;
    }
  }
  .render-error {
    position: absolute;
    inset: auto 12px 12px 12px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 8px 12px;
    border-radius: 8px;
    background: var(--danger-soft);
    color: var(--danger);
    font-size: 12px;
  }

  .page-overlay {
    position: absolute;
    inset: 0;
    pointer-events: none;
    user-select: none;
    z-index: 2;
  }
  .page-overlay.interactive {
    pointer-events: auto;
  }
  .page-overlay.drawing {
    cursor: crosshair;
    touch-action: none;
  }
  .page-overlay.interactive:not(.drawing) {
    cursor: default;
  }

  .seg-box {
    position: absolute;
    border: 1.5px solid var(--seg);
    background: var(--seg-soft);
    border-radius: 3px;
    pointer-events: auto;
    cursor: pointer;
    transition:
      background 0.12s ease,
      box-shadow 0.12s ease,
      opacity 0.12s ease;
    box-sizing: border-box;
  }
  .seg-box:hover {
    background: var(--seg-strong);
    z-index: 3;
  }
  .seg-box.selected {
    background: var(--seg-strong);
    border-width: 2px;
    box-shadow:
      0 0 0 2px color-mix(in srgb, var(--seg) 38%, transparent),
      0 6px 18px color-mix(in srgb, var(--seg) 26%, transparent);
    z-index: 5;
  }
  .seg-box.edit {
    cursor: move;
  }
  .seg-box.drawing-disabled {
    pointer-events: none;
  }
  .seg-box.dimmed {
    opacity: 0.72;
  }
  .seg-box.dimmed:hover {
    opacity: 1;
  }

  .seg-badge {
    position: absolute;
    top: -10px;
    left: -2px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 1px 5px;
    min-height: 16px;
    border-radius: 5px;
    background: var(--seg);
    color: #fff;
    font-family: var(--font-sans);
    font-size: 10px;
    font-weight: 700;
    line-height: 1.3;
    letter-spacing: 0.01em;
    white-space: nowrap;
    pointer-events: none;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.22);
    z-index: 2;
  }
  .seg-type {
    display: none;
    font-weight: 600;
    opacity: 0.94;
  }
  .seg-box:hover .seg-type,
  .seg-box.selected .seg-type {
    display: inline;
  }

  .handle {
    position: absolute;
    width: 10px;
    height: 10px;
    padding: 0;
    margin: 0;
    background: var(--surface);
    border: 2px solid var(--seg);
    border-radius: 3px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.22);
    z-index: 6;
  }
  .handle-nw { top: -5px; left: -5px; cursor: nwse-resize; }
  .handle-n { top: -5px; left: calc(50% - 5px); cursor: ns-resize; }
  .handle-ne { top: -5px; right: -5px; cursor: nesw-resize; }
  .handle-e { top: calc(50% - 5px); right: -5px; cursor: ew-resize; }
  .handle-se { bottom: -5px; right: -5px; cursor: nwse-resize; }
  .handle-s { bottom: -5px; left: calc(50% - 5px); cursor: ns-resize; }
  .handle-sw { bottom: -5px; left: -5px; cursor: nesw-resize; }
  .handle-w { top: calc(50% - 5px); left: -5px; cursor: ew-resize; }

  .draft-box {
    position: absolute;
    border: 1.8px dashed var(--accent);
    background: color-mix(in srgb, var(--accent) 16%, transparent);
    border-radius: 3px;
    pointer-events: none;
    z-index: 7;
  }

  .drawing-hint {
    position: sticky;
    bottom: 14px;
    left: 50%;
    width: fit-content;
    transform: translateX(-50%);
    margin: 0 auto 14px;
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 7px 12px;
    border-radius: 999px;
    background: color-mix(in srgb, var(--ink) 88%, transparent);
    color: var(--bg);
    font-size: 11.5px;
    font-weight: 550;
    box-shadow: var(--shadow-md);
    pointer-events: none;
    z-index: 6;
    white-space: nowrap;
  }
  .drawing-hint.subtle {
    background: color-mix(in srgb, var(--bg-elevated) 90%, transparent);
    color: var(--muted);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
  }
  .drawing-hint :global(.kbd) {
    background: color-mix(in srgb, #fff 18%, transparent);
    border-color: transparent;
    color: inherit;
  }

  .hover-bar {
    position: fixed;
    left: 50%;
    bottom: 56px;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 8px;
    max-width: min(760px, calc(100vw - 80px));
    padding: 7px 12px;
    border-radius: 10px;
    background: color-mix(in srgb, var(--surface) 96%, transparent);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-md);
    font-size: 12px;
    color: var(--ink-2);
    pointer-events: none;
    z-index: 20;
    backdrop-filter: blur(10px);
    animation: fadeIn 0.12s ease both;
  }
  .hover-dot {
    flex: none;
    width: 9px;
    height: 9px;
    border-radius: 3px;
    background: var(--seg);
  }
  .hover-bar strong {
    color: var(--ink);
    font-weight: 650;
    white-space: nowrap;
  }
  .hover-meta {
    color: var(--muted);
    font-size: 11px;
    white-space: nowrap;
  }
  .hover-text {
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
    border-left: 1px solid var(--border);
    padding-left: 8px;
  }

  @media (max-width: 1100px) {
    .viewer-toolbar {
      padding: 5px 8px;
      gap: 4px;
    }
    .tool-divider {
      margin: 0 2px;
    }
    .edit-toggle span {
      display: none;
    }
    .viewer-inner {
      padding: 20px 16px 40px;
    }
  }
</style>
