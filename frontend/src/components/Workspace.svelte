<script lang="ts">
  import { onMount, tick } from 'svelte';
  import AssistantPanel from './AssistantPanel.svelte';
  import Icon from './Icon.svelte';
  import Inspector from './Inspector.svelte';
  import OptionsPopover from './OptionsPopover.svelte';
  import PdfViewer from './PdfViewer.svelte';
  import PreviewPane from './PreviewPane.svelte';
  import SavedTranslationsModal from './SavedTranslationsModal.svelte';
  import TranslateModal from './TranslateModal.svelte';
  import {
    ApiError,
    convertDocument,
    deleteTranslation,
    downloadBlob,
    getDocument,
    getJob,
    getTranslation,
    listJobs,
    listTranslations,
    putDocument,
    startAnalysis,
    waitForJob,
  } from '$lib/api';
  import type {
    AnalyzePayload,
    BBox,
    DocumentData,
    Job,
    Notify,
    Segment,
    SegmentType,
    ServiceInfo,
    TranslationResult,
    TranslationSummary,
  } from '$lib/types';
  import { ALL_SEGMENT_TYPES } from '$lib/types';

  type Props = {
    doc: DocumentData;
    info: ServiceInfo | null;
    theme: 'light' | 'dark';
    notify: Notify;
    onBack: () => void;
    onSaved: (doc: DocumentData) => void;
    onRefreshInfo: () => Promise<void> | void;
    onToggleTheme: () => void;
  };

  let { doc, info, theme, notify, onBack, onSaved, onRefreshInfo, onToggleTheme }: Props = $props();

  let working = $state<DocumentData>(JSON.parse(JSON.stringify(doc)) as DocumentData);
  let pageNumber = $state(1);
  let selectedId = $state<string | null>(null);
  let visibleTypes = $state<Set<SegmentType>>(new Set(ALL_SEGMENT_TYPES));
  let editMode = $state(false);
  let drawing = $state(false);
  let dirty = $state(false);
  let saving = $state(false);

  let panelTab = $state<'inspect' | 'preview' | 'assistant'>('inspect');
  let panelOpen = $state(true);

  let exportOpen = $state(false);
  let exportToc = $state(false);
  let exporting = $state<string | null>(null);

  let optionsOpen = $state(false);
  let translationResult = $state<TranslationResult | null>(null);
  let translations = $state<TranslationSummary[]>([]);
  let translationsOpen = $state(false);
  let translationsLoading = $state(false);
  let translationsError = $state('');
  let openingTranslationId = $state<string | null>(null);
  let deletingTranslationId = $state<string | null>(null);
  let recoveringTranslation = $state<Job | null>(null);
  let recoveryStopped = false;

  let previewHtml = $state('');
  let previewLoading = $state(false);
  let previewError = $state('');

  let reanalyzing = $state(false);
  let reanalyzeProgress = $state(0);
  let reanalyzeStage = $state('');

  let pageCount = $derived(working.pages.length);
  let currentPage = $derived(working.pages.find((page) => page.number === pageNumber) ?? working.pages[0]);
  let pageSegments = $derived(
    currentPage ? [...currentPage.segments].sort((a, b) => a.reading_order - b.reading_order) : [],
  );
  let selectedSegment = $derived(pageSegments.find((segment) => segment.id === selectedId) ?? null);
  let stats = $derived.by(() => {
    let segments = 0;
    let ocr = 0;
    for (const page of working.pages) {
      segments += page.segments.length;
      if (page.ocr_used) ocr += 1;
    }
    return { segments, ocr };
  });

  $effect(() => {
    const title = working.title || working.filename.replace(/\.pdf$/i, '');
    document.title = `${title} · Paperstruct`;
  });

  $effect(() => {
    if (pageNumber > pageCount && pageCount > 0) pageNumber = 1;
    drawing = false;
  });

  function errorMessage(error: unknown): string {
    if (error instanceof ApiError) return error.message;
    if (error instanceof Error) return error.message;
    return 'Something went wrong.';
  }

  async function refreshTranslations(showError = false): Promise<void> {
    if (!working.id || translationsLoading) return;
    translationsLoading = true;
    if (showError) translationsError = '';
    try {
      const result = await listTranslations(working.id);
      translations = result.translations;
      translationsError = '';
    } catch (error) {
      translationsError = errorMessage(error);
      if (showError) notify(translationsError, 'error');
    } finally {
      translationsLoading = false;
    }
  }

  function openTranslations() {
    translationsOpen = true;
    void refreshTranslations(true);
  }

  async function deleteSavedTranslation(item: TranslationSummary): Promise<void> {
    if (deletingTranslationId) return;
    if (!window.confirm(`Delete the saved ${item.language_name} translation?`)) return;
    deletingTranslationId = item.id;
    try {
      await deleteTranslation(working.id, item.id);
      translations = translations.filter((translation) => translation.id !== item.id);
      notify(`${item.language_name} translation deleted.`, 'success');
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      deletingTranslationId = null;
    }
  }

  async function openSavedTranslation(item: TranslationSummary): Promise<void> {
    if (openingTranslationId) return;
    openingTranslationId = item.id;
    try {
      translationResult = await getTranslation(working.id, item.id);
      translationsOpen = false;
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      openingTranslationId = null;
    }
  }

  async function followRecoveredTranslation(jobId: string): Promise<void> {
    while (!recoveryStopped) {
      let job: Job;
      try {
        job = await getJob(jobId);
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) {
          recoveringTranslation = null;
          return;
        }
        // The service may be restarting between polls; keep watching this job id.
        await new Promise((resolve) => window.setTimeout(resolve, 1200));
        continue;
      }
      recoveringTranslation = job;
      if (job.document_id && job.document_id !== working.id) {
        recoveringTranslation = null;
        return;
      }
      if (job.status === 'queued' || job.status === 'running') {
        await new Promise((resolve) => window.setTimeout(resolve, 800));
        continue;
      }
      recoveringTranslation = null;
      if (job.status === 'succeeded' && job.result) {
        translationResult = job.result as TranslationResult;
        void refreshTranslations();
        notify('Recovered translation is ready.', 'success');
      } else if (job.status === 'failed') {
        notify(job.error?.message ?? 'Translation failed.', 'error');
      }
      return;
    }
  }

  async function resumeActiveTranslation(): Promise<void> {
    try {
      const result = await listJobs(working.id, true, 20);
      const job = result.jobs.find(
        (item) => item.kind === 'translate' && (item.status === 'queued' || item.status === 'running'),
      );
      if (job) {
        recoveringTranslation = job;
        void followRecoveredTranslation(job.id);
      }
    } catch {
      // Background recovery is best-effort; normal workspace loading is unaffected.
    }
  }

  onMount(() => {
    void refreshTranslations();
    void resumeActiveTranslation();
    return () => {
      recoveryStopped = true;
    };
  });

  function markDirty() {
    dirty = true;
  }

  function selectSegment(id: string | null) {
    selectedId = id;
  }

  function selectFromList(id: string) {
    const segment = currentPage?.segments.find((item) => item.id === id);
    if (!segment) return;
    selectedId = id;
    if (!visibleTypes.has(segment.type)) {
      const next = new Set(visibleTypes);
      next.add(segment.type);
      visibleTypes = next;
    }
  }

  function toggleType(type: SegmentType) {
    const next = new Set(visibleTypes);
    if (next.has(type)) next.delete(type);
    else next.add(type);
    visibleTypes = next;
  }

  function setVisible(types: Set<SegmentType>) {
    visibleTypes = new Set(types);
  }

  function toggleEdit() {
    drawing = false;
    editMode = !editMode;
  }

  function toggleDraw() {
    if (drawing) {
      drawing = false;
      return;
    }
    editMode = true;
    drawing = true;
    if (panelTab !== 'inspect') {
      // Keep assistant open if reviewing; otherwise switch to inspect for the new region.
      if (panelTab === 'preview') panelTab = 'inspect';
    }
  }

  function updateSegment(id: string, patch: Partial<Segment>) {
    if (!currentPage) return;
    const segment = currentPage.segments.find((item) => item.id === id);
    if (!segment) return;
    Object.assign(segment, patch);
    dirty = true;
  }

  function transformSegment(id: string, bbox: BBox) {
    if (!currentPage) return;
    const segment = currentPage.segments.find((item) => item.id === id);
    if (!segment) return;
    segment.bbox = { ...bbox };
  }

  function normalizeOrder() {
    if (!currentPage) return;
    const ordered = [...currentPage.segments].sort((a, b) => a.reading_order - b.reading_order);
    ordered.forEach((segment, index) => {
      segment.reading_order = index;
    });
  }

  function deleteSegment(id: string) {
    if (!currentPage) return;
    const index = currentPage.segments.findIndex((item) => item.id === id);
    if (index < 0) return;
    currentPage.segments.splice(index, 1);
    normalizeOrder();
    if (selectedId === id) selectedId = null;
    drawing = false;
    dirty = true;
  }

  function reorderSegment(id: string, direction: 'up' | 'down') {
    if (!currentPage) return;
    const ordered = [...currentPage.segments].sort((a, b) => a.reading_order - b.reading_order);
    const index = ordered.findIndex((item) => item.id === id);
    const swap = direction === 'up' ? index - 1 : index + 1;
    if (index < 0 || swap < 0 || swap >= ordered.length) return;
    const current = ordered[index];
    ordered[index] = ordered[swap];
    ordered[swap] = current;
    ordered.forEach((segment, order) => {
      segment.reading_order = order;
    });
    dirty = true;
  }

  function createSegment(bbox: BBox) {
    if (!currentPage) return;
    let id = '';
    do {
      id = `p${currentPage.number}-e${Math.random().toString(36).slice(2, 7)}`;
    } while (currentPage.segments.some((segment) => segment.id === id));
    const maxOrder = currentPage.segments.reduce((max, segment) => Math.max(max, segment.reading_order), -1);
    const segment: Segment = {
      id,
      page: currentPage.number,
      type: 'text',
      bbox,
      text: '',
      html: null,
      latex: null,
      reading_order: maxOrder + 1,
      confidence: null,
      source: 'user',
      raw_label: 'user:text',
      text_source: 'none',
      level: null,
      links: [],
    };
    currentPage.segments.push(segment);
    selectedId = id;
    drawing = false;
    dirty = true;
    if (panelTab === 'preview') panelTab = 'inspect';
    void tick().then(() => {
      const textarea = document.querySelector<HTMLTextAreaElement>('.editor-section textarea');
      textarea?.focus();
    });
  }

  async function saveDocument(quiet = false, refreshPreview = true): Promise<boolean> {
    if (!dirty) return true;
    if (saving) return false;
    saving = true;
    try {
      const saved = await putDocument(working);
      working.updated_at = saved.updated_at;
      working.title = saved.title;
      saved.pages.forEach((page, index) => {
        if (working.pages[index]) working.pages[index].image = page.image ?? null;
      });
      dirty = false;
      onSaved(saved);
      if (!quiet) notify('Changes saved.', 'success');
      if (refreshPreview && panelTab === 'preview') void loadPreview();
      return true;
    } catch (error) {
      notify(errorMessage(error), 'error');
      return false;
    } finally {
      saving = false;
    }
  }

  async function loadPreview() {
    if (previewLoading) return;
    previewLoading = true;
    previewError = '';
    try {
      const { blob } = await convertDocument(working.id, {
        format: 'html',
        toc: exportToc,
        embed_images: true,
        include_page_furniture: false,
      });
      previewHtml = await blob.text();
    } catch (error) {
      previewError = errorMessage(error);
    } finally {
      previewLoading = false;
    }
  }

  async function selectTab(tab: 'inspect' | 'preview' | 'assistant') {
    if (tab === 'preview') {
      if (dirty) {
        const ok = await saveDocument(true, false);
        if (!ok) return;
      }
      panelTab = 'preview';
      panelOpen = true;
      await loadPreview();
      return;
    }
    panelTab = tab;
    panelOpen = true;
  }

  async function doExport(format: 'markdown' | 'html' | 'json' | 'zip') {
    if (exporting) return;
    if (dirty) {
      const ok = await saveDocument(true, false);
      if (!ok) return;
    }
    exporting = format;
    try {
      const { blob, filename } = await convertDocument(working.id, {
        format,
        toc: exportToc,
        embed_images: format === 'markdown' || format === 'html',
        include_page_furniture: false,
      });
      downloadBlob(blob, filename);
      exportOpen = false;
      notify(`Exported ${filename}`, 'success');
    } catch (error) {
      notify(errorMessage(error), 'error');
    } finally {
      exporting = null;
    }
  }

  async function handleReanalyze(options: AnalyzePayload): Promise<boolean> {
    if (dirty && !window.confirm('Re-analyzing replaces your unsaved edits and current segments. Continue?')) {
      return false;
    }
    reanalyzing = true;
    reanalyzeProgress = 0;
    reanalyzeStage = 'Starting analysis';
    try {
      const started = await startAnalysis(working.id, options, true);
      let fresh: DocumentData;
      if ('status' in started && 'progress' in started) {
        const finished = await waitForJob(started.id, (update) => {
          reanalyzeProgress = update.progress;
          reanalyzeStage = update.message ? `${update.stage} · ${update.message}` : update.stage || 'Analyzing';
        });
        if (finished.status !== 'succeeded') {
          throw new ApiError(finished.error?.message ?? 'Analysis failed.', {
            code: finished.error?.code ?? 'analysis_failed',
          });
        }
        fresh = await getDocument(working.id);
      } else {
        fresh = started;
      }
      working = fresh;
      pageNumber = 1;
      selectedId = null;
      visibleTypes = new Set(ALL_SEGMENT_TYPES);
      drawing = false;
      dirty = false;
      previewHtml = '';
      onSaved(fresh);
      if (panelTab === 'preview') await loadPreview();
      notify('Document re-analyzed.', 'success');
      return true;
    } catch (error) {
      notify(errorMessage(error), 'error');
      if (error instanceof ApiError && (error.code === 'model_unavailable' || error.code === 'ocr_unavailable')) {
        void onRefreshInfo();
      }
      return false;
    } finally {
      reanalyzing = false;
    }
  }

  function jumpToSegment(page: number, segmentId: string) {
    if (!working.pages.length) return;
    const targetPage = Math.min(Math.max(1, page), pageCount);
    pageNumber = targetPage;
    const segment = working.pages[targetPage - 1]?.segments.find((item) => item.id === segmentId);
    selectedId = segment ? segmentId : null;
    if (segment && !visibleTypes.has(segment.type)) {
      const next = new Set(visibleTypes);
      next.add(segment.type);
      visibleTypes = next;
    }
    drawing = false;
  }

  function applySuggestionText(segmentId: string, text: string) {
    for (const page of working.pages) {
      const segment = page.segments.find((item) => item.id === segmentId);
      if (!segment) continue;
      segment.text = text;
      segment.links = [];
      pageNumber = page.number;
      selectedId = segmentId;
      if (!visibleTypes.has(segment.type)) {
        const next = new Set(visibleTypes);
        next.add(segment.type);
        visibleTypes = next;
      }
      drawing = false;
      dirty = true;
      return;
    }
  }

  function goToPage(next: number) {
    if (next < 1 || next > pageCount || next === pageNumber) return;
    pageNumber = next;
    selectedId = null;
    drawing = false;
  }

  function isEditableTarget(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
  }

  function handleKeydown(event: KeyboardEvent) {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') {
      event.preventDefault();
      if (dirty && !saving) void saveDocument();
      return;
    }
    if (isEditableTarget(event.target)) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Escape') {
      if (exportOpen) {
        exportOpen = false;
      } else if (optionsOpen) {
        optionsOpen = false;
      } else if (drawing) {
        drawing = false;
      } else if (selectedId) {
        selectedId = null;
      }
      return;
    }
    if (event.key === 'e' || event.key === 'E') {
      event.preventDefault();
      toggleEdit();
      return;
    }
    if (event.key === 'n' || event.key === 'N') {
      event.preventDefault();
      toggleDraw();
      return;
    }
    if ((event.key === 'Delete' || event.key === 'Backspace') && selectedId && editMode) {
      event.preventDefault();
      deleteSegment(selectedId);
      return;
    }
    if (event.key === 'PageDown' || event.key === 'ArrowRight') {
      event.preventDefault();
      goToPage(pageNumber + 1);
      return;
    }
    if (event.key === 'PageUp' || event.key === 'ArrowLeft') {
      event.preventDefault();
      goToPage(pageNumber - 1);
    }
  }

  function handleVisibility(types: Set<SegmentType>) {
    setVisible(types);
  }
</script>

<svelte:window onkeydown={handleKeydown} />

<div class="workspace">
  <header class="topbar">
    <div class="topbar-left">
      <button class="brand-btn" onclick={onBack} title="Back to library" aria-label="Back to library">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 32 32" width="24" height="24">
            <rect width="32" height="32" rx="8" fill="currentColor" />
            <path d="M10 7h8l5 5v13a1 1 0 0 1-1 1H10a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z" fill="var(--surface)" />
            <path d="M18 7v5h5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
            <rect x="12.5" y="15" width="7" height="1.7" rx="0.85" fill="var(--accent)" />
            <rect x="12.5" y="18.5" width="9" height="1.7" rx="0.85" fill="var(--accent)" />
            <rect x="12.5" y="22" width="5.5" height="1.7" rx="0.85" fill="var(--accent)" />
          </svg>
        </span>
        <span class="brand-name">Paperstruct</span>
      </button>
      <span class="v-divider"></span>
      <div class="doc-heading">
        <strong title={working.title || working.filename}>{working.title || working.filename.replace(/\.pdf$/i, '')}</strong>
        <span class="doc-sub">
          {working.filename} · {pageCount} page{pageCount === 1 ? '' : 's'} · {stats.segments} regions
          {#if working.analysis?.backend} · {working.analysis.backend}{/if}
          {#if stats.ocr > 0} · OCR on {stats.ocr} page{stats.ocr === 1 ? '' : 's'}{/if}
        </span>
      </div>
    </div>

    <div class="topbar-right">
      {#if dirty}
        <span class="dirty-pill" title="Unsaved changes"><span class="dirty-dot"></span> Unsaved</span>
      {/if}
      <button class="btn btn-sm save-btn" class:primary={dirty} onclick={() => void saveDocument()} disabled={!dirty || saving} title="Save edits (Ctrl/⌘+S)">
        <Icon name={saving ? 'loader' : 'save'} size={14} class={saving ? 'spinner' : ''} />
        <span>{saving ? 'Saving…' : 'Save'}</span>
      </button>

      <div class="menu-wrap">
        <button class="btn btn-sm" onclick={() => (exportOpen = !exportOpen)} aria-expanded={exportOpen} aria-haspopup="menu" title="Export document">
          <Icon name="download" size={14} /> <span>Export</span> <Icon name="chevron-down" size={13} />
        </button>
        {#if exportOpen}
          <button class="menu-scrim" aria-label="Close export menu" onclick={() => (exportOpen = false)}></button>
          <div class="export-menu" role="menu">
            <div class="export-head">
              <p class="menu-kicker">Clean output</p>
              <strong>Export document</strong>
            </div>
            <label class="export-toc">
              <input type="checkbox" bind:checked={exportToc} />
              <span>Include table of contents</span>
            </label>
            <div class="export-list">
              <button class="export-item" role="menuitem" onclick={() => void doExport('markdown')} disabled={exporting !== null}>
                <span class="export-ic md">MD</span>
                <span class="export-copy"><strong>Markdown</strong><small>Headings, lists, HTML tables, LaTeX, embedded images</small></span>
                {#if exporting === 'markdown'}<Icon name="loader" size={15} class="spinner" />{:else}<Icon name="arrow" size={14} />{/if}
              </button>
              <button class="export-item" role="menuitem" onclick={() => void doExport('html')} disabled={exporting !== null}>
                <span class="export-ic html">HTML</span>
                <span class="export-copy"><strong>Standalone HTML</strong><small>Typeset page with embedded images and TOC</small></span>
                {#if exporting === 'html'}<Icon name="loader" size={15} class="spinner" />{:else}<Icon name="arrow" size={14} />{/if}
              </button>
              <button class="export-item" role="menuitem" onclick={() => void doExport('json')} disabled={exporting !== null}>
                <span class="export-ic json">JSON</span>
                <span class="export-copy"><strong>Canonical JSON</strong><small>Versioned schema 1.0 with boxes, order and confidence</small></span>
                {#if exporting === 'json'}<Icon name="loader" size={15} class="spinner" />{:else}<Icon name="arrow" size={14} />{/if}
              </button>
              <button class="export-item" role="menuitem" onclick={() => void doExport('zip')} disabled={exporting !== null}>
                <span class="export-ic zip">ZIP</span>
                <span class="export-copy"><strong>Complete zip bundle</strong><small>Markdown, HTML, JSON and <code>_pictures/</code></small></span>
                {#if exporting === 'zip'}<Icon name="loader" size={15} class="spinner" />{:else}<Icon name="arrow" size={14} />{/if}
              </button>
            </div>
            <p class="export-foot">Edits are saved before export. Nothing is regenerated from the PDF.</p>
          </div>
        {/if}
      </div>

      {#if recoveringTranslation}
        <div
          class="recovery-pill"
          role="status"
          aria-live="polite"
          title={recoveringTranslation.message || recoveringTranslation.stage || 'Translation in progress'}
        >
          <Icon name="loader" size={13} class="spinner" />
          <span>
            {recoveringTranslation.status === 'queued'
              ? 'Translation queued'
              : `Translating ${Math.round(recoveringTranslation.progress)}%`}
          </span>
        </div>
      {/if}
      <button class="btn btn-sm translations-btn" onclick={openTranslations} title="Saved translations" aria-label="Saved translations">
        <Icon name="languages" size={14} />
        <span>Translations</span>
        {#if translations.length > 0}
          <span class="translation-count">{translations.length}</span>
        {/if}
      </button>
      <button class="icon-btn" class:active={panelOpen} onclick={() => (panelOpen = !panelOpen)} title={panelOpen ? 'Hide side panel' : 'Show side panel'} aria-label="Toggle side panel">
        <Icon name="panel" size={17} />
      </button>
      <button class="icon-btn" class:active={optionsOpen} onclick={() => (optionsOpen = !optionsOpen)} title="Analysis & OCR options" aria-label="Analysis and OCR options">
        <Icon name="settings" size={17} />
      </button>
      <button class="icon-btn" onclick={onToggleTheme} title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} aria-label="Toggle theme">
        <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={17} />
      </button>
      <button class="btn btn-sm back-btn" onclick={onBack} title="Back to library">
        <Icon name="library" size={14} /> <span>Library</span>
      </button>
    </div>
  </header>

  <div class="workspace-body" class:panel-closed={!panelOpen}>
    <PdfViewer
      doc={working}
      {pageNumber}
      segments={pageSegments}
      {visibleTypes}
      {selectedId}
      {editMode}
      {drawing}
      onSelect={selectSegment}
      onPageChange={goToPage}
      onTransform={transformSegment}
      onMutate={markDirty}
      onDraw={createSegment}
      onToggleEdit={toggleEdit}
    />

    {#if panelOpen}
      <aside class="right-panel" aria-label="Document side panel">
        <div class="panel-tabs" role="tablist" aria-label="Side panel views">
          <button class="panel-tab" class:active={panelTab === 'inspect'} role="tab" aria-selected={panelTab === 'inspect'} onclick={() => void selectTab('inspect')}>
            <Icon name="layers" size={15} /> <span>Inspect</span>
            <span class="tab-badge">{currentPage?.segments.length ?? 0}</span>
          </button>
          <button class="panel-tab" class:active={panelTab === 'preview'} role="tab" aria-selected={panelTab === 'preview'} onclick={() => void selectTab('preview')}>
            <Icon name="book" size={15} /> <span>Preview</span>
          </button>
          <button class="panel-tab" class:active={panelTab === 'assistant'} role="tab" aria-selected={panelTab === 'assistant'} onclick={() => void selectTab('assistant')}>
            <Icon name="sparkles" size={15} /> <span>Assistant</span>
            {#if info?.ai?.ready}
              <span class="ai-live" title={`${info.ai.provider_name} is available`}></span>
            {/if}
          </button>
        </div>
        <div class="panel-content" class:fill={panelTab !== 'inspect'}>
          {#if panelTab === 'inspect'}
            <Inspector
              {pageNumber}
              {pageCount}
              pageWidth={currentPage?.width ?? 1}
              pageHeight={currentPage?.height ?? 1}
              segments={pageSegments}
              selected={selectedSegment}
              {visibleTypes}
              {editMode}
              {drawing}
              onSelect={selectFromList}
              onToggleType={toggleType}
              onSetVisible={handleVisibility}
              onUpdate={updateSegment}
              onDelete={deleteSegment}
              onReorder={reorderSegment}
              onToggleDraw={toggleDraw}
            />
          {:else if panelTab === 'preview'}
            <PreviewPane html={previewHtml} loading={previewLoading} error={previewError} onRefresh={() => void loadPreview()} />
          {:else}
            <AssistantPanel
              docId={working.id}
              docTitle={working.title || working.filename}
              {info}
              {notify}
              onRefreshInfo={onRefreshInfo}
              onJump={jumpToSegment}
              onApplyText={applySuggestionText}
            />
          {/if}
        </div>
      </aside>
    {/if}
  </div>

  {#if optionsOpen}
    <OptionsPopover
      {info}
      doc={working}
      {dirty}
      {notify}
      onClose={() => (optionsOpen = false)}
      onReanalyze={handleReanalyze}
      onTranslationResult={(result) => {
        translationResult = result;
        void refreshTranslations();
      }}
      onRefreshInfo={onRefreshInfo}
    />
  {/if}

  {#if translationsOpen}
    <SavedTranslationsModal
      {translations}
      loading={translationsLoading}
      error={translationsError}
      openingId={openingTranslationId}
      deletingId={deletingTranslationId}
      onOpen={(item) => void openSavedTranslation(item)}
      onDelete={(item) => void deleteSavedTranslation(item)}
      onRefresh={() => void refreshTranslations(true)}
      onClose={() => (translationsOpen = false)}
    />
  {/if}

  {#if translationResult}
    <TranslateModal result={translationResult} {notify} onClose={() => (translationResult = null)} />
  {/if}

  {#if reanalyzing}
    <div class="busy-overlay" role="alertdialog" aria-modal="true" aria-label="Re-analyzing document">
      <div class="busy-card">
        <div class="busy-icon"><Icon name="loader" size={24} class="spinner" /></div>
        <div class="busy-copy">
          <strong>Re-analyzing document</strong>
          <span>{reanalyzeStage || 'Working…'}</span>
        </div>
        <div class="busy-bar"><span style={`width:${Math.max(3, reanalyzeProgress)}%`}></span></div>
        <div class="busy-foot">
          <span>{Math.round(reanalyzeProgress)}%</span>
          <span>Manual edits will be replaced when analysis completes</span>
        </div>
      </div>
    </div>
  {/if}
</div>

<style>
  .workspace {
    height: 100%;
    display: flex;
    flex-direction: column;
    background: var(--bg);
    overflow: hidden;
  }
  .topbar {
    flex: none;
    height: var(--topbar-h);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 0 14px 0 14px;
    border-bottom: 1px solid var(--border);
    background: color-mix(in srgb, var(--bg-elevated) 94%, transparent);
    backdrop-filter: blur(14px);
    z-index: 30;
  }
  .topbar-left {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
    flex: 1;
  }
  .brand-btn {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 0;
    background: transparent;
    padding: 4px 5px;
    margin-left: -5px;
    border-radius: 8px;
    color: var(--ink);
    font-weight: 700;
    font-size: 14.5px;
    letter-spacing: -0.02em;
  }
  .brand-btn:hover {
    background: var(--surface-2);
  }
  .brand-mark {
    display: inline-flex;
    color: var(--ink);
  }
  .v-divider {
    width: 1px;
    height: 24px;
    background: var(--border);
    flex: none;
  }
  .doc-heading {
    display: flex;
    flex-direction: column;
    gap: 0;
    min-width: 0;
    line-height: 1.3;
  }
  .doc-heading strong {
    font-size: 13.5px;
    font-weight: 650;
    letter-spacing: -0.012em;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: min(44vw, 520px);
  }
  .doc-sub {
    font-size: 10.5px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: min(46vw, 560px);
  }
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 5px;
    flex: none;
  }
  .dirty-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 7px;
    border-radius: 999px;
    background: var(--warning-soft);
    color: var(--warning);
    font-size: 10.5px;
    font-weight: 650;
    white-space: nowrap;
  }
  .dirty-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--warning);
  }
  .save-btn.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  :root[data-theme='dark'] .save-btn.primary {
    color: #0f172b;
  }
  .save-btn.primary:hover:not(:disabled) {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
  }
  .back-btn {
    margin-left: 3px;
  }
  .recovery-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 9px;
    border-radius: 999px;
    border: 1px solid color-mix(in srgb, var(--accent) 26%, var(--border));
    background: color-mix(in srgb, var(--accent) 9%, var(--surface));
    color: var(--accent);
    font-size: 10.5px;
    font-weight: 650;
    white-space: nowrap;
  }
  .translations-btn {
    gap: 6px;
  }
  .translation-count {
    display: inline-grid;
    place-items: center;
    min-width: 18px;
    height: 18px;
    padding: 0 5px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    line-height: 1;
    color: var(--muted);
  }
  .menu-wrap {
    position: relative;
  }
  .menu-scrim {
    position: fixed;
    inset: 0;
    z-index: 40;
    border: 0;
    background: transparent;
    cursor: default;
  }
  .export-menu {
    position: fixed;
    top: calc(var(--topbar-h) + 8px);
    right: 14px;
    width: min(372px, calc(100vw - 20px));
    z-index: 45;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow-lg);
    overflow: hidden;
    animation: fadeUp 0.16s ease both;
  }
  .export-head {
    padding: 13px 15px 9px;
  }
  .menu-kicker {
    margin: 0 0 1px;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--faint);
  }
  .export-head strong {
    font-size: 14px;
    font-weight: 680;
    letter-spacing: -0.012em;
  }
  .export-toc {
    display: flex;
    align-items: center;
    gap: 7px;
    margin: 0 15px 9px;
    padding: 7px 9px;
    border-radius: 8px;
    background: var(--surface-2);
    font-size: 12px;
    color: var(--ink-2);
    cursor: pointer;
  }
  .export-toc input {
    accent-color: var(--accent);
    width: 14px;
    height: 14px;
    margin: 0;
  }
  .export-list {
    display: flex;
    flex-direction: column;
    padding: 0 7px 6px;
    gap: 1px;
  }
  .export-item {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    text-align: left;
    padding: 8px 8px;
    border: 0;
    border-radius: 9px;
    background: transparent;
    color: var(--ink);
  }
  .export-item:hover:not(:disabled) {
    background: var(--surface-2);
  }
  .export-ic {
    flex: none;
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: grid;
    place-items: center;
    font-family: var(--font-mono);
    font-size: 9px;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: var(--surface-2);
    color: var(--muted);
    border: 1px solid var(--border);
  }
  .export-ic.md {
    background: color-mix(in srgb, #2f6ef0 12%, var(--surface));
    color: #2f6ef0;
    border-color: color-mix(in srgb, #2f6ef0 24%, var(--border));
  }
  .export-ic.html {
    background: color-mix(in srgb, #e5601f 12%, var(--surface));
    color: #e5601f;
    border-color: color-mix(in srgb, #e5601f 24%, var(--border));
  }
  .export-ic.json {
    background: color-mix(in srgb, #7c5cff 12%, var(--surface));
    color: #7c5cff;
    border-color: color-mix(in srgb, #7c5cff 24%, var(--border));
  }
  .export-ic.zip {
    background: color-mix(in srgb, #d58a07 13%, var(--surface));
    color: #b97506;
    border-color: color-mix(in srgb, #d58a07 25%, var(--border));
  }
  .export-copy {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 1px;
  }
  .export-copy strong {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--ink);
  }
  .export-copy small {
    font-size: 10.5px;
    line-height: 1.35;
    color: var(--muted);
  }
  .export-copy code {
    font-family: var(--font-mono);
    font-size: 10px;
  }
  .export-item > :global(svg) {
    flex: none;
    color: var(--faint);
  }
  .export-foot {
    margin: 0;
    padding: 9px 15px 11px;
    border-top: 1px solid var(--border);
    font-size: 10.5px;
    line-height: 1.45;
    color: var(--faint);
    background: color-mix(in srgb, var(--surface-2) 35%, var(--surface));
  }

  .workspace-body {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 408px;
    position: relative;
  }
  .workspace-body.panel-closed {
    grid-template-columns: minmax(0, 1fr);
  }
  .right-panel {
    min-width: 0;
    min-height: 0;
    height: 100%;
    display: flex;
    flex-direction: column;
    background: var(--bg-elevated);
    border-left: 1px solid var(--border);
    animation: panelIn 0.18s ease both;
  }
  @keyframes panelIn {
    from {
      opacity: 0;
      transform: translateX(8px);
    }
    to {
      opacity: 1;
      transform: translateX(0);
    }
  }
  .panel-tabs {
    flex: none;
    display: flex;
    align-items: center;
    gap: 2px;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    background: color-mix(in srgb, var(--bg-elevated) 94%, transparent);
  }
  .panel-tab {
    flex: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    height: 30px;
    padding: 0 6px;
    border: 1px solid transparent;
    border-radius: 8px;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    position: relative;
    white-space: nowrap;
  }
  .panel-tab:hover {
    background: var(--surface-2);
    color: var(--ink);
  }
  .panel-tab.active {
    background: var(--surface);
    border-color: var(--border);
    color: var(--ink);
    box-shadow: var(--shadow-sm);
  }
  .panel-tab.active :global(svg) {
    color: var(--accent);
  }
  .tab-badge {
    font-size: 9.5px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 999px;
    background: var(--surface-2);
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .panel-tab.active .tab-badge {
    background: var(--accent-soft);
    color: var(--accent-ink);
  }
  .ai-live {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--success) 20%, transparent);
  }
  .panel-content {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    background: var(--bg-elevated);
  }
  .panel-content.fill {
    overflow: hidden;
  }
  .panel-content.fill > :global(*) {
    height: 100%;
  }

  .busy-overlay {
    position: fixed;
    inset: 0;
    z-index: 75;
    display: grid;
    place-items: center;
    padding: 20px;
    background: rgba(12, 11, 8, 0.46);
    backdrop-filter: blur(4px);
    animation: fadeIn 0.16s ease both;
  }
  .busy-card {
    width: min(430px, 100%);
    padding: 22px;
    border-radius: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-lg);
    display: flex;
    flex-direction: column;
    gap: 11px;
    animation: fadeUp 0.2s ease both;
  }
  .busy-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .busy-copy {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .busy-copy strong {
    font-family: var(--font-serif);
    font-size: 21px;
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .busy-copy span {
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.4;
  }
  .busy-bar {
    height: 6px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .busy-bar span {
    display: block;
    height: 100%;
    background: var(--accent);
    border-radius: inherit;
    transition: width 0.25s ease;
  }
  .busy-foot {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 10.5px;
    color: var(--faint);
  }
  .busy-foot span:first-child {
    font-weight: 700;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
  }

  @media (max-width: 1100px) {
    .workspace-body {
      grid-template-columns: minmax(0, 1fr) 350px;
    }
    .doc-heading strong {
      max-width: 28vw;
    }
    .doc-sub {
      max-width: 30vw;
    }
    .back-btn span {
      display: none;
    }
  }
  @media (max-width: 900px) {
    .workspace-body {
      grid-template-columns: minmax(0, 1fr);
    }
    .right-panel {
      position: absolute;
      top: 0;
      right: 0;
      bottom: 0;
      width: min(408px, 100vw);
      z-index: 25;
      box-shadow: -12px 0 40px rgba(0, 0, 0, 0.16);
    }
    .brand-name {
      display: none;
    }
    .v-divider {
      display: none;
    }
    .doc-heading strong {
      max-width: 34vw;
    }
    .doc-sub {
      display: none;
    }
    .save-btn span {
      display: none;
    }
    .topbar-right > .btn span {
      display: none;
    }
    .dirty-pill {
      font-size: 0;
      padding: 5px;
    }
  }
</style>
