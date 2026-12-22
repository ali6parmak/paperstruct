<script lang="ts">
  import { onMount } from 'svelte';
  import Icon from './components/Icon.svelte';
  import Landing from './components/Landing.svelte';
  import Workspace from './components/Workspace.svelte';
  import {
    ApiError,
    deleteDocument,
    getDocument,
    getInfo,
    listDocuments,
    startAnalysis,
    uploadDocument,
    waitForJob,
  } from '$lib/api';
  import { loadAnalyzeOptions } from '$lib/prefs';
  import type {
    AnalyzePayload,
    DocumentData,
    DocumentSummary,
    Notify,
    ServiceInfo,
    ToastTone,
  } from '$lib/types';

  type Toast = { id: number; message: string; tone: ToastTone };
  type OverlayState = {
    filename: string;
    progress: number;
    stage: string;
    message: string;
    error?: string;
    documentId?: string;
    options?: AnalyzePayload;
  };

  function initialTheme(): 'light' | 'dark' {
    try {
      const saved = localStorage.getItem('paperstruct:theme');
      if (saved === 'light' || saved === 'dark') return saved;
    } catch {
      /* ignore */
    }
    if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
      return 'dark';
    }
    return 'light';
  }

  let theme = $state<'light' | 'dark'>(initialTheme());
  let info = $state<ServiceInfo | null>(null);
  let documents = $state<DocumentSummary[]>([]);
  let loadingLibrary = $state(true);
  let view = $state<'landing' | 'workspace'>('landing');
  let currentDoc = $state<DocumentData | null>(null);
  let workspaceKey = $state(0);
  let overlay = $state<OverlayState | null>(null);
  let toasts = $state<Toast[]>([]);
  let toastSeq = 0;

  let busy = $derived(overlay !== null && !overlay.error);
  let overlayActionable = $derived(Boolean(overlay?.documentId && overlay?.options));

  $effect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('paperstruct:theme', theme);
    } catch {
      /* ignore */
    }
  });

  const notify: Notify = (message, tone = 'info') => {
    const id = ++toastSeq;
    toasts = [...toasts, { id, message, tone }];
    window.setTimeout(() => {
      toasts = toasts.filter((toast) => toast.id !== id);
    }, 4400);
  };

  function dismissToast(id: number) {
    toasts = toasts.filter((toast) => toast.id !== id);
  }

  function toggleTheme() {
    theme = theme === 'dark' ? 'light' : 'dark';
  }

  function errorText(error: unknown): string {
    if (error instanceof ApiError) return error.message;
    if (error instanceof Error) return error.message;
    return 'Something went wrong.';
  }

  async function refreshInfo(quiet = false): Promise<void> {
    try {
      info = await getInfo();
    } catch (error) {
      if (!quiet) notify(errorText(error), 'error');
    }
  }

  async function refreshLibrary(showLoading = true): Promise<void> {
    if (showLoading) loadingLibrary = true;
    try {
      const result = await listDocuments();
      documents = result.documents;
    } catch (error) {
      notify(errorText(error), 'error');
    } finally {
      loadingLibrary = false;
    }
  }

  function setUrlDocument(id: string | null) {
    const url = id ? `${location.pathname}?doc=${encodeURIComponent(id)}` : location.pathname;
    history.replaceState(null, '', url);
  }

  function openWorkspace(doc: DocumentData) {
    currentDoc = doc;
    workspaceKey += 1;
    view = 'workspace';
    overlay = null;
    setUrlDocument(doc.id);
  }

  function backToLibrary() {
    view = 'landing';
    currentDoc = null;
    setUrlDocument(null);
    document.title = 'Paperstruct — Turn any PDF into structured, readable content';
    void refreshLibrary();
  }

  async function analyzeExisting(target: { id: string; filename: string }, options: AnalyzePayload) {
    const filename = overlay?.filename ?? target.filename;
    overlay = {
      filename,
      progress: 0,
      stage: 'Starting analysis',
      message: 'Queued on the local worker',
      documentId: target.id,
      options,
    };
    try {
      const started = await startAnalysis(target.id, options, true);
      let doc: DocumentData;
      if ('status' in started && 'progress' in started) {
        const finished = await waitForJob(started.id, (job) => {
          if (overlay) {
            overlay = {
              ...overlay,
              progress: job.progress,
              stage: job.stage || 'Analyzing',
              message: job.message || '',
            };
          }
        });
        if (finished.status !== 'succeeded') {
          throw new ApiError(finished.error?.message ?? 'Analysis failed.', {
            code: finished.error?.code ?? 'analysis_failed',
          });
        }
        doc = await getDocument(target.id);
      } else {
        doc = started;
      }
      await refreshLibrary(false);
      openWorkspace(doc);
      notify('Document analyzed and ready.', 'success');
    } catch (error) {
      const message = errorText(error);
      overlay = {
        filename,
        progress: overlay?.progress ?? 0,
        stage: overlay?.stage ?? 'Analysis',
        message: '',
        error: message,
        documentId: target.id,
        options,
      };
      void refreshLibrary(false);
      if (error instanceof ApiError && (error.code === 'model_unavailable' || error.code === 'ocr_unavailable')) {
        void refreshInfo();
      }
    }
  }

  async function handleUpload(file: File) {
    overlay = {
      filename: file.name,
      progress: 0,
      stage: 'Uploading',
      message: 'Sending the PDF to your local server',
    };
    try {
      const summary = await uploadDocument(file, (percent) => {
        if (overlay) {
          overlay = {
            ...overlay,
            progress: percent,
            stage: 'Uploading',
            message: percent >= 100 ? 'Upload complete' : `${percent}% transferred`,
          };
        }
      });
      void refreshLibrary(false);
      await analyzeExisting({ id: summary.id, filename: summary.filename }, loadAnalyzeOptions());
    } catch (error) {
      overlay = {
        filename: file.name,
        progress: overlay?.progress ?? 0,
        stage: overlay?.stage ?? 'Uploading',
        message: '',
        error: errorText(error),
      };
      void refreshLibrary(false);
    }
  }

  async function retryOverlay() {
    if (!overlay?.documentId || !overlay.options) return;
    await analyzeExisting({ id: overlay.documentId, filename: overlay.filename }, overlay.options);
  }

  function dismissOverlay() {
    overlay = null;
    void refreshLibrary(false);
  }

  async function handleOpen(item: DocumentSummary) {
    if (!item.analyzed) {
      await analyzeExisting(item, loadAnalyzeOptions());
      return;
    }
    try {
      const doc = await getDocument(item.id);
      openWorkspace(doc);
    } catch (error) {
      if (error instanceof ApiError && error.code === 'document_not_analyzed') {
        await analyzeExisting(item, loadAnalyzeOptions());
      } else if (error instanceof ApiError && error.status === 404) {
        notify('That document no longer exists. Refreshing the library.', 'error');
        void refreshLibrary();
      } else {
        notify(errorText(error), 'error');
      }
    }
  }

  async function handleDelete(item: DocumentSummary) {
    try {
      await deleteDocument(item.id);
      notify(`Deleted ${item.filename}`, 'success');
      if (currentDoc?.id === item.id) backToLibrary();
      else await refreshLibrary();
    } catch (error) {
      notify(errorText(error), 'error');
    }
  }

  function handleSaved(saved: DocumentData) {
    currentDoc = saved;
    documents = documents.map((item) =>
      item.id === saved.id
        ? {
            ...item,
            title: saved.title ?? item.title,
            page_count: saved.pages.length,
            updated_at: saved.updated_at,
            analyzed: true,
            status: 'analyzed',
          }
        : item,
    );
  }

  onMount(() => {
    document.title = 'Paperstruct — Turn any PDF into structured, readable content';
    void refreshInfo(true);
    void (async () => {
      await refreshLibrary();
      const requested = new URLSearchParams(location.search).get('doc');
      if (!requested) return;
      try {
        const doc = await getDocument(requested);
        openWorkspace(doc);
      } catch (error) {
        if (error instanceof ApiError && error.code === 'document_not_analyzed') {
          const item = documents.find((entry) => entry.id === requested);
          if (item) {
            await analyzeExisting(item, loadAnalyzeOptions());
          } else {
            setUrlDocument(null);
            notify('That document no longer exists.', 'error');
          }
        } else if (error instanceof ApiError && error.status === 404) {
          setUrlDocument(null);
          notify('That document no longer exists.', 'error');
        } else {
          setUrlDocument(null);
          notify(errorText(error), 'error');
        }
      }
    })();
  });

  const stageIndex = $derived.by(() => {
    if (!overlay) return 0;
    if (overlay.error) return 1;
    if (overlay.stage === 'Uploading' && overlay.progress < 100) return 0;
    if (overlay.stage === 'Starting analysis' || overlay.stage === 'Done') return overlay.stage === 'Done' ? 2 : 1;
    return 1;
  });
</script>

{#if view === 'landing' || !currentDoc}
  <Landing
    {info}
    {documents}
    {loadingLibrary}
    {busy}
    {theme}
    onUpload={handleUpload}
    onOpen={handleOpen}
    onDelete={handleDelete}
    onRefresh={() => void refreshLibrary()}
    onToggleTheme={toggleTheme}
  />
{:else}
  {#key workspaceKey}
    <Workspace
      doc={currentDoc}
      {info}
      {theme}
      {notify}
      onBack={backToLibrary}
      onSaved={handleSaved}
      onRefreshInfo={() => refreshInfo()}
      onToggleTheme={toggleTheme}
    />
  {/key}
{/if}

{#if overlay}
  <div class="overlay" role="dialog" aria-modal="true" aria-label={overlay.error ? 'Analysis failed' : 'Analyzing PDF'}>
    <div class="overlay-card">
      <div class="overlay-art" class:error={Boolean(overlay.error)}>
        {#if overlay.error}
          <Icon name="alert" size={26} />
        {:else if overlay.stage === 'Done'}
          <Icon name="check" size={26} />
        {:else}
          <Icon name="file" size={26} />
        {/if}
        {#if busy}
          <span class="art-pulse"></span>
        {/if}
      </div>

      {#if overlay.error}
        <div class="overlay-copy">
          <p class="overlay-kicker">Analysis stopped</p>
          <h2>We couldn't finish this document</h2>
          <p class="overlay-file" title={overlay.filename}>{overlay.filename}</p>
        </div>
        <div class="overlay-error" role="alert">{overlay.error}</div>
        <div class="overlay-actions">
          {#if overlayActionable}
            <button class="btn" onclick={() => void retryOverlay()}>
              <Icon name="refresh" size={15} /> Try again
            </button>
          {/if}
          <button class="btn btn-primary" onclick={dismissOverlay}>Back to library</button>
        </div>
      {:else}
        <div class="overlay-copy">
          <p class="overlay-kicker">Paperstruct is reading your document</p>
          <h2>{overlay.stage === 'Uploading' ? 'Uploading PDF' : 'Structuring the document'}</h2>
          <p class="overlay-file" title={overlay.filename}>{overlay.filename}</p>
        </div>

        <div class="stage-track" aria-hidden="true">
          <div class="stage-node" class:active={stageIndex === 0} class:complete={stageIndex > 0}>
            <span>1</span> Upload
          </div>
          <div class="stage-line" class:complete={stageIndex > 0}></div>
          <div class="stage-node" class:active={stageIndex === 1} class:complete={stageIndex > 1}>
            <span>2</span> Analyze
          </div>
          <div class="stage-line" class:complete={stageIndex > 1}></div>
          <div class="stage-node" class:active={stageIndex === 2}>
            <span>3</span> Ready
          </div>
        </div>

        <div class="progress-wrap">
          <div class="progress-top">
            <strong>{overlay.stage || 'Working…'}</strong>
            <span>{Math.round(overlay.progress)}%</span>
          </div>
          <div class="progress-track">
            <span style={`width:${Math.max(2, overlay.progress)}%`}></span>
          </div>
          <p class="progress-msg">{overlay.message || 'Preparing…'}</p>
        </div>

        <p class="overlay-hint">
          <Icon name="info" size={13} />
          {overlay.stage === 'Uploading'
            ? 'Files are processed and stored on this server.'
            : 'First neural run downloads the 153 MB layout model once; later runs use the cache. Scanned pages may add OCR time.'}
        </p>
      {/if}
    </div>
  </div>
{/if}

<div class="toast-stack" aria-live="polite">
  {#each toasts as toast (toast.id)}
    <div class="toast {toast.tone}" role="status">
      <span class="toast-icon">
        <Icon name={toast.tone === 'error' ? 'alert' : toast.tone === 'success' ? 'check' : 'info'} size={15} />
      </span>
      <span class="toast-msg">{toast.message}</span>
      <button class="toast-close" onclick={() => dismissToast(toast.id)} aria-label="Dismiss notification">
        <Icon name="x" size={14} />
      </button>
    </div>
  {/each}
</div>

<style>
  .overlay {
    position: fixed;
    inset: 0;
    z-index: 90;
    display: grid;
    place-items: center;
    padding: 22px;
    background: rgba(12, 11, 8, 0.52);
    backdrop-filter: blur(7px);
    animation: fadeIn 0.18s ease both;
  }
  .overlay-card {
    width: min(520px, 100%);
    padding: 28px 28px 24px;
    border-radius: 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-lg);
    display: flex;
    flex-direction: column;
    gap: 18px;
    animation: fadeUp 0.28s cubic-bezier(0.2, 0.7, 0.2, 1) both;
  }
  .overlay-art {
    position: relative;
    width: 56px;
    height: 56px;
    border-radius: 16px;
    display: grid;
    place-items: center;
    background: linear-gradient(145deg, var(--accent-soft), color-mix(in srgb, var(--accent) 16%, var(--surface)));
    border: 1px solid color-mix(in srgb, var(--accent) 24%, var(--border));
    color: var(--accent);
  }
  .overlay-art.error {
    background: var(--danger-soft);
    border-color: color-mix(in srgb, var(--danger) 28%, var(--border));
    color: var(--danger);
  }
  .art-pulse {
    position: absolute;
    inset: -1px;
    border-radius: 16px;
    border: 2px solid color-mix(in srgb, var(--accent) 42%, transparent);
    animation: pulse 1.8s ease-out infinite;
  }
  @keyframes pulse {
    0% {
      transform: scale(0.96);
      opacity: 0.85;
    }
    70% {
      transform: scale(1.18);
      opacity: 0;
    }
    100% {
      opacity: 0;
    }
  }
  .overlay-copy {
    min-width: 0;
  }
  .overlay-kicker {
    margin: 0 0 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--accent);
  }
  .overlay-copy h2 {
    margin: 0 0 6px;
    font-family: var(--font-serif);
    font-size: 27px;
    line-height: 1.12;
    letter-spacing: -0.028em;
    font-weight: 600;
    color: var(--ink);
  }
  .overlay-file {
    margin: 0;
    font-size: 12px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .stage-track {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10.5px;
    font-weight: 650;
    color: var(--faint);
    letter-spacing: 0.01em;
  }
  .stage-node {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
    transition: color 0.2s ease;
  }
  .stage-node span {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-size: 9.5px;
    font-weight: 700;
    border: 1px solid var(--border-strong);
    background: var(--surface-2);
    color: var(--faint);
    transition:
      background 0.2s ease,
      color 0.2s ease,
      border-color 0.2s ease;
  }
  .stage-node.active {
    color: var(--ink);
  }
  .stage-node.active span {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .stage-node.complete span {
    background: var(--success-soft);
    border-color: color-mix(in srgb, var(--success) 36%, transparent);
    color: var(--success);
  }
  .stage-line {
    flex: 1;
    height: 1.5px;
    background: var(--border);
    border-radius: 2px;
    min-width: 12px;
  }
  .stage-line.complete {
    background: color-mix(in srgb, var(--success) 44%, var(--border));
  }
  .progress-wrap {
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
  }
  .progress-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 8px;
  }
  .progress-top strong {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--ink);
  }
  .progress-top span {
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--accent);
  }
  .progress-track {
    height: 6px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .progress-track span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, var(--accent), color-mix(in srgb, var(--accent) 68%, #d97706));
    transition: width 0.32s ease;
    position: relative;
    overflow: hidden;
  }
  .progress-track span::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(100deg, transparent 20%, rgba(255, 255, 255, 0.42) 50%, transparent 80%);
    background-size: 200% 100%;
    animation: shimmer 1.6s linear infinite;
  }
  @keyframes shimmer {
    to {
      background-position: -200% 0;
    }
  }
  .progress-msg {
    margin: 8px 0 0;
    font-size: 11px;
    color: var(--muted);
    min-height: 16px;
    line-height: 1.45;
  }
  .overlay-hint {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    margin: 0;
    font-size: 11px;
    line-height: 1.5;
    color: var(--faint);
  }
  .overlay-hint :global(svg) {
    flex: none;
    margin-top: 2px;
  }
  .overlay-error {
    padding: 11px 12px;
    border-radius: 10px;
    background: var(--danger-soft);
    border: 1px solid color-mix(in srgb, var(--danger) 22%, transparent);
    color: var(--danger);
    font-size: 12.5px;
    line-height: 1.5;
    overflow-wrap: anywhere;
  }
  .overlay-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    flex-wrap: wrap;
  }

  .toast-stack {
    position: fixed;
    left: 18px;
    bottom: 18px;
    z-index: 120;
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-width: min(380px, calc(100vw - 24px));
    pointer-events: none;
  }
  .toast {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    padding: 10px 10px 10px 11px;
    border-radius: 11px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-md);
    pointer-events: auto;
    animation: fadeUp 0.22s ease both;
    font-size: 12.5px;
    line-height: 1.45;
    color: var(--ink-2);
  }
  .toast.error {
    border-color: color-mix(in srgb, var(--danger) 30%, var(--border));
  }
  .toast.success {
    border-color: color-mix(in srgb, var(--success) 30%, var(--border));
  }
  .toast-icon {
    flex: none;
    margin-top: 1px;
    color: var(--accent);
  }
  .toast.error .toast-icon {
    color: var(--danger);
  }
  .toast.success .toast-icon {
    color: var(--success);
  }
  .toast-msg {
    flex: 1;
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .toast-close {
    flex: none;
    width: 20px;
    height: 20px;
    border: 0;
    border-radius: 5px;
    background: transparent;
    color: var(--faint);
    display: grid;
    place-items: center;
    padding: 0;
  }
  .toast-close:hover {
    background: var(--surface-2);
    color: var(--ink);
  }
</style>
