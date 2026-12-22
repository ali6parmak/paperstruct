<script lang="ts">
  import Icon from './Icon.svelte';
  import { pageImageUrl } from '$lib/api';
  import { alpha } from '$lib/colors';
  import type { DocumentSummary, ServiceInfo } from '$lib/types';

  type Props = {
    info: ServiceInfo | null;
    documents: DocumentSummary[];
    loadingLibrary: boolean;
    busy: boolean;
    theme: 'light' | 'dark';
    onUpload: (file: File) => void;
    onOpen: (item: DocumentSummary) => void;
    onDelete: (item: DocumentSummary) => void;
    onRefresh: () => void;
    onToggleTheme: () => void;
  };

  let {
    info,
    documents,
    loadingLibrary,
    busy,
    theme,
    onUpload,
    onOpen,
    onDelete,
    onRefresh,
    onToggleTheme,
  }: Props = $props();

  let fileInput: HTMLInputElement | undefined = $state();
  let dragActive = $state(false);
  let dragDepth = 0;
  let dropError = $state('');
  let brokenThumbs = $state<Record<string, boolean>>({});
  let confirmDelete = $state<DocumentSummary | null>(null);
  let uploadHints = $derived.by(() => {
    const hints: string[] = [];
    if (info?.limits.max_upload_mb != null) hints.push(`up to ${info.limits.max_upload_mb} MB`);
    if (info?.limits.max_pages != null) hints.push(`up to ${info.limits.max_pages} pages`);
    return hints;
  });

  const features = [
    { icon: 'layers', label: 'Layout & reading order', detail: '25 region types, editable boxes' },
    { icon: 'table', label: 'Tables & formulas', detail: 'HTML cells and LaTeX' },
    { icon: 'eye', label: 'OCR when needed', detail: 'Scanned pages become searchable' },
    { icon: 'download', label: 'Clean exports', detail: 'Markdown, HTML, JSON, zip' },
    { icon: 'sparkles', label: 'AI, your provider', detail: 'Local or hosted chat, translation, review' },
  ];

  function chooseFile() {
    if (busy) return;
    fileInput?.click();
  }

  function handlePicked(event: Event) {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) pick(file);
  }

  function pick(file: File) {
    dropError = '';
    if (!file.name.toLowerCase().endsWith('.pdf') && file.type !== 'application/pdf') {
      dropError = 'That file is not a PDF. Choose a .pdf file.';
      return;
    }
    if (file.size === 0) {
      dropError = 'That file is empty.';
      return;
    }
    onUpload(file);
  }

  function onDragEnter(event: DragEvent) {
    event.preventDefault();
    dragDepth += 1;
    if (!busy) dragActive = true;
  }
  function onDragLeave(event: DragEvent) {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dragActive = false;
  }
  function onDragOver(event: DragEvent) {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = busy ? 'none' : 'copy';
  }
  function onDrop(event: DragEvent) {
    event.preventDefault();
    dragDepth = 0;
    dragActive = false;
    if (busy) return;
    const file = event.dataTransfer?.files?.[0];
    if (file) pick(file);
  }

  function formatDate(iso?: string | null): string {
    if (!iso) return '';
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return '';
    const diff = Date.now() - date.getTime();
    const minutes = Math.floor(diff / 60000);
    if (minutes < 1) return 'just now';
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    if (days < 7) return `${days}d ago`;
    return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }

  function formatSize(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function statusLabel(doc: DocumentSummary): string {
    if (doc.status === 'analyzed') return 'Ready';
    if (doc.status === 'failed') return 'Failed';
    return 'Needs analysis';
  }
</script>

<div class="landing">
  <header class="nav">
    <a class="brand" href="/" aria-label="Paperstruct home" onclick={(event) => event.preventDefault()}>
      <span class="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 32 32" width="26" height="26">
          <rect width="32" height="32" rx="8" fill="currentColor" />
          <path d="M10 7h8l5 5v13a1 1 0 0 1-1 1H10a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z" fill="var(--surface)" />
          <path d="M18 7v5h5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
          <rect x="12.5" y="15" width="7" height="1.7" rx="0.85" fill="var(--accent)" />
          <rect x="12.5" y="18.5" width="9" height="1.7" rx="0.85" fill="var(--accent)" />
          <rect x="12.5" y="22" width="5.5" height="1.7" rx="0.85" fill="var(--accent)" />
        </svg>
      </span>
      <span class="brand-name">Paperstruct</span>
    </a>
    <nav class="nav-links" aria-label="Primary">
      <a href="/docs" target="_blank" rel="noopener">API docs <Icon name="external" size={12} /></a>
      <a href="https://github.com/ali6parmak/paperstruct" target="_blank" rel="noopener">GitHub <Icon name="external" size={12} /></a>
      <button class="icon-btn" onclick={onToggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} title="Toggle theme">
        <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={17} />
      </button>
    </nav>
  </header>

  <main class="landing-main">
    <section class="hero">
      <div class="eyebrow"><span class="eyebrow-dot"></span> Local-first document understanding</div>
      <h1>Turn any PDF into<br /><em>structured</em>, readable content.</h1>
      <p class="lede">
        Accurate layout, clean reading order, tables as HTML, formulas as LaTeX, and OCR for scans —
        inspected visually, corrected by hand, exported as Markdown, HTML, JSON, or a tidy zip.
      </p>

      <div
        class="dropzone"
        class:dragging={dragActive}
        class:disabled={busy}
        role="button"
        tabindex={busy ? -1 : 0}
        aria-label="Upload a PDF"
        onclick={chooseFile}
        onkeydown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            chooseFile();
          }
        }}
        ondragenter={onDragEnter}
        ondragleave={onDragLeave}
        ondragover={onDragOver}
        ondrop={onDrop}
      >
        <input bind:this={fileInput} type="file" accept="application/pdf,.pdf" hidden onchange={handlePicked} />
        <div class="drop-icon"><Icon name="upload" size={22} /></div>
        <div class="drop-copy">
          <strong>{dragActive ? 'Drop to analyze' : 'Drop a PDF here'}</strong>
          <span>or <u>browse your files</u>{#if uploadHints.length} · {uploadHints.join(', ')}{/if}</span>
        </div>
        <span class="drop-action">Choose PDF <Icon name="arrow" size={15} /></span>
      </div>
      {#if dropError}
        <p class="drop-error" role="alert"><Icon name="alert" size={14} /> {dropError}</p>
      {/if}
      <div class="hero-meta">
        <span><Icon name="check" size={13} /> Nothing leaves your machine</span>
        <span><Icon name="check" size={13} /> CPU by default, GPU when available</span>
        <span><Icon name="check" size={13} /> Editable, deterministic output</span>
      </div>
    </section>

    <section class="features" aria-label="Capabilities">
      {#each features as feature}
        <div class="feature">
          <span class="feature-icon"><Icon name={feature.icon} size={17} /></span>
          <div>
            <strong>{feature.label}</strong>
            <span>{feature.detail}</span>
          </div>
        </div>
      {/each}
    </section>

    <section class="library">
      <div class="library-head">
        <div>
          <p class="section-kicker">Library</p>
          <h2>Recent documents</h2>
        </div>
        <button class="btn btn-ghost btn-sm" onclick={onRefresh} disabled={loadingLibrary}>
          <Icon name="refresh" size={14} class={loadingLibrary ? 'spinner' : ''} /> Refresh
        </button>
      </div>

      {#if loadingLibrary && documents.length === 0}
        <div class="library-empty"><Icon name="loader" size={20} class="spinner" /> Loading your library…</div>
      {:else if documents.length === 0}
        <div class="library-empty">
          <span class="empty-icon"><Icon name="library" size={24} /></span>
          <strong>Your library is empty</strong>
          <p>Drop a PDF above. Uploaded documents stay on this server and are remembered between visits.</p>
        </div>
      {:else}
        <div class="doc-grid">
          {#each documents as doc (doc.id)}
            <article class="doc-card" class:analyzed={doc.analyzed}>
              <button class="doc-open" onclick={() => onOpen(doc)} aria-label={`${doc.analyzed ? 'Open' : 'Analyze'} ${doc.filename}`}>
                <div class="doc-thumb">
                  {#if doc.analyzed && !brokenThumbs[doc.id]}
                    <img
                      src={pageImageUrl(doc.id, 1, 96)}
                      alt=""
                      loading="lazy"
                      onerror={() => (brokenThumbs = { ...brokenThumbs, [doc.id]: true })}
                    />
                  {:else}
                    <Icon name="file" size={26} />
                  {/if}
                  <span class="doc-pages">{doc.page_count} {doc.page_count === 1 ? 'page' : 'pages'}</span>
                </div>
                <div class="doc-info">
                  <div class="doc-title-row">
                    <strong title={doc.title || doc.filename}>{doc.title || doc.filename.replace(/\.pdf$/i, '')}</strong>
                    <span
                      class="status-pill"
                      style={doc.analyzed
                        ? `background:${alpha('#177a43', 0.12)};color:var(--success)`
                        : doc.status === 'failed'
                          ? `background:${alpha('#be3a34', 0.12)};color:var(--danger)`
                          : `background:${alpha('#a95b09', 0.12)};color:var(--warning)`}
                    >
                      {statusLabel(doc)}
                    </span>
                  </div>
                  <p class="doc-filename" title={doc.filename}>{doc.filename}</p>
                  <p class="doc-meta">{formatSize(doc.size_bytes)} · updated {formatDate(doc.updated_at || doc.created_at)}</p>
                </div>
              </button>
              <div class="doc-actions">
                <button class="btn btn-sm" onclick={() => onOpen(doc)}>
                  {doc.analyzed ? 'Open' : 'Analyze'}
                  <Icon name="arrow" size={13} />
                </button>
                <button
                  class="icon-btn sm danger"
                  onclick={() => (confirmDelete = doc)}
                  aria-label={`Delete ${doc.filename}`}
                  title="Delete document"
                >
                  <Icon name="trash" size={14} />
                </button>
              </div>
            </article>
          {/each}
        </div>
      {/if}
    </section>

    <footer class="footer">
      <span>Paperstruct {info?.version ? `v${info.version}` : ''} · Apache-2.0</span>
      <span>
        Layout by PP-DocLayoutV4 · OCR by RapidOCR ·
        {#if info?.capabilities.formulas}formulas enabled{:else}formula extra optional{/if}
      </span>
      <a href="/docs" target="_blank" rel="noopener">REST API <Icon name="external" size={11} /></a>
    </footer>
  </main>

  {#if confirmDelete}
    <div class="modal-backdrop" role="presentation" onclick={() => (confirmDelete = null)}>
      <div class="confirm-modal" role="dialog" aria-modal="true" aria-labelledby="delete-title" onclick={(event) => event.stopPropagation()}>
        <div class="confirm-icon"><Icon name="trash" size={20} /></div>
        <h3 id="delete-title">Delete this document?</h3>
        <p>
          <strong>{confirmDelete.filename}</strong> and its analysis and artifacts will be removed from this server.
          This cannot be undone.
        </p>
        <div class="confirm-actions">
          <button class="btn" onclick={() => (confirmDelete = null)}>Cancel</button>
          <button
            class="btn btn-primary danger-primary"
            onclick={() => {
              const target = confirmDelete;
              confirmDelete = null;
              if (target) onDelete(target);
            }}
          >
            <Icon name="trash" size={14} /> Delete document
          </button>
        </div>
      </div>
    </div>
  {/if}
</div>

<style>
  .landing {
    height: 100%;
    overflow-y: auto;
    background:
      radial-gradient(1100px 520px at 50% -140px, color-mix(in srgb, var(--accent) 11%, transparent), transparent 70%),
      radial-gradient(800px 400px at 95% 10%, color-mix(in srgb, #d97706 7%, transparent), transparent 70%),
      var(--bg);
  }
  .nav {
    position: sticky;
    top: 0;
    z-index: 20;
    height: var(--topbar-h);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 clamp(20px, 5vw, 56px);
    background: color-mix(in srgb, var(--bg) 76%, transparent);
    backdrop-filter: blur(16px);
    border-bottom: 1px solid color-mix(in srgb, var(--border) 70%, transparent);
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    color: var(--ink);
    text-decoration: none;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-size: 16px;
  }
  .brand-mark {
    display: inline-flex;
    color: var(--ink);
  }
  .nav-links {
    display: flex;
    align-items: center;
    gap: 4px;
    font-size: 13px;
    font-weight: 550;
  }
  .nav-links a {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    color: var(--muted);
    text-decoration: none;
    padding: 7px 10px;
    border-radius: 7px;
  }
  .nav-links a:hover {
    color: var(--ink);
    background: var(--surface-2);
  }
  .landing-main {
    max-width: 1120px;
    margin: 0 auto;
    padding: 0 clamp(20px, 5vw, 40px) 48px;
  }
  .hero {
    padding: clamp(48px, 8vw, 92px) 0 44px;
    text-align: center;
    max-width: 900px;
    margin: 0 auto;
    animation: fadeUp 0.5s ease both;
  }
  .eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border: 1px solid var(--border);
    border-radius: 999px;
    background: color-mix(in srgb, var(--surface) 72%, transparent);
    color: var(--ink-2);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
  }
  .eyebrow-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--success) 18%, transparent);
  }
  h1 {
    font-family: var(--font-serif);
    font-size: clamp(38px, 5.8vw, 68px);
    line-height: 1.02;
    letter-spacing: -0.035em;
    font-weight: 650;
    margin: 24px 0 18px;
    color: var(--ink);
    text-wrap: balance;
  }
  h1 em {
    font-style: italic;
    font-weight: 600;
    color: var(--accent);
    background: linear-gradient(180deg, transparent 66%, color-mix(in srgb, var(--accent) 16%, transparent) 0);
    padding: 0 0.06em;
  }
  .lede {
    max-width: 690px;
    margin: 0 auto;
    font-size: clamp(15px, 1.55vw, 17px);
    line-height: 1.65;
    color: var(--muted);
    text-wrap: pretty;
  }
  .dropzone {
    margin: 34px auto 0;
    max-width: 760px;
    display: flex;
    align-items: center;
    gap: 16px;
    text-align: left;
    padding: 18px 20px;
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-lg);
    background: color-mix(in srgb, var(--surface) 88%, transparent);
    box-shadow: var(--shadow-sm);
    cursor: pointer;
    transition:
      border-color 0.18s ease,
      background 0.18s ease,
      transform 0.18s ease,
      box-shadow 0.18s ease;
  }
  .dropzone:hover,
  .dropzone:focus-visible {
    border-color: var(--accent);
    background: var(--surface);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
  }
  .dropzone.dragging {
    border-color: var(--accent);
    background: var(--accent-soft);
    box-shadow: var(--shadow-lg);
    transform: scale(1.012);
  }
  .dropzone.disabled {
    opacity: 0.6;
    pointer-events: none;
  }
  .drop-icon {
    flex: none;
    width: 46px;
    height: 46px;
    display: grid;
    place-items: center;
    border-radius: 13px;
    background: var(--accent-soft);
    color: var(--accent-ink);
  }
  .drop-copy {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
    flex: 1;
  }
  .drop-copy strong {
    font-size: 15px;
    letter-spacing: -0.01em;
  }
  .drop-copy span {
    color: var(--muted);
    font-size: 12.5px;
  }
  .drop-copy u {
    text-decoration-color: color-mix(in srgb, var(--accent) 50%, transparent);
    text-underline-offset: 3px;
    color: var(--ink-2);
  }
  .drop-action {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 9px 14px;
    border-radius: 9px;
    background: var(--ink);
    color: var(--bg);
    font-weight: 600;
    font-size: 13px;
    transition: transform 0.15s ease;
  }
  .dropzone:hover .drop-action {
    transform: translateX(2px);
  }
  .drop-error {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin: 12px 0 0;
    color: var(--danger);
    font-size: 13px;
    font-weight: 550;
  }
  .hero-meta {
    margin-top: 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px 22px;
    color: var(--muted);
    font-size: 12px;
  }
  .hero-meta span {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .hero-meta :global(svg) {
    color: var(--success);
  }
  .features {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin: 8px 0 58px;
  }
  .feature {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 14px 13px;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    background: color-mix(in srgb, var(--surface) 62%, transparent);
  }
  .feature-icon {
    flex: none;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--accent);
  }
  .feature div {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .feature strong {
    font-size: 12.5px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }
  .feature span:not(.feature-icon) {
    font-size: 11.5px;
    color: var(--muted);
    line-height: 1.35;
  }
  .library {
    border-top: 1px solid var(--border);
    padding-top: 34px;
  }
  .library-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 18px;
  }
  .section-kicker {
    margin: 0 0 4px;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: var(--accent);
    font-weight: 700;
  }
  .library h2 {
    margin: 0;
    font-family: var(--font-serif);
    font-size: 27px;
    font-weight: 600;
    letter-spacing: -0.025em;
  }
  .library-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 7px;
    padding: 46px 20px;
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius-lg);
    color: var(--muted);
    background: color-mix(in srgb, var(--surface) 46%, transparent);
  }
  .library-empty strong {
    color: var(--ink);
    font-size: 14px;
  }
  .library-empty p {
    margin: 0;
    max-width: 360px;
    font-size: 12.5px;
  }
  .empty-icon {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    display: grid;
    place-items: center;
    background: var(--surface-2);
    color: var(--muted);
    margin-bottom: 4px;
  }
  .doc-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 14px;
  }
  .doc-card {
    position: relative;
    display: flex;
    flex-direction: column;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    background: var(--surface);
    overflow: hidden;
    transition:
      border-color 0.16s ease,
      box-shadow 0.16s ease,
      transform 0.16s ease;
    animation: fadeUp 0.35s ease both;
  }
  .doc-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
  }
  .doc-open {
    display: flex;
    gap: 13px;
    padding: 13px;
    text-align: left;
    background: transparent;
    border: 0;
    width: 100%;
    color: inherit;
  }
  .doc-thumb {
    position: relative;
    flex: none;
    width: 74px;
    height: 96px;
    border-radius: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    display: grid;
    place-items: center;
    color: var(--faint);
    overflow: hidden;
  }
  .doc-thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: top center;
    background: #fff;
  }
  .doc-pages {
    position: absolute;
    bottom: 4px;
    right: 4px;
    padding: 2px 5px;
    border-radius: 5px;
    font-size: 9.5px;
    font-weight: 650;
    background: color-mix(in srgb, #111 82%, transparent);
    color: #fff;
    letter-spacing: 0.01em;
  }
  .doc-info {
    min-width: 0;
    flex: 1;
    padding-top: 2px;
  }
  .doc-title-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }
  .doc-title-row strong {
    font-size: 13.5px;
    line-height: 1.35;
    letter-spacing: -0.01em;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .status-pill {
    flex: none;
    font-size: 10px;
    font-weight: 650;
    padding: 2px 6px;
    border-radius: 999px;
    white-space: nowrap;
    margin-top: 1px;
  }
  .doc-filename {
    margin: 5px 0 0;
    font-size: 11.5px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .doc-meta {
    margin: 8px 0 0;
    font-size: 11px;
    color: var(--faint);
  }
  .doc-actions {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 13px;
    border-top: 1px solid var(--border);
    background: color-mix(in srgb, var(--surface-2) 38%, var(--surface));
  }
  .icon-btn.danger:hover {
    background: var(--danger-soft);
    color: var(--danger);
  }
  .footer {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 22px;
    justify-content: center;
    align-items: center;
    padding-top: 38px;
    margin-top: 48px;
    border-top: 1px solid var(--border);
    color: var(--faint);
    font-size: 11.5px;
  }
  .footer a {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    color: var(--muted);
    text-decoration: none;
  }
  .footer a:hover {
    color: var(--ink);
  }

  /* Confirm modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 100;
    display: grid;
    place-items: center;
    background: rgba(12, 11, 8, 0.48);
    backdrop-filter: blur(4px);
    padding: 20px;
    animation: fadeIn 0.15s ease both;
  }
  .confirm-modal {
    width: min(430px, 100%);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px;
    box-shadow: var(--shadow-lg);
    animation: fadeUp 0.2s ease both;
  }
  .confirm-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: var(--danger-soft);
    color: var(--danger);
    margin-bottom: 14px;
  }
  .confirm-modal h3 {
    margin: 0 0 8px;
    font-family: var(--font-serif);
    font-size: 22px;
    letter-spacing: -0.02em;
  }
  .confirm-modal p {
    margin: 0 0 20px;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.55;
  }
  .confirm-modal p strong {
    color: var(--ink);
    font-weight: 600;
    word-break: break-all;
  }
  .confirm-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }
  .danger-primary {
    background: var(--danger) !important;
    border-color: var(--danger) !important;
    color: #fff !important;
    box-shadow: none !important;
  }

  @media (max-width: 980px) {
    .features {
      grid-template-columns: repeat(2, 1fr);
    }
    .feature:last-child {
      grid-column: span 2;
    }
  }
  @media (max-width: 680px) {
    .nav-links a:not(:last-child) {
      display: none;
    }
    .dropzone {
      flex-wrap: wrap;
    }
    .drop-action {
      width: 100%;
      justify-content: center;
    }
    .features {
      grid-template-columns: 1fr;
    }
    .feature:last-child {
      grid-column: auto;
    }
    .hero {
      padding-top: 38px;
    }
  }
</style>
