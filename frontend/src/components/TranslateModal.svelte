<script lang="ts">
  import Icon from './Icon.svelte';
  import { downloadBlob } from '$lib/api';
  import type { Notify, TranslationResult } from '$lib/types';

  type Props = {
    result: TranslationResult;
    notify: Notify;
    onClose: () => void;
  };

  let { result, notify, onClose }: Props = $props();

  let tab = $state<'preview' | 'markdown'>('preview');
  let copied = $state(false);

  let stem = $derived(result.document.filename.replace(/\.pdf$/i, '') || 'document');
  let baseName = $derived(`${stem}.${result.target_lang}`);
  let blockCount = $derived(result.document.pages.reduce((total, page) => total + page.segments.length, 0));

  async function copyMarkdown() {
    try {
      await navigator.clipboard.writeText(result.markdown);
      copied = true;
      notify('Translated Markdown copied.', 'success');
      window.setTimeout(() => (copied = false), 1800);
    } catch {
      notify('Could not access the clipboard. Select and copy the Markdown manually.', 'error');
    }
  }

  function download(format: 'md' | 'html' | 'json') {
    let blob: Blob;
    let name: string;
    if (format === 'md') {
      blob = new Blob([result.markdown], { type: 'text/markdown;charset=utf-8' });
      name = `${baseName}.md`;
    } else if (format === 'html') {
      blob = new Blob([result.html], { type: 'text/html;charset=utf-8' });
      name = `${baseName}.html`;
    } else {
      blob = new Blob([JSON.stringify(result.document, null, 2)], { type: 'application/json' });
      name = `${baseName}.json`;
    }
    downloadBlob(blob, name);
  }
</script>

<svelte:window onkeydown={(event) => { if (event.key === 'Escape') onClose(); }} />

<div class="modal-backdrop" role="presentation" onclick={onClose}>
  <div class="translate-modal" role="dialog" aria-modal="true" aria-labelledby="translate-title" onclick={(event) => event.stopPropagation()}>
    <header class="modal-head">
      <div class="title-wrap">
        <span class="lang-icon"><Icon name="languages" size={19} /></span>
        <div>
          <p class="kicker">{result.translation_id ? 'Saved translation' : 'Translated document'} · {result.model}</p>
          <h2 id="translate-title">{result.language_name}</h2>
        </div>
      </div>
      <div class="head-right">
        <div class="segmented" role="tablist" aria-label="Translated output view">
          <button class:active={tab === 'preview'} role="tab" aria-selected={tab === 'preview'} onclick={() => (tab = 'preview')}>Preview</button>
          <button class:active={tab === 'markdown'} role="tab" aria-selected={tab === 'markdown'} onclick={() => (tab = 'markdown')}>Markdown</button>
        </div>
        <button class="icon-btn" onclick={onClose} aria-label="Close translation preview" title="Close (Esc)">
          <Icon name="x" size={18} />
        </button>
      </div>
    </header>

    <div class="modal-body">
      {#if tab === 'preview'}
        <iframe class="preview-frame" title={`Translated ${result.language_name} preview`} sandbox="allow-popups allow-popups-to-escape-sandbox" srcdoc={result.html}></iframe>
      {:else}
        <pre class="markdown-source">{result.markdown}</pre>
      {/if}
    </div>

    <footer class="modal-foot">
      <span class="foot-meta">
        {result.document.page_count} page{result.document.page_count === 1 ? '' : 's'} · {blockCount} region{blockCount === 1 ? '' : 's'} · structure, images, tables and formulas preserved
      </span>
      <div class="foot-actions">
        <button class="btn btn-sm" onclick={() => void copyMarkdown()}>
          <Icon name={copied ? 'check' : 'copy'} size={14} /> {copied ? 'Copied' : 'Copy Markdown'}
        </button>
        <button class="btn btn-sm" onclick={() => download('json')}>
          <Icon name="file" size={14} /> JSON
        </button>
        <button class="btn btn-sm" onclick={() => download('html')}>
          <Icon name="download" size={14} /> HTML
        </button>
        <button class="btn btn-sm btn-primary" onclick={() => download('md')}>
          <Icon name="download" size={14} /> Markdown
        </button>
      </div>
    </footer>
  </div>
</div>

<style>
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 80;
    display: grid;
    place-items: center;
    background: rgba(12, 11, 8, 0.56);
    backdrop-filter: blur(5px);
    padding: 20px;
    animation: fadeIn 0.15s ease both;
  }
  .translate-modal {
    width: min(1080px, 100%);
    height: min(88vh, 900px);
    display: flex;
    flex-direction: column;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 18px;
    box-shadow: var(--shadow-lg);
    overflow: hidden;
    animation: fadeUp 0.22s ease both;
  }
  .modal-head {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 13px 14px 12px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  .title-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .lang-icon {
    flex: none;
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .kicker {
    margin: 0 0 1px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--faint);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  h2 {
    margin: 0;
    font-family: var(--font-serif);
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.1;
  }
  .head-right {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .segmented {
    display: inline-flex;
    padding: 2px;
    border-radius: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .segmented button {
    border: 0;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 6px;
  }
  .segmented button.active {
    background: var(--surface);
    color: var(--ink);
    box-shadow: var(--shadow-sm);
  }
  .modal-body {
    flex: 1;
    min-height: 0;
    background: var(--bg);
    position: relative;
  }
  .preview-frame {
    display: block;
    width: 100%;
    height: 100%;
    border: 0;
    background: var(--bg);
  }
  .markdown-source {
    margin: 0;
    height: 100%;
    overflow: auto;
    padding: 22px 24px 32px;
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 1.65;
    color: var(--ink-2);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: var(--surface);
  }
  .modal-foot {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 14px 10px 18px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    flex-wrap: wrap;
  }
  .foot-meta {
    font-size: 11px;
    color: var(--muted);
    line-height: 1.4;
  }
  .foot-actions {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
  }
  @media (max-width: 720px) {
    .modal-backdrop {
      padding: 0;
    }
    .translate-modal {
      width: 100%;
      height: 100vh;
      border-radius: 0;
      border: 0;
    }
    .foot-meta {
      display: none;
    }
    .foot-actions {
      width: 100%;
      justify-content: flex-end;
    }
  }
</style>
