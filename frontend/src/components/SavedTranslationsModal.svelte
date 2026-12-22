<script lang="ts">
  import Icon from './Icon.svelte';
  import type { TranslationSummary } from '$lib/types';

  type Props = {
    translations: TranslationSummary[];
    loading: boolean;
    error: string;
    openingId: string | null;
    deletingId: string | null;
    onOpen: (item: TranslationSummary) => void;
    onDelete: (item: TranslationSummary) => void;
    onRefresh: () => void;
    onClose: () => void;
  };

  let {
    translations,
    loading,
    error,
    openingId,
    deletingId,
    onOpen,
    onDelete,
    onRefresh,
    onClose,
  }: Props = $props();

  function formatDate(iso: string): string {
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return '';
    return date.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  }
</script>

<svelte:window
  onkeydown={(event) => {
    if (event.key === 'Escape') onClose();
  }}
/>

<div class="modal-backdrop" role="presentation" onclick={onClose}>
  <div
    class="saved-modal"
    role="dialog"
    aria-modal="true"
    aria-labelledby="translations-title"
    onclick={(event) => event.stopPropagation()}
  >
    <header class="modal-head">
      <div class="title-wrap">
        <span class="icon-wrap"><Icon name="languages" size={18} /></span>
        <div>
          <p class="kicker">Translation library</p>
          <h2 id="translations-title">Saved translations</h2>
        </div>
      </div>
      <div class="head-actions">
        <button
          class="icon-btn sm"
          onclick={onRefresh}
          disabled={loading}
          title="Refresh saved translations"
          aria-label="Refresh saved translations"
        >
          <Icon name="refresh" size={15} class={loading ? 'spinner' : ''} />
        </button>
        <button class="icon-btn sm" onclick={onClose} title="Close" aria-label="Close saved translations">
          <Icon name="x" size={16} />
        </button>
      </div>
    </header>

    <div class="modal-body">
      {#if error}
        <div class="inline-error" role="alert">
          <span><Icon name="alert" size={13} /> {error}</span>
          <button class="mini-link" onclick={onRefresh}>Retry</button>
        </div>
      {/if}

      {#if loading && translations.length === 0}
        <div class="state">
          <span class="state-icon"><Icon name="loader" size={22} class="spinner" /></span>
          <strong>Loading saved translations…</strong>
        </div>
      {:else if translations.length === 0}
        <div class="state">
          <span class="state-icon"><Icon name="languages" size={22} /></span>
          <strong>No saved translations yet</strong>
          <p>Open Options and run Translate &amp; preview. Completed translations stay here and can be reopened or exported anytime.</p>
        </div>
      {:else}
        <div class="translation-list">
          {#each translations as item (item.id)}
            <article class="translation-row">
              <span class="lang-badge">{item.target_lang.toUpperCase()}</span>
              <div class="translation-copy">
                <strong>{item.language_name}</strong>
                <span title={`${item.model} · ${item.created_at}`}>
                  {item.model} · {formatDate(item.created_at)}
                </span>
              </div>
              <div class="row-actions">
                <button
                  class="btn btn-sm btn-primary"
                  onclick={() => onOpen(item)}
                  disabled={openingId !== null || deletingId !== null}
                  aria-label={`Open and export ${item.language_name} translation`}
                >
                  {#if openingId === item.id}
                    <Icon name="loader" size={14} class="spinner" /> Opening…
                  {:else}
                    <Icon name="file" size={14} /> Open &amp; export
                  {/if}
                </button>
                <button
                  class="delete-btn"
                  onclick={() => onDelete(item)}
                  disabled={openingId !== null || deletingId !== null}
                  title={`Delete ${item.language_name} translation`}
                  aria-label={`Delete ${item.language_name} translation`}
                >
                  {#if deletingId === item.id}
                    <Icon name="loader" size={14} class="spinner" />
                  {:else}
                    <Icon name="trash" size={14} />
                  {/if}
                </button>
              </div>
            </article>
          {/each}
        </div>
      {/if}
    </div>

    <footer class="modal-foot">
      <Icon name="download" size={13} />
      <span>Saved on this server · reopen to preview, copy or download Markdown, HTML and JSON</span>
      {#if translations.length > 0}
        <span class="count">{translations.length} saved</span>
      {/if}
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
  .saved-modal {
    width: min(700px, 100%);
    max-height: min(82vh, 760px);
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
    padding: 14px 14px 13px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  .title-wrap {
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
  }
  .icon-wrap {
    flex: none;
    width: 38px;
    height: 38px;
    border-radius: 11px;
    display: grid;
    place-items: center;
    color: var(--accent);
    background: color-mix(in srgb, var(--accent) 12%, var(--surface));
    border: 1px solid color-mix(in srgb, var(--accent) 25%, var(--border));
  }
  .kicker {
    margin: 0 0 1px;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--faint);
  }
  h2 {
    margin: 0;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .head-actions {
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .modal-body {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 16px 18px 18px;
  }
  .inline-error {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
    padding: 9px 11px;
    border-radius: 10px;
    background: var(--danger-soft);
    color: var(--danger);
    font-size: 12px;
  }
  .inline-error > span {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }
  .mini-link {
    flex: none;
    border: 0;
    background: transparent;
    color: inherit;
    font-weight: 700;
    font-size: 11.5px;
    text-decoration: underline;
    cursor: pointer;
    padding: 2px 4px;
  }
  .state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 7px;
    min-height: 240px;
    padding: 36px 24px;
    text-align: center;
    color: var(--muted);
  }
  .state-icon {
    display: grid;
    place-items: center;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    margin-bottom: 4px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--accent);
  }
  .state strong {
    color: var(--ink);
    font-size: 14px;
    font-weight: 650;
  }
  .state p {
    max-width: 390px;
    margin: 0;
    font-size: 12px;
    line-height: 1.55;
  }
  .translation-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .translation-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 11px 12px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
  }
  .row-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex: none;
  }
  .delete-btn {
    display: grid;
    place-items: center;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
  }
  .delete-btn:hover:not(:disabled) {
    color: var(--danger);
    border-color: color-mix(in srgb, var(--danger) 40%, var(--border));
    background: var(--danger-soft);
  }
  .delete-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .lang-badge {
    flex: none;
    width: 42px;
    height: 38px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    font-family: var(--font-mono);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.03em;
    color: var(--accent);
    background: color-mix(in srgb, var(--accent) 11%, var(--surface));
    border: 1px solid color-mix(in srgb, var(--accent) 24%, var(--border));
  }
  .translation-copy {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .translation-copy strong {
    font-size: 13px;
    font-weight: 650;
    color: var(--ink);
  }
  .translation-copy span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 11px;
    color: var(--muted);
  }
  .modal-foot {
    flex: none;
    display: flex;
    align-items: center;
    gap: 7px;
    padding: 10px 18px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    font-size: 11px;
    color: var(--faint);
  }
  .modal-foot .count {
    margin-left: auto;
    flex: none;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--muted);
  }
  @media (max-width: 600px) {
    .modal-backdrop {
      padding: 10px;
    }
    .translation-row {
      flex-wrap: wrap;
    }
    .translation-copy {
      min-width: 150px;
    }
    .translation-row .row-actions {
      width: 100%;
    }
    .translation-row .row-actions .btn {
      flex: 1;
      justify-content: center;
    }
    .modal-foot {
      flex-wrap: wrap;
    }
    .modal-head {
      padding-left: 14px;
    }
  }
</style>
