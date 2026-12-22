<script lang="ts">
  import Icon from './Icon.svelte';

  type Props = {
    html: string;
    loading: boolean;
    error: string;
    onRefresh: () => void;
  };

  let { html, loading, error, onRefresh }: Props = $props();
</script>

<div class="preview-pane">
  <div class="preview-head">
    <div>
      <p class="kicker">Export preview</p>
      <h3>Rendered HTML</h3>
    </div>
    <button class="icon-btn sm" onclick={onRefresh} disabled={loading} title="Refresh preview" aria-label="Refresh preview">
      <Icon name="refresh" size={15} class={loading ? 'spinner' : ''} />
    </button>
  </div>
  <div class="preview-frame-wrap">
    {#if error}
      <div class="preview-state error">
        <Icon name="alert" size={22} />
        <strong>Preview failed</strong>
        <p>{error}</p>
        <button class="btn btn-sm" onclick={onRefresh}><Icon name="refresh" size={14} /> Try again</button>
      </div>
    {:else if loading && !html}
      <div class="preview-state">
        <Icon name="loader" size={22} class="spinner" />
        <span>Rendering preview…</span>
      </div>
    {:else if html}
      <iframe title="Rendered document preview" sandbox="allow-popups allow-popups-to-escape-sandbox" srcdoc={html}></iframe>
      {#if loading}
        <div class="preview-loading"><Icon name="loader" size={14} class="spinner" /> Updating…</div>
      {/if}
    {:else}
      <div class="preview-state">
        <Icon name="book" size={22} />
        <span>No preview yet.</span>
      </div>
    {/if}
  </div>
  <p class="preview-foot">
    Preview uses the saved document. Unsaved edits are saved automatically when you open or refresh this tab.
  </p>
</div>

<style>
  .preview-pane {
    display: flex;
    flex-direction: column;
    height: 100%;
    min-height: 0;
    background: var(--bg-elevated);
  }
  .preview-head {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 14px 16px 10px;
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
  }
  .preview-frame-wrap {
    position: relative;
    flex: 1;
    min-height: 0;
    margin: 0 12px;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: var(--surface);
    box-shadow: var(--shadow-sm);
  }
  iframe {
    display: block;
    width: 100%;
    height: 100%;
    border: 0;
    background: #fff;
  }
  .preview-state {
    height: 100%;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    color: var(--muted);
    font-size: 12.5px;
    padding: 20px;
    text-align: center;
  }
  .preview-state.error {
    color: var(--danger);
  }
  .preview-state.error strong {
    color: var(--ink);
  }
  .preview-state p {
    margin: 0;
    color: var(--muted);
    max-width: 280px;
    line-height: 1.5;
  }
  .preview-loading {
    position: absolute;
    top: 10px;
    right: 10px;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 8px;
    border-radius: 6px;
    background: color-mix(in srgb, var(--surface) 94%, transparent);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 11px;
    box-shadow: var(--shadow-sm);
  }
  .preview-foot {
    flex: none;
    margin: 0;
    padding: 9px 16px 12px;
    font-size: 10.5px;
    line-height: 1.45;
    color: var(--faint);
  }
</style>
