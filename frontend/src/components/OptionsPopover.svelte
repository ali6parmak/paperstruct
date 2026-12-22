<script lang="ts">
  import Icon from './Icon.svelte';
  import {
    ApiError,
    startOcr,
    startTranslation,
    waitForJob,
  } from '$lib/api';
  import { loadAnalyzeOptions, saveAnalyzeOptions } from '$lib/prefs';
  import type {
    AnalyzePayload,
    DocumentData,
    Job,
    Notify,
    OcrLanguage,
    ServiceInfo,
    TranslationResult,
  } from '$lib/types';

  type Props = {
    info: ServiceInfo | null;
    doc: DocumentData;
    dirty: boolean;
    notify: Notify;
    onClose: () => void;
    onReanalyze: (options: AnalyzePayload) => Promise<boolean>;
    onTranslationResult: (result: TranslationResult) => void;
    onRefreshInfo: () => Promise<void> | void;
  };

  let {
    info,
    doc,
    dirty,
    notify,
    onClose,
    onReanalyze,
    onTranslationResult,
    onRefreshInfo,
  }: Props = $props();

  const TARGET_LANGUAGES = [
    { code: 'es', name: 'Spanish' },
    { code: 'fr', name: 'French' },
    { code: 'de', name: 'German' },
    { code: 'it', name: 'Italian' },
    { code: 'pt', name: 'Portuguese' },
    { code: 'nl', name: 'Dutch' },
    { code: 'ar', name: 'Arabic' },
    { code: 'zh', name: 'Chinese (Simplified)' },
    { code: 'zh-TW', name: 'Chinese (Traditional)' },
    { code: 'ja', name: 'Japanese' },
    { code: 'ko', name: 'Korean' },
    { code: 'ru', name: 'Russian' },
    { code: 'tr', name: 'Turkish' },
    { code: 'hi', name: 'Hindi' },
    { code: 'en', name: 'English' },
  ];

  const FALLBACK_LANGUAGES: OcrLanguage[] = [
    { code: 'auto', name: 'Auto (Chinese + English + Japanese)', route: 'ch' },
    { code: 'en', name: 'English', route: 'en' },
    { code: 'zh', name: 'Chinese (Simplified)', route: 'ch' },
    { code: 'ko', name: 'Korean', route: 'korean' },
    { code: 'ja', name: 'Japanese', route: 'japan' },
    { code: 'fr', name: 'French', route: 'latin' },
    { code: 'de', name: 'German', route: 'latin' },
    { code: 'es', name: 'Spanish', route: 'latin' },
    { code: 'ar', name: 'Arabic', route: 'arabic' },
    { code: 'ru', name: 'Russian', route: 'cyrillic' },
  ];

  let options = $state<AnalyzePayload>(loadAnalyzeOptions());
  let analyzing = $state(false);

  let ocrLang = $state(options.ocr_lang === 'auto' ? 'en' : options.ocr_lang);
  let ocrRunning = $state(false);
  let ocrProgress = $state(0);
  let ocrStage = $state('');
  let ocrJob = $state<Job | null>(null);
  let ocrError = $state('');

  let targetLang = $state('es');
  let translationModel = $state('');
  let translating = $state(false);
  let translateProgress = $state(0);
  let translateStage = $state('');
  let translateError = $state('');

  let ocrLanguages = $derived(info?.capabilities.ocr_languages ?? FALLBACK_LANGUAGES);
  let layoutBackends = $derived(info?.layout_backends ?? []);
  let formulaAvailable = $derived(info?.capabilities.formulas ?? false);
  let tableModelAvailable = $derived(info?.capabilities.table_model ?? false);
  let tableModelCached = $derived(info?.capabilities.table_model_cached ?? false);
  let ai = $derived(info?.ai ?? null);
  let aiReady = $derived(Boolean(ai?.ready));
  let busy = $derived(analyzing || ocrRunning || translating);
  let selectedBackend = $derived(layoutBackends.find((backend) => backend.name === options.layout));
  let ocrLineCount = $derived.by(() => {
    if (!ocrJob?.result || typeof ocrJob.result !== 'object') return null;
    const pages = (ocrJob.result as { pages?: Array<{ lines?: unknown[] }> }).pages ?? [];
    return pages.reduce((total, page) => total + (page.lines?.length ?? 0), 0);
  });

  $effect(() => {
    if (!translationModel && ai?.default_model) translationModel = ai.default_model;
    if (translationModel && ai && !ai.models.includes(translationModel)) {
      translationModel = ai.default_model ?? ai.models[0] ?? '';
    }
  });

  function close() {
    if (!busy) onClose();
  }

  async function runAnalyze() {
    if (analyzing) return;
    analyzing = true;
    const draft: AnalyzePayload = {
      ...options,
      formulas: options.formulas && formulaAvailable,
    };
    saveAnalyzeOptions(draft);
    try {
      const ok = await onReanalyze(draft);
      if (ok) onClose();
    } finally {
      analyzing = false;
    }
  }

  async function runOcrJob() {
    if (ocrRunning || !doc.id) return;
    ocrRunning = true;
    ocrError = '';
    ocrJob = null;
    ocrProgress = 0;
    ocrStage = 'Starting OCR';
    try {
      const job = await startOcr(doc.id, ocrLang);
      const finished = await waitForJob(job.id, (update) => {
        ocrProgress = update.progress;
        ocrStage = update.message ? `${update.stage} · ${update.message}` : update.stage;
      });
      ocrJob = finished;
      if (finished.status !== 'succeeded') {
        ocrError = finished.error?.message ?? 'OCR failed.';
      } else {
        notify('Searchable PDF is ready to download.', 'success');
      }
    } catch (error) {
      ocrError = error instanceof Error ? error.message : 'OCR failed.';
      if (error instanceof ApiError && (error.code === 'ai_unavailable' || error.code === 'model_unavailable')) {
        void onRefreshInfo();
      }
    } finally {
      ocrRunning = false;
    }
  }

  async function runTranslation() {
    if (translating || !aiReady || !doc.id) return;
    translating = true;
    translateError = '';
    translateProgress = 0;
    translateStage = 'Starting translation';
    try {
      const started = await startTranslation(doc.id, targetLang, translationModel || null, true);
      let finished: Job;
      if ('status' in started && 'id' in started && 'progress' in started) {
        finished = await waitForJob(started.id, (update) => {
          translateProgress = update.progress;
          translateStage = update.message ? `${update.stage} · ${update.message}` : update.stage;
        });
      } else {
        // Sync response (unlikely because we request background=true) still works.
        onTranslationResult(started as TranslationResult);
        onClose();
        return;
      }
      if (finished.status !== 'succeeded' || !finished.result) {
        translateError = finished.error?.message ?? 'Translation failed.';
        if (finished.error?.code === 'ai_unavailable') void onRefreshInfo();
        return;
      }
      onTranslationResult(finished.result as TranslationResult);
      onClose();
    } catch (error) {
      translateError = error instanceof Error ? error.message : 'Translation failed.';
      if (error instanceof ApiError && (error.code === 'ai_unavailable' || error.code === 'model_unavailable')) {
        void onRefreshInfo();
      }
    } finally {
      translating = false;
    }
  }
</script>

<div class="popover-scrim" role="presentation" onclick={close}>
  <aside
    class="options-popover"
    role="dialog"
    aria-modal="true"
    aria-label="Analysis and OCR options"
    onclick={(event) => event.stopPropagation()}
  >
    <div class="pop-head">
      <div>
        <p class="kicker">Document pipeline</p>
        <h3>Options</h3>
      </div>
      <button class="icon-btn sm" onclick={close} disabled={busy} aria-label="Close options" title={busy ? 'Wait for the running task' : 'Close'}>
        <Icon name="x" size={16} />
      </button>
    </div>

    <div class="pop-scroll">
      <section class="pop-section">
        <div class="section-title"><Icon name="layers" size={15} /><h4>Analyze layout</h4></div>
        <label class="form-field">
          <span>Layout backend</span>
          <select class="select" bind:value={options.layout} disabled={analyzing}>
            <option value="pp-doclayout-v4">PP-DocLayoutV4 · neural (25 classes + reading order)</option>
            <option value="heuristic">Heuristic · offline PDF geometry</option>
          </select>
        </label>
        {#if selectedBackend}
          <p class="field-note">
            {selectedBackend.description}
            {#if options.layout === 'pp-doclayout-v4' && !selectedBackend.cached}
              <strong> First run downloads about 153 MB once.</strong>
            {/if}
          </p>
        {/if}

        <div class="field-row">
          <label class="form-field">
            <span>OCR mode</span>
            <select class="select" bind:value={options.ocr} disabled={analyzing}>
              <option value="auto">Auto — scanned pages only</option>
              <option value="always">Always — every page</option>
              <option value="never">Never</option>
            </select>
          </label>
          <label class="form-field">
            <span>OCR language</span>
            <select class="select" bind:value={options.ocr_lang} disabled={analyzing || options.ocr === 'never'}>
              {#each ocrLanguages as language}
                <option value={language.code}>{language.name}</option>
              {/each}
            </select>
          </label>
        </div>

        <div class="check-row">
          <label class="check">
            <input type="checkbox" bind:checked={options.tables} disabled={analyzing} />
            <span>Extract tables <small>→ HTML</small></span>
          </label>
          <label class="check" class:disabled={!formulaAvailable}>
            <input type="checkbox" bind:checked={options.formulas} disabled={analyzing || !formulaAvailable} />
            <span>Recognise formulas <small>→ LaTeX</small></span>
          </label>
        </div>
        {#if options.tables}
          <label class="form-field">
            <span>Table structure</span>
            <select
              class="select"
              bind:value={options.table_model}
              disabled={analyzing || !tableModelAvailable}
            >
              <option value="auto">Auto — digital grid, model fallback</option>
              <option value="always">Always use table model</option>
              <option value="never">Digital grid only</option>
            </select>
          </label>
          {#if !tableModelAvailable}
            <p class="field-note warn">Table structure model is not installed. Enable it with <code>uv sync --extra tables</code>.</p>
          {:else if !tableModelCached && options.table_model !== 'never'}
            <p class="field-note">The SLANet-Plus table model (~8 MB) downloads once on first use.</p>
          {/if}
        {/if}
        {#if !formulaAvailable}
          <p class="field-note warn">Formula recognition is not installed. Enable it with <code>uv sync --extra formula</code>.</p>
        {/if}
        <p class="field-note">
          Re-analyzing replaces existing segments and manual edits on this document.
          {#if dirty}<strong> You have unsaved edits.</strong>{/if}
        </p>
        <button class="btn btn-primary full" onclick={() => void runAnalyze()} disabled={analyzing || ocrRunning || translating}>
          <Icon name="refresh" size={14} class={analyzing ? 'spinner' : ''} />
          {analyzing ? 'Re-analyzing…' : 'Re-analyze document'}
        </button>
      </section>

      <section class="pop-section">
        <div class="section-title"><Icon name="eye" size={15} /><h4>OCR &amp; searchable PDF</h4></div>
        <label class="form-field">
          <span>Language</span>
          <select class="select" bind:value={ocrLang} disabled={ocrRunning}>
            {#each ocrLanguages.filter((language) => language.code !== 'auto') as language}
              <option value={language.code}>{language.name}</option>
            {/each}
          </select>
        </label>
        <p class="field-note">Adds an invisible OCR text layer to the original PDF pages, so scans become selectable and searchable.</p>
        {#if ocrRunning}
          <div class="job-progress">
            <div class="job-progress-top">
              <span>{ocrStage || 'Working…'}</span>
              <span>{Math.round(ocrProgress)}%</span>
            </div>
            <div class="bar"><span style={`width:${Math.max(2, ocrProgress)}%`}></span></div>
          </div>
        {/if}
        {#if ocrError}
          <p class="inline-error" role="alert"><Icon name="alert" size={13} /> {ocrError}</p>
        {/if}
        {#if ocrJob?.status === 'succeeded' && ocrJob.artifact_url}
          <div class="artifact-card">
            <div class="artifact-info">
              <Icon name="file" size={18} />
              <div>
                <strong>{ocrJob.artifact_filename ?? 'searchable.pdf'}</strong>
                <span>{ocrLineCount ?? 0} text line(s) added{ocrJob.artifact_size_bytes ? ` · ${(ocrJob.artifact_size_bytes / 1024).toFixed(0)} KB` : ''}</span>
              </div>
            </div>
            <a class="btn btn-sm btn-primary" href={ocrJob.artifact_url} download>
              <Icon name="download" size={14} /> Download
            </a>
          </div>
        {/if}
        <button class="btn full" onclick={() => void runOcrJob()} disabled={ocrRunning || analyzing || translating}>
          <Icon name="eye" size={14} class={ocrRunning ? 'spinner' : ''} />
          {ocrRunning ? 'Running OCR…' : 'Run OCR & build searchable PDF'}
        </button>
      </section>

      <section class="pop-section">
        <div class="section-title"><Icon name="languages" size={15} /><h4>Translate</h4></div>
        {#if !aiReady}
          <div class="ai-inline">
            <Icon name="sparkles" size={16} />
            <div>
              <strong>{ai?.available ? 'No AI model is available' : `${ai?.provider_name ?? 'AI provider'} is not ready`}</strong>
              <span>
                {ai?.error ?? 'Check the configured provider, API key and model to enable translation.'}
              </span>
              <button class="mini-link" onclick={() => void onRefreshInfo()}><Icon name="refresh" size={12} /> Check again</button>
            </div>
          </div>
        {:else}
          <div class="field-row">
            <label class="form-field">
              <span>Target language</span>
              <select class="select" bind:value={targetLang} disabled={translating}>
                {#each TARGET_LANGUAGES as language}
                  <option value={language.code}>{language.name}</option>
                {/each}
              </select>
            </label>
            <label class="form-field">
              <span>{ai?.provider_name ?? 'AI'} model</span>
              <select class="select" bind:value={translationModel} disabled={translating}>
                {#each ai?.models ?? [] as model}
                  <option value={model}>{model}</option>
                {/each}
              </select>
            </label>
          </div>
          <p class="field-note">Translates headings, paragraphs, lists, captions and table cells while keeping layout, images and formulas intact.</p>
          {#if ai?.remote}
            <p class="field-note warn">Hosted provider: translated text is sent to {ai.provider_name}.</p>
          {/if}
          {#if translating}
            <div class="job-progress">
              <div class="job-progress-top">
                <span>{translateStage || 'Translating…'}</span>
                <span>{Math.round(translateProgress)}%</span>
              </div>
              <div class="bar"><span style={`width:${Math.max(2, translateProgress)}%`}></span></div>
            </div>
          {/if}
          {#if translateError}
            <p class="inline-error" role="alert"><Icon name="alert" size={13} /> {translateError}</p>
          {/if}
          <button class="btn full" onclick={() => void runTranslation()} disabled={translating || !aiReady}>
            <Icon name="languages" size={14} class={translating ? 'spinner' : ''} />
            {translating ? 'Translating…' : 'Translate & preview'}
          </button>
        {/if}
      </section>
    </div>
  </aside>
</div>

<style>
  .popover-scrim {
    position: fixed;
    inset: 0;
    z-index: 60;
    background: rgba(15, 14, 11, 0.18);
    backdrop-filter: blur(1px);
  }
  .options-popover {
    position: absolute;
    top: calc(var(--topbar-h) + 8px);
    right: 14px;
    width: min(400px, calc(100vw - 24px));
    max-height: calc(100vh - var(--topbar-h) - 24px);
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow-lg);
    overflow: hidden;
    animation: fadeUp 0.16s ease both;
  }
  .pop-head {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 13px 11px 11px 16px;
    border-bottom: 1px solid var(--border);
    background: color-mix(in srgb, var(--surface) 70%, var(--bg-elevated));
  }
  .kicker {
    margin: 0 0 1px;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--faint);
  }
  .pop-head h3 {
    margin: 0;
    font-size: 14px;
    font-weight: 680;
    letter-spacing: -0.012em;
  }
  .pop-scroll {
    overflow-y: auto;
    min-height: 0;
  }
  .pop-section {
    padding: 14px 16px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .pop-section:last-child {
    border-bottom: 0;
  }
  .section-title {
    display: flex;
    align-items: center;
    gap: 7px;
    color: var(--accent);
  }
  .section-title h4 {
    margin: 0;
    font-size: 12px;
    font-weight: 680;
    color: var(--ink);
    letter-spacing: -0.005em;
  }
  .field-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .form-field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
    font-size: 11px;
    font-weight: 600;
    color: var(--ink-2);
  }
  .form-field .select {
    height: 32px;
    font-size: 12px;
    padding: 0 26px 0 8px;
    min-width: 0;
  }
  .field-note {
    margin: 0;
    font-size: 10.5px;
    line-height: 1.48;
    color: var(--muted);
  }
  .field-note strong {
    color: var(--ink-2);
    font-weight: 600;
  }
  .field-note.warn {
    color: var(--warning);
  }
  .field-note code {
    font-family: var(--font-mono);
    font-size: 10px;
    background: var(--surface-2);
    padding: 1px 4px;
    border-radius: 4px;
  }
  .check-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
  }
  .check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--ink-2);
    cursor: pointer;
  }
  .check.disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .check input {
    accent-color: var(--accent);
    width: 14px;
    height: 14px;
    margin: 0;
  }
  .check small {
    color: var(--faint);
    font-size: 10px;
    font-weight: 500;
  }
  .btn.full {
    width: 100%;
    height: 34px;
    font-size: 12.5px;
  }
  .mini-link {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin-top: 4px;
    border: 0;
    background: transparent;
    padding: 0;
    color: var(--accent);
    font-size: 11px;
    font-weight: 600;
  }
  .mini-link:hover {
    text-decoration: underline;
  }
  .ai-inline {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 10px;
    border: 1px solid var(--border);
    background: var(--bg-elevated);
    border-radius: 9px;
    color: var(--accent);
  }
  .ai-inline div {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .ai-inline strong {
    font-size: 11.5px;
    color: var(--ink);
  }
  .ai-inline span {
    font-size: 10.5px;
    line-height: 1.45;
    color: var(--muted);
  }
  .job-progress {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .job-progress-top {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-size: 10.5px;
    color: var(--muted);
  }
  .bar {
    height: 5px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
  }
  .bar span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--accent);
    transition: width 0.25s ease;
  }
  .inline-error {
    display: flex;
    align-items: flex-start;
    gap: 5px;
    margin: 0;
    padding: 7px 8px;
    border-radius: 7px;
    background: var(--danger-soft);
    color: var(--danger);
    font-size: 11px;
    line-height: 1.45;
  }
  .artifact-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 9px;
    border: 1px solid color-mix(in srgb, var(--success) 30%, var(--border));
    border-radius: 9px;
    background: var(--success-soft);
    color: var(--success);
  }
  .artifact-info {
    display: flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
  }
  .artifact-info div {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .artifact-info strong {
    color: var(--ink);
    font-size: 11.5px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .artifact-info span {
    font-size: 10px;
    color: var(--muted);
  }
  .artifact-card .btn {
    flex: none;
    text-decoration: none;
    height: 28px;
    font-size: 11.5px;
  }
</style>
