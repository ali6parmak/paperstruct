<script lang="ts">
  import { onDestroy, tick } from 'svelte';
  import Icon from './Icon.svelte';
  import {
    ApiError,
    reviewDocument,
    streamChat,
  } from '$lib/api';
  import { renderMarkdown } from '$lib/markdown';
  import type {
    ChatEvent,
    Citation,
    Notify,
    ReviewResult,
    ServiceInfo,
  } from '$lib/types';

  type ChatMessage = {
    role: 'user' | 'assistant';
    content: string;
    citations?: Citation[];
    error?: string;
    streaming?: boolean;
  };

  type Props = {
    docId: string;
    docTitle: string;
    info: ServiceInfo | null;
    notify: Notify;
    onRefreshInfo: () => Promise<void> | void;
    onJump: (page: number, segmentId: string) => void;
    onApplyText: (segmentId: string, text: string) => void;
  };

  let { docId, docTitle, info, notify, onRefreshInfo, onJump, onApplyText }: Props = $props();

  let messages = $state<ChatMessage[]>([]);
  let input = $state('');
  let sending = $state(false);
  let selectedModel = $state('');
  let checkLoading = $state(false);
  let messagesEl: HTMLDivElement | undefined = $state();
  let reviewLoading = $state(false);
  let reviewResult = $state<ReviewResult | null>(null);
  let reviewError = $state('');
  let appliedSuggestions = $state<Set<string>>(new Set());
  let abortController: AbortController | null = null;
  let scrollScheduled = false;

  let ai = $derived(info?.ai ?? null);
  let aiReady = $derived(Boolean(ai?.ready));
  let prompts = $derived.by(() => {
    const list = ['Summarize this document', 'What are the key points?', 'List the tables and figures'];
    if (docTitle) list.push(`What is “${docTitle.slice(0, 48)}” about?`);
    return list.slice(0, 4);
  });

  $effect(() => {
    const status = ai;
    if (!status) return;
    if (status.default_model && (!selectedModel || !status.models.includes(selectedModel))) {
      selectedModel = status.default_model;
    }
  });

  onDestroy(() => {
    abortController?.abort();
  });

  function scheduleScroll(force = false) {
    if (scrollScheduled) return;
    scrollScheduled = true;
    requestAnimationFrame(() => {
      scrollScheduled = false;
      if (!messagesEl) return;
      const nearBottom = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 160;
      if (force || nearBottom) messagesEl.scrollTop = messagesEl.scrollHeight;
    });
  }

  async function refreshInfo() {
    if (checkLoading) return;
    checkLoading = true;
    try {
      await onRefreshInfo();
    } finally {
      checkLoading = false;
    }
  }

  function handleEvent(index: number, event: ChatEvent) {
    const message = messages[index];
    if (!message) return;
    if (event.type === 'token' && event.content) {
      message.content += event.content;
      scheduleScroll();
    } else if (event.type === 'citations' && event.citations) {
      message.citations = event.citations;
    } else if (event.type === 'error') {
      message.error = event.error?.message || 'The assistant stream failed.';
      message.streaming = false;
      if (event.error?.code === 'ai_unavailable') void onRefreshInfo();
    } else if (event.type === 'done') {
      message.streaming = false;
      scheduleScroll();
    }
  }

  async function send(questionOverride?: string) {
    const question = (questionOverride ?? input).trim();
    if (!question || sending || !aiReady) return;
    const history = messages
      .filter((message) => !message.error && message.content.trim() && !message.streaming)
      .slice(-8)
      .map((message) => ({ role: message.role, content: message.content }));
    messages.push({ role: 'user', content: question });
    messages.push({ role: 'assistant', content: '', citations: [], streaming: true });
    const assistantIndex = messages.length - 1;
    input = '';
    sending = true;
    await tick();
    scheduleScroll(true);
    abortController = new AbortController();
    try {
      await streamChat(
        docId,
        { question, model: selectedModel || null, history },
        (event) => handleEvent(assistantIndex, event),
        abortController.signal,
      );
    } catch (error) {
      const message = messages[assistantIndex];
      if (message) {
        if ((error as Error)?.name === 'AbortError') {
          message.error = 'Generation stopped.';
        } else {
          message.error = error instanceof Error ? error.message : 'The assistant request failed.';
        }
        message.streaming = false;
      }
      if (error instanceof ApiError && error.code === 'ai_unavailable') {
        void onRefreshInfo();
      }
    } finally {
      const message = messages[assistantIndex];
      if (message) message.streaming = false;
      sending = false;
      abortController = null;
      scheduleScroll();
    }
  }

  function stop() {
    abortController?.abort();
  }

  function clearChat() {
    if (sending) return;
    messages = [];
    messagesEl?.scrollTo({ top: 0 });
  }

  async function runReview() {
    if (!aiReady || reviewLoading) return;
    reviewLoading = true;
    reviewError = '';
    try {
      const result = await reviewDocument(docId, selectedModel || null);
      reviewResult = result;
      appliedSuggestions = new Set();
      if (result.suggestions.length) {
        notify(`AI review flagged ${result.suggestions.length} region${result.suggestions.length === 1 ? '' : 's'}.`, 'info');
      } else {
        notify('AI review found no issues.', 'success');
      }
    } catch (error) {
      reviewError = error instanceof Error ? error.message : 'AI review failed.';
      if (error instanceof ApiError && error.code === 'ai_unavailable') void onRefreshInfo();
    } finally {
      reviewLoading = false;
    }
  }

  function applySuggestion(segmentId: string, text: string) {
    onApplyText(segmentId, text);
    appliedSuggestions = new Set([...appliedSuggestions, segmentId]);
    notify('Suggestion applied — save to keep your change.', 'success');
  }

  function handleComposerKey(event: KeyboardEvent) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void send();
    }
  }

  const ACTION_LABEL: Record<string, string> = {
    relabel: 'Relabel',
    edit_text: 'Edit text',
    check_table: 'Check table',
    check_formula: 'Check formula',
    other: 'Review',
  };
</script>

<div class="assistant-panel">
  <div class="assistant-head">
    <div class="head-title">
      <span class="spark"><Icon name="sparkles" size={17} /></span>
      <div>
        <p class="kicker">{ai?.remote ? 'Hosted AI' : 'Local AI'} · {ai?.provider_name ?? 'AI'}</p>
        <h3>Document assistant</h3>
      </div>
    </div>
    <div class="head-actions">
      {#if aiReady}
        <select class="select model-select" bind:value={selectedModel} aria-label="AI model" title="AI model">
          {#each ai?.models ?? [] as model}
            <option value={model}>{model}</option>
          {/each}
        </select>
      {/if}
      <button class="icon-btn sm" onclick={() => void refreshInfo()} disabled={checkLoading} title="Refresh AI status" aria-label="Refresh AI status">
        <Icon name="refresh" size={15} class={checkLoading ? 'spinner' : ''} />
      </button>
    </div>
  </div>

  {#if !ai}
    <div class="ai-state">
      <span class="state-icon"><Icon name="loader" size={22} class="spinner" /></span>
      <strong>Checking AI status…</strong>
    </div>
  {:else if !aiReady}
    <div class="ai-state">
      <span class="state-icon"><Icon name="sparkles" size={22} /></span>
      <strong>{ai.available ? `${ai.provider_name} is connected, but no model is available` : `${ai.provider_name} is optional — and currently off`}</strong>
      <p>
        {ai.error ?? 'Check the configured provider, API key and model to enable chat, translation and AI review.'}
      </p>
      {#if !ai.remote}
        {#if !ai.available}
          <label class="cmd-label">Start Ollama</label>
          <code class="cmd">ollama serve</code>
        {/if}
        <label class="cmd-label">Pull a model</label>
        <code class="cmd">ollama pull llama3.2</code>
      {:else}
        <label class="cmd-label">Server configuration</label>
        <code class="cmd">PAPERSTRUCT_AI_PROVIDER={ai.provider}</code>
        <code class="cmd">PAPERSTRUCT_AI_MODEL=&lt;model&gt;</code>
      {/if}
      <button class="btn btn-sm" onclick={() => void refreshInfo()} disabled={checkLoading}>
        <Icon name="refresh" size={14} class={checkLoading ? 'spinner' : ''} /> Check again
      </button>
      <p class="state-foot">
        Provider: <code>{ai.url || ai.provider_name}</code>{#if ai.error}<br />{ai.error}{/if}
      </p>
    </div>
  {:else}
    <div class="assistant-tools">
      <button class="btn btn-sm review-btn" onclick={() => void runReview()} disabled={reviewLoading}>
        <Icon name="wand" size={14} class={reviewLoading ? 'spinner' : ''} />
        {reviewLoading ? 'Reviewing…' : 'AI review'}
      </button>
      <span class="tools-hint">
        {#if ai.remote}
          Retrieved context is sent to {ai.provider_name}; document stays canonical.
        {:else}
          Opt-in suggestions; your document stays canonical.
        {/if}
      </span>
      {#if messages.length > 0}
        <button class="clear-btn" onclick={clearChat} disabled={sending}>Clear chat</button>
      {/if}
    </div>

    {#if reviewError}
      <div class="review-error" role="alert"><Icon name="alert" size={14} /> {reviewError}</div>
    {/if}
    {#if reviewResult}
      <div class="review-box">
        <div class="review-box-head">
          <strong><Icon name="wand" size={13} /> AI review {reviewResult.cached ? '(cached)' : ''}</strong>
          <button class="icon-btn sm" onclick={() => (reviewResult = null)} aria-label="Dismiss review results" title="Dismiss">
            <Icon name="x" size={14} />
          </button>
        </div>
        {#if reviewResult.suggestions.length === 0}
          <p class="review-empty"><Icon name="check" size={14} /> No structural or extraction issues flagged.</p>
        {:else}
          <div class="suggestion-list">
            {#each reviewResult.suggestions as suggestion (suggestion.segment_id + suggestion.action)}
              {@const applied = appliedSuggestions.has(suggestion.segment_id)}
              <div class="suggestion">
                <div class="suggestion-top">
                  <button class="page-link" onclick={() => onJump(suggestion.page, suggestion.segment_id)}>p.{suggestion.page}</button>
                  <span class="action-tag">{ACTION_LABEL[suggestion.action] ?? suggestion.action}</span>
                  <span class="segment-id">{suggestion.segment_id}</span>
                </div>
                <p class="reason">{suggestion.reason}</p>
                {#if suggestion.proposed_text}
                  <div class="proposed"><span>Proposed</span>{suggestion.proposed_text}</div>
                {/if}
                <div class="suggestion-actions">
                  <button class="btn btn-sm" onclick={() => onJump(suggestion.page, suggestion.segment_id)}>Show region</button>
                  {#if suggestion.proposed_text}
                    <button class="btn btn-sm btn-primary" onclick={() => applySuggestion(suggestion.segment_id, suggestion.proposed_text ?? '')} disabled={applied}>
                      <Icon name="check" size={13} /> {applied ? 'Applied' : 'Apply text'}
                    </button>
                  {/if}
                </div>
              </div>
            {/each}
          </div>
        {/if}
      </div>
    {/if}

    <div class="chat-scroll" bind:this={messagesEl}>
      {#if messages.length === 0}
        <div class="chat-empty">
          <div class="empty-orb"><Icon name="message" size={22} /></div>
          <strong>Ask your document anything</strong>
          <p>Answers are grounded in the structured text on each page, with citations you can jump to.</p>
          <div class="prompt-list">
            {#each prompts as prompt}
              <button class="prompt-chip" onclick={() => void send(prompt)}>{prompt}</button>
            {/each}
          </div>
        </div>
      {:else}
        {#each messages as message, index (index)}
          {#if message.role === 'user'}
            <div class="message user">
              <div class="bubble">{message.content}</div>
            </div>
          {:else}
            <div class="message assistant">
              <div class="avatar"><Icon name="sparkles" size={13} /></div>
              <div class="assistant-body">
                {#if message.content}
                  <div class="answer markdown">{@html renderMarkdown(message.content)}</div>
                {:else if message.streaming}
                  <div class="typing" aria-label="Assistant is thinking"><span></span><span></span><span></span></div>
                {/if}
                {#if message.error}
                  <div class="message-error"><Icon name="alert" size={13} /> {message.error}</div>
                {/if}
                {#if message.citations && message.citations.length > 0}
                  <div class="citations">
                    <span class="citations-label">Sources</span>
                    <div class="citation-list">
                      {#each message.citations as citation (citation.segment_id)}
                        <button class="citation-chip" onclick={() => onJump(citation.page, citation.segment_id)} title={citation.quote}>
                          <span class="cite-page">p.{citation.page}</span>
                          <span class="cite-quote">{citation.quote}</span>
                        </button>
                      {/each}
                    </div>
                  </div>
                {/if}
              </div>
            </div>
          {/if}
        {/each}
      {/if}
    </div>

    <div class="composer-wrap">
      <div class="composer">
        <textarea
          rows="1"
          placeholder="Ask about this document…"
          bind:value={input}
          onkeydown={handleComposerKey}
          disabled={sending}
          aria-label="Message the document assistant"
        ></textarea>
        {#if sending}
          <button class="send-btn stop" onclick={stop} aria-label="Stop generating" title="Stop generating">
            <Icon name="square" size={12} />
          </button>
        {:else}
          <button class="send-btn" onclick={() => void send()} disabled={!input.trim()} aria-label="Send message" title="Send (Enter)">
            <Icon name="send" size={15} />
          </button>
        {/if}
      </div>
      <p class="composer-hint">
        <span><span class="kbd">Enter</span> send · <span class="kbd">Shift</span>+<span class="kbd">Enter</span> newline</span>
        <span>Answers cite page &amp; region</span>
      </p>
    </div>
  {/if}
</div>

<style>
  .assistant-panel {
    display: flex;
    flex-direction: column;
    height: 100%;
    min-height: 0;
    background: var(--bg-elevated);
  }
  .assistant-head {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 14px 14px 10px 16px;
  }
  .head-title {
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
  }
  .spark {
    flex: none;
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: grid;
    place-items: center;
    background: linear-gradient(140deg, var(--accent-soft), color-mix(in srgb, #d58a07 14%, var(--surface)));
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 18%, var(--border));
  }
  .kicker {
    margin: 0 0 1px;
    font-size: 9.5px;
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
    white-space: nowrap;
  }
  .head-actions {
    display: flex;
    align-items: center;
    gap: 3px;
    min-width: 0;
  }
  .model-select {
    width: auto;
    max-width: 122px;
    height: 28px;
    padding: 0 24px 0 8px;
    font-size: 11px;
    border-radius: 7px;
  }

  .ai-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 7px;
    padding: 28px 30px 40px;
    color: var(--muted);
    overflow-y: auto;
  }
  .state-icon {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    display: grid;
    place-items: center;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--accent);
    margin-bottom: 4px;
    box-shadow: var(--shadow-sm);
  }
  .ai-state strong {
    color: var(--ink);
    font-size: 13.5px;
    max-width: 270px;
    line-height: 1.35;
  }
  .ai-state p {
    margin: 0 0 6px;
    font-size: 12px;
    line-height: 1.55;
    max-width: 300px;
  }
  .cmd-label {
    align-self: flex-start;
    margin-left: calc(50% - 130px);
    font-size: 10px;
    font-weight: 650;
    color: var(--faint);
    text-transform: uppercase;
    letter-spacing: 0.07em;
  }
  .cmd {
    align-self: stretch;
    max-width: 280px;
    margin: 0 auto 5px;
    padding: 7px 10px;
    border-radius: 7px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--ink-2);
    user-select: all;
  }
  .ai-state .btn {
    margin-top: 6px;
  }
  .state-foot {
    margin-top: 10px;
    font-size: 10.5px;
    color: var(--faint);
    line-height: 1.5;
    overflow-wrap: anywhere;
  }
  .state-foot code {
    font-family: var(--font-mono);
    font-size: 10px;
  }

  .assistant-tools {
    flex: none;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 0 14px 10px 16px;
  }
  .review-btn {
    flex: none;
    height: 28px;
    font-size: 11.5px;
    padding: 0 9px;
  }
  .tools-hint {
    flex: 1;
    min-width: 0;
    font-size: 10.5px;
    color: var(--faint);
    line-height: 1.3;
  }
  .clear-btn {
    flex: none;
    border: 0;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 550;
    padding: 3px 4px;
    border-radius: 5px;
  }
  .clear-btn:hover:not(:disabled) {
    color: var(--ink);
    background: var(--surface-2);
  }
  .review-error {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    margin: 0 14px 8px 16px;
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--danger-soft);
    color: var(--danger);
    font-size: 11.5px;
    line-height: 1.45;
  }
  .review-box {
    flex: none;
    margin: 0 12px 10px 14px;
    border: 1px solid color-mix(in srgb, var(--accent) 24%, var(--border));
    border-radius: 10px;
    background: var(--surface);
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    max-height: 42vh;
    display: flex;
    flex-direction: column;
  }
  .review-box-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 8px 7px 11px;
    background: color-mix(in srgb, var(--accent-soft) 65%, var(--surface));
    border-bottom: 1px solid var(--border);
  }
  .review-box-head strong {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 650;
    color: var(--accent-ink);
  }
  .review-empty {
    display: flex;
    align-items: center;
    gap: 6px;
    margin: 0;
    padding: 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .suggestion-list {
    overflow-y: auto;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .suggestion {
    padding: 8px 9px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg-elevated);
  }
  .suggestion-top {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
  }
  .page-link {
    border: 0;
    background: var(--accent-soft);
    color: var(--accent-ink);
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 10px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .page-link:hover {
    background: var(--accent);
    color: #fff;
  }
  .action-tag {
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--warning);
  }
  .segment-id {
    margin-left: auto;
    font-family: var(--font-mono);
    font-size: 9.5px;
    color: var(--faint);
  }
  .reason {
    margin: 0 0 5px;
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--ink-2);
  }
  .proposed {
    margin: 0 0 6px;
    padding: 5px 7px;
    border-radius: 6px;
    background: var(--surface-2);
    font-size: 11px;
    line-height: 1.4;
    color: var(--ink-2);
    overflow-wrap: anywhere;
  }
  .proposed span {
    display: block;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--faint);
    font-weight: 700;
    margin-bottom: 1px;
  }
  .suggestion-actions {
    display: flex;
    gap: 5px;
  }
  .suggestion-actions .btn {
    height: 25px;
    font-size: 11px;
    padding: 0 8px;
  }

  .chat-scroll {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 4px 14px 12px 16px;
    scroll-behavior: smooth;
  }
  .chat-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 26px 12px 14px;
    gap: 6px;
  }
  .empty-orb {
    width: 46px;
    height: 46px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    background: radial-gradient(circle at 30% 30%, var(--surface), var(--accent-soft));
    border: 1px solid color-mix(in srgb, var(--accent) 18%, var(--border));
    color: var(--accent);
    margin-bottom: 5px;
  }
  .chat-empty strong {
    font-size: 13px;
    font-weight: 650;
    color: var(--ink);
  }
  .chat-empty p {
    margin: 0;
    max-width: 270px;
    font-size: 12px;
    line-height: 1.5;
    color: var(--muted);
  }
  .prompt-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    width: 100%;
    max-width: 290px;
    margin-top: 10px;
  }
  .prompt-chip {
    text-align: left;
    padding: 7px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 11.5px;
    font-weight: 500;
    transition:
      border-color 0.14s ease,
      background 0.14s ease,
      transform 0.14s ease;
  }
  .prompt-chip:hover {
    border-color: color-mix(in srgb, var(--accent) 40%, var(--border));
    background: var(--accent-soft);
    color: var(--accent-ink);
    transform: translateX(2px);
  }

  .message {
    display: flex;
    margin-bottom: 12px;
    animation: fadeUp 0.2s ease both;
  }
  .message.user {
    justify-content: flex-end;
  }
  .bubble {
    max-width: 88%;
    padding: 8px 11px;
    border-radius: 12px 12px 4px 12px;
    background: var(--accent);
    color: #fff;
    font-size: 12.5px;
    line-height: 1.5;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    box-shadow: 0 3px 10px color-mix(in srgb, var(--accent) 22%, transparent);
  }
  :root[data-theme='dark'] .bubble {
    color: #0f172b;
  }
  .message.assistant {
    align-items: flex-start;
    gap: 8px;
  }
  .avatar {
    flex: none;
    width: 24px;
    height: 24px;
    border-radius: 7px;
    display: grid;
    place-items: center;
    background: var(--accent-soft);
    color: var(--accent);
    margin-top: 1px;
  }
  .assistant-body {
    min-width: 0;
    flex: 1;
  }
  .answer {
    font-size: 12.5px;
    line-height: 1.6;
    color: var(--ink-2);
    overflow-wrap: anywhere;
  }
  .answer :global(p) {
    margin: 0 0 0.65em;
  }
  .answer :global(p:last-child) {
    margin-bottom: 0;
  }
  .answer :global(ul),
  .answer :global(ol) {
    margin: 0.4em 0 0.65em;
    padding-left: 1.25em;
  }
  .answer :global(li) {
    margin: 0.18em 0;
  }
  .answer :global(strong) {
    color: var(--ink);
    font-weight: 650;
  }
  .answer :global(code) {
    font-family: var(--font-mono);
    font-size: 0.88em;
    padding: 1px 4px;
    border-radius: 4px;
    background: var(--surface-2);
  }
  .answer :global(pre) {
    margin: 0.6em 0;
    padding: 9px 10px;
    border-radius: 8px;
    background: var(--surface-2);
    overflow-x: auto;
    font-size: 11px;
  }
  .answer :global(pre code) {
    padding: 0;
    background: transparent;
  }
  .answer :global(a) {
    color: var(--accent);
  }
  .answer :global(h1),
  .answer :global(h2),
  .answer :global(h3) {
    font-size: 13px;
    margin: 0.7em 0 0.3em;
    color: var(--ink);
  }
  .typing {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 7px 4px;
  }
  .typing span {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--faint);
    animation: blink 1.1s infinite ease-in-out both;
  }
  .typing span:nth-child(2) {
    animation-delay: 0.16s;
  }
  .typing span:nth-child(3) {
    animation-delay: 0.32s;
  }
  @keyframes blink {
    0%,
    80%,
    100% {
      opacity: 0.25;
      transform: translateY(0);
    }
    40% {
      opacity: 1;
      transform: translateY(-2px);
    }
  }
  .message-error {
    display: flex;
    align-items: flex-start;
    gap: 5px;
    margin-top: 5px;
    color: var(--danger);
    font-size: 11.5px;
    line-height: 1.45;
  }
  .citations {
    margin-top: 9px;
  }
  .citations-label {
    display: block;
    margin-bottom: 4px;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--faint);
  }
  .citation-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .citation-chip {
    display: flex;
    align-items: center;
    gap: 6px;
    width: 100%;
    text-align: left;
    padding: 5px 7px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 10.5px;
    line-height: 1.35;
    transition:
      border-color 0.14s ease,
      background 0.14s ease;
  }
  .citation-chip:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .cite-page {
    flex: none;
    font-weight: 700;
    color: var(--accent);
    font-variant-numeric: tabular-nums;
  }
  .cite-quote {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--muted);
  }

  .composer-wrap {
    flex: none;
    padding: 10px 14px 11px 16px;
    border-top: 1px solid var(--border);
    background: color-mix(in srgb, var(--surface) 70%, var(--bg-elevated));
  }
  .composer {
    display: flex;
    align-items: flex-end;
    gap: 6px;
    padding: 6px 6px 6px 10px;
    border: 1px solid var(--border-strong);
    border-radius: 11px;
    background: var(--surface);
    box-shadow: var(--shadow-sm);
    transition:
      border-color 0.15s ease,
      box-shadow 0.15s ease;
  }
  .composer:focus-within {
    border-color: var(--accent);
    box-shadow: var(--ring);
  }
  .composer textarea {
    flex: 1;
    min-width: 0;
    resize: none;
    border: 0;
    outline: none;
    background: transparent;
    padding: 5px 0 4px;
    font-size: 12.5px;
    line-height: 1.45;
    max-height: 110px;
    field-sizing: content;
  }
  .composer textarea::placeholder {
    color: var(--faint);
  }
  .send-btn {
    flex: none;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    border: 0;
    display: grid;
    place-items: center;
    background: var(--accent);
    color: #fff;
    transition:
      background 0.15s ease,
      transform 0.12s ease;
  }
  :root[data-theme='dark'] .send-btn {
    color: #0f172b;
  }
  .send-btn:hover:not(:disabled) {
    background: var(--accent-hover);
  }
  .send-btn:active:not(:disabled) {
    transform: scale(0.95);
  }
  .send-btn:disabled {
    background: var(--surface-3);
    color: var(--faint);
    opacity: 1;
  }
  .send-btn.stop {
    background: var(--ink);
    color: var(--bg);
  }
  .composer-hint {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin: 6px 2px 0;
    color: var(--faint);
    font-size: 10px;
  }
  .composer-hint :global(.kbd) {
    height: 16px;
    min-width: 16px;
    font-size: 9px;
    padding: 0 3px;
  }
</style>
