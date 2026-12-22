import type {
  AnalyzePayload,
  ChatEvent,
  ChatResult,
  ConvertRequest,
  DocumentData,
  DocumentSummary,
  Job,
  ReviewResult,
  ServiceInfo,
  TranslationResult,
  TranslationSummary,
} from './types';

export class ApiError extends Error {
  code: string;
  status: number;
  detail?: unknown;
  requestId?: string;

  constructor(
    message: string,
    options: { code?: string; status?: number; detail?: unknown; requestId?: string } = {},
  ) {
    super(message);
    this.name = 'ApiError';
    this.code = options.code ?? 'error';
    this.status = options.status ?? 0;
    this.detail = options.detail;
    this.requestId = options.requestId;
  }
}

function errorFromPayload(status: number, payload: unknown, headerRequestId?: string | null): ApiError {
  const root = (payload ?? {}) as Record<string, unknown>;
  const err = (root.error ?? {}) as Record<string, unknown>;
  return new ApiError(
    typeof err.message === 'string' && err.message ? err.message : `Request failed (${status})`,
    {
      code: typeof err.code === 'string' ? err.code : 'http_error',
      status,
      detail: err.detail,
      requestId:
        (typeof root.request_id === 'string' ? root.request_id : undefined) ?? headerRequestId ?? undefined,
    },
  );
}

async function parseError(response: Response): Promise<ApiError> {
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    /* non-JSON error body */
  }
  return errorFromPayload(response.status, payload, response.headers.get('X-Request-ID'));
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: {
        ...(init.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}),
        ...(init.headers ?? {}),
      },
    });
  } catch {
    throw new ApiError('Could not reach the Paperstruct server. Is it running?', {
      code: 'network_error',
      status: 0,
    });
  }
  if (!response.ok) throw await parseError(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function filenameFromDisposition(header: string | null): string | null {
  if (!header) return null;
  const utf = header.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf?.[1]) {
    try {
      return decodeURIComponent(utf[1]);
    } catch {
      /* fall through */
    }
  }
  const plain = header.match(/filename="?([^";]+)"?/i);
  return plain?.[1] ?? null;
}

export function getInfo(): Promise<ServiceInfo> {
  return request<ServiceInfo>('/api/v1/info');
}

export function listDocuments(limit = 100): Promise<{ documents: DocumentSummary[]; total: number }> {
  return request(`/api/v1/documents?limit=${limit}`);
}

export function getDocument(id: string): Promise<DocumentData> {
  return request<DocumentData>(`/api/v1/documents/${encodeURIComponent(id)}`);
}

export function putDocument(document: DocumentData): Promise<DocumentData> {
  return request<DocumentData>(`/api/v1/documents/${encodeURIComponent(document.id)}`, {
    method: 'PUT',
    body: JSON.stringify(document),
  });
}

export function deleteDocument(id: string): Promise<void> {
  return request<void>(`/api/v1/documents/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

export function uploadDocument(
  file: File,
  onProgress?: (percent: number) => void,
): Promise<DocumentSummary> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/v1/documents');
    xhr.responseType = 'json';
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) {
        resolve(xhr.response as DocumentSummary);
      } else {
        reject(errorFromPayload(xhr.status, xhr.response, xhr.getResponseHeader('X-Request-ID')));
      }
    };
    xhr.onerror = () =>
      reject(new ApiError('Upload failed: could not reach the Paperstruct server.', { code: 'network_error' }));
    const form = new FormData();
    form.append('file', file, file.name);
    xhr.send(form);
  });
}

export function startAnalysis(
  id: string,
  payload: AnalyzePayload,
  background: boolean,
): Promise<DocumentData | Job> {
  return request<DocumentData | Job>(
    `/api/v1/documents/${encodeURIComponent(id)}/analyze${background ? '?async=true' : ''}`,
    { method: 'POST', body: JSON.stringify(payload) },
  );
}

export function getJob(id: string): Promise<Job> {
  return request<Job>(`/api/v1/jobs/${encodeURIComponent(id)}`);
}

export function listJobs(
  documentId: string,
  activeOnly = false,
  limit = 30,
): Promise<{ jobs: Job[]; total: number }> {
  const params = new URLSearchParams({
    document_id: documentId,
    active: String(activeOnly),
    limit: String(limit),
  });
  return request(`/api/v1/jobs?${params.toString()}`);
}

export function cancelJob(id: string): Promise<Job> {
  return request<Job>(`/api/v1/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export async function waitForJob(
  id: string,
  onUpdate?: (job: Job) => void,
  signal?: AbortSignal,
): Promise<Job> {
  for (;;) {
    const job = await getJob(id);
    onUpdate?.(job);
    if (job.status === 'succeeded' || job.status === 'failed' || job.status === 'cancelled') {
      return job;
    }
    await sleep(350, signal);
  }
}

export async function convertDocument(
  id: string,
  options: ConvertRequest,
): Promise<{ blob: Blob; filename: string }> {
  let response: Response;
  try {
    response = await fetch(`/api/v1/documents/${encodeURIComponent(id)}/convert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(options),
    });
  } catch {
    throw new ApiError('Could not reach the Paperstruct server. Is it running?', {
      code: 'network_error',
      status: 0,
    });
  }
  if (!response.ok) throw await parseError(response);
  const blob = await response.blob();
  const filename =
    filenameFromDisposition(response.headers.get('Content-Disposition')) ?? `${id}.${options.format}`;
  return { blob, filename };
}

export function pdfUrl(id: string): string {
  return `/api/v1/documents/${encodeURIComponent(id)}/pdf`;
}

export function pageImageUrl(id: string, page: number, dpi = 120): string {
  return `/api/v1/documents/${encodeURIComponent(id)}/pages/${page}/image?dpi=${dpi}`;
}

export function startOcr(id: string, lang: string): Promise<Job> {
  return request<Job>(`/api/v1/documents/${encodeURIComponent(id)}/ocr`, {
    method: 'POST',
    body: JSON.stringify({ lang }),
  });
}

export async function startTranslation(
  id: string,
  targetLang: string,
  model: string | null,
  background = true,
): Promise<Job | TranslationResult> {
  return request<Job | TranslationResult>(
    `/api/v1/documents/${encodeURIComponent(id)}/translate${background ? '?async=true' : ''}`,
    {
      method: 'POST',
      body: JSON.stringify({ target_lang: targetLang, model: model || null, async: background }),
    },
  );
}

export function listTranslations(
  id: string,
): Promise<{ document_id: string; translations: TranslationSummary[]; total: number }> {
  return request(`/api/v1/documents/${encodeURIComponent(id)}/translations`);
}

export function getTranslation(id: string, translationId: string): Promise<TranslationResult> {
  return request<TranslationResult>(
    `/api/v1/documents/${encodeURIComponent(id)}/translations/${encodeURIComponent(translationId)}`,
  );
}

export function deleteTranslation(id: string, translationId: string): Promise<void> {
  return request<void>(
    `/api/v1/documents/${encodeURIComponent(id)}/translations/${encodeURIComponent(translationId)}`,
    { method: 'DELETE' },
  );
}

export function chatOnce(
  id: string,
  question: string,
  model: string | null,
  history: { role: 'user' | 'assistant'; content: string }[],
): Promise<ChatResult> {
  return request<ChatResult>(`/api/v1/documents/${encodeURIComponent(id)}/chat`, {
    method: 'POST',
    body: JSON.stringify({ question, model, history }),
  });
}

export async function streamChat(
  id: string,
  payload: {
    question: string;
    model: string | null;
    history: { role: 'user' | 'assistant'; content: string }[];
  },
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`/api/v1/documents/${encodeURIComponent(id)}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if ((error as Error).name === 'AbortError') throw error;
    throw new ApiError('Could not reach the Paperstruct server. Is it running?', {
      code: 'network_error',
      status: 0,
    });
  }
  if (!response.ok) throw await parseError(response);
  if (!response.body) {
    throw new ApiError('Streaming responses are not supported by this browser.', {
      code: 'stream_unsupported',
      status: 0,
    });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const dispatch = (block: string) => {
    const dataLines = block
      .split('\n')
      .map((line) => line.trimStart())
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trim());
    if (!dataLines.length) return;
    const raw = dataLines.join('\n');
    try {
      onEvent(JSON.parse(raw) as ChatEvent);
    } catch {
      /* ignore malformed event */
    }
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let boundary = buffer.indexOf('\n\n');
      while (boundary >= 0) {
        dispatch(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf('\n\n');
      }
    }
    if (buffer.trim()) dispatch(buffer);
  } finally {
    reader.releaseLock();
  }
}

export function reviewDocument(id: string, model: string | null): Promise<ReviewResult> {
  return request<ReviewResult>(`/api/v1/documents/${encodeURIComponent(id)}/ai/review`, {
    method: 'POST',
    body: JSON.stringify({ model: model || null }),
  });
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}
