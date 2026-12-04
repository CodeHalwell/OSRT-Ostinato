import type {
  BenchmarksPayload,
  CheckpointInfo,
  EngineTelemetry,
  HarnessTask,
  LoadModelRequest,
  SandboxFileEntry,
  SandboxPreset,
  SandboxSessionInfo,
  SkillDetail,
  SkillSummary,
  StatusResponse,
} from './types';

export interface SseEvent {
  event: string;
  data: unknown;
}

class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!response.ok) {
    const detail = await readErrorMessage(response);
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text().catch(() => '');
  if (!text) return `HTTP ${response.status}`;
  try {
    const parsed = JSON.parse(text) as { detail?: string; message?: string; error?: string };
    return parsed.detail ?? parsed.message ?? parsed.error ?? text;
  } catch {
    return text;
  }
}

function splitSseField(rawLine: string): { field: string; value: string } {
  const colon = rawLine.indexOf(':');
  if (colon === -1) return { field: rawLine, value: '' };
  const rawValue = rawLine.slice(colon + 1);
  return {
    field: rawLine.slice(0, colon),
    value: rawValue.startsWith(' ') ? rawValue.slice(1) : rawValue,
  };
}

function parseSseBlock(block: string): SseEvent | null {
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const rawLine of block.split(/\r?\n/)) {
    if (!rawLine || rawLine.startsWith(':')) continue;
    const { field, value } = splitSseField(rawLine);
    if (field === 'event') eventName = value;
    else if (field === 'data') dataLines.push(value);
  }

  if (dataLines.length === 0) return null;
  const joined = dataLines.join('\n');
  try {
    return { event: eventName, data: JSON.parse(joined) };
  } catch {
    return { event: eventName, data: { raw: joined } };
  }
}

function drainSseBuffer(buffer: string, onEvent: (ev: SseEvent) => void): string {
  const parts = buffer.split(/\r?\n\r?\n/);
  const remainder = parts.pop() ?? '';
  for (const block of parts) {
    const parsed = parseSseBlock(block);
    if (parsed) onEvent(parsed);
  }
  return remainder;
}

export async function streamSse(
  url: string,
  body: Record<string, unknown>,
  onEvent: (ev: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    throw new ApiError(response.status, await readErrorMessage(response));
  }
  if (!response.body) {
    throw new ApiError(500, 'Empty stream body');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = drainSseBuffer(buffer, onEvent);
    }
    const tail = buffer + decoder.decode();
    if (tail.trim()) {
      const parsed = parseSseBlock(tail);
      if (parsed) onEvent(parsed);
    }
  } finally {
    reader.releaseLock();
  }
}

export const workbenchApi = {
  getStatus: () => requestJson<StatusResponse>('/api/status'),

  getCheckpoints: () => requestJson<{ checkpoints: CheckpointInfo[] }>('/api/checkpoints'),

  loadModel: (payload: LoadModelRequest) =>
    requestJson<StatusResponse>('/api/model/load', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  clearCache: (clearPrefix: boolean, clearMetal: boolean) =>
    requestJson<{ ok: boolean; telemetry: EngineTelemetry }>('/api/model/cache/clear', {
      method: 'POST',
      body: JSON.stringify({ clear_prefix: clearPrefix, clear_metal: clearMetal }),
    }),

  abortGeneration: () =>
    requestJson<{ ok: boolean; aborted: boolean }>('/api/generation/abort', {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  getSandboxPresets: () => requestJson<{ presets: SandboxPreset[] }>('/api/sandbox/presets'),

  createSandboxSession: (payload: {
    preset_id?: string;
    files?: Record<string, string>;
    system_prompt?: string;
    skill_ids?: string[];
  }) =>
    requestJson<SandboxSessionInfo>('/api/sandbox/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listSandboxFiles: (sessionId: string) =>
    requestJson<{ files: SandboxFileEntry[] }>(`/api/sandbox/sessions/${sessionId}/files`),

  readSandboxFile: (sessionId: string, path: string) =>
    requestJson<{ path: string; content: string }>(
      `/api/sandbox/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`,
    ),

  writeSandboxFile: (sessionId: string, path: string, content: string) =>
    requestJson<{ ok: boolean; path: string; size: number }>(
      `/api/sandbox/sessions/${sessionId}/file`,
      {
        method: 'PUT',
        body: JSON.stringify({ path, content }),
      },
    ),

  deleteSandboxFile: (sessionId: string, path: string) =>
    requestJson<{ ok: boolean }>(
      `/api/sandbox/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`,
      { method: 'DELETE' },
    ),

  deleteSandboxSession: (sessionId: string) =>
    requestJson<{ ok: boolean }>(`/api/sandbox/sessions/${sessionId}`, { method: 'DELETE' }),

  resetSandboxChat: (sessionId: string) =>
    requestJson<{ ok: boolean }>(`/api/sandbox/sessions/${sessionId}/reset-chat`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  getHarnessTasks: () => requestJson<{ tasks: HarnessTask[] }>('/api/harness/tasks'),

  getBenchmarks: () => requestJson<BenchmarksPayload>('/api/benchmarks'),

  fetchSkills: () => requestJson<{ skills: SkillSummary[] }>('/api/skills'),

  getSkill: (skillId: string) =>
    requestJson<SkillDetail>(`/api/skills/${encodeURIComponent(skillId)}`),
};

export async function fetchSkills(): Promise<SkillSummary[]> {
  const res = await workbenchApi.fetchSkills();
  return res.skills;
}

export async function abortActiveStream(controller: AbortController | null): Promise<void> {
  if (controller) controller.abort();
  await workbenchApi.abortGeneration().catch(() => undefined);
}
