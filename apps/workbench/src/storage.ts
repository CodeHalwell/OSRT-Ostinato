import type { ChatThread, InferenceSettings, ThemeMode } from './types';
import { DEFAULT_CHAT_SYSTEM_PROMPT, LEGACY_CHAT_SYSTEM_PROMPTS } from './presets';

const LEGACY_SYSTEM_PROMPT_SET = new Set(LEGACY_CHAT_SYSTEM_PROMPTS);

function upgradeLegacySystemPrompt(value: unknown): string {
  if (typeof value !== 'string') return DEFAULT_CHAT_SYSTEM_PROMPT;
  return LEGACY_SYSTEM_PROMPT_SET.has(value.trim()) ? DEFAULT_CHAT_SYSTEM_PROMPT : value;
}

const KEYS = {
  theme: 'osrt_workbench_theme',
  threads: 'osrt_workbench_threads_v1',
  settings: 'osrt_workbench_settings_v1',
};

export const DEFAULT_SETTINGS: InferenceSettings = {
  num_loops: 6,
  temperature: 0.6,
  top_p: 0.95,
  max_tokens: 1024,
  strict_tool_names: false,
  max_repeat_tool_calls: 0,
};

export function loadTheme(): ThemeMode {
  const saved = localStorage.getItem(KEYS.theme);
  return saved === 'light' ? 'light' : 'dark';
}

export function saveTheme(theme: ThemeMode): void {
  localStorage.setItem(KEYS.theme, theme);
  document.documentElement.setAttribute('data-theme', theme);
}

export function loadInferenceSettings(): InferenceSettings {
  try {
    const raw = localStorage.getItem(KEYS.settings);
    if (!raw) return DEFAULT_SETTINGS;
    return { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<InferenceSettings>) };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveInferenceSettings(settings: InferenceSettings): void {
  localStorage.setItem(KEYS.settings, JSON.stringify(settings));
}

export function createEmptyThread(systemPrompt = DEFAULT_CHAT_SYSTEM_PROMPT): ChatThread {
  return {
    id: `chat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    title: 'New chat',
    system_prompt: systemPrompt,
    messages: [],
    updated_at: Date.now(),
  };
}

export function loadChatThreads(): ChatThread[] {
  try {
    const raw = localStorage.getItem(KEYS.threads);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as ChatThread[];
    if (!Array.isArray(parsed)) return [];
    return parsed.slice(0, 40).map((thread) => ({
      ...thread,
      system_prompt: upgradeLegacySystemPrompt(thread.system_prompt),
    }));
  } catch {
    return [];
  }
}

export function saveChatThreads(threads: ChatThread[]): void {
  const cleaned = threads.slice(0, 40).map((t) => ({
    ...t,
    messages: t.messages.map((m) => ({ ...m, streaming: false })),
  }));
  localStorage.setItem(KEYS.threads, JSON.stringify(cleaned));
}

export function deriveThreadTitle(prompt: string): string {
  const singleLine = prompt.replace(/\s+/g, ' ').trim();
  if (!singleLine) return 'New chat';
  return singleLine.length > 44 ? `${singleLine.slice(0, 44)}…` : singleLine;
}
