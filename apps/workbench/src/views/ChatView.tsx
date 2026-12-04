import { useEffect, useRef, useState } from 'react';
import { Download, RotateCcw, Trash2 } from 'lucide-react';
import type {
  ChatMessage,
  ChatThread,
  CheckpointInfo,
  EngineTelemetry,
  InferenceSettings,
  SkillSummary,
  StatusResponse,
} from '../types';
import { abortActiveStream, streamSse } from '../api';
import { applyChatSseEvent } from '../streamReducers';
import { CHAT_PROBE_PRESETS, DEFAULT_CHAT_SYSTEM_PROMPT } from '../presets';
import { deriveThreadTitle } from '../storage';
import { formatModelBadge } from '../format';
import { ChatComposer } from '../components/ChatComposer';
import { ChatMessageItem } from '../components/ChatMessageItem';
import { SkillsPicker } from '../components/SkillsPicker';

interface ChatViewProps {
  thread: ChatThread;
  status: StatusResponse | null;
  checkpoints: CheckpointInfo[];
  settings: InferenceSettings;
  skills: SkillSummary[];
  onUpdateThread: (updater: (prev: ChatThread) => ChatThread) => void;
  onUpdateTelemetry: (telemetry: EngineTelemetry) => void;
  onChangeLoops: (loops: number) => void;
  onChangeActiveSkills: (skillIds: string[]) => void;
}

function buildApiMessages(systemPrompt: string, messages: ChatMessage[]): Array<{ role: string; content: string }> {
  const payload: Array<{ role: string; content: string }> = [];
  if (systemPrompt.trim()) {
    payload.push({ role: 'system', content: systemPrompt.trim() });
  }
  for (const msg of messages) {
    if (msg.role === 'user' || msg.role === 'assistant') {
      payload.push({ role: msg.role, content: msg.content });
    }
  }
  return payload;
}

function InlineSystemPromptEditor({
  value,
  rows,
  compact = false,
  onChange,
}: {
  value: string;
  rows: number;
  compact?: boolean;
  onChange: (next: string) => void;
}) {
  const isCustom = value !== DEFAULT_CHAT_SYSTEM_PROMPT;
  return (
    <div
      className={`${compact ? 'rounded-xl' : 'rounded-2xl'} border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-3`}
    >
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span
          className={
            compact
              ? 'text-[11px] font-medium text-[var(--text-muted)] uppercase'
              : 'text-xs font-medium text-[var(--text-secondary)]'
          }
        >
          System prompt
        </span>
        {isCustom ? (
          <button
            type="button"
            onClick={() => onChange(DEFAULT_CHAT_SYSTEM_PROMPT)}
            className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset default</span>
          </button>
        ) : null}
      </div>
      <textarea
        rows={rows}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Optional system instruction for Chat…"
        className="w-full resize-y bg-transparent text-xs leading-relaxed text-[var(--text-primary)] outline-none"
      />
    </div>
  );
}

export function ChatView({
  thread,
  status,
  checkpoints,
  settings,
  skills,
  onUpdateThread,
  onUpdateTelemetry,
  onChangeLoops,
  onChangeActiveSkills,
}: ChatViewProps) {
  const [draft, setDraft] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [systemOpen, setSystemOpen] = useState(false);
  const [skillsOpen, setSkillsOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [thread.messages.length, streaming]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && streaming) {
        void handleAbort();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [streaming]);

  const maxLoops = status?.model?.max_loops ?? 6;
  const modelReady = status?.state === 'ready';
  const labelMap = new Map(checkpoints.map((c) => [c.id, c.label || c.name]));
  const activeSubtitle = status?.model
    ? formatModelBadge(status.model, labelMap)
    : status?.state === 'loading'
      ? 'Loading checkpoint…'
      : 'Select a checkpoint in the top bar to begin';

  const handleAbort = async () => {
    await abortActiveStream(abortRef.current);
    abortRef.current = null;
    setStreaming(false);
    onUpdateThread((prev) => ({
      ...prev,
      messages: prev.messages.map((m) => (m.streaming ? { ...m, streaming: false } : m)),
    }));
  };

  const runCompletion = async (historyMessages: ChatMessage[], systemPrompt: string) => {
    const assistantId = `msg-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const placeholder: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      reasoning_content: '',
      raw_text: '',
      tool_calls: [],
      streaming: true,
      created_at: Date.now(),
    };

    onUpdateThread((prev) => ({
      ...prev,
      messages: [...historyMessages, placeholder],
      updated_at: Date.now(),
    }));

    const controller = new AbortController();
    abortRef.current = controller;
    setStreaming(true);

    const patchAssistant = (fn: (m: ChatMessage) => ChatMessage) => {
      onUpdateThread((prev) => ({
        ...prev,
        messages: prev.messages.map((m) => (m.id === assistantId ? fn(m) : m)),
        updated_at: Date.now(),
      }));
    };

    try {
      await streamSse(
        '/api/chat/stream',
        {
          messages: buildApiMessages(systemPrompt, historyMessages),
          temperature: settings.temperature,
          top_p: settings.top_p,
          max_tokens: settings.max_tokens,
          num_loops: settings.num_loops,
          tools: null,
          strict_tool_names: settings.strict_tool_names,
          max_repeat_tool_calls: settings.max_repeat_tool_calls,
          skill_ids: settings.active_skill_ids,
        },
        ({ event, data }) => {
          const payload = (data ?? {}) as Record<string, unknown>;
          patchAssistant((m) => applyChatSseEvent(m, event, payload));
          if (event === 'done' && payload.telemetry) {
            onUpdateTelemetry(payload.telemetry as EngineTelemetry);
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        patchAssistant((m) => ({
          ...m,
          error: err instanceof Error ? err.message : 'Request failed',
          streaming: false,
        }));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      patchAssistant((m) => (m.streaming ? { ...m, streaming: false } : m));
    }
  };

  const handleSendText = async (textOverride?: string) => {
    const content = (textOverride ?? draft).trim();
    if (!content || streaming) return;
    setDraft('');

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content,
      created_at: Date.now(),
    };
    const nextMessages = [...thread.messages, userMsg];
    const nextTitle = thread.messages.length === 0 ? deriveThreadTitle(content) : thread.title;

    onUpdateThread((prev) => ({
      ...prev,
      title: nextTitle,
      messages: nextMessages,
      updated_at: Date.now(),
    }));

    await runCompletion(nextMessages, thread.system_prompt);
  };

  const handleRegenerate = async () => {
    if (streaming || thread.messages.length === 0) return;
    const trimmed = [...thread.messages];
    if (trimmed[trimmed.length - 1]?.role === 'assistant') trimmed.pop();
    if (trimmed.length === 0) return;
    await runCompletion(trimmed, thread.system_prompt);
  };

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(thread, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${thread.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCycleLoops = () => {
    onChangeLoops(settings.num_loops >= maxLoops ? 1 : settings.num_loops + 1);
  };

  const activeSkillSet = new Set(settings.active_skill_ids);
  const activeSkillsTokens = skills.reduce(
    (sum, s) => (activeSkillSet.has(s.id) ? sum + s.approx_tokens : sum),
    0,
  );
  const isEmpty = thread.messages.length === 0;
  const lastAssistantIdx = thread.messages.reduce(
    (acc, m, idx) => (m.role === 'assistant' ? idx : acc),
    -1,
  );

  if (isEmpty) {
    return (
      <div className="flex h-full flex-col items-center justify-center overflow-y-auto px-4 py-10">
        <div className="w-full max-w-2xl space-y-6">
          <div className="text-center space-y-1.5">
            <h1 className="text-2xl font-medium tracking-tight text-[var(--text-primary)]">
              OSRT-Ostinato v7
            </h1>
            <p className="text-sm text-[var(--text-secondary)]">
              {activeSubtitle} · {settings.num_loops} recursive loops
            </p>
          </div>

          {systemOpen ? (
            <InlineSystemPromptEditor
              value={thread.system_prompt}
              rows={5}
              onChange={(system_prompt) =>
                onUpdateThread((prev) => ({ ...prev, system_prompt }))
              }
            />
          ) : null}

          {skillsOpen ? (
            <SkillsPicker
              compact
              skills={skills}
              activeIds={settings.active_skill_ids}
              onChange={onChangeActiveSkills}
            />
          ) : null}

          <ChatComposer
            value={draft}
            streaming={streaming}
            disabled={!modelReady}
            numLoops={settings.num_loops}
            maxLoops={maxLoops}
            systemOpen={systemOpen}
            skillsOpen={skillsOpen}
            activeSkillsCount={settings.active_skill_ids.length}
            activeSkillsTokens={activeSkillsTokens}
            onChange={setDraft}
            onSend={() => void handleSendText()}
            onAbort={() => void handleAbort()}
            onCycleLoops={handleCycleLoops}
            onToggleSystem={() => setSystemOpen((v) => !v)}
            onToggleSkills={() => setSkillsOpen((v) => !v)}
          />

          <div className="flex flex-wrap justify-center gap-2 pt-1">
            {CHAT_PROBE_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                disabled={!modelReady}
                onClick={() => void handleSendText(preset.prompt)}
                className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-3 py-1.5 text-xs text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] disabled:opacity-45"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      <div className="mx-auto flex w-full max-w-3xl items-center justify-between gap-2 px-4 pt-2.5 pb-1">
        <span className="truncate text-xs text-[var(--text-muted)]">{thread.title}</span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export JSON</span>
          </button>
          <button
            type="button"
            disabled={streaming}
            onClick={() =>
              onUpdateThread((prev) => ({ ...prev, messages: [], title: 'New chat' }))
            }
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--err)] disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Clear</span>
          </button>
        </div>
      </div>

      {systemOpen ? (
        <div className="mx-auto w-full max-w-3xl px-4 pb-2">
          <InlineSystemPromptEditor
            value={thread.system_prompt}
            rows={4}
            compact
            onChange={(system_prompt) =>
              onUpdateThread((prev) => ({ ...prev, system_prompt }))
            }
          />
        </div>
      ) : null}

      <div className="flex-1 overflow-y-auto px-4 py-4">
        <div className="mx-auto max-w-3xl space-y-6 pb-4">
          {thread.messages.map((msg, idx) => (
            <ChatMessageItem
              key={msg.id}
              message={msg}
              isLastAssistant={idx === lastAssistantIdx}
              streaming={streaming}
              onRegenerate={() => void handleRegenerate()}
            />
          ))}
          <div ref={scrollEndRef} />
        </div>
      </div>

      <div className="shrink-0 px-4 pt-2 pb-4">
        <div className="mx-auto max-w-3xl space-y-2">
          {skillsOpen ? (
            <SkillsPicker
              compact
              skills={skills}
              activeIds={settings.active_skill_ids}
              onChange={onChangeActiveSkills}
            />
          ) : null}
          <ChatComposer
            value={draft}
            streaming={streaming}
            disabled={!modelReady}
            numLoops={settings.num_loops}
            maxLoops={maxLoops}
            systemOpen={systemOpen}
            skillsOpen={skillsOpen}
            activeSkillsCount={settings.active_skill_ids.length}
            activeSkillsTokens={activeSkillsTokens}
            onChange={setDraft}
            onSend={() => void handleSendText()}
            onAbort={() => void handleAbort()}
            onCycleLoops={handleCycleLoops}
            onToggleSystem={() => setSystemOpen((v) => !v)}
            onToggleSkills={() => setSkillsOpen((v) => !v)}
          />
        </div>
      </div>
    </div>
  );
}
