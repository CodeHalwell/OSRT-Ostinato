import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  ArrowUp,
  BookOpen,
  Code2,
  FolderOpen,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Square,
  Wrench,
} from 'lucide-react';
import type {
  AgentRunExchange,
  AgentTurnRecord,
  EngineTelemetry,
  InferenceSettings,
  SandboxFileEntry,
  SandboxPreset,
  SandboxSessionInfo,
  StatusResponse,
} from '../types';
import { abortActiveStream, streamSse, workbenchApi } from '../api';
import { applyAgentSseEvent } from '../streamReducers';
import { formatSafetyDowngrade, formatStatsParts } from '../format';
import { MarkdownView } from '../components/MarkdownView';
import { ThinkingBlock } from '../components/ThinkingBlock';
import { ToolCallCard } from '../components/ToolCallCard';
import { WireTokenView } from '../components/WireTokenView';
import { WorkspacePane } from '../components/WorkspacePane';

interface AgentViewProps {
  status: StatusResponse | null;
  settings: InferenceSettings;
  onUpdateTelemetry: (telemetry: EngineTelemetry) => void;
  onOpenControls: () => void;
}

function TurnItem({ turn }: { turn: AgentTurnRecord }) {
  const [showRaw, setShowRaw] = useState(false);
  const statParts = formatStatsParts(turn.stats);

  return (
    <div className="space-y-2.5">
      <div className="flex items-center gap-2 text-[11px] font-mono text-[var(--text-muted)]">
        <span>Turn {turn.turn}</span>
        {statParts.length > 0 ? <span>· {statParts.join(' · ')}</span> : null}
        {turn.raw_text ? (
          <button
            type="button"
            onClick={() => setShowRaw((v) => !v)}
            className="ml-auto inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <Code2 className="h-3 w-3" />
            <span>Wire</span>
          </button>
        ) : null}
      </div>

      <ThinkingBlock
        content={turn.reasoning_content}
        streaming={Boolean(turn.streaming && !turn.content)}
      />

      {turn.safety_downgrades && turn.safety_downgrades.length > 0 ? (
        <div className="flex flex-wrap gap-1.5">
          {turn.safety_downgrades.map((note, idx) => (
            <span
              key={idx}
              title={typeof note === 'string' ? note : note.raw ?? note.reason}
              className="inline-flex items-center gap-1 rounded-full bg-[var(--warn-soft)] px-2.5 py-0.5 text-[11px] text-[var(--warn)]"
            >
              <ShieldAlert className="h-3 w-3" />
              {formatSafetyDowngrade(note)}
            </span>
          ))}
        </div>
      ) : null}

      {turn.content ? <MarkdownView content={turn.content} /> : null}

      {turn.tool_executions.length > 0 ? (
        <div className="space-y-2">
          {turn.tool_executions.map((exec) => (
            <ToolCallCard key={exec.call_id} execution={exec} />
          ))}
        </div>
      ) : null}

      {showRaw && turn.raw_text ? <WireTokenView rawText={turn.raw_text} /> : null}
    </div>
  );
}

export function AgentView({ status, settings, onUpdateTelemetry, onOpenControls }: AgentViewProps) {
  const [presets, setPresets] = useState<SandboxPreset[]>([]);
  const [presetId, setPresetId] = useState('');
  const [session, setSession] = useState<SandboxSessionInfo | null>(null);
  const [files, setFiles] = useState<SandboxFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState('');
  const [dirty, setDirty] = useState(false);
  const [savingFile, setSavingFile] = useState(false);
  const [loadingFile, setLoadingFile] = useState(false);
  const [workspaceOpen, setWorkspaceOpen] = useState(true);
  const [enableTools, setEnableTools] = useState(true);
  const [maxTurns, setMaxTurns] = useState(8);
  const [prompt, setPrompt] = useState('');
  const [exchanges, setExchanges] = useState<AgentRunExchange[]>([]);
  const [running, setRunning] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const sessionRef = useRef<SandboxSessionInfo | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    sessionRef.current = session;
  }, [session]);

  const loadFile = useCallback(async (sid: string, path: string) => {
    setSelectedPath(path);
    setLoadingFile(true);
    try {
      const res = await workbenchApi.readSandboxFile(sid, path);
      setFileContent(res.content);
      setDirty(false);
    } catch {
      setFileContent('');
    } finally {
      setLoadingFile(false);
    }
  }, []);

  const initSession = useCallback(
    async (targetPresetId: string) => {
      setSessionError(null);
      if (sessionRef.current) {
        await workbenchApi.deleteSandboxSession(sessionRef.current.session_id).catch(() => undefined);
      }
      try {
        const created = await workbenchApi.createSandboxSession({ preset_id: targetPresetId });
        setSession(created);
        setFiles(created.files);
        setExchanges([]);
        if (created.files.length > 0) {
          void loadFile(created.session_id, created.files[0].path);
        } else {
          setSelectedPath(null);
          setFileContent('');
          setDirty(false);
        }
      } catch (err) {
        setSessionError(err instanceof Error ? err.message : 'Could not create sandbox session');
      }
    },
    [loadFile],
  );

  useEffect(() => {
    let active = true;
    workbenchApi
      .getSandboxPresets()
      .then((res) => {
        if (!active) return;
        setPresets(res.presets);
        if (res.presets.length > 0) {
          const first = res.presets[0];
          setPresetId(first.id);
          void initSession(first.id);
        }
      })
      .catch((err) => {
        if (active) setSessionError(err instanceof Error ? err.message : 'Failed to load presets');
      });

    return () => {
      active = false;
      if (sessionRef.current) {
        void workbenchApi.deleteSandboxSession(sessionRef.current.session_id).catch(() => undefined);
      }
    };
  }, [initSession]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [exchanges, running]);

  const activePreset = presets.find((p) => p.id === presetId) ?? null;

  const handleAbort = useCallback(async () => {
    await abortActiveStream(abortRef.current);
    abortRef.current = null;
    setRunning(false);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape' && running) void handleAbort();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [running, handleAbort]);

  const handleRun = async (promptOverride?: string) => {
    const text = (promptOverride ?? prompt).trim();
    if (!text || running || !session) return;
    setPrompt('');

    const exchangeId = `ex-${Date.now()}`;
    setExchanges((prev) => [...prev, { id: exchangeId, prompt: text, turns: [], done: false }]);

    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);

    const patchExchange = (fn: (ex: AgentRunExchange) => AgentRunExchange) => {
      setExchanges((prev) => prev.map((ex) => (ex.id === exchangeId ? fn(ex) : ex)));
    };

    try {
      await streamSse(
        `/api/sandbox/sessions/${session.session_id}/run`,
        {
          prompt: text,
          system_prompt: session.system_prompt,
          max_turns: maxTurns,
          temperature: settings.temperature,
          top_p: settings.top_p,
          max_tokens: settings.max_tokens,
          num_loops: settings.num_loops,
          strict_tool_names: settings.strict_tool_names,
          max_repeat_tool_calls: settings.max_repeat_tool_calls,
          enable_tools: enableTools,
          skill_ids: settings.active_skill_ids,
        },
        ({ event, data }) => {
          const payload = (data ?? {}) as Record<string, unknown>;
          patchExchange((ex) => applyAgentSseEvent(ex, event, payload));
          if (event === 'tool_result' && Array.isArray(payload.changed_files) && payload.changed_files.length > 0) {
            void workbenchApi.listSandboxFiles(session.session_id).then((res) => setFiles(res.files)).catch(() => undefined);
            if (selectedPath && (payload.changed_files as string[]).includes(selectedPath)) {
              void loadFile(session.session_id, selectedPath);
            }
          }
          if (event === 'done') {
            if (Array.isArray(payload.files)) {
              setFiles(payload.files as SandboxFileEntry[]);
              if (selectedPath) void loadFile(session.session_id, selectedPath);
            }
            if (payload.telemetry) onUpdateTelemetry(payload.telemetry as EngineTelemetry);
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        patchExchange((ex) => ({
          ...ex,
          done: true,
          error: err instanceof Error ? err.message : 'Agent request failed',
        }));
      }
    } finally {
      abortRef.current = null;
      setRunning(false);
    }
  };

  const handleSaveFile = async () => {
    if (!session || !selectedPath) return;
    setSavingFile(true);
    try {
      await workbenchApi.writeSandboxFile(session.session_id, selectedPath, fileContent);
      setDirty(false);
      const listed = await workbenchApi.listSandboxFiles(session.session_id);
      setFiles(listed.files);
    } finally {
      setSavingFile(false);
    }
  };

  const handleCreateFile = async (path: string) => {
    if (!session) return;
    await workbenchApi.writeSandboxFile(session.session_id, path, '');
    const listed = await workbenchApi.listSandboxFiles(session.session_id);
    setFiles(listed.files);
    await loadFile(session.session_id, path);
  };

  const handleDeleteFile = async (path: string) => {
    if (!session) return;
    await workbenchApi.deleteSandboxFile(session.session_id, path);
    const listed = await workbenchApi.listSandboxFiles(session.session_id);
    setFiles(listed.files);
    if (selectedPath === path) {
      if (listed.files.length > 0) await loadFile(session.session_id, listed.files[0].path);
      else {
        setSelectedPath(null);
        setFileContent('');
        setDirty(false);
      }
    }
  };

  const handleResetChat = async () => {
    if (!session || running) return;
    await workbenchApi.resetSandboxChat(session.session_id);
    setExchanges([]);
  };

  const latestSummary = [...exchanges].reverse().find((e) => e.summary)?.summary;
  const totalTurns = latestSummary?.turns ?? exchanges.reduce((n, ex) => n + ex.turns.length, 0);
  const totalCalls =
    latestSummary?.tool_calls_count ??
    exchanges.reduce(
      (n, ex) => n + ex.turns.reduce((m, t) => m + t.tool_executions.length, 0),
      0,
    );
  const duplicateCalls = latestSummary?.duplicate_calls ?? 0;
  const disallowedCalls = latestSummary?.disallowed_calls ?? 0;
  const modelReady = status?.state === 'ready';

  const handleComposerKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape' && running) {
      e.preventDefault();
      void handleAbort();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !running && modelReady && prompt.trim()) {
      e.preventDefault();
      void handleRun();
    }
  };

  return (
    <div className="flex h-full min-h-0">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={presetId}
              disabled={running}
              onChange={(e) => {
                setPresetId(e.target.value);
                void initSession(e.target.value);
              }}
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.title} ({p.bucket})
                </option>
              ))}
            </select>

            <div className="hidden md:flex items-center gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-3 py-1 text-[11.5px] font-mono text-[var(--text-secondary)]">
              <span>Turns {totalTurns}</span>
              <span>Calls {totalCalls}</span>
              <span className={duplicateCalls > 0 ? 'text-[var(--warn)]' : ''}>
                Dup {duplicateCalls}
              </span>
              <span className={disallowedCalls > 0 ? 'text-[var(--err)]' : ''}>
                Disallowed {disallowedCalls}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2.5 py-1 text-xs text-[var(--text-secondary)]">
              <input
                type="checkbox"
                checked={enableTools}
                onChange={(e) => setEnableTools(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <Wrench className="h-3 w-3" />
              <span className="hidden sm:inline">pi 4-tool schema</span>
            </label>

            <select
              value={maxTurns}
              onChange={(e) => setMaxTurns(Number(e.target.value))}
              title="Max agent turns"
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2 py-1 font-mono text-xs text-[var(--text-secondary)] outline-none"
            >
              {[4, 8, 12, 16].map((n) => (
                <option key={n} value={n}>
                  {n} turns
                </option>
              ))}
            </select>

            <button
              type="button"
              disabled={running}
              onClick={() => void handleResetChat()}
              title="Clear agent conversation while keeping workspace files"
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Reset chat</span>
            </button>

            <button
              type="button"
              onClick={onOpenControls}
              title="Manage attached local skills in Controls"
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                settings.active_skill_ids.length > 0
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)]'
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">
                {settings.active_skill_ids.length > 0
                  ? `Skills (${settings.active_skill_ids.length})`
                  : 'Skills'}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setWorkspaceOpen((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                workspaceOpen
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)]'
              }`}
            >
              <FolderOpen className="h-3.5 w-3.5" />
              <span>Workspace ({files.length})</span>
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-5">
          <div className="mx-auto max-w-3xl space-y-6">
            {sessionError ? (
              <div className="rounded-xl border border-[var(--err)]/30 bg-[var(--err-soft)] px-4 py-3 text-xs text-[var(--err)]">
                {sessionError}
              </div>
            ) : null}

            {exchanges.length === 0 ? (
              <div className="py-12 text-center space-y-3">
                <h2 className="text-lg font-medium text-[var(--text-primary)]">
                  {activePreset?.title ?? 'Agent Sandbox'}
                </h2>
                <p className="mx-auto max-w-md text-sm text-[var(--text-secondary)]">
                  {activePreset?.description ??
                    'Run multi-turn coding tasks with read, edit, write, and bash inside an isolated workspace.'}
                </p>
                {activePreset?.suggested_prompt ? (
                  <button
                    type="button"
                    disabled={!modelReady || !session}
                    onClick={() => void handleRun(activePreset.suggested_prompt)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-surface-hover)] disabled:opacity-45"
                  >
                    <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span>Run suggested prompt</span>
                  </button>
                ) : null}
              </div>
            ) : (
              exchanges.map((ex) => (
                <div key={ex.id} className="space-y-4">
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl bg-[var(--bg-user-bubble)] px-4 py-2.5 text-[14.5px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
                      {ex.prompt}
                    </div>
                  </div>
                  <div className="space-y-4 pl-1">
                    {ex.turns.map((turn) => (
                      <TurnItem key={turn.id} turn={turn} />
                    ))}
                    {ex.error ? (
                      <div className="rounded-xl bg-[var(--err-soft)] px-3.5 py-2 text-xs text-[var(--err)]">
                        {ex.error}
                      </div>
                    ) : null}
                  </div>
                </div>
              ))
            )}
            <div ref={endRef} />
          </div>
        </div>

        <div className="shrink-0 px-4 pt-2 pb-4">
          <div
            className="mx-auto max-w-3xl rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 pt-3 pb-2.5 focus-within:border-[var(--accent)]"
            style={{ boxShadow: 'var(--shadow-float)' }}
          >
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={handleComposerKey}
              placeholder="Give the agent a coding task in this workspace…"
              className="w-full resize-none bg-transparent text-[14.5px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
            />
            <div className="mt-2 flex items-center justify-between gap-2">
              {activePreset?.suggested_prompt ? (
                <button
                  type="button"
                  onClick={() => setPrompt(activePreset.suggested_prompt)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
                >
                  <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                  <span>Suggested prompt</span>
                </button>
              ) : (
                <span />
              )}

              <div className="flex items-center gap-2">
                <span className="hidden sm:inline text-[11px] text-[var(--text-muted)]">
                  {running ? 'Esc to abort' : '⌘↵ to run'}
                </span>
                {running ? (
                  <button
                    type="button"
                    onClick={() => void handleAbort()}
                    title="Abort agent run"
                    className="flex h-8 w-8 items-center justify-center rounded-full bg-[var(--text-primary)] text-[var(--bg-canvas)]"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!modelReady || !session || !prompt.trim()}
                    onClick={() => void handleRun()}
                    title="Run agent"
                    className="flex h-8 w-8 items-center justify-center rounded-full bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-35"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {workspaceOpen ? (
        <WorkspacePane
          preset={activePreset}
          files={files}
          selectedPath={selectedPath}
          fileContent={fileContent}
          dirty={dirty}
          saving={savingFile}
          loadingFile={loadingFile}
          onSelectFile={(path) => {
            if (session) void loadFile(session.session_id, path);
          }}
          onChangeContent={(val) => {
            setFileContent(val);
            setDirty(true);
          }}
          onSaveFile={handleSaveFile}
          onCreateFile={handleCreateFile}
          onDeleteFile={handleDeleteFile}
          onResetWorkspace={() => initSession(presetId)}
          onClose={() => setWorkspaceOpen(false)}
        />
      ) : null}
    </div>
  );
}
