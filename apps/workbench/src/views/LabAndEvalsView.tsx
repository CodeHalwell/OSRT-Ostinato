import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { Loader2, Pin, Play, RotateCcw, Square, Trash2 } from 'lucide-react';
import type {
  CheckpointInfo,
  EngineTelemetry,
  InferenceSettings,
  LoopDepthRun,
  PinnedLabSnapshot,
  StatusResponse,
} from '../types';
import { abortActiveStream, streamSse } from '../api';
import { applyLabDepthEvent } from '../streamReducers';
import { DEFAULT_CHAT_SYSTEM_PROMPT, LAB_PROMPT_PRESETS } from '../presets';
import { formatDurationMs, formatModelBadge, formatQuantLabel } from '../format';
import { MarkdownView } from '../components/MarkdownView';
import { ThinkingBlock } from '../components/ThinkingBlock';
import { BenchmarksSection } from '../components/BenchmarksSection';

interface LabAndEvalsViewProps {
  status: StatusResponse | null;
  checkpoints: CheckpointInfo[];
  settings: InferenceSettings;
  onUpdateTelemetry: (telemetry: EngineTelemetry) => void;
}

const ALL_DEPTHS = [1, 2, 3, 4, 5, 6];

function DepthResultCard({ run }: { run: LoopDepthRun }) {
  const stats = run.stats;
  const totalMs = stats ? stats.prefill_ms + stats.decode_ms : 0;

  return (
    <div className="flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <div className="mb-3 flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
        <div className="flex items-center gap-2">
          <span className="rounded-lg bg-[var(--accent-soft)] px-2 py-0.5 font-mono text-xs font-medium text-[var(--accent)]">
            {run.num_loops} {run.num_loops === 1 ? 'loop' : 'loops'}
          </span>
          {run.status === 'running' ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--warn)]" />
          ) : null}
        </div>
        {stats ? (
          <span className="font-mono text-[11px] text-[var(--text-muted)]">
            {stats.completion_tokens} tok · {stats.decode_tok_s.toFixed(1)} tok/s ·{' '}
            {formatDurationMs(totalMs)}
          </span>
        ) : (
          <span className="font-mono text-[11px] text-[var(--text-muted)]">{run.status}</span>
        )}
      </div>

      <div className="min-h-[120px] flex-1 space-y-2">
        <ThinkingBlock
          content={run.reasoning_content}
          streaming={run.status === 'running' && !run.content}
        />
        {run.content ? <MarkdownView content={run.content} className="text-sm" /> : null}
        {run.error ? (
          <div className="rounded-lg bg-[var(--err-soft)] px-2.5 py-1.5 text-xs text-[var(--err)]">
            {run.error}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function formatSystemToggleLabel(showSystem: boolean, systemPrompt: string): string {
  if (showSystem) return 'Hide system';
  return systemPrompt.trim() ? 'System prompt' : '+ System prompt';
}

function LabSystemPromptPanel({
  value,
  onChange,
}: {
  value: string;
  onChange: (next: string) => void;
}) {
  const isCustom = value !== DEFAULT_CHAT_SYSTEM_PROMPT;
  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-3">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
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
        rows={5}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Optional system prompt…"
        className="w-full resize-y bg-transparent text-xs leading-relaxed text-[var(--text-primary)] outline-none"
      />
    </div>
  );
}

export function LabAndEvalsView({
  status,
  checkpoints,
  settings,
  onUpdateTelemetry,
}: LabAndEvalsViewProps) {
  const [prompt, setPrompt] = useState(LAB_PROMPT_PRESETS[0].prompt);
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_CHAT_SYSTEM_PROMPT);
  const [showSystem, setShowSystem] = useState(false);
  const [selectedDepths, setSelectedDepths] = useState<number[]>([1, 2, 4, 6]);
  const [runs, setRuns] = useState<LoopDepthRun[]>([]);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [pinned, setPinned] = useState<PinnedLabSnapshot[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const maxLoops = status?.model?.max_loops ?? 6;
  const modelReady = status?.state === 'ready';
  const labelMap = new Map(checkpoints.map((c) => [c.id, c.label || c.name]));

  const toggleDepth = (depth: number) => {
    setSelectedDepths((prev) => {
      if (prev.includes(depth)) {
        return prev.length > 1 ? prev.filter((d) => d !== depth) : prev;
      }
      return [...prev, depth].sort((a, b) => a - b);
    });
  };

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

  const handleCompare = async () => {
    const trimmed = prompt.trim();
    if (!trimmed || running || !modelReady) return;

    const depths = selectedDepths.filter((d) => d <= maxLoops);
    if (depths.length === 0) return;

    setRunError(null);
    setRunning(true);
    setRuns(
      depths.map((d) => ({
        num_loops: d,
        status: 'pending',
        reasoning_content: '',
        content: '',
        raw_text: '',
        stats: null,
      })),
    );

    const controller = new AbortController();
    abortRef.current = controller;

    const patchDepth = (depth: number, fn: (r: LoopDepthRun) => LoopDepthRun) => {
      setRuns((prev) => prev.map((item) => (item.num_loops === depth ? fn(item) : item)));
    };

    try {
      await streamSse(
        '/api/lab/compare-loops',
        {
          prompt: trimmed,
          system_prompt: systemPrompt.trim(),
          depths,
          temperature: settings.temperature,
          top_p: settings.top_p,
          max_tokens: Math.min(settings.max_tokens, 1024),
        },
        ({ event, data }) => {
          const payload = (data ?? {}) as Record<string, unknown>;
          const depth = Number(payload.num_loops ?? 0);
          if (depth) patchDepth(depth, (r) => applyLabDepthEvent(r, event, payload));
          if (event === 'done' && payload.telemetry) {
            onUpdateTelemetry(payload.telemetry as EngineTelemetry);
          } else if (event === 'error') {
            setRunError(String(payload.message ?? 'Loop comparison error'));
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setRunError(err instanceof Error ? err.message : 'Loop comparison failed');
      }
    } finally {
      abortRef.current = null;
      setRunning(false);
    }
  };

  const handlePinSnapshot = () => {
    if (runs.length === 0) return;
    const model = status?.model;
    const snapshot: PinnedLabSnapshot = {
      id: `pin-${Date.now()}`,
      checkpoint_label: formatModelBadge(model ?? null, labelMap),
      ckpt_id: model?.ckpt_id ?? 'unknown',
      quant_bits: model?.quant_bits ?? 0,
      prompt: prompt.trim(),
      pinned_at: new Date().toLocaleTimeString(),
      results: runs.map((r) => ({ ...r })),
    };
    setPinned((prev) => [snapshot, ...prev].slice(0, 4));
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape' && running) {
      e.preventDefault();
      void handleAbort();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !running && modelReady && prompt.trim()) {
      e.preventDefault();
      void handleCompare();
    }
  };

  const gridCols =
    runs.length === 1
      ? 'grid-cols-1'
      : runs.length === 2
        ? 'grid-cols-1 md:grid-cols-2'
        : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-4';

  return (
    <div className="h-full overflow-y-auto px-5 py-6">
      <div className="mx-auto max-w-6xl space-y-10 pb-8">
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h1 className="text-base font-medium text-[var(--text-primary)]">
                Recursive Loop Depth Comparator
              </h1>
              <p className="text-xs text-[var(--text-secondary)]">
                Compare Ostinato reasoning depth side-by-side and pin snapshots across checkpoints.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {LAB_PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => setPrompt(preset.prompt)}
                  className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-4 space-y-3">
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Enter a prompt to test across Ostinato loop depths…"
              className="w-full resize-y bg-transparent text-sm leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
            />

            {showSystem ? (
              <LabSystemPromptPanel value={systemPrompt} onChange={setSystemPrompt} />
            ) : null}

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs text-[var(--text-secondary)]">Depths:</span>
                {ALL_DEPTHS.map((d) => {
                  const active = selectedDepths.includes(d);
                  return (
                    <button
                      key={d}
                      type="button"
                      disabled={d > maxLoops || running}
                      onClick={() => toggleDepth(d)}
                      className={`h-7 w-7 rounded-lg border font-mono text-xs font-medium transition-colors disabled:opacity-30 ${
                        active
                          ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      {d}
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => setShowSystem((v) => !v)}
                  className={`ml-1 rounded-lg px-2 py-1 text-xs transition-colors ${
                    showSystem
                      ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {formatSystemToggleLabel(showSystem, systemPrompt)}
                </button>
              </div>

              <div className="flex items-center gap-2">
                {runs.length > 0 && !running ? (
                  <button
                    type="button"
                    onClick={handlePinSnapshot}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-alt)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]"
                  >
                    <Pin className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span>Pin current run</span>
                  </button>
                ) : null}

                {running ? (
                  <button
                    type="button"
                    onClick={() => void handleAbort()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--text-primary)] px-3.5 py-1.5 text-xs font-medium text-[var(--bg-canvas)]"
                  >
                    <Square className="h-3 w-3 fill-current" />
                    <span>Abort</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!modelReady || !prompt.trim()}
                    onClick={() => void handleCompare()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3.5 py-1.5 text-xs font-medium text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-40"
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Compare depths</span>
                  </button>
                )}
              </div>
            </div>
          </div>

          {runError ? (
            <div className="rounded-xl bg-[var(--err-soft)] px-4 py-2.5 text-xs text-[var(--err)]">
              {runError}
            </div>
          ) : null}

          {runs.length > 0 ? (
            <div className={`grid gap-3.5 ${gridCols}`}>
              {runs.map((run) => (
                <DepthResultCard key={run.num_loops} run={run} />
              ))}
            </div>
          ) : null}

          {pinned.length > 0 ? (
            <div className="space-y-4 pt-2">
              <div className="text-xs font-medium text-[var(--text-muted)] uppercase">
                Pinned A/B Checkpoint Snapshots ({pinned.length})
              </div>
              {pinned.map((snap) => (
                <div
                  key={snap.id}
                  className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-soft)] px-2.5 py-0.5 font-medium text-[var(--accent)]">
                        <Pin className="h-3 w-3" />
                        {snap.checkpoint_label}
                      </span>
                      <span className="font-mono text-[var(--text-muted)]">
                        {formatQuantLabel(snap.quant_bits)} · pinned {snap.pinned_at}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setPinned((prev) => prev.filter((p) => p.id !== snap.id))}
                      className="rounded-lg p-1 text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--err)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <p className="truncate text-xs text-[var(--text-secondary)]">{snap.prompt}</p>
                  <div
                    className={`grid gap-3 ${
                      snap.results.length <= 2
                        ? 'grid-cols-1 md:grid-cols-2'
                        : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-4'
                    }`}
                  >
                    {snap.results.map((r) => (
                      <DepthResultCard key={r.num_loops} run={r} />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : null}
        </section>

        <hr className="border-[var(--border-subtle)]" />

        <BenchmarksSection />
      </div>
    </div>
  );
}
