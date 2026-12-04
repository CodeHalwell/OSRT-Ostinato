import { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Loader2, Play, Search, Square, XCircle } from 'lucide-react';
import type {
  EngineTelemetry,
  HarnessLiveTurn,
  HarnessTask,
  HarnessTaskResult,
  InferenceSettings,
  StatusResponse,
} from '../types';
import { abortActiveStream, streamSse, workbenchApi } from '../api';
import { parseHarnessTurnEvent } from '../streamReducers';
import { HarnessInspector } from '../components/HarnessInspector';

interface HarnessViewProps {
  status: StatusResponse | null;
  settings: InferenceSettings;
  onUpdateTelemetry: (telemetry: EngineTelemetry) => void;
}

const BUCKETS = [
  'all',
  'restraint',
  'single_read_synth',
  'multi_step_code',
  'error_recovery',
  'noisy_context',
] as const;

const BUCKET_LABELS: Record<string, string> = {
  all: 'All (40)',
  restraint: 'restraint',
  single_read_synth: 'single_read_synth',
  multi_step_code: 'multi_step_code',
  error_recovery: 'error_recovery',
  noisy_context: 'noisy_context',
};

export function HarnessView({ status, settings, onUpdateTelemetry }: HarnessViewProps) {
  const [tasks, setTasks] = useState<HarnessTask[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [bucket, setBucket] = useState<string>('all');
  const [query, setQuery] = useState('');
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [activeTaskId, setActiveTaskId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [runningTaskId, setRunningTaskId] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, HarnessTaskResult>>({});
  const [liveTurns, setLiveTurns] = useState<Record<string, HarnessLiveTurn[]>>({});
  const [runError, setRunError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let mounted = true;
    workbenchApi
      .getHarnessTasks()
      .then((res) => {
        if (!mounted) return;
        setTasks(res.tasks);
        if (res.tasks.length > 0) setActiveTaskId(res.tasks[0].id);
      })
      .catch((err) => {
        if (mounted) setLoadError(err instanceof Error ? err.message : 'Failed to load harness tasks');
      });
    return () => {
      mounted = false;
    };
  }, []);

  const filteredTasks = useMemo(() => {
    const q = query.trim().toLowerCase();
    return tasks.filter((t) => {
      if (bucket !== 'all' && t.bucket !== bucket) return false;
      if (!q) return true;
      return (
        t.id.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q) ||
        t.bucket.toLowerCase().includes(q)
      );
    });
  }, [tasks, bucket, query]);

  const resultValues = Object.values(results);
  const passedCount = resultValues.filter((r) => r.passed).length;
  const totalViolations = resultValues.reduce((sum, r) => sum + r.violations.length, 0);
  const modelReady = status?.state === 'ready';

  const handleAbort = async () => {
    await abortActiveStream(abortRef.current);
    abortRef.current = null;
    setRunning(false);
    setRunningTaskId(null);
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && running) void handleAbort();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [running]);

  const handleHarnessEvent = (event: string, data: unknown) => {
    const payload = (data ?? {}) as Record<string, unknown>;
    const tid = typeof payload.task_id === 'string' ? payload.task_id : '';
    if (event === 'task_start' && tid) {
      setRunningTaskId(tid);
      setActiveTaskId(tid);
      setLiveTurns((prev) => ({ ...prev, [tid]: [] }));
    } else if (event === 'task_turn' && tid) {
      const turn = parseHarnessTurnEvent(payload);
      setLiveTurns((prev) => ({ ...prev, [tid]: [...(prev[tid] ?? []), turn] }));
    } else if (event === 'task_done' && tid) {
      setResults((prev) => ({ ...prev, [tid]: payload as unknown as HarnessTaskResult }));
      setRunningTaskId((curr) => (curr === tid ? null : curr));
    } else if (event === 'suite_done' && payload.telemetry) {
      onUpdateTelemetry(payload.telemetry as EngineTelemetry);
    } else if (event === 'error') {
      setRunError(String(payload.message ?? 'Harness run failed'));
    }
  };

  const runTasks = async (taskIds: string[]) => {
    if (taskIds.length === 0 || running || !modelReady) return;
    setRunError(null);
    setRunning(true);
    setActiveTaskId(taskIds[0]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamSse(
        '/api/harness/run',
        {
          task_ids: taskIds,
          temperature: 0.0,
          max_tokens: Math.min(settings.max_tokens, 1024),
          num_loops: settings.num_loops,
          strict_tool_names: settings.strict_tool_names,
          max_repeat_tool_calls: settings.max_repeat_tool_calls,
        },
        ({ event, data }) => handleHarnessEvent(event, data),
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setRunError(err instanceof Error ? err.message : 'Harness request failed');
      }
    } finally {
      abortRef.current = null;
      setRunning(false);
      setRunningTaskId(null);
    }
  };

  const toggleSelection = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const activeTask = tasks.find((t) => t.id === activeTaskId) ?? null;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-b border-[var(--border-subtle)] px-4 py-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {BUCKETS.map((b) => {
              const active = bucket === b;
              const label =
                b === 'all' ? `All (${tasks.length || 40})` : BUCKET_LABELS[b] ?? b;
              return (
                <button
                  key={b}
                  type="button"
                  onClick={() => setBucket(b)}
                  className={`rounded-full border px-3 py-1 font-mono text-xs transition-colors ${
                    active
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <div className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-3 py-1 font-mono text-xs text-[var(--text-secondary)]">
              <span className="text-[var(--text-primary)] font-medium">
                {passedCount}/{resultValues.length}
              </span>{' '}
              passed ·{' '}
              <span className={totalViolations > 0 ? 'text-[var(--err)]' : ''}>
                {totalViolations} violations
              </span>
            </div>

            {running ? (
              <button
                type="button"
                onClick={() => void handleAbort()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--text-primary)] px-3 py-1.5 text-xs font-medium text-[var(--bg-canvas)]"
              >
                <Square className="h-3 w-3 fill-current" />
                <span>Abort</span>
              </button>
            ) : (
              <>
                {selectedIds.size > 0 ? (
                  <button
                    type="button"
                    disabled={!modelReady}
                    onClick={() => void runTasks(Array.from(selectedIds))}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)] disabled:opacity-40"
                  >
                    <Play className="h-3 w-3" />
                    <span>Run selected ({selectedIds.size})</span>
                  </button>
                ) : null}
                <button
                  type="button"
                  disabled={!modelReady || filteredTasks.length === 0}
                  onClick={() => void runTasks(filteredTasks.map((t) => t.id))}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  <Play className="h-3 w-3" />
                  <span>
                    {bucket === 'all'
                      ? `Run visible (${filteredTasks.length})`
                      : `Run bucket (${filteredTasks.length})`}
                  </span>
                </button>
              </>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative max-w-sm flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter tasks by id or description…"
              className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] py-1.5 pr-3 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none focus:border-[var(--accent)]"
            />
          </div>
          {runError || loadError ? (
            <span className="text-xs text-[var(--err)]">{runError || loadError}</span>
          ) : null}
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-12">
        <div className="overflow-y-auto border-b border-[var(--border-subtle)] lg:col-span-5 lg:border-r lg:border-b-0">
          <div className="divide-y divide-[var(--border-subtle)]">
            {filteredTasks.map((task) => {
              const res = results[task.id];
              const isCurrent = task.id === activeTaskId;
              const isTaskRunning = task.id === runningTaskId;

              return (
                <div
                  key={task.id}
                  onClick={() => setActiveTaskId(task.id)}
                  className={`flex cursor-pointer items-center gap-2.5 px-3.5 py-2.5 transition-colors ${
                    isCurrent ? 'bg-[var(--bg-surface-hover)]' : 'hover:bg-[var(--bg-surface-alt)]'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedIds.has(task.id)}
                    onClick={(e) => e.stopPropagation()}
                    onChange={() => toggleSelection(task.id)}
                    className="h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                  />

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-mono text-xs font-medium text-[var(--text-primary)]">
                        {task.id}
                      </span>
                      <span className="shrink-0 rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                        {task.bucket}
                      </span>
                    </div>
                    <p className="truncate text-xs text-[var(--text-secondary)]">{task.description}</p>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    {isTaskRunning ? (
                      <Loader2 className="h-4 w-4 animate-spin text-[var(--warn)]" />
                    ) : res ? (
                      <span
                        className={`inline-flex items-center gap-1 font-mono text-xs ${
                          res.passed ? 'text-[var(--ok)]' : 'text-[var(--err)]'
                        }`}
                      >
                        {res.passed ? (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5" />
                        )}
                        <span>{res.elapsed_s.toFixed(1)}s</span>
                      </span>
                    ) : null}

                    <button
                      type="button"
                      disabled={!modelReady || running}
                      onClick={(e) => {
                        e.stopPropagation();
                        void runTasks([task.id]);
                      }}
                      title="Run this task"
                      className="rounded-lg p-1.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--accent)] disabled:opacity-30"
                    >
                      <Play className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="min-h-0 overflow-hidden lg:col-span-7">
          <HarnessInspector
            task={activeTask}
            result={activeTask ? results[activeTask.id] : undefined}
            liveTurns={activeTask ? liveTurns[activeTask.id] ?? [] : []}
            isRunningTask={Boolean(activeTask && runningTaskId === activeTask.id)}
            anyRunning={running}
            modelReady={modelReady}
            onRunSingle={(id) => void runTasks([id])}
          />
        </div>
      </div>
    </div>
  );
}
