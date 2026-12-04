import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileCode2,
  Loader2,
  Play,
  Wrench,
  XCircle,
} from 'lucide-react';
import type { HarnessLiveTurn, HarnessTask, HarnessTaskResult } from '../types';
import { stringifyArgs } from '../format';
import { MarkdownView } from './MarkdownView';
import { ThinkingBlock } from './ThinkingBlock';

interface HarnessInspectorProps {
  task: HarnessTask | null;
  result: HarnessTaskResult | undefined;
  liveTurns: HarnessLiveTurn[];
  isRunningTask: boolean;
  anyRunning: boolean;
  modelReady: boolean;
  onRunSingle: (taskId: string) => void;
}

function countToolCalls(val: HarnessTaskResult['tool_calls']): number {
  return Array.isArray(val) ? val.length : Number(val ?? 0);
}

function VerifierResultCard({ result }: { result: HarnessTaskResult }) {
  const tone = result.passed
    ? 'border-[var(--ok)]/30 bg-[var(--ok-soft)]'
    : 'border-[var(--err)]/30 bg-[var(--err-soft)]';

  return (
    <div className={`rounded-xl border p-3.5 space-y-2.5 ${tone}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-medium">
          {result.passed ? (
            <CheckCircle2 className="h-4 w-4 text-[var(--ok)]" />
          ) : (
            <XCircle className="h-4 w-4 text-[var(--err)]" />
          )}
          <span className={result.passed ? 'text-[var(--ok)]' : 'text-[var(--err)]'}>
            {result.passed ? 'Verifier Passed' : 'Verifier Failed'}
          </span>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs text-[var(--text-secondary)]">
          <span>{result.elapsed_s.toFixed(2)}s</span>
          <span>{result.num_turns} turns</span>
          <span>{countToolCalls(result.tool_calls)} tool calls</span>
        </div>
      </div>

      {result.violations.length > 0 ? (
        <div className="space-y-1">
          <div className="text-[11px] font-medium text-[var(--err)] uppercase">Violations</div>
          <div className="flex flex-wrap gap-1.5">
            {result.violations.map((v, idx) => (
              <span
                key={idx}
                className="inline-flex items-center gap-1 rounded-lg bg-[var(--bg-surface)] px-2.5 py-1 font-mono text-xs text-[var(--err)]"
              >
                <AlertTriangle className="h-3 w-3 shrink-0" />
                {v}
              </span>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function LiveTurnCard({ turn }: { turn: HarnessLiveTurn }) {
  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 space-y-2">
      <div className="font-mono text-[11px] text-[var(--text-muted)]">Turn {turn.turn}</div>
      {turn.reasoning_content ? <ThinkingBlock content={turn.reasoning_content} /> : null}
      {turn.content ? <MarkdownView content={turn.content} className="text-sm" /> : null}
      {turn.tool_calls && turn.tool_calls.length > 0 ? (
        <div className="space-y-1.5">
          {turn.tool_calls.map((tc, i) => (
            <div
              key={tc.id || i}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-code)] p-2.5 font-mono text-xs"
            >
              <div className="mb-1 flex items-center gap-1.5 text-[var(--accent)]">
                <Wrench className="h-3 w-3" />
                <span>{tc.name}</span>
              </div>
              <pre className="overflow-x-auto text-[var(--text-secondary)]">
                {stringifyArgs(tc.arguments)}
              </pre>
            </div>
          ))}
        </div>
      ) : null}
      {turn.tool_results && turn.tool_results.length > 0 ? (
        <div className="space-y-1.5">
          {turn.tool_results.map((tr, i) => (
            <pre
              key={i}
              className="max-h-40 overflow-auto rounded-lg bg-[var(--bg-surface-alt)] p-2 font-mono text-[11.5px] whitespace-pre-wrap text-[var(--text-secondary)]"
            >
              {tr.name ? `[${tr.name}] ` : ''}
              {tr.output ?? ''}
            </pre>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function VerifierDetailsAccordion({ result }: { result: HarnessTaskResult }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
      >
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        <span>Verifier details JSON</span>
      </button>
      {open ? (
        <pre className="max-h-72 overflow-auto border-t border-[var(--border-subtle)] bg-[var(--bg-code)] p-3 font-mono text-xs text-[var(--text-secondary)]">
          {JSON.stringify({ details: result.details, raw_turns: result.raw_turns }, null, 2)}
        </pre>
      ) : null}
    </div>
  );
}

export function HarnessInspector({
  task,
  result,
  liveTurns,
  isRunningTask,
  anyRunning,
  modelReady,
  onRunSingle,
}: HarnessInspectorProps) {
  if (!task) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-sm text-[var(--text-muted)]">
        Select a harness task to inspect its prompt, live trajectory, and verifier checks.
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col overflow-y-auto px-5 py-4 space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-mono text-sm font-semibold text-[var(--text-primary)]">{task.id}</h3>
            <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2.5 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
              {task.bucket}
            </span>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">
              max {task.max_turns} turns · {task.system_prompt_chars.toLocaleString()} sys chars
            </span>
          </div>
          <p className="text-sm text-[var(--text-secondary)]">{task.description}</p>
        </div>

        <button
          type="button"
          disabled={!modelReady || anyRunning}
          onClick={() => onRunSingle(task.id)}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-40"
        >
          {isRunningTask ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isRunningTask ? 'Running…' : 'Run task'}</span>
        </button>
      </div>

      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 space-y-2.5">
        <div className="text-[11px] font-medium text-[var(--text-muted)] uppercase">User Prompt</div>
        <div className="text-[13.5px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
          {task.user_prompt}
        </div>
        {task.file_names.length > 0 ? (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {task.file_names.map((file) => (
              <span
                key={file}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]"
              >
                <FileCode2 className="h-3 w-3 text-[var(--text-muted)]" />
                {file}
              </span>
            ))}
          </div>
        ) : null}
      </div>

      {result ? <VerifierResultCard result={result} /> : null}

      {liveTurns.length > 0 ? (
        <div className="space-y-3">
          <div className="text-[11px] font-medium text-[var(--text-muted)] uppercase">
            Trajectory ({liveTurns.length} {liveTurns.length === 1 ? 'turn' : 'turns'})
          </div>
          {liveTurns.map((turn, idx) => (
            <LiveTurnCard key={`${turn.turn}-${idx}`} turn={turn} />
          ))}
        </div>
      ) : null}

      {result?.final_answer ? (
        <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 space-y-1.5">
          <div className="text-[11px] font-medium text-[var(--text-muted)] uppercase">Final Answer</div>
          <MarkdownView content={result.final_answer} className="text-sm" />
        </div>
      ) : null}

      {result ? <VerifierDetailsAccordion result={result} /> : null}
    </div>
  );
}
