import { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileCode2,
  FileEdit,
  FilePlus2,
  Loader2,
  Terminal,
  Wrench,
  XCircle,
} from 'lucide-react';
import type { AgentToolExecution } from '../types';
import { formatDurationMs, parseArgsObject, stringifyArgs } from '../format';
import { DiffViewer } from './DiffViewer';

interface ToolCallCardProps {
  execution: AgentToolExecution;
}

const TOOL_META: Record<string, { icon: typeof Wrench; verb: string; fallback: string }> = {
  read: { icon: FileCode2, verb: 'Read', fallback: 'Read file' },
  edit: { icon: FileEdit, verb: 'Edit', fallback: 'Edit file' },
  write: { icon: FilePlus2, verb: 'Write', fallback: 'Write file' },
};

function describeTool(exec: AgentToolExecution): { icon: typeof Wrench; summary: string } {
  const args = parseArgsObject(exec.arguments);
  if (exec.name === 'bash') {
    const cmd = typeof args.command === 'string' ? args.command : '';
    const shortCmd = cmd.length > 64 ? `${cmd.slice(0, 64)}…` : cmd;
    return { icon: Terminal, summary: shortCmd ? `Run ${shortCmd}` : 'Run bash' };
  }
  const meta = TOOL_META[exec.name];
  if (meta) {
    const path = typeof args.path === 'string' ? args.path : '';
    return { icon: meta.icon, summary: path ? `${meta.verb} ${path}` : meta.fallback };
  }
  return { icon: Wrench, summary: `${exec.name}()` };
}

function ToolStatusIcon({ execution }: { execution: AgentToolExecution }) {
  if (execution.status === 'running') {
    return <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--warn)]" />;
  }
  if (execution.ok === false) {
    return <XCircle className="h-3.5 w-3.5 text-[var(--err)]" />;
  }
  return <CheckCircle2 className="h-3.5 w-3.5 text-[var(--ok)]" />;
}

function ToolCardDetails({ execution }: { execution: AgentToolExecution }) {
  const diffTitle =
    execution.changed_files && execution.changed_files.length > 0
      ? `Diff · ${execution.changed_files.join(', ')}`
      : 'Unified diff';

  return (
    <div className="border-t border-[var(--border-subtle)] px-3 py-2.5 space-y-2.5">
      <div>
        <div className="mb-1 text-[10.5px] font-medium text-[var(--text-muted)] uppercase">
          Arguments
        </div>
        <pre className="max-h-44 overflow-auto rounded-lg bg-[var(--bg-code)] p-2.5 font-mono text-xs text-[var(--text-secondary)]">
          {stringifyArgs(execution.arguments)}
        </pre>
      </div>

      {execution.output !== undefined ? (
        <div>
          <div className="mb-1 text-[10.5px] font-medium text-[var(--text-muted)] uppercase">
            Output
          </div>
          <pre className="max-h-56 overflow-auto rounded-lg bg-[var(--bg-code)] p-2.5 font-mono text-xs whitespace-pre-wrap break-words text-[var(--text-primary)]">
            {execution.output || '(empty output)'}
          </pre>
        </div>
      ) : null}

      {execution.diff?.trim() ? <DiffViewer diff={execution.diff} title={diffTitle} /> : null}
    </div>
  );
}

export function ToolCallCard({ execution }: ToolCallCardProps) {
  const [expanded, setExpanded] = useState(Boolean(execution.diff?.trim()) || execution.ok === false);
  const { icon: Icon, summary } = describeTool(execution);

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors hover:bg-[var(--bg-surface-hover)]"
      >
        <div className="flex min-w-0 items-center gap-2">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          )}
          <Icon className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
          <span className="truncate font-mono text-xs text-[var(--text-primary)]">{summary}</span>
        </div>

        <div className="flex shrink-0 items-center gap-2 text-[11px] font-mono">
          {typeof execution.duration_ms === 'number' ? (
            <span className="text-[var(--text-muted)]">{formatDurationMs(execution.duration_ms)}</span>
          ) : null}
          <ToolStatusIcon execution={execution} />
        </div>
      </button>

      {expanded ? <ToolCardDetails execution={execution} /> : null}
    </div>
  );
}
