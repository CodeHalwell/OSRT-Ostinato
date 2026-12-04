import { CopyButton } from './CopyButton';

interface DiffViewerProps {
  diff: string;
  title?: string;
}

function classifyDiffLine(line: string): string {
  if (line.startsWith('+++') || line.startsWith('---')) {
    return 'text-[var(--text-muted)] font-medium';
  }
  if (line.startsWith('@@')) {
    return 'text-[var(--accent)] bg-[var(--accent-soft)]';
  }
  if (line.startsWith('+')) {
    return 'bg-[var(--diff-add-bg)] text-[var(--diff-add-text)]';
  }
  if (line.startsWith('-')) {
    return 'bg-[var(--diff-del-bg)] text-[var(--diff-del-text)]';
  }
  return 'text-[var(--text-secondary)]';
}

export function DiffViewer({ diff, title = 'Unified diff' }: DiffViewerProps) {
  if (!diff.trim()) return null;
  const lines = diff.replace(/\r\n/g, '\n').split('\n');

  return (
    <div className="mt-2 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-code)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3 py-1 text-[11px] text-[var(--text-secondary)]">
        <span className="font-mono">{title}</span>
        <CopyButton text={diff} label="Copy diff" />
      </div>
      <div className="max-h-72 overflow-auto py-1 font-mono text-xs leading-5">
        {lines.map((line, i) => (
          <div key={i} className={`px-3 whitespace-pre ${classifyDiffLine(line)}`}>
            {line || ' '}
          </div>
        ))}
      </div>
    </div>
  );
}
