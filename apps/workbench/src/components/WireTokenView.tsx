import { Fragment } from 'react';
import { CopyButton } from './CopyButton';

const WIRE_TOKEN_REGEX = /(<\|\/?(?:think|answer|tool_call|tool_result|end_turn|untrusted|plan|confession|system|user|assistant)\|>)/g;

interface WireTokenViewProps {
  rawText: string;
}

export function WireTokenView({ rawText }: WireTokenViewProps) {
  const parts = rawText.split(WIRE_TOKEN_REGEX);

  return (
    <div className="mt-2 overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-code)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-secondary)]">
        <span className="font-mono">raw wire tokens</span>
        <CopyButton text={rawText} label="Copy raw" />
      </div>
      <pre className="max-h-72 overflow-auto p-3 text-xs leading-relaxed font-mono whitespace-pre-wrap break-words text-[var(--text-secondary)]">
        {parts.map((part, idx) =>
          part.startsWith('<|') && part.endsWith('|>') ? (
            <span
              key={idx}
              className="mx-0.5 inline-block rounded px-1 py-0.25 bg-[var(--accent-soft)] text-[var(--accent)] font-medium"
            >
              {part}
            </span>
          ) : (
            <Fragment key={idx}>{part}</Fragment>
          ),
        )}
      </pre>
    </div>
  );
}
