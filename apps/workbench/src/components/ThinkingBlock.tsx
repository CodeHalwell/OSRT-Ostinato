import { useState } from 'react';
import { ChevronDown, ChevronRight, Sparkles } from 'lucide-react';

interface ThinkingBlockProps {
  content: string;
  streaming?: boolean;
  defaultOpen?: boolean;
}

function estimateTokenCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return Math.max(1, Math.round(trimmed.length / 4));
}

export function ThinkingBlock({ content, streaming = false, defaultOpen = false }: ThinkingBlockProps) {
  const [userExpanded, setUserExpanded] = useState<boolean | null>(null);
  if (!content && !streaming) return null;

  const isOpen = userExpanded !== null ? userExpanded : streaming || defaultOpen;
  const approxTokens = estimateTokenCount(content);
  const label = streaming
    ? 'Thinking…'
    : `Thought (~${approxTokens} tok)`;

  return (
    <div className="mb-3">
      <button
        type="button"
        onClick={() => setUserExpanded(!isOpen)}
        className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
      >
        <Sparkles className={`h-3.5 w-3.5 text-[var(--warn)] ${streaming ? 'animate-pulse-subtle' : ''}`} />
        <span>{label}</span>
        {isOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>
      {isOpen ? (
        <div className="mt-1.5 rounded-xl border border-[var(--border-subtle)] border-l-2 border-l-[var(--warn)] bg-[var(--bg-think)] px-3.5 py-2.5 text-[13px] leading-relaxed text-[var(--text-secondary)] whitespace-pre-wrap">
          {content || 'Reasoning…'}
        </div>
      ) : null}
    </div>
  );
}
