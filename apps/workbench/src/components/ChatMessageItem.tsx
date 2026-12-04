import { useState } from 'react';
import { Code2, RotateCcw, ShieldAlert, Wrench } from 'lucide-react';
import type { ChatMessage, SafetyDowngrade, ToolCallPayload } from '../types';
import { formatSafetyDowngrade, formatStatsParts, stringifyArgs } from '../format';
import { CopyButton } from './CopyButton';
import { MarkdownView } from './MarkdownView';
import { ThinkingBlock } from './ThinkingBlock';
import { WireTokenView } from './WireTokenView';

interface ChatMessageItemProps {
  message: ChatMessage;
  isLastAssistant: boolean;
  streaming: boolean;
  onRegenerate: () => void;
}

function SafetyDowngradePills({ items }: { items?: Array<SafetyDowngrade | string> }) {
  if (!items || items.length === 0) return null;
  return (
    <div className="mb-2 flex flex-wrap gap-1.5">
      {items.map((note, idx) => (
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
  );
}

function ToolCallsList({ calls }: { calls?: ToolCallPayload[] }) {
  if (!calls || calls.length === 0) return null;
  return (
    <div className="mt-3 space-y-2">
      {calls.map((tc, i) => (
        <div
          key={tc.id || i}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-3.5 py-2.5"
        >
          <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-primary)]">
            <Wrench className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="font-mono">{tc.name}</span>
          </div>
          <pre className="mt-1.5 overflow-x-auto font-mono text-xs text-[var(--text-secondary)]">
            {stringifyArgs(tc.arguments)}
          </pre>
        </div>
      ))}
    </div>
  );
}

function MessageActionBar({
  message,
  isLastAssistant,
  streaming,
  showRaw,
  onToggleRaw,
  onRegenerate,
}: {
  message: ChatMessage;
  isLastAssistant: boolean;
  streaming: boolean;
  showRaw: boolean;
  onToggleRaw: () => void;
  onRegenerate: () => void;
}) {
  if (message.streaming) return null;
  const statParts = formatStatsParts(message.stats);

  return (
    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-xs text-[var(--text-muted)]">
      {message.content ? <CopyButton text={message.content} /> : null}

      {isLastAssistant && !streaming ? (
        <button
          type="button"
          onClick={onRegenerate}
          title="Regenerate response"
          className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Regenerate</span>
        </button>
      ) : null}

      {message.raw_text ? (
        <button
          type="button"
          onClick={onToggleRaw}
          title="Inspect raw wire tokens"
          className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs transition-colors ${
            showRaw
              ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
              : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
          }`}
        >
          <Code2 className="h-3.5 w-3.5" />
          <span>Raw tokens</span>
        </button>
      ) : null}

      {statParts.length > 0 ? (
        <span className="ml-auto font-mono text-[11.5px] text-[var(--text-muted)]">
          {statParts.join(' · ')}
        </span>
      ) : null}
    </div>
  );
}

export function ChatMessageItem({
  message,
  isLastAssistant,
  streaming,
  onRegenerate,
}: ChatMessageItemProps) {
  const [showRaw, setShowRaw] = useState(false);

  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl bg-[var(--bg-user-bubble)] px-4 py-2.5 text-[15px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
          {message.content}
        </div>
      </div>
    );
  }

  const showPendingDot = Boolean(message.streaming && !message.content && !message.reasoning_content);

  return (
    <article className="w-full">
      <ThinkingBlock
        content={message.reasoning_content ?? ''}
        streaming={Boolean(message.streaming && !message.content)}
      />
      <SafetyDowngradePills items={message.safety_downgrades} />
      {message.content ? <MarkdownView content={message.content} /> : null}
      {showPendingDot ? (
        <div className="inline-flex items-center gap-1.5 py-1 text-sm text-[var(--text-muted)]">
          <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)] animate-pulse-subtle" />
          <span>Generating…</span>
        </div>
      ) : null}
      <ToolCallsList calls={message.tool_calls} />
      {message.error ? (
        <div className="mt-2 rounded-xl border border-[var(--err)]/30 bg-[var(--err-soft)] px-3.5 py-2 text-xs text-[var(--err)]">
          {message.error}
        </div>
      ) : null}
      <MessageActionBar
        message={message}
        isLastAssistant={isLastAssistant}
        streaming={streaming}
        showRaw={showRaw}
        onToggleRaw={() => setShowRaw((v) => !v)}
        onRegenerate={onRegenerate}
      />
      {showRaw && message.raw_text ? <WireTokenView rawText={message.raw_text} /> : null}
    </article>
  );
}
