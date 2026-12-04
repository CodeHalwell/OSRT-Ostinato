import { useEffect, useRef, type KeyboardEvent } from 'react';
import { ArrowUp, BookOpen, Layers, SlidersHorizontal, Square } from 'lucide-react';
import { formatApproxTokens } from './SkillsPicker';

interface ChatComposerProps {
  value: string;
  streaming: boolean;
  disabled: boolean;
  numLoops: number;
  maxLoops: number;
  systemOpen: boolean;
  skillsOpen?: boolean;
  activeSkillsCount?: number;
  activeSkillsTokens?: number;
  placeholder?: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onAbort: () => void;
  onCycleLoops: () => void;
  onToggleSystem: () => void;
  onToggleSkills?: () => void;
}

export function ChatComposer({
  value,
  streaming,
  disabled,
  numLoops,
  maxLoops,
  systemOpen,
  skillsOpen = false,
  activeSkillsCount = 0,
  activeSkillsTokens = 0,
  placeholder = 'Message OSRT-Ostinato v7…',
  onChange,
  onSend,
  onAbort,
  onCycleLoops,
  onToggleSystem,
  onToggleSkills,
}: ChatComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [value]);

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Escape' && streaming) {
      event.preventDefault();
      onAbort();
      return;
    }
    const isMetaSend = (event.metaKey || event.ctrlKey) && event.key === 'Enter';
    const isPlainSend = event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing;
    if (isMetaSend || isPlainSend) {
      event.preventDefault();
      if (!streaming && !disabled && value.trim()) onSend();
    }
  };

  return (
    <div
      className="rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-4 pt-3 pb-2.5 transition-colors focus-within:border-[var(--accent)]"
      style={{ boxShadow: 'var(--shadow-float)' }}
    >
      <textarea
        ref={textareaRef}
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className="w-full resize-none bg-transparent text-[15px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none"
      />
      <div className="mt-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onCycleLoops}
            title={`Click to cycle Ostinato loop depth (1–${maxLoops})`}
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="font-mono">{numLoops} loops</span>
          </button>
          <button
            type="button"
            onClick={onToggleSystem}
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
              systemOpen
                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
            }`}
          >
            <SlidersHorizontal className="h-3 w-3" />
            <span>System prompt</span>
          </button>
          {onToggleSkills ? (
            <button
              type="button"
              onClick={onToggleSkills}
              title="Attach local skills to the system prompt"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                skillsOpen || activeSkillsCount > 0
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
              }`}
            >
              <BookOpen className="h-3 w-3" />
              <span>
                {activeSkillsCount > 0
                  ? `Skills (${activeSkillsCount} · ${formatApproxTokens(activeSkillsTokens)})`
                  : 'Skills'}
              </span>
            </button>
          ) : null}
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden sm:inline text-[11px] text-[var(--text-muted)]">
            {streaming ? 'Esc to stop' : '⌘↵ to send'}
          </span>
          {streaming ? (
            <button
              type="button"
              onClick={onAbort}
              title="Stop generation (Esc)"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-[var(--text-primary)] text-[var(--bg-canvas)] transition-opacity hover:opacity-90"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              disabled={disabled || !value.trim()}
              onClick={onSend}
              title="Send message"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-[var(--accent)] text-[var(--accent-ink)] transition-colors hover:bg-[var(--accent-hover)] disabled:opacity-35"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
