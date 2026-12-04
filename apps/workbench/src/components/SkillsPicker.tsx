import { useMemo, useState } from 'react';
import { BookOpen, Search, X } from 'lucide-react';
import type { SkillSummary } from '../types';

interface SkillsPickerProps {
  skills: SkillSummary[];
  activeIds: string[];
  compact?: boolean;
  onChange: (nextIds: string[]) => void;
}

export function formatApproxTokens(tokens: number): string {
  if (tokens >= 1000) return `~${(tokens / 1000).toFixed(1)}K tok`;
  return `~${tokens} tok`;
}

function matchesQuery(skill: SkillSummary, query: string): boolean {
  if (!query) return true;
  const hay = `${skill.id} ${skill.name} ${skill.description} ${skill.source}`.toLowerCase();
  return hay.includes(query);
}

export function SkillsPicker({
  skills,
  activeIds,
  compact = false,
  onChange,
}: SkillsPickerProps) {
  const [query, setQuery] = useState('');
  const activeSet = useMemo(() => new Set(activeIds), [activeIds]);

  const totalTokens = useMemo(
    () => skills.reduce((sum, s) => (activeSet.has(s.id) ? sum + s.approx_tokens : sum), 0),
    [skills, activeSet],
  );

  const visibleSkills = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = skills.filter((s) => matchesQuery(s, q));
    return filtered.sort((a, b) => {
      const aSel = activeSet.has(a.id) ? 0 : 1;
      const bSel = activeSet.has(b.id) ? 0 : 1;
      if (aSel !== bSel) return aSel - bSel;
      return a.name.localeCompare(b.name);
    });
  }, [skills, query, activeSet]);

  const toggleSkill = (id: string) => {
    if (activeSet.has(id)) {
      onChange(activeIds.filter((item) => item !== id));
      return;
    }
    onChange([...activeIds, id]);
  };

  return (
    <div
      className={`${compact ? 'rounded-xl p-3' : 'rounded-xl p-3.5'} border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] space-y-2.5`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-primary)]">
          <BookOpen className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>Local Skills</span>
          <span className="font-mono text-[11px] font-normal text-[var(--text-muted)]">
            ({skills.length})
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          {activeIds.length > 0 ? (
            <>
              <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 font-mono text-[10.5px] font-medium text-[var(--accent)]">
                {activeIds.length} · {formatApproxTokens(totalTokens)}
              </span>
              <button
                type="button"
                onClick={() => onChange([])}
                className="inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--text-muted)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
              >
                <X className="h-3 w-3" />
                <span>Clear</span>
              </button>
            </>
          ) : (
            <span className="font-mono text-[10.5px] text-[var(--text-muted)]">None attached</span>
          )}
        </div>
      </div>

      <div className="relative">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter skills by name or description…"
          className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] py-1.5 pl-8 pr-2.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] outline-none focus:border-[var(--accent)]"
        />
      </div>

      <div className={`${compact ? 'max-h-48' : 'max-h-56'} space-y-1 overflow-y-auto pr-0.5`}>
        {skills.length === 0 ? (
          <div className="rounded-lg border border-dashed border-[var(--border-subtle)] p-2.5 text-[11.5px] text-[var(--text-muted)]">
            No local skills found under `~/.agents/skills/` or `~/.gemini/skills/`.
          </div>
        ) : visibleSkills.length === 0 ? (
          <div className="py-3 text-center text-[11.5px] text-[var(--text-muted)]">
            No skills match “{query.trim()}”.
          </div>
        ) : (
          visibleSkills.map((skill) => {
            const checked = activeSet.has(skill.id);
            return (
              <label
                key={skill.id}
                className={`flex cursor-pointer items-start gap-2 rounded-lg border px-2.5 py-1.5 transition-colors ${
                  checked
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:bg-[var(--bg-surface-hover)]'
                }`}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleSkill(skill.id)}
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="truncate text-xs font-medium text-[var(--text-primary)]">
                      {skill.name}
                    </span>
                    <div className="flex shrink-0 items-center gap-1 font-mono text-[10px] text-[var(--text-muted)]">
                      <span className="rounded bg-[var(--bg-surface-alt)] px-1 py-0.25">
                        {skill.source}
                      </span>
                      <span>{formatApproxTokens(skill.approx_tokens)}</span>
                    </div>
                  </div>
                  {skill.description ? (
                    <p className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-[var(--text-secondary)]">
                      {skill.description}
                    </p>
                  ) : null}
                </div>
              </label>
            );
          })
        )}
      </div>
    </div>
  );
}
