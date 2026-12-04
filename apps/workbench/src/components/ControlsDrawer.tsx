import { useState } from 'react';
import { Cpu, RotateCcw, ShieldAlert, Trash2, X } from 'lucide-react';
import type { EngineTelemetry, InferenceSettings, SkillSummary, StatusResponse } from '../types';
import { formatContextLabel, formatKvLabel, formatQuantLabel } from '../format';
import { DEFAULT_CHAT_SYSTEM_PROMPT } from '../presets';
import { SkillsPicker } from './SkillsPicker';

interface ControlsDrawerProps {
  open: boolean;
  status: StatusResponse | null;
  settings: InferenceSettings;
  skills: SkillSummary[];
  systemPrompt: string;
  onChangeSettings: (patch: Partial<InferenceSettings>) => void;
  onChangeSystemPrompt: (value: string) => void;
  onClearCache: (clearPrefix: boolean, clearMetal: boolean) => Promise<void>;
  onClose: () => void;
}

const LOOP_DEPTHS = [1, 2, 3, 4, 5, 6];
const MAX_TOKEN_PRESETS = [
  { label: '1K', value: 1024 },
  { label: '4K', value: 4096 },
  { label: '8K', value: 8192 },
  { label: '16K', value: 16384 },
];

function TelemetryCard({
  telemetry,
  onClear,
}: {
  telemetry: EngineTelemetry | undefined;
  onClear: (prefix: boolean, metal: boolean) => Promise<void>;
}) {
  const [clearing, setClearing] = useState<'kv' | 'metal' | null>(null);
  const activeMb = telemetry?.active_mb ?? 0;
  const peakMb = telemetry?.peak_mb ?? 0;
  const cacheMb = telemetry?.cache_mb ?? 0;
  const limitMb = telemetry?.cache_limit_mb || 2048;
  const cachePct = Math.min(100, Math.round((cacheMb / limitMb) * 100));
  const stats = telemetry?.last_stats ?? null;

  const runClear = async (kind: 'kv' | 'metal') => {
    setClearing(kind);
    try {
      await onClear(kind === 'kv', kind === 'metal');
    } finally {
      setClearing(null);
    }
  };

  return (
    <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-3.5 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-primary)]">
          <Cpu className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>Metal & KDV Telemetry</span>
        </div>
        <span className="rounded-full bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
          Prefix {telemetry?.prefix_cached_tokens ?? 0} tok
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2 text-center">
        <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">Active</div>
          <div className="font-mono text-xs font-medium text-[var(--text-primary)]">
            {Math.round(activeMb)} MB
          </div>
        </div>
        <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">Peak</div>
          <div className="font-mono text-xs font-medium text-[var(--text-primary)]">
            {Math.round(peakMb)} MB
          </div>
        </div>
        <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">Cache</div>
          <div className="font-mono text-xs font-medium text-[var(--text-primary)]">
            {Math.round(cacheMb)} MB
          </div>
        </div>
      </div>

      <div>
        <div className="mb-1 flex justify-between text-[11px] text-[var(--text-muted)]">
          <span>Metal cache usage</span>
          <span className="font-mono">{Math.round(cacheMb)} / {Math.round(limitMb)} MB</span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-[var(--bg-surface)]">
          <div
            className="h-full rounded-full bg-[var(--accent)] transition-all"
            style={{ width: `${cachePct}%` }}
          />
        </div>
      </div>

      <div className="flex gap-2">
        <button
          type="button"
          disabled={clearing !== null}
          onClick={() => runClear('kv')}
          className="flex flex-1 items-center justify-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] disabled:opacity-50"
        >
          <Trash2 className="h-3 w-3" />
          <span>{clearing === 'kv' ? 'Clearing…' : 'Clear KV'}</span>
        </button>
        <button
          type="button"
          disabled={clearing !== null}
          onClick={() => runClear('metal')}
          className="flex flex-1 items-center justify-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] disabled:opacity-50"
        >
          <Trash2 className="h-3 w-3" />
          <span>{clearing === 'metal' ? 'Clearing…' : 'Clear Metal'}</span>
        </button>
      </div>

      {stats ? (
        <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-[var(--border-subtle)] pt-2.5 text-xs">
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)]">Decode</span>
            <span className="font-mono text-[var(--text-primary)]">{stats.decode_tok_s.toFixed(1)} tok/s</span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)]">Prefill</span>
            <span className="font-mono text-[var(--text-primary)]">{stats.prefill_tok_s.toFixed(0)} tok/s</span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)]">TTFT</span>
            <span className="font-mono text-[var(--text-primary)]">{Math.round(stats.ttft_ms)} ms</span>
          </div>
          <div className="flex justify-between">
            <span className="text-[var(--text-muted)]">Prefix hit</span>
            <span className={`font-mono ${stats.prefix_hit ? 'text-[var(--ok)]' : 'text-[var(--text-muted)]'}`}>
              {stats.prefix_hit ? 'Yes' : 'No'}
            </span>
          </div>
        </div>
      ) : null}
    </section>
  );
}

export function ControlsDrawer({
  open,
  status,
  settings,
  skills,
  systemPrompt,
  onChangeSettings,
  onChangeSystemPrompt,
  onClearCache,
  onClose,
}: ControlsDrawerProps) {
  if (!open) return null;
  const model = status?.model ?? null;
  const maxLoops = model?.max_loops ?? 6;

  return (
    <aside className="flex h-full w-[330px] shrink-0 flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
        <div>
          <h2 className="text-sm font-medium text-[var(--text-primary)]">Inference Controls</h2>
          {model ? (
            <p className="text-[11px] font-mono text-[var(--text-muted)]">
              {model.backend.toUpperCase()} · {formatQuantLabel(model.quant_bits)} · KV {formatKvLabel(model.kv_quant)} · {formatContextLabel(model.max_len)}
            </p>
          ) : null}
        </div>
        <button
          type="button"
          onClick={onClose}
          title="Close controls"
          className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        <section className="space-y-3">
          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--text-secondary)]">Recursive Loops</span>
              <span className="font-mono text-[var(--text-muted)]">Ostinato depth {settings.num_loops}/{maxLoops}</span>
            </div>
            <div className="grid grid-cols-6 gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-1">
              {LOOP_DEPTHS.map((depth) => (
                <button
                  key={depth}
                  type="button"
                  disabled={depth > maxLoops}
                  onClick={() => onChangeSettings({ num_loops: depth })}
                  className={`rounded-lg py-1 font-mono text-xs font-medium transition-colors disabled:opacity-30 ${
                    settings.num_loops === depth
                      ? 'bg-[var(--accent)] text-[var(--accent-ink)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {depth}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-[var(--text-secondary)]">Temperature</span>
              <span className="font-mono text-[var(--text-primary)]">{settings.temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={settings.temperature}
              onChange={(e) => onChangeSettings({ temperature: parseFloat(e.target.value) })}
              className="w-full accent-[var(--accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-[var(--text-secondary)]">Top-P</span>
              <span className="font-mono text-[var(--text-primary)]">{settings.top_p.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={1}
              step={0.05}
              value={settings.top_p}
              onChange={(e) => onChangeSettings({ top_p: parseFloat(e.target.value) })}
              className="w-full accent-[var(--accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-[var(--text-secondary)]">Max Tokens</span>
              <span className="font-mono text-[var(--text-primary)]">{settings.max_tokens}</span>
            </div>
            <input
              type="range"
              min={256}
              max={16384}
              step={256}
              value={Math.min(16384, Math.max(256, settings.max_tokens))}
              onChange={(e) => onChangeSettings({ max_tokens: parseInt(e.target.value, 10) })}
              className="w-full accent-[var(--accent)]"
            />
            <div className="mt-1.5 grid grid-cols-4 gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-0.5">
              {MAX_TOKEN_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => onChangeSettings({ max_tokens: preset.value })}
                  className={`rounded-md py-0.5 font-mono text-[11px] font-medium transition-colors ${
                    settings.max_tokens === preset.value
                      ? 'bg-[var(--accent)] text-[var(--accent-ink)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="border-t border-[var(--border-subtle)] pt-4">
          <SkillsPicker
            skills={skills}
            activeIds={settings.active_skill_ids}
            onChange={(active_skill_ids) => onChangeSettings({ active_skill_ids })}
          />
        </section>

        <section className="space-y-1.5 border-t border-[var(--border-subtle)] pt-4">
          <div className="flex items-center justify-between gap-2">
            <label className="block text-xs font-medium text-[var(--text-secondary)]">
              Chat System Prompt
            </label>
            {systemPrompt !== DEFAULT_CHAT_SYSTEM_PROMPT ? (
              <button
                type="button"
                onClick={() => onChangeSystemPrompt(DEFAULT_CHAT_SYSTEM_PROMPT)}
                className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Reset default</span>
              </button>
            ) : null}
          </div>
          <textarea
            rows={6}
            value={systemPrompt}
            onChange={(e) => onChangeSystemPrompt(e.target.value)}
            placeholder="Optional system instruction for Chat…"
            className="w-full resize-y rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs leading-relaxed text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
          />
        </section>

        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-3.5 space-y-3">
          <div>
            <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-primary)]">
              <ShieldAlert className="h-3.5 w-3.5 text-[var(--warn)]" />
              <span>Interactive Safety Valves</span>
            </div>
            <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
              OFF by default — raw weights
            </p>
          </div>

          <label className="flex cursor-pointer items-center justify-between gap-2 text-xs">
            <span className="text-[var(--text-secondary)]">Strict tool names</span>
            <input
              type="checkbox"
              checked={settings.strict_tool_names}
              onChange={(e) => onChangeSettings({ strict_tool_names: e.target.checked })}
              className="h-4 w-4 accent-[var(--accent)]"
            />
          </label>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-[var(--text-secondary)]">Max repeat tool calls</span>
              <span className="font-mono text-[var(--text-primary)]">
                {settings.max_repeat_tool_calls === 0 ? 'Off (0)' : settings.max_repeat_tool_calls}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={5}
              step={1}
              value={settings.max_repeat_tool_calls}
              onChange={(e) => onChangeSettings({ max_repeat_tool_calls: parseInt(e.target.value, 10) })}
              className="w-full accent-[var(--accent)]"
            />
          </div>
        </section>

        <TelemetryCard telemetry={status?.telemetry} onClear={onClearCache} />
      </div>
    </aside>
  );
}
