import { useEffect, useState } from 'react';
import { Check, Loader2, RefreshCw, Sparkles } from 'lucide-react';
import type { CheckpointInfo, InferenceSettings, LoadModelRequest, StatusResponse } from '../types';

interface ModelPickerPopoverProps {
  checkpoints: CheckpointInfo[];
  status: StatusResponse | null;
  settings: InferenceSettings;
  onRefreshCheckpoints: () => void;
  onLoadModel: (payload: LoadModelRequest) => Promise<void>;
  onClose: () => void;
}

const QUANT_OPTIONS = [
  { label: 'Q4', value: 4 },
  { label: 'Q8', value: 8 },
  { label: 'BF16', value: 0 },
];

const KV_OPTIONS = [
  { label: 'BF16', value: '' },
  { label: 'INT8', value: 'int8' },
];

const CONTEXT_OPTIONS = [
  { label: '8K', value: 8192 },
  { label: '16K', value: 16384 },
  { label: '32K', value: 32768 },
  { label: '64K', value: 65536 },
  { label: '128K', value: 131072 },
  { label: '256K', value: 262144 },
];

function normaliseKv(kv: string | undefined): string {
  return (kv ?? '').toLowerCase() === 'int8' ? 'int8' : '';
}

export function ModelPickerPopover({
  checkpoints,
  status,
  settings,
  onRefreshCheckpoints,
  onLoadModel,
  onClose,
}: ModelPickerPopoverProps) {
  const loaded = status?.model ?? null;
  const defaultCkpt = loaded?.ckpt_id ?? checkpoints.find((c) => c.recommended)?.id ?? checkpoints[0]?.id ?? '';

  const [ckptId, setCkptId] = useState(defaultCkpt);
  const [quantBits, setQuantBits] = useState(loaded?.quant_bits ?? 0);
  const [kvQuant, setKvQuant] = useState(normaliseKv(loaded?.kv_quant));
  const [maxLen, setMaxLen] = useState(loaded?.max_len ?? 262144);
  const [submitting, setSubmitting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    if (!ckptId && checkpoints.length > 0) {
      setCkptId(checkpoints.find((c) => c.recommended)?.id ?? checkpoints[0].id);
    }
  }, [checkpoints, ckptId]);

  const isLoading = status?.state === 'loading' || submitting;
  const hasDiff =
    !loaded ||
    loaded.ckpt_id !== ckptId ||
    loaded.quant_bits !== quantBits ||
    normaliseKv(loaded.kv_quant) !== kvQuant ||
    loaded.max_len !== maxLen;

  const handleLoad = async () => {
    if (!ckptId) return;
    setSubmitting(true);
    setLoadError(null);
    try {
      await onLoadModel({
        ckpt_id: ckptId,
        quant_bits: quantBits,
        kv_quant: kvQuant,
        max_len: maxLen,
        num_loops: settings.num_loops,
        strict_tool_names: settings.strict_tool_names,
        max_repeat_tool_calls: settings.max_repeat_tool_calls,
      });
      onClose();
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to start model load');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="absolute left-0 top-full z-50 mt-2 w-[390px] max-w-[calc(100vw-2rem)] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3.5"
      style={{ boxShadow: 'var(--shadow-float)' }}
    >
      <div className="mb-2.5 flex items-center justify-between">
        <span className="text-xs font-medium text-[var(--text-secondary)]">Checkpoints</span>
        <button
          type="button"
          onClick={onRefreshCheckpoints}
          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
        >
          <RefreshCw className="h-3 w-3" />
          Refresh
        </button>
      </div>

      <div className="max-h-56 space-y-1 overflow-y-auto pr-0.5">
        {checkpoints.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[var(--border-subtle)] p-3 text-xs text-[var(--text-muted)]">
            No `.pt` checkpoints discovered under `checkpoints/`.
          </div>
        ) : (
          checkpoints.map((ckpt) => {
            const selected = ckpt.id === ckptId;
            const active = loaded?.ckpt_id === ckpt.id;
            return (
              <button
                key={ckpt.id}
                type="button"
                onClick={() => setCkptId(ckpt.id)}
                className={`w-full rounded-xl border px-3 py-2 text-left transition-colors ${
                  selected
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] hover:bg-[var(--bg-surface-hover)]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="truncate text-[13px] font-medium text-[var(--text-primary)]">
                      {ckpt.label || ckpt.name}
                    </span>
                    {ckpt.recommended ? (
                      <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent)]">
                        <Sparkles className="h-2.5 w-2.5" />
                        Recommended
                      </span>
                    ) : null}
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
                    <span>{ckpt.size_gb.toFixed(1)} GB</span>
                    {active ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : null}
                  </div>
                </div>
                {ckpt.notes ? (
                  <p className="mt-0.5 truncate text-[11.5px] text-[var(--text-secondary)]">{ckpt.notes}</p>
                ) : null}
              </button>
            );
          })
        )}
      </div>

      <div className="mt-3 space-y-2.5 border-t border-[var(--border-subtle)] pt-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs text-[var(--text-secondary)]">Weights</span>
          <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-0.5">
            {QUANT_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                onClick={() => setQuantBits(opt.value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  quantBits === opt.value
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-xs text-[var(--text-secondary)]">KV cache</span>
          <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-0.5">
            {KV_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                onClick={() => setKvQuant(opt.value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  kvQuant === opt.value
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-xs text-[var(--text-secondary)]">Context</span>
          <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-0.5">
            {CONTEXT_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                onClick={() => setMaxLen(opt.value)}
                className={`rounded-md px-1.5 py-1 text-xs font-medium transition-colors ${
                  maxLen === opt.value
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {loadError ? (
        <div className="mt-2.5 rounded-lg bg-[var(--err-soft)] px-2.5 py-1.5 text-xs text-[var(--err)]">
          {loadError}
        </div>
      ) : null}

      <div className="mt-3 flex items-center justify-end gap-2">
        <button
          type="button"
          onClick={onClose}
          className="rounded-xl px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)]"
        >
          Cancel
        </button>
        <button
          type="button"
          disabled={!ckptId || isLoading}
          onClick={handleLoad}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
            hasDiff
              ? 'bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)]'
              : 'border border-[var(--border-strong)] bg-[var(--bg-surface-alt)] text-[var(--text-primary)] hover:bg-[var(--bg-surface-hover)]'
          }`}
        >
          {isLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
          <span>{loaded ? (hasDiff ? 'Hot-swap model' : 'Reload model') : 'Load model'}</span>
        </button>
      </div>
    </div>
  );
}
