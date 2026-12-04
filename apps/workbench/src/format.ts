import type { GenerationStats, LoadedModelInfo, SafetyDowngrade } from './types';

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDurationMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

export function formatQuantLabel(bits: number): string {
  if (bits === 4) return 'Q4';
  if (bits === 8) return 'Q8';
  return 'BF16';
}

export function formatKvLabel(kv: string): string {
  return kv.toLowerCase().includes('int8') || kv.toLowerCase() === 'q8' ? 'INT8' : 'BF16';
}

export function formatContextLabel(maxLen: number): string {
  return `${Math.round(maxLen / 1024)}K`;
}

export function formatStatsParts(stats: GenerationStats | null | undefined): string[] {
  if (!stats) return [];
  const parts: string[] = [];
  if (stats.decode_tok_s > 0) parts.push(`${stats.decode_tok_s.toFixed(1)} tok/s`);
  if (stats.ttft_ms > 0) parts.push(`TTFT ${Math.round(stats.ttft_ms)}ms`);
  if (stats.completion_tokens > 0) parts.push(`${stats.completion_tokens} tok`);
  if (stats.num_loops > 0) parts.push(`${stats.num_loops} loops`);
  if (stats.prefix_hit) parts.push('prefix hit');
  return parts;
}

export function formatModelBadge(model: LoadedModelInfo | null, labelMap: Map<string, string>): string {
  if (!model) return 'Select model';
  const label = labelMap.get(model.ckpt_id) ?? model.ckpt_id.split('/').pop()?.replace(/\.pt$/, '') ?? 'Loaded';
  return `${label} · ${formatQuantLabel(model.quant_bits)}`;
}

export function stringifyArgs(args: string | Record<string, unknown>): string {
  if (typeof args === 'string') {
    try {
      return JSON.stringify(JSON.parse(args), null, 2);
    } catch {
      return args;
    }
  }
  return JSON.stringify(args, null, 2);
}

export function parseArgsObject(args: string | Record<string, unknown>): Record<string, unknown> {
  if (typeof args !== 'string') return args;
  try {
    const parsed = JSON.parse(args);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

export function formatPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${val.toFixed(digits)}%`;
}

export function formatRatioPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatSafetyDowngrade(item: SafetyDowngrade | string): string {
  if (typeof item === 'string') return item;
  const reason = item.reason.replace(/_/g, ' ');
  return item.name ? `${item.name}: ${reason}` : reason;
}
