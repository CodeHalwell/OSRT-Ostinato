import { useCallback, useEffect, useState } from 'react';
import { Loader2, RefreshCw } from 'lucide-react';
import type { BenchmarksPayload, HarnessComparisonRow, StandardBenchmarkRow } from '../types';
import { workbenchApi } from '../api';
import { formatPct, formatRatioPct } from '../format';

type BenchmarkGroup = 'core' | 'long_context';

function HarnessTable({ rows }: { rows: HarnessComparisonRow[] }) {
  return (
    <div className="overflow-x-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <table className="w-full border-collapse text-left text-xs">
        <thead>
          <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)] uppercase">
            <th className="px-4 py-3 font-medium">Checkpoint</th>
            <th className="px-3 py-3 font-medium">40-Task Harness</th>
            <th className="px-3 py-3 font-medium">Violations</th>
            <th className="px-3 py-3 font-medium">Weaknesses (24)</th>
            <th className="px-3 py-3 font-medium">Buckets</th>
            <th className="px-4 py-3 font-medium">Notes</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {rows.map((row) => (
            <tr key={row.id} className="hover:bg-[var(--bg-surface-alt)]">
              <td className="px-4 py-3">
                <div className="font-medium text-[var(--text-primary)]">{row.label}</div>
                <div className="font-mono text-[11px] text-[var(--text-muted)]">{row.ckpt}</div>
              </td>
              <td className="px-3 py-3 font-mono">
                {row.harness_passed !== null && row.harness_total !== null ? (
                  <span className="font-medium text-[var(--text-primary)]">
                    {formatPct(row.harness_pass_rate)}{' '}
                    <span className="text-[var(--text-muted)]">
                      ({row.harness_passed}/{row.harness_total})
                    </span>
                  </span>
                ) : (
                  <span className="text-[var(--text-muted)]">—</span>
                )}
              </td>
              <td className="px-3 py-3 font-mono text-[var(--text-secondary)]">
                {row.violations ?? '—'}
              </td>
              <td className="px-3 py-3 font-mono">
                {row.weaknesses_passed !== null && row.weaknesses_total !== null ? (
                  <span className="text-[var(--text-primary)]">
                    {formatPct(row.weaknesses_pass_rate)}{' '}
                    <span className="text-[var(--text-muted)]">
                      ({row.weaknesses_passed}/{row.weaknesses_total})
                    </span>
                  </span>
                ) : (
                  <span className="text-[var(--text-muted)]">—</span>
                )}
              </td>
              <td className="px-3 py-3">
                {row.buckets ? (
                  <div className="flex flex-wrap gap-1">
                    {Object.entries(row.buckets).map(([name, score]) => (
                      <span
                        key={name}
                        className="rounded bg-[var(--bg-surface-alt)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--text-secondary)]"
                      >
                        {name.split('_')[0]}:{score.passed}/{score.total}
                      </span>
                    ))}
                  </div>
                ) : (
                  <span className="text-[var(--text-muted)]">—</span>
                )}
              </td>
              <td className="px-4 py-3 text-[var(--text-secondary)]">{row.notes || '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  if (status === 'eval_running') {
    return (
      <span className="ml-1.5 inline-flex items-center rounded-full bg-[var(--warn-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--warn)]">
        running
      </span>
    );
  }
  if (status === 'partial') {
    return (
      <span className="ml-1.5 inline-flex items-center rounded-full bg-[var(--bg-surface-hover)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
        partial
      </span>
    );
  }
  return null;
}

function StandardBenchmarksTable({
  rows,
  group,
}: {
  rows: StandardBenchmarkRow[];
  group: BenchmarkGroup;
}) {
  return (
    <div className="overflow-x-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <table className="w-full border-collapse text-left text-xs">
        <thead>
          <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)] uppercase">
            <th className="px-4 py-3 font-medium">Model</th>
            <th className="px-3 py-3 font-medium">Params (Act)</th>
            <th className="px-3 py-3 font-medium">Tokens</th>
            {group === 'core' ? (
              <>
                <th className="px-3 py-3 font-medium">IFEval</th>
                <th className="px-3 py-3 font-medium">HumanEval</th>
                <th className="px-3 py-3 font-medium">GSM8K</th>
                <th className="px-3 py-3 font-medium">MMLU</th>
                <th className="px-3 py-3 font-medium">HellaSwag</th>
                <th className="px-3 py-3 font-medium">PIQA</th>
                <th className="px-3 py-3 font-medium">Winogrande</th>
                <th className="px-3 py-3 font-medium">ARC-E / C</th>
              </>
            ) : (
              <>
                <th className="px-3 py-3 font-medium">Context</th>
                <th className="px-3 py-3 font-medium">KV KB/tok</th>
                <th className="px-3 py-3 font-medium">RULER 4K</th>
                <th className="px-3 py-3 font-medium">32K</th>
                <th className="px-3 py-3 font-medium">64K</th>
                <th className="px-3 py-3 font-medium">128K</th>
                <th className="px-3 py-3 font-medium">256K</th>
                <th className="px-3 py-3 font-medium">LongWriter</th>
              </>
            )}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {rows.map((row) => (
            <tr
              key={row.id}
              className={
                row.is_osrt
                  ? 'bg-[var(--accent-soft)]/50 hover:bg-[var(--accent-soft)]'
                  : 'hover:bg-[var(--bg-surface-alt)]'
              }
            >
              <td className="px-4 py-2.5">
                <div className="flex items-center">
                  <span className={`font-medium ${row.is_osrt ? 'text-[var(--accent)]' : 'text-[var(--text-primary)]'}`}>
                    {row.model}
                  </span>
                  <StatusBadge status={row.status} />
                </div>
                {row.notes ? (
                  <div className="max-w-[240px] truncate text-[11px] text-[var(--text-muted)]">
                    {row.notes}
                  </div>
                ) : null}
              </td>
              <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                {row.params_total ?? '—'}
                {row.params_active ? ` (${row.params_active})` : ''}
              </td>
              <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                {row.pretrain_tokens ?? '—'}
              </td>
              {group === 'core' ? (
                <>
                  <td
                    className="px-3 py-2.5 font-mono text-[var(--text-primary)]"
                    title={
                      row.ifeval_strict_prompt !== null
                        ? `Prompt strict: ${formatPct(row.ifeval_strict_prompt)} · Strict avg: ${formatPct(row.ifeval_strict_avg)}`
                        : undefined
                    }
                  >
                    {formatPct(row.ifeval_strict_avg ?? row.ifeval_strict_prompt)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatPct(row.humaneval)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatPct(row.gsm8k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatPct(row.mmlu)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatPct(row.hellaswag)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatPct(row.piqa)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatPct(row.winogrande)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {row.arc_easy !== null || row.arc_challenge !== null
                      ? `${formatPct(row.arc_easy)} / ${formatPct(row.arc_challenge)}`
                      : '—'}
                  </td>
                </>
              ) : (
                <>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {row.context_length ?? '—'}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {row.kv_kb_per_tok !== null ? row.kv_kb_per_tok.toFixed(1) : '—'}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatRatioPct(row.ruler_4k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatRatioPct(row.ruler_32k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatRatioPct(row.ruler_64k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatRatioPct(row.ruler_128k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-secondary)]">
                    {formatRatioPct(row.ruler_256k)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--text-primary)]">
                    {formatRatioPct(row.longwriter_dist5)}
                  </td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function BenchmarksSection() {
  const [data, setData] = useState<BenchmarksPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [group, setGroup] = useState<BenchmarkGroup>('core');

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = await workbenchApi.getBenchmarks();
      setData(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load benchmarks');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchData();
  }, [fetchData]);

  const harnessRows = data?.harness_comparison ?? [];
  const standardRows = data?.standard_benchmarks ?? [];
  const throughputRows = data?.systems_throughput ?? [];
  const sources = data?.dynamic_sources ?? [];

  return (
    <section className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-medium text-[var(--text-primary)]">Verified Benchmarks</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            40-task harness progression and peer 1B–2B comparisons
            {sources.length > 0 ? ` · ${sources.length} live Modal eval file(s) merged` : ''}
          </p>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => void fetchData()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] disabled:opacity-50"
        >
          {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
          <span>Refresh evals</span>
        </button>
      </div>

      {error ? (
        <div className="rounded-xl bg-[var(--err-soft)] px-4 py-3 text-xs text-[var(--err)]">
          {error}
        </div>
      ) : null}

      {harnessRows.length > 0 ? (
        <div className="space-y-2">
          <h3 className="text-xs font-medium text-[var(--text-muted)] uppercase">
            40-Task Harness & Weaknesses
          </h3>
          <HarnessTable rows={harnessRows} />
        </div>
      ) : null}

      {standardRows.length > 0 ? (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-medium text-[var(--text-muted)] uppercase">
              Standard Benchmarks & Long Context
            </h3>
            <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] p-0.5">
              <button
                type="button"
                onClick={() => setGroup('core')}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors ${
                  group === 'core'
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                Core & Coding
              </button>
              <button
                type="button"
                onClick={() => setGroup('long_context')}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors ${
                  group === 'long_context'
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)]'
                }`}
              >
                Long Context (RULER)
              </button>
            </div>
          </div>
          <StandardBenchmarksTable rows={standardRows} group={group} />
        </div>
      ) : null}

      {throughputRows.length > 0 ? (
        <div className="space-y-2">
          <h3 className="text-xs font-medium text-[var(--text-muted)] uppercase">
            Measured Throughput
          </h3>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {throughputRows.map((row, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2.5"
              >
                <div className="text-xs font-medium text-[var(--text-primary)]">{row.mode}</div>
                <div className="mt-0.5 flex items-baseline justify-between text-xs text-[var(--text-secondary)]">
                  <span>{row.kv_cache}</span>
                  <span className="font-mono text-sm font-medium text-[var(--accent)]">
                    {row.decode_tok_s !== null ? `${row.decode_tok_s.toFixed(1)} tok/s` : '—'}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
