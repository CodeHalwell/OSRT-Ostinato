import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Loader2, PanelLeftOpen, SlidersHorizontal } from 'lucide-react';
import type { CheckpointInfo, InferenceSettings, LoadModelRequest, StatusResponse } from '../types';
import { formatModelBadge } from '../format';
import { ModelPickerPopover } from './ModelPickerPopover';

interface TopBarProps {
  sidebarOpen: boolean;
  status: StatusResponse | null;
  checkpoints: CheckpointInfo[];
  settings: InferenceSettings;
  controlsOpen: boolean;
  onOpenSidebar: () => void;
  onChangeLoops: (loops: number) => void;
  onToggleControls: () => void;
  onRefreshCheckpoints: () => void;
  onLoadModel: (payload: LoadModelRequest) => Promise<void>;
}

const LOOP_DEPTHS = [1, 2, 3, 4, 5, 6];

function statusIndicator(status: StatusResponse | null): { label: string; dot: string } {
  const state = status?.state ?? 'unloaded';
  if (state === 'ready') return { label: 'Ready', dot: 'bg-[var(--ok)]' };
  if (state === 'loading') return { label: 'Loading…', dot: 'bg-[var(--warn)] animate-pulse-subtle' };
  if (state === 'error') return { label: 'Error', dot: 'bg-[var(--err)]' };
  return { label: 'Unloaded', dot: 'bg-[var(--text-muted)]' };
}

export function TopBar({
  sidebarOpen,
  status,
  checkpoints,
  settings,
  controlsOpen,
  onOpenSidebar,
  onChangeLoops,
  onToggleControls,
  onRefreshCheckpoints,
  onLoadModel,
}: TopBarProps) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const pickerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!pickerOpen) return;
    const handleOutside = (event: MouseEvent) => {
      if (pickerRef.current && !pickerRef.current.contains(event.target as Node)) {
        setPickerOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, [pickerOpen]);

  const labelMap = new Map(checkpoints.map((c) => [c.id, c.label || c.name]));
  const modelText = formatModelBadge(status?.model ?? null, labelMap);
  const indicator = statusIndicator(status);
  const maxLoops = status?.model?.max_loops ?? 6;

  return (
    <header className="flex h-13 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4">
      <div className="flex min-w-0 items-center gap-2">
        {!sidebarOpen ? (
          <button
            type="button"
            onClick={onOpenSidebar}
            title="Expand sidebar"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <PanelLeftOpen className="h-4 w-4" />
          </button>
        ) : null}

        <div className="relative" ref={pickerRef}>
          <button
            type="button"
            onClick={() => setPickerOpen((v) => !v)}
            className="inline-flex max-w-[320px] items-center gap-2 rounded-xl px-3 py-1.5 text-sm font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-surface)]"
          >
            {status?.state === 'loading' ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--warn)]" />
            ) : null}
            <span className="truncate">{modelText}</span>
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          </button>

          {pickerOpen ? (
            <ModelPickerPopover
              checkpoints={checkpoints}
              status={status}
              settings={settings}
              onRefreshCheckpoints={onRefreshCheckpoints}
              onLoadModel={onLoadModel}
              onClose={() => setPickerOpen(false)}
            />
          ) : null}
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <div
          className="hidden sm:inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] px-1.5 py-1"
          title="Ostinato recursive loop depth (1..6)"
        >
          <span className="px-1.5 text-[11px] font-medium text-[var(--text-muted)]">Loops</span>
          {LOOP_DEPTHS.map((depth) => {
            const disabled = depth > maxLoops;
            const active = settings.num_loops === depth;
            return (
              <button
                key={depth}
                type="button"
                disabled={disabled}
                onClick={() => onChangeLoops(depth)}
                className={`h-6 w-6 rounded-lg font-mono text-xs font-medium transition-colors disabled:opacity-30 ${
                  active
                    ? 'bg-[var(--accent)] text-[var(--accent-ink)]'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
                }`}
              >
                {depth}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onToggleControls}
          className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition-colors ${
            controlsOpen
              ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
              : 'border-[var(--border-subtle)] bg-[var(--bg-surface-alt)] text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]'
          }`}
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
          <span className="hidden md:inline">Controls</span>
        </button>

        <div
          className="inline-flex items-center gap-1.5 rounded-full px-2 py-1 text-xs text-[var(--text-secondary)]"
          title={status?.error ?? indicator.label}
        >
          <span className={`h-2 w-2 rounded-full ${indicator.dot}`} />
          <span className="hidden lg:inline">{indicator.label}</span>
        </div>
      </div>
    </header>
  );
}
