import {
  Layers,
  ListChecks,
  MessageSquare,
  Moon,
  PanelLeftClose,
  Plus,
  SlidersHorizontal,
  Sun,
  TerminalSquare,
  Trash2,
} from 'lucide-react';
import type { ChatThread, NavTab, StatusResponse, ThemeMode } from '../types';

interface SidebarProps {
  open: boolean;
  activeTab: NavTab;
  threads: ChatThread[];
  activeThreadId: string;
  status: StatusResponse | null;
  theme: ThemeMode;
  onClose: () => void;
  onSelectTab: (tab: NavTab) => void;
  onNewChat: () => void;
  onSelectThread: (id: string) => void;
  onDeleteThread: (id: string) => void;
  onToggleTheme: () => void;
  onOpenControls: () => void;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof MessageSquare }> = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'agent', label: 'Agent (Codex)', icon: TerminalSquare },
  { id: 'harness', label: 'Harness (40)', icon: ListChecks },
  { id: 'lab', label: 'Loop Lab & Evals', icon: Layers },
];

function formatMetalBadge(status: StatusResponse | null): { label: string; tone: string } {
  if (!status || status.state === 'unloaded') {
    return { label: 'Model unloaded', tone: 'bg-[var(--text-muted)]' };
  }
  if (status.state === 'loading') {
    return { label: 'Loading model…', tone: 'bg-[var(--warn)] animate-pulse-subtle' };
  }
  if (status.state === 'error') {
    return { label: 'Engine error', tone: 'bg-[var(--err)]' };
  }
  const backend = (status.model?.backend ?? 'mlx').toUpperCase();
  const activeMb = Math.round(status.telemetry?.active_mb ?? 0);
  const label = activeMb > 0 ? `${backend} · ${activeMb} MB` : `${backend} · Ready`;
  return { label, tone: 'bg-[var(--ok)]' };
}

export function Sidebar({
  open,
  activeTab,
  threads,
  activeThreadId,
  status,
  theme,
  onClose,
  onSelectTab,
  onNewChat,
  onSelectThread,
  onDeleteThread,
  onToggleTheme,
  onOpenControls,
}: SidebarProps) {
  if (!open) return null;
  const badge = formatMetalBadge(status);

  return (
    <aside className="flex h-full w-[260px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)] select-none">
      <div className="flex items-center justify-between gap-2 px-3 pt-3 pb-2">
        <button
          type="button"
          onClick={onNewChat}
          className="flex flex-1 items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-surface-hover)]"
        >
          <Plus className="h-4 w-4 text-[var(--accent)]" />
          <span>New chat</span>
        </button>
        <button
          type="button"
          onClick={onClose}
          title="Collapse sidebar"
          className="rounded-lg p-2 text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      <nav className="px-2 py-1.5 space-y-0.5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13.5px] font-medium transition-colors ${
                active
                  ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-alt)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Icon className={`h-4 w-4 ${active ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="mt-3 flex min-h-0 flex-1 flex-col px-2">
        <div className="px-2.5 pb-1.5 text-[11px] font-medium tracking-wide text-[var(--text-muted)] uppercase">
          Recent chats
        </div>
        <div className="flex-1 overflow-y-auto space-y-0.5 pr-0.5">
          {threads.length === 0 ? (
            <div className="px-2.5 py-2 text-xs text-[var(--text-muted)]">No conversations yet</div>
          ) : (
            threads.map((thread) => {
              const isSelected = activeTab === 'chat' && thread.id === activeThreadId;
              return (
                <div
                  key={thread.id}
                  className={`group flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[13px] transition-colors ${
                    isSelected
                      ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-alt)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectThread(thread.id)}
                    className="flex-1 truncate text-left"
                    title={thread.title}
                  >
                    {thread.title}
                  </button>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteThread(thread.id);
                    }}
                    title="Delete chat"
                    className="rounded p-1 opacity-0 text-[var(--text-muted)] transition-opacity hover:bg-[var(--bg-surface)] hover:text-[var(--err)] group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      <div className="border-t border-[var(--border-subtle)] p-2.5">
        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            onClick={onOpenControls}
            title="View live Metal & KDV telemetry"
            className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <span className={`h-2 w-2 shrink-0 rounded-full ${badge.tone}`} />
            <span className="truncate font-mono text-[11.5px]">{badge.label}</span>
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            className="rounded-lg p-1.5 text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={onOpenControls}
            title="Inference controls & telemetry"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <SlidersHorizontal className="h-4 w-4" />
          </button>
        </div>
      </div>
    </aside>
  );
}
