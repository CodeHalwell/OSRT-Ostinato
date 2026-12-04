import { useState } from 'react';
import { FileCode2, FilePlus2, FolderOpen, RotateCcw, Save, Trash2, X } from 'lucide-react';
import type { SandboxFileEntry, SandboxPreset } from '../types';
import { formatBytes } from '../format';

interface WorkspacePaneProps {
  preset: SandboxPreset | null;
  files: SandboxFileEntry[];
  selectedPath: string | null;
  fileContent: string;
  dirty: boolean;
  saving: boolean;
  loadingFile: boolean;
  onSelectFile: (path: string) => void;
  onChangeContent: (content: string) => void;
  onSaveFile: () => Promise<void>;
  onCreateFile: (path: string) => Promise<void>;
  onDeleteFile: (path: string) => Promise<void>;
  onResetWorkspace: () => Promise<void>;
  onClose: () => void;
}

export function WorkspacePane({
  preset,
  files,
  selectedPath,
  fileContent,
  dirty,
  saving,
  loadingFile,
  onSelectFile,
  onChangeContent,
  onSaveFile,
  onCreateFile,
  onDeleteFile,
  onResetWorkspace,
  onClose,
}: WorkspacePaneProps) {
  const [creating, setCreating] = useState(false);
  const [newPath, setNewPath] = useState('');

  const submitNewFile = async () => {
    const trimmed = newPath.trim();
    if (!trimmed) return;
    await onCreateFile(trimmed);
    setNewPath('');
    setCreating(false);
  };

  return (
    <aside className="flex h-full w-[380px] max-w-[46vw] shrink-0 flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <FolderOpen className="h-4 w-4 shrink-0 text-[var(--accent)]" />
          <span className="truncate text-xs font-medium text-[var(--text-primary)]">
            Sandbox Workspace
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setCreating((v) => !v)}
            title="New file"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <FilePlus2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => void onResetWorkspace()}
            title="Reset workspace files"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Close workspace pane"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {preset?.description ? (
        <div className="border-b border-[var(--border-subtle)] px-3.5 py-2 text-[11.5px] leading-relaxed text-[var(--text-secondary)]">
          {preset.description}
        </div>
      ) : null}

      {creating ? (
        <div className="flex items-center gap-1.5 border-b border-[var(--border-subtle)] px-3 py-2">
          <input
            type="text"
            value={newPath}
            onChange={(e) => setNewPath(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void submitNewFile();
              if (e.key === 'Escape') setCreating(false);
            }}
            placeholder="e.g. src/helper.py"
            autoFocus
            className="flex-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 font-mono text-xs text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
          />
          <button
            type="button"
            onClick={() => void submitNewFile()}
            className="rounded-lg bg-[var(--accent)] px-2.5 py-1 text-xs font-medium text-[var(--accent-ink)] hover:bg-[var(--accent-hover)]"
          >
            Add
          </button>
        </div>
      ) : null}

      <div className="max-h-44 shrink-0 overflow-y-auto border-b border-[var(--border-subtle)] p-2 space-y-0.5">
        {files.length === 0 ? (
          <div className="px-2 py-3 text-center text-xs text-[var(--text-muted)]">
            Empty workspace
          </div>
        ) : (
          files.map((file) => {
            const active = file.path === selectedPath;
            return (
              <div
                key={file.path}
                className={`group flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs transition-colors ${
                  active
                    ? 'bg-[var(--bg-surface-hover)] text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-alt)] hover:text-[var(--text-primary)]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectFile(file.path)}
                  className="flex min-w-0 flex-1 items-center gap-2 text-left"
                >
                  <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                  <span className="truncate font-mono text-[12px]">{file.path}</span>
                </button>
                <span className="shrink-0 font-mono text-[10.5px] text-[var(--text-muted)]">
                  {formatBytes(file.size)}
                </span>
                <button
                  type="button"
                  onClick={() => void onDeleteFile(file.path)}
                  title="Delete file"
                  className="rounded p-0.5 opacity-0 text-[var(--text-muted)] hover:text-[var(--err)] group-hover:opacity-100"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            );
          })
        )}
      </div>

      <div className="flex min-h-0 flex-1 flex-col">
        {selectedPath ? (
          <>
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3 py-1.5">
              <span className="truncate font-mono text-[11.5px] text-[var(--text-secondary)]">
                {selectedPath}
                {dirty ? ' •' : ''}
              </span>
              <button
                type="button"
                disabled={!dirty || saving}
                onClick={() => void onSaveFile()}
                className="inline-flex items-center gap-1 rounded-md bg-[var(--accent)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent-ink)] hover:bg-[var(--accent-hover)] disabled:opacity-35"
              >
                <Save className="h-3 w-3" />
                <span>{saving ? 'Saving…' : 'Save'}</span>
              </button>
            </div>
            {loadingFile ? (
              <div className="p-4 text-xs text-[var(--text-muted)]">Loading file…</div>
            ) : (
              <textarea
                value={fileContent}
                onChange={(e) => onChangeContent(e.target.value)}
                spellCheck={false}
                className="flex-1 resize-none bg-[var(--bg-code)] p-3 font-mono text-xs leading-relaxed text-[var(--text-primary)] outline-none"
              />
            )}
          </>
        ) : (
          <div className="flex flex-1 items-center justify-center p-4 text-xs text-[var(--text-muted)]">
            Select a file to inspect or edit
          </div>
        )}
      </div>
    </aside>
  );
}
