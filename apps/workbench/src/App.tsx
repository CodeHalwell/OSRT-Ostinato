import { useCallback, useEffect, useState } from 'react';
import type {
  ChatThread,
  CheckpointInfo,
  EngineTelemetry,
  InferenceSettings,
  LoadModelRequest,
  NavTab,
  SkillSummary,
  StatusResponse,
  ThemeMode,
} from './types';
import { workbenchApi } from './api';
import {
  createEmptyThread,
  loadChatThreads,
  loadInferenceSettings,
  loadTheme,
  saveChatThreads,
  saveInferenceSettings,
  saveTheme,
} from './storage';
import { Sidebar } from './components/Sidebar';
import { TopBar } from './components/TopBar';
import { ControlsDrawer } from './components/ControlsDrawer';
import { ChatView } from './views/ChatView';
import { AgentView } from './views/AgentView';
import { HarnessView } from './views/HarnessView';
import { LabAndEvalsView } from './views/LabAndEvalsView';

interface ThreadStore {
  threads: ChatThread[];
  activeId: string;
}

function initThreadStore(): ThreadStore {
  const saved = loadChatThreads();
  const threads = saved.length > 0 ? saved : [createEmptyThread()];
  return { threads, activeId: threads[0].id };
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => loadTheme());
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 900);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<NavTab>('chat');
  const [visitedTabs, setVisitedTabs] = useState<Set<NavTab>>(() => new Set<NavTab>(['chat']));

  const [store, setStore] = useState<ThreadStore>(initThreadStore);
  const [settings, setSettings] = useState<InferenceSettings>(() => loadInferenceSettings());

  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [backendOffline, setBackendOffline] = useState(false);

  useEffect(() => {
    saveTheme(theme);
  }, [theme]);

  useEffect(() => {
    saveChatThreads(store.threads);
  }, [store.threads]);

  useEffect(() => {
    saveInferenceSettings(settings);
  }, [settings]);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await workbenchApi.getStatus();
      setStatus(next);
      setBackendOffline(false);
      const maxLoops = next.model?.max_loops;
      if (maxLoops) {
        setSettings((prev) => (prev.num_loops > maxLoops ? { ...prev, num_loops: maxLoops } : prev));
      }
    } catch {
      setBackendOffline(true);
    }
  }, []);

  const refreshCheckpoints = useCallback(async () => {
    try {
      const res = await workbenchApi.getCheckpoints();
      setCheckpoints(res.checkpoints);
    } catch {
      setCheckpoints([]);
    }
  }, []);

  const refreshSkills = useCallback(async () => {
    try {
      const res = await workbenchApi.fetchSkills();
      setSkills(res.skills);
    } catch {
      setSkills([]);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    void refreshCheckpoints();
    void refreshSkills();
  }, [refreshStatus, refreshCheckpoints, refreshSkills]);

  useEffect(() => {
    const intervalMs = status?.state === 'loading' ? 500 : 8000;
    const timer = window.setInterval(() => {
      void refreshStatus();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [status?.state, refreshStatus]);

  const selectTab = (tab: NavTab) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev.has(tab) ? prev : new Set(prev).add(tab)));
  };

  const handleNewChat = () => {
    const fresh = createEmptyThread();
    setStore((prev) => ({ threads: [fresh, ...prev.threads], activeId: fresh.id }));
    selectTab('chat');
  };

  const handleSelectThread = (id: string) => {
    setStore((prev) => ({ ...prev, activeId: id }));
    selectTab('chat');
  };

  const handleDeleteThread = (id: string) => {
    setStore((prev) => {
      const remaining = prev.threads.filter((t) => t.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptyThread();
        return { threads: [fresh], activeId: fresh.id };
      }
      const activeId = prev.activeId === id ? remaining[0].id : prev.activeId;
      return { threads: remaining, activeId };
    });
  };

  const handleUpdateActiveThread = (updater: (prev: ChatThread) => ChatThread) => {
    setStore((prev) => ({
      ...prev,
      threads: prev.threads.map((thread) =>
        thread.id === prev.activeId ? updater(thread) : thread,
      ),
    }));
  };

  const handleChangeSettings = (patch: Partial<InferenceSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  };

  const handleUpdateTelemetry = useCallback((telemetry: EngineTelemetry) => {
    setStatus((prev) => (prev ? { ...prev, telemetry } : prev));
  }, []);

  const handleLoadModel = async (payload: LoadModelRequest) => {
    const next = await workbenchApi.loadModel(payload);
    setStatus(next);
  };

  const handleClearCache = async (clearPrefix: boolean, clearMetal: boolean) => {
    const res = await workbenchApi.clearCache(clearPrefix, clearMetal);
    if (res.telemetry) handleUpdateTelemetry(res.telemetry);
  };

  const activeThread = store.threads.find((t) => t.id === store.activeId) ?? store.threads[0];

  return (
    <div className="flex h-full w-full overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <Sidebar
        open={sidebarOpen}
        activeTab={activeTab}
        threads={store.threads}
        activeThreadId={activeThread.id}
        status={status}
        theme={theme}
        onClose={() => setSidebarOpen(false)}
        onSelectTab={selectTab}
        onNewChat={handleNewChat}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onOpenControls={() => setControlsOpen((v) => !v)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          sidebarOpen={sidebarOpen}
          status={status}
          checkpoints={checkpoints}
          settings={settings}
          controlsOpen={controlsOpen}
          onOpenSidebar={() => setSidebarOpen(true)}
          onChangeLoops={(num_loops) => handleChangeSettings({ num_loops })}
          onToggleControls={() => setControlsOpen((v) => !v)}
          onRefreshCheckpoints={() => void refreshCheckpoints()}
          onLoadModel={handleLoadModel}
        />

        {backendOffline ? (
          <div className="border-b border-[var(--err)]/30 bg-[var(--err-soft)] px-4 py-1.5 text-center text-xs text-[var(--err)]">
            Unable to reach Workbench backend at <code className="font-mono">/api/status</code>. Start{' '}
            <code className="font-mono">scripts/serve_workbench.py</code> on port 8000.
          </div>
        ) : null}

        {status?.state === 'error' && status.error ? (
          <div className="border-b border-[var(--err)]/30 bg-[var(--err-soft)] px-4 py-1.5 text-center text-xs text-[var(--err)]">
            Model error: {status.error}
          </div>
        ) : null}

        <main className="relative min-h-0 flex-1 overflow-hidden">
          <div className={activeTab === 'chat' ? 'h-full' : 'hidden'}>
            <ChatView
              thread={activeThread}
              status={status}
              checkpoints={checkpoints}
              settings={settings}
              skills={skills}
              onUpdateThread={handleUpdateActiveThread}
              onUpdateTelemetry={handleUpdateTelemetry}
              onChangeLoops={(num_loops) => handleChangeSettings({ num_loops })}
              onChangeActiveSkills={(active_skill_ids) => handleChangeSettings({ active_skill_ids })}
            />
          </div>

          {visitedTabs.has('agent') ? (
            <div className={activeTab === 'agent' ? 'h-full' : 'hidden'}>
              <AgentView
                status={status}
                settings={settings}
                onUpdateTelemetry={handleUpdateTelemetry}
                onOpenControls={() => setControlsOpen(true)}
              />
            </div>
          ) : null}

          {visitedTabs.has('harness') ? (
            <div className={activeTab === 'harness' ? 'h-full' : 'hidden'}>
              <HarnessView
                status={status}
                settings={settings}
                onUpdateTelemetry={handleUpdateTelemetry}
              />
            </div>
          ) : null}

          {visitedTabs.has('lab') ? (
            <div className={activeTab === 'lab' ? 'h-full' : 'hidden'}>
              <LabAndEvalsView
                status={status}
                checkpoints={checkpoints}
                settings={settings}
                onUpdateTelemetry={handleUpdateTelemetry}
              />
            </div>
          ) : null}
        </main>
      </div>

      <ControlsDrawer
        open={controlsOpen}
        status={status}
        settings={settings}
        skills={skills}
        systemPrompt={activeThread.system_prompt}
        onChangeSettings={handleChangeSettings}
        onChangeSystemPrompt={(system_prompt) =>
          handleUpdateActiveThread((prev) => ({ ...prev, system_prompt }))
        }
        onClearCache={handleClearCache}
        onClose={() => setControlsOpen(false)}
      />
    </div>
  );
}
