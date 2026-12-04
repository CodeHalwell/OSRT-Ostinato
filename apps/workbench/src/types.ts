export type ThemeMode = 'dark' | 'light';
export type NavTab = 'chat' | 'agent' | 'harness' | 'lab';
export type EngineState = 'ready' | 'loading' | 'unloaded' | 'error';

export interface LoadedModelInfo {
  ckpt_path: string;
  ckpt_id: string;
  backend: string;
  quant_bits: number;
  kv_quant: string;
  max_len: number;
  max_loops: number;
  default_num_loops: number;
  strict_tool_names: boolean;
  max_repeat_tool_calls: number;
  loaded_at: string | number | null;
}

export interface GenerationStats {
  prompt_tokens: number;
  completion_tokens: number;
  prefill_ms: number;
  decode_ms: number;
  prefill_tok_s: number;
  decode_tok_s: number;
  ttft_ms: number;
  prefix_hit: boolean;
  num_loops: number;
}

export interface EngineTelemetry {
  active_mb: number;
  peak_mb: number;
  cache_mb: number;
  cache_limit_mb: number;
  prefix_cached_tokens: number;
  busy: boolean;
  last_stats: GenerationStats | null;
}

export interface StatusResponse {
  state: EngineState;
  error: string | null;
  model: LoadedModelInfo | null;
  telemetry: EngineTelemetry;
}

export interface CheckpointInfo {
  id: string;
  name: string;
  label: string;
  group: string;
  path: string;
  size_bytes: number;
  size_gb: number;
  modified_at: string | number | null;
  recommended: boolean;
  notes: string;
}

export interface LoadModelRequest {
  ckpt_id: string;
  quant_bits: number;
  kv_quant: string;
  max_len: number;
  num_loops: number;
  strict_tool_names: boolean;
  max_repeat_tool_calls: number;
}

export interface SkillSummary {
  id: string;
  name: string;
  description: string;
  source: string;
  chars: number;
  approx_tokens: number;
}

export interface SkillDetail extends SkillSummary {
  content: string;
}

export interface InferenceSettings {
  num_loops: number;
  temperature: number;
  top_p: number;
  max_tokens: number;
  strict_tool_names: boolean;
  max_repeat_tool_calls: number;
  active_skill_ids: string[];
}

export interface ToolCallPayload {
  id: string;
  name: string;
  arguments: string | Record<string, unknown>;
  raw_arguments?: string;
}

export interface SafetyDowngrade {
  name: string;
  reason: string;
  raw?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoning_content?: string;
  raw_text?: string;
  tool_calls?: ToolCallPayload[];
  safety_downgrades?: Array<SafetyDowngrade | string>;
  finish_reason?: string;
  stats?: GenerationStats | null;
  streaming?: boolean;
  error?: string;
  created_at: number;
}

export interface ChatThread {
  id: string;
  title: string;
  system_prompt: string;
  messages: ChatMessage[];
  updated_at: number;
}

export interface SandboxPreset {
  id: string;
  title: string;
  description: string;
  bucket: string;
  suggested_prompt: string;
  system_prompt: string;
  files: Record<string, string>;
}

export interface SandboxFileEntry {
  path: string;
  size: number;
}

export interface SandboxSessionInfo {
  session_id: string;
  preset_id: string | null;
  system_prompt: string;
  files: SandboxFileEntry[];
  messages: unknown[];
}

export interface AgentToolExecution {
  call_id: string;
  name: string;
  arguments: string | Record<string, unknown>;
  status: 'running' | 'done';
  ok?: boolean;
  output?: string;
  duration_ms?: number;
  changed_files?: string[];
  diff?: string;
}

export interface AgentTurnRecord {
  id: string;
  turn: number;
  reasoning_content: string;
  content: string;
  raw_text: string;
  tool_calls: ToolCallPayload[];
  tool_executions: AgentToolExecution[];
  finish_reason?: string;
  stats?: GenerationStats | null;
  safety_downgrades?: Array<SafetyDowngrade | string>;
  streaming?: boolean;
}

export interface AgentRunExchange {
  id: string;
  prompt: string;
  turns: AgentTurnRecord[];
  done: boolean;
  aborted?: boolean;
  error?: string;
  summary?: {
    turns: number;
    tool_calls_count: number;
    duplicate_calls: number;
    disallowed_calls: number;
  };
}

export interface HarnessTask {
  id: string;
  bucket: string;
  description: string;
  user_prompt: string;
  max_turns: number;
  file_names: string[];
  system_prompt_chars: number;
}

export interface HarnessLiveTurn {
  turn: number;
  max_turns?: number;
  content?: string;
  reasoning_content?: string;
  raw_text?: string;
  tool_calls?: ToolCallPayload[];
  tool_results?: Array<{ name?: string; ok?: boolean; output?: string; call_id?: string }>;
  stats?: GenerationStats | null;
}

export interface HarnessTaskResult {
  task_id: string;
  bucket: string;
  description?: string;
  passed: boolean;
  elapsed_s: number;
  num_turns: number;
  tool_calls: number | ToolCallPayload[];
  violations: string[];
  details: Record<string, unknown>;
  final_answer: string;
  raw_turns: unknown[];
}

export interface LoopDepthRun {
  num_loops: number;
  status: 'pending' | 'running' | 'done' | 'error';
  reasoning_content: string;
  content: string;
  raw_text: string;
  finish_reason?: string;
  stats: GenerationStats | null;
  error?: string;
}

export interface PinnedLabSnapshot {
  id: string;
  checkpoint_label: string;
  ckpt_id: string;
  quant_bits: number;
  prompt: string;
  pinned_at: string;
  results: LoopDepthRun[];
}

export interface BucketScore {
  passed: number;
  total: number;
}

export interface HarnessComparisonRow {
  id: string;
  label: string;
  ckpt: string;
  harness_passed: number | null;
  harness_total: number | null;
  harness_pass_rate: number | null;
  violations: number | null;
  buckets: Record<string, BucketScore> | null;
  weaknesses_passed: number | null;
  weaknesses_total: number | null;
  weaknesses_pass_rate: number | null;
  notes: string;
}

export interface StandardBenchmarkRow {
  id: string;
  model: string;
  is_osrt: boolean;
  params_total: string | null;
  params_active: string | null;
  pretrain_tokens: string | null;
  context_length: string | null;
  kv_kb_per_tok: number | null;
  ifeval_strict_prompt: number | null;
  ifeval_strict_avg: number | null;
  humaneval: number | null;
  gsm8k: number | null;
  mmlu: number | null;
  hellaswag: number | null;
  piqa: number | null;
  arc_easy: number | null;
  arc_challenge: number | null;
  winogrande: number | null;
  ruler_4k: number | null;
  ruler_32k: number | null;
  ruler_64k: number | null;
  ruler_128k: number | null;
  ruler_256k: number | null;
  longwriter_dist5: number | null;
  status: 'verified' | 'eval_running' | 'partial' | string;
  notes: string;
}

export interface SystemsThroughputRow {
  mode: string;
  kv_cache: string;
  decode_tok_s: number | null;
}

export interface BenchmarksPayload {
  updated_at?: string;
  dynamic_sources?: string[];
  harness_comparison?: HarnessComparisonRow[];
  standard_benchmarks?: StandardBenchmarkRow[];
  systems_throughput?: SystemsThroughputRow[];
}
