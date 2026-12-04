import type {
  AgentRunExchange,
  AgentToolExecution,
  AgentTurnRecord,
  ChatMessage,
  GenerationStats,
  HarnessLiveTurn,
  LoopDepthRun,
  SafetyDowngrade,
  ToolCallPayload,
} from './types';

function readStr(obj: Record<string, unknown>, key: string): string | undefined {
  return typeof obj[key] === 'string' ? (obj[key] as string) : undefined;
}

function normaliseSafetyDowngrades(raw: unknown): Array<SafetyDowngrade | string> | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: Array<SafetyDowngrade | string> = [];
  for (const item of raw) {
    if (typeof item === 'string') {
      out.push(item);
    } else if (item && typeof item === 'object') {
      const obj = item as Record<string, unknown>;
      out.push({
        name: String(obj.name ?? ''),
        reason: String(obj.reason ?? 'blocked'),
        raw: typeof obj.raw === 'string' ? obj.raw : undefined,
      });
    }
  }
  return out;
}

function appendChatDelta(msg: ChatMessage, payload: Record<string, unknown>): ChatMessage {
  const channel = String(payload.channel ?? 'content');
  const text = String(payload.text ?? '');
  const raw = readStr(payload, 'raw_text');
  const rawNext = raw ? `${msg.raw_text ?? ''}${raw}` : channel === 'raw' ? `${msg.raw_text ?? ''}${text}` : msg.raw_text;
  return {
    ...msg,
    reasoning_content: channel === 'think' ? `${msg.reasoning_content ?? ''}${text}` : msg.reasoning_content,
    content: channel === 'content' ? `${msg.content}${text}` : msg.content,
    raw_text: rawNext,
  };
}

function finaliseChatDone(msg: ChatMessage, payload: Record<string, unknown>): ChatMessage {
  return {
    ...msg,
    content: readStr(payload, 'content') ?? msg.content,
    reasoning_content: readStr(payload, 'reasoning_content') ?? msg.reasoning_content,
    raw_text: readStr(payload, 'raw_text') ?? msg.raw_text,
    tool_calls: Array.isArray(payload.tool_calls) ? (payload.tool_calls as ToolCallPayload[]) : msg.tool_calls,
    safety_downgrades: normaliseSafetyDowngrades(payload.safety_downgrades) ?? msg.safety_downgrades,
    finish_reason: readStr(payload, 'finish_reason'),
    stats: (payload.stats as GenerationStats | null) ?? msg.stats,
    streaming: false,
  };
}

export function applyChatSseEvent(
  msg: ChatMessage,
  event: string,
  payload: Record<string, unknown>,
): ChatMessage {
  if (event === 'delta') return appendChatDelta(msg, payload);
  if (event === 'tool_call') {
    return { ...msg, tool_calls: [...(msg.tool_calls ?? []), payload as unknown as ToolCallPayload] };
  }
  if (event === 'done') return finaliseChatDone(msg, payload);
  if (event === 'error') {
    return { ...msg, error: String(payload.message ?? 'Stream error'), streaming: false };
  }
  return msg;
}

function updateAgentTurn(
  turns: AgentTurnRecord[],
  turnNum: number,
  updater: (turn: AgentTurnRecord) => AgentTurnRecord,
): AgentTurnRecord[] {
  if (!turns.some((t) => t.turn === turnNum)) {
    const fresh: AgentTurnRecord = {
      id: `turn-${turnNum}-${Date.now()}`,
      turn: turnNum,
      reasoning_content: '',
      content: '',
      raw_text: '',
      tool_calls: [],
      tool_executions: [],
      streaming: true,
    };
    return [...turns, updater(fresh)];
  }
  return turns.map((t) => (t.turn === turnNum ? updater(t) : t));
}

function upsertToolExec(list: AgentToolExecution[], next: AgentToolExecution): AgentToolExecution[] {
  const exists = list.some((item) => item.call_id === next.call_id);
  return exists ? list.map((item) => (item.call_id === next.call_id ? { ...item, ...next } : item)) : [...list, next];
}

function applyAgentToolEvent(
  turn: AgentTurnRecord,
  event: string,
  payload: Record<string, unknown>,
): AgentTurnRecord {
  const exec: AgentToolExecution = {
    call_id: String(payload.call_id ?? `call-${Date.now()}`),
    name: String(payload.name ?? 'tool'),
    arguments: (payload.arguments as string | Record<string, unknown>) ?? {},
    status: event === 'tool_result' ? 'done' : 'running',
    ok: event === 'tool_result' ? Boolean(payload.ok) : undefined,
    output: event === 'tool_result' ? String(payload.output ?? '') : undefined,
    duration_ms: typeof payload.duration_ms === 'number' ? payload.duration_ms : undefined,
    changed_files: Array.isArray(payload.changed_files) ? (payload.changed_files as string[]) : undefined,
    diff: readStr(payload, 'diff'),
  };
  return { ...turn, tool_executions: upsertToolExec(turn.tool_executions, exec) };
}

function applyAgentTurnPayload(
  turn: AgentTurnRecord,
  event: string,
  payload: Record<string, unknown>,
): AgentTurnRecord {
  if (event === 'turn_start') return { ...turn, streaming: true };
  if (event === 'delta') {
    const channel = String(payload.channel ?? 'content');
    const chunk = String(payload.text ?? '');
    const rawChunk = readStr(payload, 'raw_text') ?? '';
    return {
      ...turn,
      reasoning_content: channel === 'think' ? `${turn.reasoning_content}${chunk}` : turn.reasoning_content,
      content: channel === 'content' ? `${turn.content}${chunk}` : turn.content,
      raw_text: rawChunk ? `${turn.raw_text}${rawChunk}` : turn.raw_text,
    };
  }
  if (event === 'assistant_turn') {
    return {
      ...turn,
      content: readStr(payload, 'content') ?? turn.content,
      reasoning_content: readStr(payload, 'reasoning_content') ?? turn.reasoning_content,
      raw_text: readStr(payload, 'raw_text') ?? turn.raw_text,
      tool_calls: Array.isArray(payload.tool_calls) ? (payload.tool_calls as ToolCallPayload[]) : turn.tool_calls,
      finish_reason: readStr(payload, 'finish_reason'),
      stats: (payload.stats as GenerationStats | null) ?? turn.stats,
      safety_downgrades: normaliseSafetyDowngrades(payload.safety_downgrades) ?? turn.safety_downgrades,
      streaming: false,
    };
  }
  if (event === 'tool_start' || event === 'tool_result') {
    return applyAgentToolEvent(turn, event, payload);
  }
  return turn;
}

export function applyAgentSseEvent(
  ex: AgentRunExchange,
  event: string,
  payload: Record<string, unknown>,
): AgentRunExchange {
  if (event === 'done') {
    return {
      ...ex,
      done: true,
      aborted: Boolean(payload.aborted),
      summary: {
        turns: Number(payload.turns ?? ex.turns.length),
        tool_calls_count: Number(payload.tool_calls_count ?? 0),
        duplicate_calls: Number(payload.duplicate_calls ?? 0),
        disallowed_calls: Number(payload.disallowed_calls ?? 0),
      },
    };
  }
  if (event === 'error') {
    return { ...ex, done: true, error: String(payload.message ?? 'Agent run error') };
  }
  const turnNum = Number(payload.turn ?? 1);
  return {
    ...ex,
    turns: updateAgentTurn(ex.turns, turnNum, (t) => applyAgentTurnPayload(t, event, payload)),
  };
}

export function parseHarnessTurnEvent(payload: Record<string, unknown>): HarnessLiveTurn {
  return {
    turn: Number(payload.turn ?? 1),
    max_turns: typeof payload.max_turns === 'number' ? payload.max_turns : undefined,
    content: readStr(payload, 'content'),
    reasoning_content: readStr(payload, 'reasoning_content'),
    raw_text: readStr(payload, 'raw_text'),
    tool_calls: Array.isArray(payload.tool_calls)
      ? (payload.tool_calls as HarnessLiveTurn['tool_calls'])
      : undefined,
    tool_results: Array.isArray(payload.tool_results)
      ? (payload.tool_results as HarnessLiveTurn['tool_results'])
      : undefined,
  };
}

export function applyLabDepthEvent(
  run: LoopDepthRun,
  event: string,
  payload: Record<string, unknown>,
): LoopDepthRun {
  if (event === 'depth_start') return { ...run, status: 'running' };
  if (event === 'depth_delta') {
    const channel = String(payload.channel ?? 'content');
    const chunk = String(payload.text ?? '');
    const rawChunk = readStr(payload, 'raw_text') ?? '';
    return {
      ...run,
      status: 'running',
      reasoning_content: channel === 'think' ? `${run.reasoning_content}${chunk}` : run.reasoning_content,
      content: channel === 'content' ? `${run.content}${chunk}` : run.content,
      raw_text: rawChunk ? `${run.raw_text}${rawChunk}` : run.raw_text,
    };
  }
  if (event === 'depth_done') {
    return {
      ...run,
      status: 'done',
      content: readStr(payload, 'content') ?? run.content,
      reasoning_content: readStr(payload, 'reasoning_content') ?? run.reasoning_content,
      raw_text: readStr(payload, 'raw_text') ?? run.raw_text,
      finish_reason: readStr(payload, 'finish_reason'),
      stats: (payload.stats as GenerationStats | null) ?? run.stats,
    };
  }
  return run;
}
