import { Fragment, type ReactNode } from 'react';
import { CopyButton } from './CopyButton';

type Block =
  | { type: 'code'; lang: string; content: string }
  | { type: 'heading'; level: number; text: string }
  | { type: 'blockquote'; lines: string[] }
  | { type: 'list'; ordered: boolean; items: string[] }
  | { type: 'table'; headers: string[]; rows: string[][] }
  | { type: 'hr' }
  | { type: 'paragraph'; text: string };

const INLINE_PATTERN = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;

function isTableSeparator(line: string): boolean {
  return /^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(line.trim());
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

function consumeCodeBlock(lines: string[], start: number): { block: Block; next: number } {
  const lang = lines[start].trim().slice(3).trim();
  const body: string[] = [];
  let i = start + 1;
  while (i < lines.length && !lines[i].trim().startsWith('```')) {
    body.push(lines[i]);
    i += 1;
  }
  return {
    block: { type: 'code', lang, content: body.join('\n') },
    next: i < lines.length ? i + 1 : i,
  };
}

function consumeTable(lines: string[], start: number): { block: Block; next: number } {
  const headers = splitTableRow(lines[start]);
  const rows: string[][] = [];
  let i = start + 2;
  while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
    rows.push(splitTableRow(lines[i]));
    i += 1;
  }
  return { block: { type: 'table', headers, rows }, next: i };
}

function consumeList(lines: string[], start: number, ordered: boolean): { block: Block; next: number } {
  const regex = ordered ? /^\s*\d+\.\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/;
  const items: string[] = [];
  let i = start;
  while (i < lines.length) {
    const match = lines[i].match(regex);
    if (!match) break;
    items.push(match[1]);
    i += 1;
  }
  return { block: { type: 'list', ordered, items }, next: i };
}

function consumeBlockquote(lines: string[], start: number): { block: Block; next: number } {
  const quoted: string[] = [];
  let i = start;
  while (i < lines.length && lines[i].trim().startsWith('>')) {
    quoted.push(lines[i].trim().replace(/^>\s?/, ''));
    i += 1;
  }
  return { block: { type: 'blockquote', lines: quoted }, next: i };
}

function isSpecialLine(lines: string[], i: number): boolean {
  const line = lines[i];
  const trimmed = line.trim();
  if (!trimmed) return true;
  if (trimmed.startsWith('```') || /^#{1,6}\s+/.test(trimmed) || /^[-*_]{3,}$/.test(trimmed)) return true;
  if (trimmed.startsWith('>') || /^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) return true;
  return line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]);
}

function parseSingleBlock(lines: string[], i: number): { block: Block; next: number } {
  const line = lines[i];
  const trimmed = line.trim();

  if (trimmed.startsWith('```')) return consumeCodeBlock(lines, i);
  const heading = trimmed.match(/^(#{1,6})\s+(.*)$/);
  if (heading) return { block: { type: 'heading', level: heading[1].length, text: heading[2] }, next: i + 1 };
  if (/^[-*_]{3,}$/.test(trimmed)) return { block: { type: 'hr' }, next: i + 1 };
  if (line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) return consumeTable(lines, i);
  if (trimmed.startsWith('>')) return consumeBlockquote(lines, i);
  if (/^\s*[-*+]\s+/.test(line)) return consumeList(lines, i, false);
  if (/^\s*\d+\.\s+/.test(line)) return consumeList(lines, i, true);

  const para: string[] = [line];
  let next = i + 1;
  while (next < lines.length && !isSpecialLine(lines, next)) {
    para.push(lines[next]);
    next += 1;
  }
  return { block: { type: 'paragraph', text: para.join('\n') }, next };
}

function parseMarkdownBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n/g, '\n').split('\n');
  const blocks: Block[] = [];
  let i = 0;

  while (i < lines.length) {
    if (!lines[i].trim()) {
      i += 1;
      continue;
    }
    const parsed = parseSingleBlock(lines, i);
    blocks.push(parsed.block);
    i = parsed.next;
  }
  return blocks;
}

function renderInlineToken(token: string, key: number): ReactNode {
  if (token.startsWith('`') && token.endsWith('`')) {
    return (
      <code
        key={key}
        className="rounded px-1.5 py-0.5 text-[0.86em] font-mono bg-[var(--bg-code)] border border-[var(--border-subtle)] text-[var(--text-primary)]"
      >
        {token.slice(1, -1)}
      </code>
    );
  }
  if (token.startsWith('**') && token.endsWith('**')) {
    return <strong key={key} className="font-semibold text-[var(--text-primary)]">{token.slice(2, -2)}</strong>;
  }
  if (token.startsWith('*') && token.endsWith('*')) {
    return <em key={key}>{token.slice(1, -1)}</em>;
  }
  const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
  if (linkMatch) {
    const [, label, href] = linkMatch;
    if (/^https?:\/\//i.test(href)) {
      return (
        <a
          key={key}
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-[var(--border-strong)] underline-offset-2 text-[var(--accent)] hover:text-[var(--accent-hover)]"
        >
          {label}
        </a>
      );
    }
    return <span key={key}>{label}</span>;
  }
  return <Fragment key={key}>{token}</Fragment>;
}

function renderInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let cursor = 0;
  let key = 0;
  for (const match of text.matchAll(INLINE_PATTERN)) {
    const idx = match.index ?? 0;
    if (idx > cursor) nodes.push(<Fragment key={key++}>{text.slice(cursor, idx)}</Fragment>);
    nodes.push(renderInlineToken(match[0], key++));
    cursor = idx + match[0].length;
  }
  if (cursor < text.length) nodes.push(<Fragment key={key++}>{text.slice(cursor)}</Fragment>);
  return nodes;
}

function renderHeading(level: number, text: string, idx: number): ReactNode {
  const sizes: Record<number, string> = {
    1: 'text-xl font-semibold mt-5 mb-2',
    2: 'text-lg font-semibold mt-4 mb-2',
    3: 'text-base font-semibold mt-3.5 mb-1.5',
    4: 'text-sm font-semibold mt-3 mb-1',
  };
  return (
    <div key={idx} className={`${sizes[level] ?? sizes[4]} text-[var(--text-primary)]`}>
      {renderInline(text)}
    </div>
  );
}

function renderBlock(block: Block, idx: number): ReactNode {
  if (block.type === 'code') {
    return (
      <div
        key={idx}
        className="my-3 overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-code)]"
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3.5 py-1.5 text-xs text-[var(--text-secondary)]">
          <span className="font-mono lowercase">{block.lang || 'text'}</span>
          <CopyButton text={block.content} label="Copy" />
        </div>
        <pre className="overflow-x-auto p-3.5 text-[13px] leading-relaxed font-mono text-[var(--text-primary)]">
          <code>{block.content}</code>
        </pre>
      </div>
    );
  }
  if (block.type === 'heading') return renderHeading(block.level, block.text, idx);
  if (block.type === 'hr') return <hr key={idx} className="my-4 border-[var(--border-subtle)]" />;
  if (block.type === 'blockquote') {
    return (
      <blockquote
        key={idx}
        className="my-2.5 border-l-2 border-[var(--border-strong)] pl-3.5 text-[var(--text-secondary)] italic"
      >
        {block.lines.map((line, i) => (
          <p key={i} className="my-1">{renderInline(line)}</p>
        ))}
      </blockquote>
    );
  }
  if (block.type === 'list') {
    const ListTag = block.ordered ? 'ol' : 'ul';
    return (
      <ListTag
        key={idx}
        className={`my-2 space-y-1 pl-5 ${block.ordered ? 'list-decimal' : 'list-disc'}`}
      >
        {block.items.map((item, i) => (
          <li key={i} className="leading-relaxed">{renderInline(item)}</li>
        ))}
      </ListTag>
    );
  }
  if (block.type === 'table') {
    return (
      <div key={idx} className="my-3 overflow-x-auto rounded-lg border border-[var(--border-subtle)]">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-alt)]">
              {block.headers.map((header, i) => (
                <th key={i} className="px-3 py-2 font-medium text-[var(--text-primary)]">
                  {renderInline(header)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row, r) => (
              <tr key={r} className="border-b border-[var(--border-subtle)] last:border-b-0">
                {row.map((cell, c) => (
                  <td key={c} className="px-3 py-2 text-[var(--text-secondary)]">
                    {renderInline(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <p key={idx} className="my-2 whitespace-pre-wrap leading-relaxed first:mt-0 last:mb-0">
      {renderInline(block.text)}
    </p>
  );
}

interface MarkdownViewProps {
  content: string;
  className?: string;
}

export function MarkdownView({ content, className = '' }: MarkdownViewProps) {
  if (!content) return null;
  const blocks = parseMarkdownBlocks(content);
  return <div className={`text-[15px] text-[var(--text-primary)] ${className}`}>{blocks.map(renderBlock)}</div>;
}
