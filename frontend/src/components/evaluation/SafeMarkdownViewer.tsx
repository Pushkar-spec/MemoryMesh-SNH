import React from 'react';
import { Copy, Check } from 'lucide-react';

interface SafeMarkdownViewerProps {
  content: string;
  className?: string;
}

function stripControlAndWhitespace(str: string): string {
  let result = '';
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    // Exclude ASCII control characters (0-31), space (32), and DEL (127)
    if (code > 32 && code !== 127) {
      result += str[i];
    }
  }
  return result;
}

function isSafeUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed) return false;

  // Reject backslashes anywhere (UNC paths, windows path traversal, scheme bypasses)
  if (trimmed.includes('\\')) return false;

  // Reject protocol-relative URLs (e.g. //example.com)
  if (trimmed.startsWith('//')) return false;

  const stripped = stripControlAndWhitespace(trimmed).toLowerCase();

  // Try decoding URI components to catch encoded schemes e.g. %6a%61%76%61...
  let decoded = stripped;
  try {
    decoded = decodeURIComponent(stripped);
  } catch {
    // Malformed URI encoding
  }

  const isDangerous = (str: string) => {
    return (
      str.startsWith('javascript:') ||
      str.startsWith('data:') ||
      str.startsWith('vbscript:') ||
      str.startsWith('file:') ||
      str.startsWith('blob:')
    );
  };

  const cleanDecoded = stripControlAndWhitespace(decoded);
  if (isDangerous(stripped) || isDangerous(cleanDecoded)) {
    return false;
  }

  // Safe root-relative paths (e.g., /docs, /eval)
  if (trimmed.startsWith('/')) return true;

  // Safe fragment links (e.g., #summary, #heading)
  if (trimmed.startsWith('#')) return true;

  // Safe mailto links
  if (stripped.startsWith('mailto:')) return true;

  // Safe absolute HTTP and HTTPS URLs
  if (stripped.startsWith('http://') || stripped.startsWith('https://')) {
    try {
      const parsed = new URL(trimmed);
      return parsed.protocol === 'http:' || parsed.protocol === 'https:';
    } catch {
      return false;
    }
  }

  return false;
}

function renderInline(text: string): React.ReactNode[] {
  // Regex matches:
  // 1. Links: [text](url)
  // 2. Bold: **text**
  // 3. Inline code: `code`
  // 4. Italic: *text* or _text_
  const tokenRegex = /(\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|_[^_]+_)/g;
  const parts = text.split(tokenRegex);

  return parts.map((part, i) => {
    // 1. Links: [label](url)
    if (part.startsWith('[') && part.includes('](') && part.endsWith(')')) {
      const match = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (match) {
        const [, label, url] = match;
        if (isSafeUrl(url)) {
          return (
            <a
              key={i}
              href={url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-indigo-400 hover:text-indigo-300 underline font-medium"
            >
              {label}
            </a>
          );
        }
        // Unsafe URLs remain inert plain text
        return part;
      }
    }

    // 2. Bold: **text**
    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      const inner = part.slice(2, -2);
      if (inner.startsWith('`') && inner.endsWith('`') && inner.length >= 2) {
        return (
          <strong key={i} className="font-semibold text-slate-100">
            <code
              className="px-1.5 py-0.5 rounded bg-slate-800 text-indigo-300 font-mono text-[11px]"
            >
              {inner.slice(1, -1)}
            </code>
          </strong>
        );
      }
      return (
        <strong key={i} className="font-semibold text-slate-100">
          {renderInline(inner)}
        </strong>
      );
    }

    // 3. Code span: `code`
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code
          key={i}
          className="px-1.5 py-0.5 rounded bg-slate-800 text-indigo-300 font-mono text-[11px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    // 4. Italic: *text* or _text_
    if (
      (part.startsWith('*') && part.endsWith('*') && part.length >= 2) ||
      (part.startsWith('_') && part.endsWith('_') && part.length >= 2)
    ) {
      return (
        <em key={i} className="italic text-slate-300">
          {renderInline(part.slice(1, -1))}
        </em>
      );
    }

    // Unescape escaped markdown symbols: \* -> *, \_ -> _, \| -> |
    const unescaped = part.replace(/\\([*_|`[\]()])/g, '$1');
    return unescaped;
  });
}

function splitTableCells(rowStr: string): string[] {
  const cells: string[] = [];
  let current = '';
  let inBacktick = false;
  let i = 0;

  // Trim outer leading/trailing pipes if present
  let trimmed = rowStr.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);

  while (i < trimmed.length) {
    const char = trimmed[i];

    if (char === '\\' && i + 1 < trimmed.length && trimmed[i + 1] === '|') {
      current += '|';
      i += 2;
      continue;
    }

    if (char === '`') {
      inBacktick = !inBacktick;
      current += char;
      i++;
      continue;
    }

    if (char === '|' && !inBacktick) {
      cells.push(current.trim());
      current = '';
      i++;
      continue;
    }

    current += char;
    i++;
  }

  cells.push(current.trim());
  return cells;
}

type TableAlignment = 'left' | 'center' | 'right';

function parseAlignments(delimiterRow: string): TableAlignment[] {
  const cells = splitTableCells(delimiterRow);
  return cells.map((cell) => {
    const trimmed = cell.trim();
    const starts = trimmed.startsWith(':');
    const ends = trimmed.endsWith(':');
    if (starts && ends) return 'center';
    if (ends) return 'right';
    return 'left';
  });
}

interface ListItemDef {
  text: string;
  depth: number;
}

type MarkdownBlock =
  | { type: 'header'; level: number; text: string }
  | { type: 'hr' }
  | { type: 'blockquote'; text: string }
  | { type: 'code'; lines: string[]; lang?: string }
  | {
      type: 'table';
      headers: string[];
      alignments: TableAlignment[];
      rows: string[][];
    }
  | { type: 'ul'; items: ListItemDef[] }
  | { type: 'ol'; items: ListItemDef[] }
  | { type: 'p'; text: string };

function parseMarkdownBlocks(rawText: string): MarkdownBlock[] {
  const lines = rawText.split('\n');
  const blocks: MarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Fenced Code Block
    if (trimmed.startsWith('```')) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      i++;
      blocks.push({ type: 'code', lines: codeLines, lang });
      continue;
    }

    // Headers
    if (trimmed.startsWith('#')) {
      let level = 0;
      while (level < trimmed.length && trimmed[level] === '#') {
        level++;
      }
      const headerText = trimmed.slice(level).trim();
      blocks.push({
        type: 'header',
        level: Math.min(level, 4),
        text: headerText,
      });
      i++;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      blocks.push({ type: 'blockquote', text: quoteLines.join(' ') });
      continue;
    }

    // Horizontal Rule
    if (trimmed === '---' || trimmed === '***' || trimmed === '___') {
      blocks.push({ type: 'hr' });
      i++;
      continue;
    }

    // Table
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      const tableLines: string[] = [];
      while (
        i < lines.length &&
        lines[i].trim().startsWith('|') &&
        lines[i].trim().endsWith('|')
      ) {
        tableLines.push(lines[i].trim());
        i++;
      }
      if (tableLines.length >= 2) {
        const headers = splitTableCells(tableLines[0]);
        const alignments = parseAlignments(tableLines[1]);
        const rows: string[][] = [];
        for (let r = 2; r < tableLines.length; r++) {
          rows.push(splitTableCells(tableLines[r]));
        }
        blocks.push({ type: 'table', headers, alignments, rows });
      }
      continue;
    }

    // Unordered List with visual margin-left indentation based on depth.
    // Note: Emits <li> elements with calculated margins; does not emit nested <ul>/<ol> trees.
    if (/^\s*[-*]\s+/.test(line)) {
      const items: ListItemDef[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const currentLine = lines[i];
        const leadingSpaces = currentLine.match(/^\s*/)?.[0].length || 0;
        const depth = Math.floor(leadingSpaces / 2);
        const itemText = currentLine.trim().replace(/^[-*]\s+/, '').trim();
        items.push({ text: itemText, depth });
        i++;
      }
      blocks.push({ type: 'ul', items });
      continue;
    }

    // Ordered List with visual margin-left indentation based on depth.
    // Note: Emits <li> elements with calculated margins; does not emit nested <ul>/<ol> trees.
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: ListItemDef[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const currentLine = lines[i];
        const leadingSpaces = currentLine.match(/^\s*/)?.[0].length || 0;
        const depth = Math.floor(leadingSpaces / 2);
        const itemText = currentLine.trim().replace(/^\d+\.\s+/, '').trim();
        items.push({ text: itemText, depth });
        i++;
      }
      blocks.push({ type: 'ol', items });
      continue;
    }

    // Paragraph
    blocks.push({ type: 'p', text: trimmed });
    i++;
  }

  return blocks;
}

function CodeBlock({
  lines,
  lang,
}: {
  lines: string[];
  lang?: string;
}): React.JSX.Element {
  const [copied, setCopied] = React.useState(false);
  const timeoutRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);
  const codeText = lines.join('\n');

  React.useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, []);

  const handleCopy = () => {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard.writeText(codeText).then(() => {
        setCopied(true);
        if (timeoutRef.current) {
          clearTimeout(timeoutRef.current);
        }
        timeoutRef.current = setTimeout(() => {
          setCopied(false);
        }, 2000);
      }).catch(() => {});
    }
  };

  return (
    <div className="relative group my-2">
      {lang && (
        <span
          className={
            'absolute right-12 top-2 text-[10px] uppercase font-mono ' +
            'text-slate-500 select-none'
          }
        >
          {lang}
        </span>
      )}
      <button
        type="button"
        onClick={handleCopy}
        aria-label="Copy code block"
        className={
          'absolute right-2 top-2 p-1 rounded bg-slate-800/80 hover:bg-slate-700 ' +
          'text-slate-300 transition opacity-80 group-hover:opacity-100'
        }
      >
        {copied ? (
          <Check className="w-3.5 h-3.5 text-emerald-400" />
        ) : (
          <Copy className="w-3.5 h-3.5 text-slate-400" />
        )}
      </button>
      <pre
        className={
          'p-3 pr-20 rounded-lg bg-slate-950 border border-slate-800 ' +
          'font-mono text-[11px] text-slate-300 overflow-x-auto'
        }
      >
        <code>{codeText}</code>
      </pre>
    </div>
  );
}

export function SafeMarkdownViewer({
  content,
  className = '',
}: SafeMarkdownViewerProps): React.JSX.Element {
  const blocks = React.useMemo(() => parseMarkdownBlocks(content), [content]);

  return (
    <div
      className={
        `space-y-3 text-xs text-slate-300 leading-relaxed ${className}`
      }
    >
      {blocks.map((block, idx) => {
        switch (block.type) {
          case 'header': {
            if (block.level === 1) {
              return (
                <h1
                  key={idx}
                  className={
                    'text-base font-bold text-white border-b border-slate-800 ' +
                    'pb-2 mt-6 first:mt-0'
                  }
                >
                  {renderInline(block.text)}
                </h1>
              );
            }
            if (block.level === 2) {
              return (
                <h2
                  key={idx}
                  className={
                    'text-sm font-bold text-slate-100 border-b border-slate-800/60 ' +
                    'pb-1 mt-5'
                  }
                >
                  {renderInline(block.text)}
                </h2>
              );
            }
            if (block.level === 3) {
              return (
                <h3
                  key={idx}
                  className="text-xs font-semibold text-indigo-300 mt-4"
                >
                  {renderInline(block.text)}
                </h3>
              );
            }
            return (
              <h4
                key={idx}
                className="text-xs font-semibold text-slate-200 mt-3"
              >
                {renderInline(block.text)}
              </h4>
            );
          }
          case 'blockquote':
            return (
              <blockquote
                key={idx}
                className={
                  'border-l-2 border-indigo-500/80 pl-3.5 py-1.5 my-2.5 ' +
                  'text-slate-300 italic bg-indigo-950/20 rounded-r'
                }
              >
                {renderInline(block.text)}
              </blockquote>
            );
          case 'hr':
            return <hr key={idx} className="border-slate-800 my-4" />;
          case 'code':
            return (
              <CodeBlock
                key={idx}
                lines={block.lines}
                lang={block.lang}
              />
            );
          case 'table':
            return (
              <div
                key={idx}
                className={
                  'overflow-x-auto my-3 rounded-lg border border-slate-800 ' +
                  'bg-slate-950/40'
                }
              >
                <table className="w-full text-xs">
                  <thead
                    className={
                      'bg-slate-950/80 border-b border-slate-800 ' +
                      'text-slate-400 font-medium'
                    }
                  >
                    <tr>
                      {block.headers.map((h, hIdx) => {
                        const align = block.alignments[hIdx] || 'left';
                        const alignClass =
                          align === 'center'
                            ? 'text-center'
                            : align === 'right'
                            ? 'text-right'
                            : 'text-left';
                        return (
                          <th
                            key={hIdx}
                            className={`py-2.5 px-3 whitespace-nowrap ${alignClass}`}
                          >
                            {renderInline(h)}
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {block.rows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-800/20">
                        {row.map((cell, cIdx) => {
                          const align = block.alignments[cIdx] || 'left';
                          const alignClass =
                            align === 'center'
                              ? 'text-center'
                              : align === 'right'
                              ? 'text-right'
                              : 'text-left';
                          return (
                            <td
                              key={cIdx}
                              className={`py-2 px-3 whitespace-nowrap ${alignClass}`}
                            >
                              {renderInline(cell)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case 'ul':
            return (
              <ul
                key={idx}
                className="list-disc list-inside space-y-1 text-slate-300 my-2"
              >
                {block.items.map((item, iIdx) => (
                  <li
                    key={iIdx}
                    style={{ marginLeft: `${item.depth * 1.25}rem` }}
                  >
                    {renderInline(item.text)}
                  </li>
                ))}
              </ul>
            );
          case 'ol':
            return (
              <ol
                key={idx}
                className={
                  'list-decimal list-inside space-y-1 text-slate-300 my-2'
                }
              >
                {block.items.map((item, iIdx) => (
                  <li
                    key={iIdx}
                    style={{ marginLeft: `${item.depth * 1.25}rem` }}
                  >
                    {renderInline(item.text)}
                  </li>
                ))}
              </ol>
            );
          case 'p':
            return (
              <p key={idx} className="text-slate-300 leading-relaxed my-1.5">
                {renderInline(block.text)}
              </p>
            );
        }
      })}
    </div>
  );
}
