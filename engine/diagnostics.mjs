import { t } from './i18n.mjs';
// Rust/Elm-inspired diagnostics for Kyn core: multi-line context code frames,
// color-aware output, Levenshtein "did you mean" hints, and error-code tips.
// Respects NO_COLOR, FORCE_COLOR, TERM=dumb and preserves `file:line:column`.

export class KynError extends Error {
  constructor(code, message, span = null) {
    super(message);
    this.name = 'KynError';
    this.code = code;
    this.span = span;
    this.frames = [];
    this.suggestions = [];
  }
}

export function levenshtein(a, b) {
  if (a === b) return 0;
  const s = String(a).slice(0, 64);
  const strB = String(b).slice(0, 64);
  if (!s.length) return strB.length;
  if (!strB.length) return s.length;
  let prev = Array.from({ length: strB.length + 1 }, (_, i) => i);
  let curr = new Array(strB.length + 1);
  for (let i = 1; i <= s.length; i++) {
    curr[0] = i;
    for (let j = 1; j <= strB.length; j++) {
      curr[j] = Math.min(
        prev[j] + 1,
        curr[j - 1] + 1,
        prev[j - 1] + (s[i - 1] === strB[j - 1] ? 0 : 1),
      );
    }
    [prev, curr] = [curr, prev];
  }
  return prev[strB.length];
}

export function suggest(name, candidates, limit = 3) {
  if (typeof name !== 'string' || !Array.isArray(candidates) || !candidates.length) return [];
  const scored = candidates
    .filter((c) => typeof c === 'string' && c !== name)
    .map((c) => ({ c, d: levenshtein(name, c), prefix: c.startsWith(name) || name.startsWith(c) ? 0 : 1 }))
    .filter((x) => x.d <= Math.max(2, Math.floor(Math.max(name.length, x.c.length) / 2)))
    .sort((a, b) => a.prefix - b.prefix || a.d - b.d || a.c.localeCompare(b.c, 'en'));
  return scored.slice(0, limit).map((x) => x.c);
}

function useColor(options) {
  if (options?.color === true) return true;
  if (options?.color === false) return false;
  if (typeof process === 'undefined' || !process) return false;
  const env = process.env || {};
  if (env.NO_COLOR !== undefined && env.NO_COLOR !== '') return false;
  if (env.FORCE_COLOR === '1' || env.FORCE_COLOR === 'true') return true;
  if (env.TERM === 'dumb') return false;
  return Boolean(process.stdout?.isTTY);
}

const C = {
  reset: '\u001b[0m',
  red: '\u001b[31m',
  bold: '\u001b[1m',
  dim: '\u001b[2m',
  cyan: '\u001b[36m',
  yellow: '\u001b[33m',
};

function automaticTip(code, message) {
  if (code === 'E_INDENT') return t('diag.tip_indent');
  if (code === 'E_STEP_LIMIT') return t('diag.tip_step_limit');
  if (code === 'E_MEMORY_LIMIT') return t('diag.tip_memory_limit');
  if (code === 'E_RECURSION_LIMIT') return t('diag.tip_frame_limit');
  if (code === 'E_SANDBOX') return t('diag.tip_sandbox');
  if (code === 'E_WASM') return t('diag.tip_wasm');
  if (code === 'NameError' || /name '[^']+' is not defined/u.test(String(message ?? ''))) {
    return t('diag.tip_name');
  }
  return null;
}

export function formatDiagnostic(error, source = '', options = {}) {
  const span = error.span;
  const color = useColor(options);
  const w = (code, text) => (color ? `${code}${text}${C.reset}` : text);
  const location = span ? `${span.filename}:${span.line}:${span.column}` : '<runtime>';
  const codeLabel = error.code ?? error.name ?? 'E_RUNTIME';
  const lines = [`${w(C.bold, location)} [${w(C.red, codeLabel)}] ${error.message}`];

  if (span && source && options.showSource !== false) {
    const srcLines = String(source).split(/\r?\n/u);
    const lineNo = span.line;
    const text = srcLines[lineNo - 1];
    if (text !== undefined) {
      const gutterWidth = Math.max(4, String(Math.min(srcLines.length, lineNo + 1)).length);
      const prevText = lineNo > 1 ? srcLines[lineNo - 2] : undefined;
      const nextText = lineNo < srcLines.length ? srcLines[lineNo] : undefined;

      if (prevText !== undefined && options.contextLines !== 0) {
        const prevGutter = String(lineNo - 1).padStart(gutterWidth);
        lines.push(`  ${w(C.dim, `${prevGutter} | ${prevText}`)}`);
      }

      const width = span.endLine === span.line ? Math.max(1, span.endColumn - span.column) : 1;
      const gutter = String(lineNo).padStart(gutterWidth);
      lines.push(`  ${w(C.cyan + C.bold, gutter)} | ${text}`);
      const pad = ' '.repeat(Math.max(0, span.column - 1));
      const caret = w(C.red + C.bold, '^'.repeat(Math.min(width, 80)));
      lines.push(`  ${' '.repeat(gutterWidth)} | ${pad}${caret}`);

      if (nextText !== undefined && options.contextLines !== 0) {
        const nextGutter = String(lineNo + 1).padStart(gutterWidth);
        lines.push(`  ${w(C.dim, `${nextGutter} | ${nextText}`)}`);
      }

      let hints = Array.isArray(error.suggestions) ? [...error.suggestions] : [];
      const nameMatch = /name '([^']+)' is not defined/u.exec(String(error.message ?? ''));
      if (!hints.length && nameMatch) {
        const candidates = Array.isArray(options.knownNames) ? options.knownNames : knownNamesFromSource(source);
        hints = suggest(nameMatch[1], candidates);
      }
      if (hints.length) {
        lines.push(`  ${w(C.cyan, t('diag.hint'))} ${hints.map((h) => `'${h}'`).join(', ')}`);
      }
    }
  }

  const tipText = (options.hint && typeof options.hint === 'string')
    ? options.hint
    : automaticTip(codeLabel, error.message);
  if (tipText) {
    lines.push(`  ${w(C.yellow, t('diag.tip'))} ${tipText}`);
  }

  if (options.showFrames !== false) {
    for (const frame of [...(error.frames ?? [])].reverse()) {
      const at = frame.span;
      lines.push(`  ${t('diag.at')} ${frame.name}${at ? ` (${at.filename}:${at.line}:${at.column})` : ''}`);
    }
  }
  let cause = error.cause;
  let depth = 0;
  while (cause && depth < 3) {
    lines.push(`  ${w(C.dim, t('diag.cause'))} ${cause.message ?? cause}`);
    cause = cause.cause;
    depth++;
  }
  return lines.join('\n');
}

export function knownNamesFromSource(source) {
  if (typeof source !== 'string') return [];
  const names = new Set();
  for (const m of String(source).matchAll(/(?:^|[^\p{L}\p{N}_])([\p{ID_Start}_][\p{ID_Continue}_]*)/gu)) {
    if (m[1].length <= 40) names.add(m[1]);
  }
  return [...names];
}
