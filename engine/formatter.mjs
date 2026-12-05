// Formatter nhẹ an toàn cho mã nguồn Kyn (1.0.0).
// Chỉ chuẩn hoá không phá vỡ ngữ nghĩa hay phá chuỗi/comment:
// - chuẩn hoá LF, tab đầu dòng -> 4 spaces, trim trailing whitespace,
// - tối đa 1 dòng trống liên tiếp (gom 3+ newline thành 2),
// - đảm bảo đúng 1 newline cuối file (file rỗng giữ rỗng).
// Idempotent: format(format(x)) === format(x).
// Formatter đầy đủ kiểu black (reflow biểu thức, quote...) nằm ở bridge Python
// (`python -m kyn fmt`); lõi Node dùng formatter nhẹ này cho `kyn fmt` + LSP.

export function formatSource(source) {
  if (typeof source !== 'string') throw new TypeError('formatSource cần chuỗi nguồn.');
  if (source === '') return '';
  const normalized = source.replace(/\r\n?/gu, '\n');
  const lines = normalized.split('\n');
  // Bỏ newline cuối của split (file kết thúc \n sẽ tạo phần tử rỗng cuối)
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  const out = [];
  let blankRun = 0;
  for (const raw of lines) {
    const indentMatch = raw.match(/^[ \t]*/u);
    const indent = indentMatch ? indentMatch[0] : '';
    const expandedIndent = indent.replace(/\t/gu, '    ');
    const rest = raw.slice(indent.length);
    const trimmed = (expandedIndent + rest).replace(/[ \t]+$/u, '');
    if (trimmed === '') {
      blankRun++;
      if (blankRun <= 1) out.push('');
      continue;
    }
    blankRun = 0;
    out.push(trimmed);
  }
  return out.join('\n') + '\n';
}

// Kiểm tra style nhẹ (dùng cho `fmt --check` và LSP formatting).
export function checkStyle(source) {
  const issues = [];
  if (typeof source !== 'string') return issues;
  if (source.includes('\r')) issues.push('Dùng LF cho cuối dòng (hiện có CRLF/CR).');
  const lines = source.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].replace(/\r$/u, '');
    if (/^[ \t]*\t/u.test(line) || /^\t/u.test(line)) issues.push(`Dòng ${i + 1}: dùng tab để thụt đầu dòng (hãy dùng 4 spaces).`);
    if (/[ \t]+$/u.test(line)) issues.push(`Dòng ${i + 1}: khoảng trắng cuối dòng.`);
  }
  if (source !== '' && !source.endsWith('\n')) issues.push('Thiếu newline cuối file.');
  return issues;
}
