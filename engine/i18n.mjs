// Zero-dependency internationalization (i18n) for Kyn core runtime, compiler, WASM, LSP & CLI.
// Default locale is 'en' (English-first). Switch via KYN_LANG=vi, --lang vi, or setLocale('vi').

const MESSAGES = {
  en: {
    'diag.hint': 'Hint:',
    'diag.tip': 'Tip:',
    'diag.at': 'at',
    'diag.cause': 'Caused by:',
    'diag.tip_name': 'Check spelling or define the variable/import before referencing it.',
    'diag.tip_indent': 'Use consistent 4-space indentation (avoid mixing tabs and spaces).',
    'diag.tip_step_limit': 'Increase the budget with --max-steps <N> or check for an infinite loop.',
    'diag.tip_memory_limit': 'Increase the budget with --max-memory <bytes> or reduce container allocations.',
    'diag.tip_frame_limit': 'Increase --max-frames <N> or convert deep recursion into a loop.',
    'diag.tip_sandbox': 'Remove --sandbox if this trusted script requires filesystem, network, or Python bridge access.',
    'diag.tip_wasm': 'Run with the full Kyn VM (`kyn run <file.kyn>`) for dynamic objects, dicts, classes, or async code.',
    'cli.help': (version) => `Kyn ${version} — Independent Polyglot Programming Language (Node.js, Browser & WebAssembly)

  kyn <file.kyn> [-- args...]        Run a Kyn source file or .kbc bytecode
  kyn -c "code" [--check]            Execute inline code
  kyn init [dir]                     Scaffold a new Kyn project with kyn.toml
  kyn check <file.kyn>               Syntax/compile check without executing
  kyn compile <file.kyn> -o <out.kbc>
                                     Compile to portable Kyn bytecode (.kbc)
  kyn run <file.kyn|file.kbc>        Explicitly execute source or bytecode
  kyn build <file.kyn> --target wasm [-o out.wasm]
                                     Compile numeric/loop/array/print subset to WebAssembly (.wasm)
  kyn wasm <file.kyn> [-o out.wasm]  Alias for \`kyn build <file.kyn> --target wasm\`
  kyn dis <file.kyn|file.kbc>        Disassemble bytecode
  kyn tokens|ast <file.kyn>          Emit tokens or AST as JSON
  kyn fmt <file.kyn> [--check] [--write]
                                     Format source (LF, 4-space indent, trailing newline)
  kyn lint <file.kyn> [--json]       Run static syntax, compile & style checks
  kyn test [path]                    Run engine test suite (or Kyn *_test.kyn / test_*.kyn files)
  kyn repl                           Interactive REPL (history + Tab completion)
  kyn lsp                            Language Server (stdio, JSON-RPC)
  kyn bench [--json]                 Run VM benchmark (median of 7 runs after 3 warmups)
  kyn doctor [--json]                Run runtime diagnostics
  kyn info                           Print version/capability metadata (JSON)
  kyn version                        Print version (alias --version)

  --lang <en|vi>      Diagnostic & CLI language (default: en, or KYN_LANG env)
  --max-steps N       Opcode step budget per run (default 10000000)
  --max-frames N      Max call stack depth (default 256)
  --max-memory N      VM memory budget in bytes (default 134217728 = 128MB)
  --sandbox           Block filesystem, network, and Python bridge
  --check             Compile without executing
  --opt               Enable constant folding & peephole optimization
  --json              Emit JSON output for bench/doctor/lint
  --version           Print engine version

REPL commands: :help, :clear, :info, :quit.
Optional Python/AI Bridge: python -m kyn <file.kyn>`,
    'cli.missing_value': (flag) => `Missing value for ${flag}.`,
    'cli.invalid_positive_int': (flag) => `${flag} requires a positive safe integer.`,
    'cli.invalid_lang': (val) => `Unsupported language '${val}'. Use 'en' or 'vi'.`,
    'cli.unknown_option': (arg) => `Unknown option: ${arg}. Run --help for usage.`,
    'cli.missing_file': 'Source file required. Run --help for usage.',
    'cli.args_after_sep': 'Program arguments must be placed after --.',
    'cli.combine_c_file': 'Cannot combine -c with a source file.',
    'cli.compile_needs_o': 'compile requires -o <file.kbc>.',
    'cli.no_overwrite_source': 'Cannot overwrite source file with bytecode output.',
    'cli.unsupported_target': (target) => `Unsupported build target: ${target}.`,
    'cli.valid': (file) => `Valid: ${file}`,
    'cli.lint_ok': (file) => `Lint OK: ${file}`,
    'cli.wrote_bytecode': (out) => `Wrote bytecode: ${out}`,
    'cli.built_wasm': (out, bytes) => `Built WASM: ${out} (${bytes} bytes)`,
    'cli.formatted': (dest) => `Formatted: ${dest}`,
    'cli.unchanged': (dest) => `Already formatted: ${dest}`,
    'cli.style_ok': (file) => `Style OK: ${file}`,
    'cli.init_created': (dir) => `Initialized Kyn project in ${dir} (kyn.toml, main.kyn)`,
    'cli.init_exists': (file) => `Refusing to overwrite existing ${file}.`,
    'vm.step_limit': (limit) => `Execution step limit exceeded (${limit} steps).`,
    'vm.frame_limit': (limit) => `Maximum call stack depth exceeded (${limit} frames).`,
    'vm.memory_limit': (used, limit) => `VM memory limit exceeded (${used} > ${limit} bytes).`,
    'vm.const_reassign': (name) => `Cannot reassign constant '${name}'.`,
    'vm.sandbox_blocked': (feature) => `PermissionError: '${feature}' is disabled in --sandbox mode.`,
    'wasm.empty_module': 'At least one function or statement is required to compile to WASM.',
    'wasm.pos_params_only': 'WASM emitter currently supports positional parameters only.',
    'wasm.unsupported_literal': (t) => `WASM emitter supports integer, float, and boolean literals in expressions (got ${t}). Hint: use strings inside in(...) / print(...).`,
    'wasm.unassigned_local': (name) => `Local variable '${name}' must be assigned before use in WASM.`,
    'wasm.unsupported_unary': (op) => `Unary operator '${op}' is not supported in WASM.`,
    'wasm.unsupported_binary': (op) => `Binary operator '${op}' is not supported in WASM.`,
    'wasm.unsupported_compare': (op) => `Comparison operator '${op}' is not supported in WASM.`,
    'wasm.single_compare_only': 'WASM emitter supports single comparisons only (e.g. a < b).',
    'wasm.undefined_call': (name) => `Function '${name}' is not defined in this WASM module.`,
    'wasm.unsupported_expr': (type) => `Expression '${type}' is not supported in WASM. Hint: run with Kyn VM instead of --target wasm.`,
    'wasm.single_assign_only': 'WASM emitter supports single-variable assignment only.',
    'wasm.for_range_only': 'WASM for-loops currently support `for i in range(...)` only.',
    'wasm.range_arity': 'WASM range() supports 1 or 2 arguments.',
    'wasm.break_outside_loop': 'break used outside a loop.',
    'wasm.continue_outside_loop': 'continue used outside a loop.',
    'wasm.unsupported_stmt': (type) => `Statement '${type}' is not supported in WASM. Hint: run with Kyn VM instead of --target wasm.`,
    'import.not_found': (name) => `Module '${name}' not found.`,
    'import.sandbox_url': (spec) => `PermissionError: external/JS import '${spec}' is blocked in --sandbox mode.`,
  },
  vi: {
    'diag.hint': 'Gợi ý:',
    'diag.tip': 'Mẹo:',
    'diag.at': 'tại',
    'diag.cause': 'Nguyên nhân:',
    'diag.tip_name': 'Kiểm tra chính tả hoặc khai báo biến/import trước khi sử dụng.',
    'diag.tip_indent': 'Dùng thụt lề 4 khoảng trắng nhất quán (tránh trộn Tab và Space).',
    'diag.tip_step_limit': 'Tăng giới hạn bằng --max-steps <N> hoặc kiểm tra vòng lặp vô hạn.',
    'diag.tip_memory_limit': 'Tăng giới hạn bằng --max-memory <bytes> hoặc giảm cấp phát bộ nhớ.',
    'diag.tip_frame_limit': 'Tăng --max-frames <N> hoặc chuyển đệ quy sâu sang vòng lặp.',
    'diag.tip_sandbox': 'Bỏ cờ --sandbox nếu script tin cậy cần đọc/ghi tệp, mạng hoặc Python bridge.',
    'diag.tip_wasm': 'Chạy bằng Kyn VM đầy đủ (`kyn run <tệp.kyn>`) cho dict, class, hoặc mã bất đồng bộ.',
    'cli.help': (version) => `Kyn ${version} — Ngôn ngữ lập trình độc lập đa ngữ (Node.js, Trình duyệt & WebAssembly)

  kyn <tệp.kyn> [-- đối_số...]    Chạy tệp nguồn hoặc bytecode .kbc
  kyn -c "mã nguồn" [--check]       Chạy mã trực tiếp
  kyn init [thư_mục]                Khởi tạo dự án Kyn mới kèm kyn.toml
  kyn check <tệp.kyn>               Chỉ kiểm tra cú pháp, không thực thi
  kyn compile <tệp.kyn> -o <tệp.kbc>
                                    Biên dịch sang bytecode .kbc
  kyn run <tệp.kyn|tệp.kbc>         Chạy rõ ràng (tương đương mặc định)
  kyn build <tệp.kyn> --target wasm [-o out.wasm]
                                    Biên dịch tập con sang WebAssembly (.wasm)
  kyn wasm <tệp.kyn> [-o out.wasm]  Alias cho \`kyn build <tệp.kyn> --target wasm\`
  kyn dis <tệp.kyn|tệp.kbc>         Disassemble bytecode ra màn hình
  kyn tokens|ast <tệp.kyn>          Xuất tokens/AST dạng JSON
  kyn fmt <tệp.kyn> [--check] [--write]
                                    Định dạng nhẹ (LF, 4 spaces, newline cuối)
  kyn lint <tệp.kyn> [--json]       Kiểm tra tĩnh cú pháp, biên dịch và style
  kyn test [đường_dẫn]              Chạy bộ test engine (hoặc tệp *_test.kyn / test_*.kyn)
  kyn repl                          REPL tương tác (lịch sử + Tab completion)
  kyn lsp                           Máy chủ ngôn ngữ (stdio, JSON-RPC)
  kyn bench [--json]                Benchmark VM (trung vị, 3 warmups + 7 samples)
  kyn doctor [--json]               Chẩn đoán lõi (Node, compile, artifact)
  kyn info                          Thông tin phiên bản/tính năng (JSON)
  kyn version                       In phiên bản (alias --version)

  --lang <en|vi>      Ngôn ngữ chẩn đoán & CLI (mặc định: en, hoặc KYN_LANG)
  --max-steps N       Ngân sách opcode mỗi lần chạy (mặc định 10000000)
  --max-frames N      Giới hạn lời gọi lồng nhau (mặc định 256)
  --max-memory N      Giới hạn bộ nhớ VM tính theo byte (mặc định 134217728 = 128MB)
  --sandbox           Chặn truy cập tệp, mạng và Python bridge
  --check             Biên dịch nhưng không thực thi
  --opt               Gấp hằng số + tối ưu Peephole bytecode
  --json              Xuất JSON cho bench/doctor/lint
  --version           Phiên bản lõi

REPL: :help xem lệnh, :clear xóa màn hình, :info thông tin, :quit thoát.
Bridge Python/AI tùy chọn: python -m kyn <tệp.kyn>`,
    'cli.missing_value': (flag) => `Thiếu giá trị cho ${flag}.`,
    'cli.invalid_positive_int': (flag) => `${flag} cần số nguyên dương an toàn.`,
    'cli.invalid_lang': (val) => `Không hỗ trợ ngôn ngữ '${val}'. Dùng 'en' hoặc 'vi'.`,
    'cli.unknown_option': (arg) => `Tùy chọn không xác định: ${arg}. Dùng --help để xem cách chạy.`,
    'cli.missing_file': 'Cần chỉ định tệp nguồn. Dùng --help để xem cách chạy.',
    'cli.args_after_sep': 'Đối số chương trình phải đặt sau --.',
    'cli.combine_c_file': 'Không thể kết hợp -c với tệp nguồn.',
    'cli.compile_needs_o': 'compile yêu cầu -o <tệp.kbc>.',
    'cli.no_overwrite_source': 'Không ghi bytecode đè lên tệp nguồn.',
    'cli.unsupported_target': (target) => `Target không hỗ trợ: ${target}.`,
    'cli.valid': (file) => `Hợp lệ: ${file}`,
    'cli.lint_ok': (file) => `Lint đạt chuẩn: ${file}`,
    'cli.wrote_bytecode': (out) => `Đã ghi bytecode: ${out}`,
    'cli.built_wasm': (out, bytes) => `Đã build WASM: ${out} (${bytes} bytes)`,
    'cli.formatted': (dest) => `Đã định dạng: ${dest}`,
    'cli.unchanged': (dest) => `Đã chuẩn, không đổi: ${dest}`,
    'cli.style_ok': (file) => `Chuẩn: ${file}`,
    'cli.init_created': (dir) => `Đã khởi tạo dự án Kyn tại ${dir} (kyn.toml, main.kyn)`,
    'cli.init_exists': (file) => `Không ghi đè tệp đã tồn tại: ${file}.`,
    'vm.step_limit': (limit) => `Vượt ngân sách bước thực thi (${limit} bước).`,
    'vm.frame_limit': (limit) => `Vượt giới hạn đệ quy ngăn xếp (${limit} khung).`,
    'vm.memory_limit': (used, limit) => `Vượt giới hạn bộ nhớ VM (${used} > ${limit} bytes).`,
    'vm.const_reassign': (name) => `Không thể gán lại hằng số '${name}'.`,
    'vm.sandbox_blocked': (feature) => `PermissionError: '${feature}' bị chặn trong chế độ --sandbox.`,
    'wasm.empty_module': 'Cần ít nhất một hàm hoặc câu lệnh để biên dịch sang WASM.',
    'wasm.pos_params_only': 'WASM emitter chỉ hỗ trợ tham số vị trí.',
    'wasm.unsupported_literal': (t) => `WASM emitter chỉ hỗ trợ số nguyên/thực/boolean trong biểu thức (gặp ${t}). Gợi ý: chuỗi dùng trực tiếp trong in(...) / print(...).`,
    'wasm.unassigned_local': (name) => `Biến cục bộ '${name}' chưa được gán trước khi dùng trong WASM.`,
    'wasm.unsupported_unary': (op) => `Toán tử một ngôi '${op}' chưa hỗ trợ trong WASM.`,
    'wasm.unsupported_binary': (op) => `Toán tử '${op}' chưa hỗ trợ trong WASM.`,
    'wasm.unsupported_compare': (op) => `Phép so sánh '${op}' chưa hỗ trợ trong WASM.`,
    'wasm.single_compare_only': 'WASM chỉ hỗ trợ so sánh đơn.',
    'wasm.undefined_call': (name) => `Hàm '${name}' chưa được định nghĩa trong module WASM.`,
    'wasm.unsupported_expr': (type) => `Biểu thức '${type}' chưa hỗ trợ trong WASM. Gợi ý: chạy bằng Kyn VM thay vì --target wasm.`,
    'wasm.single_assign_only': 'WASM chỉ hỗ trợ gán biến đơn.',
    'wasm.for_range_only': 'WASM for-loop chỉ hỗ trợ dạng `for i in range(...)`.',
    'wasm.range_arity': 'WASM range() hỗ trợ 1 hoặc 2 đối số.',
    'wasm.break_outside_loop': 'break ngoài vòng lặp.',
    'wasm.continue_outside_loop': 'continue ngoài vòng lặp.',
    'wasm.unsupported_stmt': (type) => `Câu lệnh '${type}' chưa hỗ trợ trong WASM. Gợi ý: chạy bằng Kyn VM thay vì --target wasm.`,
    'import.not_found': (name) => `Không tìm thấy module '${name}'.`,
    'import.sandbox_url': (spec) => `PermissionError: import ngoài/JS '${spec}' bị chặn trong chế độ --sandbox.`,
  },
};

let overrideLocale = null;

export function getLocale() {
  if (overrideLocale) return overrideLocale;
  const envLang = typeof process !== 'undefined' ? process.env?.KYN_LANG : '';
  return envLang && envLang.toLowerCase().startsWith('vi') ? 'vi' : 'en';
}

export function setLocale(locale) {
  if (locale == null) {
    overrideLocale = null;
    return getLocale();
  }
  const norm = String(locale).toLowerCase().trim();
  if (norm !== 'en' && norm !== 'vi') {
    throw new Error(`Unsupported locale: ${locale}`);
  }
  overrideLocale = norm;
  return overrideLocale;
}

export function t(key, ...args) {
  const loc = getLocale();
  const table = MESSAGES[loc] || MESSAGES.en;
  const entry = table[key] ?? MESSAGES.en[key];
  if (typeof entry === 'function') return entry(...args);
  return entry ?? key;
}
