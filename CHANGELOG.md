# Changelog

All notable changes to **Kyn** are documented in this file. Version increments follow `+0.0.1` (`1.1.1`, `1.0.1002`, ...).

## [1.1.1] - 2026-12-05

- **Security Fixes (`kyn/sandbox.py`, `engine/stdlib.mjs`, `kyn/ml/nn.py`):** Blocked `string.Formatter` (`vformat`/`get_field`) sandbox escape, enforced subprocess ReDoS probe for callable `re.sub` replacements, closed TOCTOU window in `readFileBounded` via `openSync`/`fstatSync`, and validated `mode` in `kaiming_uniform_`/`kaiming_normal_`.
- **CI & CLI Improvements (Sandbox Staging):** Sanitized `NPM_TOKEN` whitespace/newlines in `publish.yml`, added `ky v -j` (`version --json`) output in `engine/cli.mjs`, and normalized SemVer/PEP 440 versioning (`1.1.1`, incrementing `+0.0.1` with carry `1.0.9 -> 1.1.1`).
- **Clean Unified Release (`1.1.1`):** Synchronized `kyn-engine` (npm), `kyn-lang` (PyPI), VS Code extension (`editors/vscode`), `engine/protocol.mjs`, `kyn/_version.py`, `docs/`, `README.md`, and `README.vi.md` under `MPL-2.0`.
- **Zero-Docker Sandbox Runtime (`engine/`):** Capability-based policy (`fs.read`/`fs.write` with `realpathSync`, SSRF/DNS/CGNAT/IPv6 protection, `pyBridge.allowModules`), deterministic `maxSteps`/`maxFrames`/`maxMemoryBytes`/`maxWallTimeMs` budgets, ReDoS protection, `@wasm` hybrid JIT offload with checked `i64` & fuel metering, and ring-buffer execution trace.
- **Developer Ergonomics (`ky` CLI & VS Code):** Short `ky` binary alias, 1–2 char subcommands (`r`, `s`/`sb`, `w`, `c`, `f`, `l`, `t`, `d`, `b`, `i`, `v`, `h`), `-e`/`--eval`, stdin `-` pipe, human-readable units (`--mem 64m`, `--steps 5m`, `--time 500ms`), and bilingual VS Code snippets.
- **Python Bridge & Security (`kyn/`):** Safe AST sandbox (`execute_sandboxed`), `kyn/cache.py` symlink TOCTOU hardening (`O_NOFOLLOW`), NFD Vietnamese identifier support in `kyn/super_syntax.py`, and single-file `kyn_single.py` / `kyn_single_ml.pyz` distributions.
- **CI/CD & Documentation:** GitHub Actions CI (Node 18/22 + Python 3.10–3.14 + `npm run lint` + `ruff check .`), CodeQL static analysis, Dependabot, GitHub Pages Playground, `.editorconfig`, and `docs/FAQ.md`.
