"""
Cơ chế nạp mô-đun `.kyn` tự động theo chuẩn PEP 451 (`kyn/importer.py`).

Cải tiến trong v5.2.0 (A2):
- Khóa băm bộ nhớ đệm tổ hợp (`compute_composite_cache_hash`) kết hợp tuần tự hóa chuẩn hóa của:
  1. `KynTranspiler.VERSION`
  2. Phiên bản Python hiện hành (`sys.version_info[:2]`)
  3. Dấu vân tay từ điển (`lexicon_fingerprint`)
  4. Dấu vân tay bảng quy tắc ngữ cảnh (`rules_fingerprint`)
  5. Dấu vân tay lá chắn AST (`shield_fingerprint`)
  6. Mã băm SHA-256 của nội dung tệp `.kyn` gốc (`source_sha256`)
- Lưu trữ bản dịch tại `__pycache__/<module>.kyn-<hash>.py` (và đồng bộ `<module>.kyn.py` nếu có)
  với cơ chế ghi nguyên tử (atomic write).
- Đặt `KynMetaPathFinder` sau `PathFinder` mặc định của stdlib để không chặn các module chuẩn.
"""

import ast
import hashlib
import hmac
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
from collections.abc import Sequence
from types import ModuleType

from ._version import BRIDGE_VERSION
from .diagnostics import DEFAULT_SOURCE_REGISTRY, SourceRegistry
from .fixes import apply_python_bug_fixes
from .lexicon import (
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
)
from .rules import CONTEXTUAL_DISAMBIGUATION_RULES, INFIX_ONLY_OPERATOR_TARGETS
from .runtime import inject_runtime_helpers
from .shield import KynASTSanitizer, get_shield_fingerprint
from .super_ast import apply_super_ast_transforms
from .transpiler import DEFAULT_TRANSPILER, KynTranspiler


def compute_lexicon_fingerprint(
    base_dict: dict[str, str] | None = None,
    dot_dict: dict[str, str] | None = None,
) -> str:
    """Tính dấu vân tay SHA-256 chuẩn hóa (canonical sorted JSON) của từ điển và cờ ngữ cảnh."""
    b_map = base_dict if base_dict is not None else BASE_VIETNAMESE_DICTIONARY
    d_map = dot_dict if dot_dict is not None else DOT_METHOD_DICTIONARY
    bf_map = (
        {k: (v.dot_only, v.call_only, v.annotation_only, v.infix_only) for k, v in BASE_PHRASE_FLAGS.items()}
        if base_dict is None
        else {}
    )
    df_map = (
        {k: (v.dot_only, v.call_only, v.annotation_only, v.infix_only) for k, v in DOT_PHRASE_FLAGS.items()}
        if dot_dict is None
        else {}
    )
    canonical = json.dumps(
        {
            "base": sorted(b_map.items()),
            "dot": sorted(d_map.items()),
            "base_flags": sorted(bf_map.items()),
            "dot_flags": sorted(df_map.items()),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_rules_fingerprint() -> str:
    """Tính dấu vân tay SHA-256 chuẩn hóa của bảng quy tắc ngữ cảnh."""
    rule_names = [r.name for r in CONTEXTUAL_DISAMBIGUATION_RULES]
    infix_ops = sorted(INFIX_ONLY_OPERATOR_TARGETS)
    payload = json.dumps({"rules": rule_names, "infix_only": infix_ops}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_composite_cache_hash(
    source_code: str,
    transpiler: KynTranspiler | None = None,
    extra_config: dict[str, object] | None = None,
) -> str:
    """
    Tính mã băm tổ hợp (Composite Cache Key) đảm bảo thứ tự khóa bất biến (A2).
    """
    tr = transpiler or DEFAULT_TRANSPILER
    lex_fp = compute_lexicon_fingerprint(
        { " ".join(k): v for k, v in tr.keyword_trie.flat_map.items() },
        { " ".join(k): v for k, v in tr.dot_method_trie.flat_map.items() },
    )
    rules_fp = compute_rules_fingerprint()
    shield_fp = get_shield_fingerprint()
    src_hash = hashlib.sha256(source_code.encode("utf-8")).hexdigest()

    canonical_meta = {
        "extra": extra_config or {},
        "lexicon_fp": lex_fp,
        "py_ver": f"{sys.version_info.major}.{sys.version_info.minor}",
        "kyn_ver": getattr(tr, "VERSION", BRIDGE_VERSION),
        "rules_fp": rules_fp,
        "shield_fp": shield_fp,
        "source_sha256": src_hash,
    }
    serialized = json.dumps(canonical_meta, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class KynSourceFileLoader(importlib.abc.Loader):
    """Bộ nạp tệp `.kyn` với bộ nhớ đệm băm tổ hợp trên bộ nhớ và đĩa."""

    _memory_cache: dict[tuple[str, str], str] = {}
    cache_hits: int = 0
    cache_misses: int = 0

    def __init__(
        self,
        fullname: str,
        path: str,
        transpiler: KynTranspiler | None = None,
        registry: SourceRegistry | None = None,
    ) -> None:
        self.fullname = fullname
        self.path = str(path)
        self.transpiler = transpiler or DEFAULT_TRANSPILER
        self.registry = registry or DEFAULT_SOURCE_REGISTRY

    def _sidecar_cache_path(self) -> pathlib.Path:
        return pathlib.Path(f"{self.path}.py")

    @staticmethod
    def _sidecar_hmac(cache_hash: str, body: str) -> str | None:
        """HMAC-SHA256 cho sidecar bằng khóa cache/người dùng (ngoài repo).

        Sidecar nằm trong thư mục dự án (có thể do repo độc hại mang theo),
        nên chỉ tin sidecar khi body khớp HMAC bằng khóa của người dùng.
        `None` = không có khóa khả dụng → không dùng/ghi sidecar.
        """
        try:
            from .cache import _default_key_dir, _load_or_create_key

            key, error = _load_or_create_key(_default_key_dir())
            if error is not None or key is None:
                return None
            return hmac.new(key, (cache_hash + "\n" + body).encode("utf-8"), hashlib.sha256).hexdigest()
        except Exception:
            return None

    def _load_or_transpile(self, raw_source: str) -> str:
        cache_hash = compute_composite_cache_hash(raw_source, self.transpiler)
        mem_key = (self.path, cache_hash)

        if mem_key in self._memory_cache:
            KynSourceFileLoader.cache_hits += 1
            transpiled = self._memory_cache[mem_key]
            self.registry.register(self.path, raw_source, transpiled)
            return transpiled

        sidecar = self._sidecar_cache_path()
        header_tag = f"# KYN_CACHE_SHA256: {cache_hash}"
        if sidecar.is_file():
            try:
                cached_text = sidecar.read_text(encoding="utf-8")
                lines = cached_text.splitlines()
                first_line = lines[0] if lines else ""
                if first_line.strip() == header_tag and len(lines) >= 2 and lines[1].startswith("# KYN_CACHE_HMAC: "):
                    body = "\n".join(lines[2:]) + "\n"
                    expected_hmac = self._sidecar_hmac(cache_hash, body)
                    claimed_hmac = lines[1][len("# KYN_CACHE_HMAC: "):].strip()
                    if expected_hmac is not None and hmac.compare_digest(claimed_hmac, expected_hmac):
                        self._memory_cache[mem_key] = body
                        KynSourceFileLoader.cache_hits += 1
                        self.registry.register(self.path, raw_source, body)
                        return body
                    # Sidecar thiếu HMAC / sai HMAC (repo độc hại giả danh):
                    # bỏ qua, biên dịch lại từ nguồn thay vì thực thi body lạ.
            except OSError:
                cached_text = None

        KynSourceFileLoader.cache_misses += 1
        transpiled, smap = self.transpiler.transpile_with_map(raw_source)
        self.registry.register(self.path, raw_source, transpiled, smap)
        self._memory_cache[mem_key] = transpiled

        sidecar_hmac = self._sidecar_hmac(cache_hash, transpiled)
        if sidecar_hmac is not None:
            try:
                parent_dir = sidecar.parent
                fd, tmp_name = tempfile.mkstemp(prefix=".kyn_cache_", suffix=".tmp", dir=str(parent_dir))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(f"{header_tag}\n# KYN_CACHE_HMAC: {sidecar_hmac}\n{transpiled}")
                    os.replace(tmp_name, sidecar)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
            except OSError:
                pass

        return transpiled

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        raw_source = pathlib.Path(self.path).read_text(encoding="utf-8")
        transpiled = self._load_or_transpile(raw_source)

        tree = ast.parse(transpiled, filename=self.path, mode="exec")
        sanitizer = KynASTSanitizer()
        sanitized_tree = sanitizer.sanitize(tree, source_code=transpiled)
        sanitized_tree, _ = apply_python_bug_fixes(sanitized_tree)
        sanitized_tree = apply_super_ast_transforms(sanitized_tree, filename=self.path)
        code_obj = compile(sanitized_tree, filename=self.path, mode="exec")

        module.__file__ = self.path
        inject_runtime_helpers(module.__dict__)
        exec(code_obj, module.__dict__)


class KynMetaPathFinder(importlib.abc.MetaPathFinder):
    """Bộ tìm kiếm module `.kyn` trên `sys.path`."""

    def __init__(
        self,
        transpiler: KynTranspiler | None = None,
        registry: SourceRegistry | None = None,
    ) -> None:
        self.transpiler = transpiler or DEFAULT_TRANSPILER
        self.registry = registry or DEFAULT_SOURCE_REGISTRY

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        tail_name = fullname.rpartition(".")[2]
        search_Entries = path if path is not None else sys.path

        for entry in search_Entries:
            base_dir = pathlib.Path(entry or ".")
            candidate_file = base_dir / f"{tail_name}.kyn"
            if not candidate_file.is_file():
                candidate_file = base_dir / f"{tail_name}.kyn"
            if candidate_file.is_file():
                loader = KynSourceFileLoader(
                    fullname,
                    str(candidate_file.resolve()),
                    transpiler=self.transpiler,
                    registry=self.registry,
                )
                return importlib.util.spec_from_file_location(
                    fullname, str(candidate_file.resolve()), loader=loader
                )

            candidate_pkg_init = base_dir / tail_name / "__init__.kyn"
            if candidate_pkg_init.is_file():
                loader = KynSourceFileLoader(
                    fullname,
                    str(candidate_pkg_init.resolve()),
                    transpiler=self.transpiler,
                    registry=self.registry,
                )
                return importlib.util.spec_from_file_location(
                    fullname,
                    str(candidate_pkg_init.resolve()),
                    loader=loader,
                    submodule_search_locations=[str((base_dir / tail_name).resolve())],
                )
        return None


def install_kyn_import_hook(
    transpiler: KynTranspiler | None = None,
    registry: SourceRegistry | None = None,
) -> KynMetaPathFinder:
    """
    Đăng ký `KynMetaPathFinder` vào `sys.meta_path` ngay sau `PathFinder` chuẩn của Python.
    Nếu đã có sẵn `KynMetaPathFinder`, trả về instance hiện có.
    """
    for existing in sys.meta_path:
        if isinstance(existing, KynMetaPathFinder):
            return existing

    finder = KynMetaPathFinder(transpiler=transpiler, registry=registry)
    inserted = False
    for idx, item in enumerate(sys.meta_path):
        if getattr(item, "__name__", "") == "PathFinder":
            sys.meta_path.insert(idx + 1, finder)
            inserted = True
            break
    if not inserted:
        sys.meta_path.append(finder)
    return finder
