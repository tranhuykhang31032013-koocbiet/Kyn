"""
Điểm vào thực thi gói `python -m kyn` (`kyn/__main__.py`).

Fast-path (Phase 2): `--version`/`-V`/`version` được trả lời ngay từ
`_version` (nhẹ, không import `cli`/transpiler/lexicon), nên
`python -m kyn --version` chạy trong vài chục mili-giây thay vì
~2 giây như trước. Mọi lệnh khác vẫn đi qua `kyn.cli:main` như cũ.
"""

import sys

if __name__ == "__main__":
    _args = sys.argv[1:]
    if _args and _args[0] in ("--version", "-V", "version", "phien_ban"):
        from ._version import BRIDGE_VERSION, ENGINE_VERSION, ML_VERSION

        print(f"Kyn v{BRIDGE_VERSION} (bridge {BRIDGE_VERSION} / engine {ENGINE_VERSION} / ml {ML_VERSION})")
        sys.exit(0)
    from .cli import main

    sys.exit(main())
