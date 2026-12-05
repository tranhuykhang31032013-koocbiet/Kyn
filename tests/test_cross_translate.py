import pathlib
import unicodedata

from kyn.cli import main as cli_main
from kyn.lexicon import get_language_pack, list_language_packs
from kyn.transpiler import translate_source


def test_language_packs_vi_and_en_available():
    assert "vi" in list_language_packs()
    assert "en" in list_language_packs()
    vi_pack = get_language_pack("vi")
    en_pack = get_language_pack("en")
    assert vi_pack.code == "vi"
    assert en_pack.code == "en"
    assert "print" in en_pack.base_dict
    assert len(vi_pack.base_dict) > 100


def test_cross_translate_vi_to_en_preserves_comments_strings_and_attrs():
    src = """# Bình luận giữ nguyên: hàm nếu trả về
hàm chào(user):
    tên = user.tên
    nếu tên == "hàm nếu":
        trả về f"Xin chào {tên}!"
    trả về "Khách"
in(chào(obj))
"""
    en = translate_source(src, src_lang="vi", dst_lang="en")
    assert "# Bình luận giữ nguyên: hàm nếu trả về" in en
    assert "def chào(user):" in en
    assert "user.tên" in en
    assert '"hàm nếu"' in en
    assert 'f"Xin chào {tên}!"' in en
    assert "return" in en
    assert "print(" in en


def test_cross_translate_unicode_nfc_and_nfd_equivalence():
    nfc_src = unicodedata.normalize("NFC", "hàm tính(x):\n    nếu x > 0:\n        trả về x\n")
    nfd_src = unicodedata.normalize("NFD", nfc_src)
    en_from_nfc = translate_source(nfc_src, src_lang="vi", dst_lang="en")
    en_from_nfd = translate_source(nfd_src, src_lang="vi", dst_lang="en")
    assert "def " in en_from_nfc
    assert "if x > 0:" in en_from_nfc
    assert "return x" in en_from_nfc
    assert "if x > 0:" in en_from_nfd
    assert "return x" in en_from_nfd


def test_cross_translate_en_to_vi_preserves_fstring_and_dot_attr():
    py_src = """# Keep comment: def return
def greet(user):
    if user.name:
        return f"Hello {user.name}"
    return "Guest"
print(greet(u))
"""
    vi = translate_source(py_src, src_lang="en", dst_lang="vi")
    assert "# Keep comment: def return" in vi
    assert "user.name" in vi
    assert 'f"Hello {user.name}"' in vi
    assert "nếu " in vi or "nếu(" in vi
    assert "trả về" in vi or "trả_về" in vi


def test_cli_translate_subcommand(tmp_path: pathlib.Path, capsys):
    pvn_file = tmp_path / "sample.kyn"
    out_file = tmp_path / "sample.py"
    pvn_file.write_text("hàm cộng(a, b):\n    trả về a + b\nin(cộng(2, 3))\n", encoding="utf-8")

    rc = cli_main(["translate", str(pvn_file), "--from", "vi", "--to", "en", "-o", str(out_file)])
    assert rc == 0
    written = out_file.read_text(encoding="utf-8")
    assert "def cộng(a, b):" in written
    assert "return a + b" in written
    assert "print(" in written

    rc2 = cli_main(["translate", str(out_file), "--from", "en", "--to", "vi"])
    assert rc2 == 0
    captured = capsys.readouterr().out
    assert "hàm " in captured
    assert "trả " in captured
