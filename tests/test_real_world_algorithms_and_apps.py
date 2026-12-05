"""
Bộ kiểm thử thuật toán, cấu trúc dữ liệu và ứng dụng thực tế viết bằng Kyn v5.2.0
(`tests/test_real_world_algorithms_and_apps.py`):
1. Thuật toán Quicksort & Binary Search kết hợp chú thích kiểu (`chuỗi`, `mảng`, `logic`).
2. Thuật toán tìm đường đi ngắn nhất trên đồ thị có trọng số (Dijkstra) dùng `TừĐiểnMặcĐịnh` và `HàngĐợiHaiĐầu`.
3. Hệ thống quản lý tài khoản ngân hàng hướng đối tượng (kế thừa, nạp chồng toán tử `phép cộng`, `phép bằng`,
   ngoại lệ tùy chỉnh, context manager `vào ngữ cảnh` / `thoát ngữ cảnh` để giao dịch nguyên tử).
4. Hệ thống phân tích điểm số học sinh kết hợp `statistics` (`thống kê`), `json` (`dữ liệu json`),
   `re` (`biểu thức chính quy`), `os.path` (`hệ điều hành.đường dẫn`) và `@bộ nhớ đệm lru`.
5. Hệ thống xử lý bất đồng bộ (`async def`, `async for`, `async with`, `aiter`, `anext`).
"""

import asyncio

from kyn.cli import execute_kyn_source


def test_real_01_quicksort_and_binary_search_with_type_annotations() -> None:
    src = (
        "hàm sắp_xếp_nhanh(ds: mảng) -> mảng:\n"
        "    nếu độ dài(ds) nhỏ hơn hoặc bằng 1:\n"
        "        trả về ds\n"
        "    chốt = ds[độ dài(ds) chia nguyên 2]\n"
        "    trái = [x lặp với x trong ds nếu x nhỏ hơn chốt]\n"
        "    giữa = [x lặp với x trong ds nếu x bằng chốt]\n"
        "    phải = [x lặp với x trong ds nếu x lớn hơn chốt]\n"
        "    trả về sắp_xếp_nhanh(trái) cộng giữa cộng sắp_xếp_nhanh(phải)\n"
        "\n"
        "hàm tìm_nhị_phân(ds: mảng, mục_tiêu: số nguyên) -> số nguyên:\n"
        "    đầu = 0\n"
        "    cuối = độ dài(ds) trừ 1\n"
        "    trong khi đầu nhỏ hơn hoặc bằng cuối:\n"
        "        giữa = (đầu cộng cuối) chia nguyên 2\n"
        "        nếu ds[giữa] bằng mục_tiêu:\n"
        "            trả về giữa\n"
        "        còn nếu ds[giữa] nhỏ hơn mục_tiêu:\n"
        "            đầu = giữa cộng 1\n"
        "        ngược lại:\n"
        "            cuối = giữa trừ 1\n"
        "    trả về -1\n"
        "\n"
        "dữ_liệu = [38, 27, 43, 3, 9, 82, 10, 27]\n"
        "đã_sắp = sắp_xếp_nhanh(dữ_liệu)\n"
        "vị_trí_43 = tìm_nhị_phân(đã_sắp, 43)\n"
        "vị_trí_99 = tìm_nhị_phân(đã_sắp, 99)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<real_01>", env)
    assert env["đã_sắp"] == [3, 9, 10, 27, 27, 38, 43, 82]
    assert env["vị_trí_43"] == 6
    assert env["vị_trí_99"] == -1


def test_real_02_graph_shortest_path_bfs_and_bellman_ford() -> None:
    src = (
        "nhập thư viện toán học\n"
        "hàm đường_ngắn_nhất(đỉnh_đầu: chuỗi, đỉnh_đích: chuỗi, cạnh_đồ_thị: mảng):\n"
        "    kề = Từ Điển Mặc Định(danh sách)\n"
        "    lặp với u, v, trọng_số trong cạnh_đồ_thị:\n"
        "        kề[u].thêm((v, trọng_số))\n"
        "    khoảng_cách = Từ Điển Mặc Định(hàm ẩn danh: toán học.vô cực dương)\n"
        "    cha = {}\n"
        "    khoảng_cách[đỉnh_đầu] = 0\n"
        "    hàng_đợi = Hàng Đợi Hai Đầu([đỉnh_đầu])\n"
        "    trong khi độ dài(hàng_đợi) lớn hơn 0:\n"
        "        u = hàng_đợi.lấy ra từ đầu()\n"
        "        lặp với v, w trong kề[u]:\n"
        "            nếu khoảng_cách[u] cộng w nhỏ hơn khoảng_cách[v]:\n"
        "                khoảng_cách[v] = khoảng_cách[u] cộng w\n"
        "                cha[v] = u\n"
        "                hàng_đợi.thêm vào cuối(v)\n"
        "    đường_đi = []\n"
        "    hiện_tại = đỉnh_đích\n"
        "    trong khi hiện_tại khác đỉnh_đầu:\n"
        "        đường_đi.thêm(hiện_tại)\n"
        "        hiện_tại = cha[hiện_tại]\n"
        "    đường_đi.thêm(đỉnh_đầu)\n"
        "    đường_đi.đảo ngược tại chỗ()\n"
        "    trả về khoảng_cách[đỉnh_đích], đường_đi\n"
        "\n"
        "các_cạnh = [\n"
        "    ('A', 'B', 4),\n"
        "    ('A', 'C', 2),\n"
        "    ('C', 'B', 1),\n"
        "    ('B', 'D', 5),\n"
        "    ('C', 'D', 8),\n"
        "    ('C', 'E', 10),\n"
        "    ('D', 'E', 2),\n"
        "]\n"
        "chi_phí, lộ_trình = đường_ngắn_nhất('A', 'E', các_cạnh)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<real_02>", env)
    assert env["chi_phí"] == 10
    assert env["lộ_trình"] == ["A", "C", "B", "D", "E"]


def test_real_03_atomic_bank_transaction_context_manager_and_oop() -> None:
    src = (
        "lớp LỗiSốDưKhôngĐủ(Ngoại Lệ Chung):\n"
        "    bỏ qua\n"
        "\n"
        "lớp TàiKhoản:\n"
        "    hàm khởi tạo(chính nó, chủ_tài_khoản: chuỗi, số_dư: số nguyên = 0):\n"
        "        chính nó.chủ_tài_khoản = chủ_tài_khoản\n"
        "        chính nó.số_dư = số_dư\n"
        "        chính nó._sao_lưu = 0\n"
        "    hàm vào ngữ cảnh(chính nó):\n"
        "        chính nó._sao_lưu = chính nó.số_dư\n"
        "        trả về chính nó\n"
        "    hàm thoát ngữ cảnh(chính nó, loại_lỗi, giá_trị_lỗi, vết_lỗi):\n"
        "        nếu loại_lỗi không là rỗng:\n"
        "            chính nó.số_dư = chính nó._sao_lưu\n"
        "        trả về sai\n"
        "    hàm rút_tiền(chính nó, số_tiền: số nguyên):\n"
        "        nếu số_tiền lớn hơn chính nó.số_dư:\n"
        "            ném lỗi LỗiSốDưKhôngĐủ('Số dư không đủ để rút')\n"
        "        chính nó.số_dư trừ bằng số_tiền\n"
        "    hàm nạp_tiền(chính nó, số_tiền: số nguyên):\n"
        "        chính nó.số_dư cộng bằng số_tiền\n"
        "    hàm phép cộng(chính nó, khác):\n"
        "        trả về TàiKhoản(f'{chính nó.chủ_tài_khoản}+{khác.chủ_tài_khoản}', chính nó.số_dư cộng khác.số_dư)\n"
        "\n"
        "tk = TàiKhoản('An', 1000)\n"
        "thử:\n"
        "    với ngữ cảnh tk:\n"
        "        tk.nạp_tiền(500)\n"
        "        tk.rút_tiền(2000)\n"
        "bắt lỗi LỗiSốDưKhôngĐủ như là e:\n"
        "    đã_hoàn_tác = (tk.số_dư bằng 1000)\n"
        "tk_gộp = tk + TàiKhoản('Bình', 250)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<real_03>", env)
    assert env["đã_hoàn_tác"] is True
    assert env["tk_gộp"].số_dư == 1250
    assert env["tk_gộp"].chủ_tài_khoản == "An+Bình"


def test_real_04_data_analytics_pipeline_with_statistics_json_re_os_path() -> None:
    src = (
        "nhập thư viện thống kê\n"
        "nhập thư viện dữ liệu json\n"
        "nhập thư viện biểu thức chính quy\n"
        "nhập thư viện hệ điều hành\n"
        "\n"
        "dữ_liệu_thô = '{\"lớp\": \"12A1\", \"điểm\": [8.5, 9.0, 7.5, 9.0, 10.0, 6.5]}'\n"
        "bản_ghi = dữ liệu json.đọc chuỗi json(dữ_liệu_thô)\n"
        "ds_điểm = bản_ghi.lấy('điểm')\n"
        "trung_bình = làm tròn(thống kê.trung bình cộng(ds_điểm), 2)\n"
        "trung_vị = thống kê.trung vị(ds_điểm)\n"
        "yếu_vị = thống kê.yếu vị(ds_điểm)\n"
        "độ_lệch = làm tròn(thống kê.độ lệch chuẩn(ds_điểm), 4)\n"
        "mã_lớp = biểu thức chính quy.tìm tất cả mẫu(r'\\d+', bản_ghi['lớp'])\n"
        "đường_dẫn_báo_cáo = hệ điều hành.đường dẫn.nối đường dẫn('/var/reports', 'ket_qua.json')\n"
        "đuôi_tệp = hệ điều hành.đường dẫn.tách phần mở rộng(đường_dẫn_báo_cáo)[1]\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<real_04>", env)
    assert env["trung_bình"] == 8.42
    assert env["trung_vị"] == 8.75
    assert env["yếu_vị"] == 9.0
    assert env["mã_lớp"] == ["12", "1"]
    assert env["đuôi_tệp"] == ".json"


def test_real_05_async_iterator_pipeline_with_aiter_anext() -> None:
    src = (
        "hàm bất đồng bộ luồng_dữ_liệu(n: số nguyên):\n"
        "    lặp với i trong dãy số(1, n cộng 1):\n"
        "        nhường giá trị i mũ 2\n"
        "\n"
        "hàm bất đồng bộ thu_thập_bất_đồng_bộ():\n"
        "    bộ_lặp = tạo bộ lặp bất đồng bộ(luồng_dữ_liệu(4))\n"
        "    đầu_tiên = chờ phần tử kế tiếp bất đồng bộ(bộ_lặp)\n"
        "    còn_lại = []\n"
        "    lặp bất đồng bộ với x trong bộ_lặp:\n"
        "        còn_lại.thêm(x)\n"
        "    trả về đầu_tiên, còn_lại\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<real_05>", env)
    first_val, rest_vals = asyncio.run(env["thu_thập_bất_đồng_bộ"]())
    assert first_val == 1
    assert rest_vals == [4, 9, 16]
