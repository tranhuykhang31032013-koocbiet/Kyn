def tính_tổng_chẵn(n):
    kết_quả = 0
    for i in range(n):
        if i % 2 == 0:
            kết_quả += i
        else:
            continue
    return kết_quả
