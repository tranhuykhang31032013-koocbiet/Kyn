# -*- coding: utf-8 -*-
"""Thư viện Đồ thị thuần Python cho Kyn (`kyn/graph_vn.py`)."""

from __future__ import annotations

import heapq
from collections import deque
from typing import Any


class ĐồThị:
    """Đồ thị có hướng hoặc vô hướng hỗ trợ trọng số."""

    def __init__(self, có_hướng: bool = False) -> None:
        self.có_hướng = có_hướng
        self._adj: dict[Any, list[tuple[Any, float]]] = {}

    def thêm_đỉnh(self, đỉnh: Any) -> None:
        self._adj.setdefault(đỉnh, [])

    def thêm_cạnh(self, nguồn: Any, đích: Any, trọng_số: float = 1.0) -> None:
        self.thêm_đỉnh(nguồn)
        self.thêm_đỉnh(đích)
        self._adj[nguồn].append((đích, float(trọng_số)))
        if not self.có_hướng:
            self._adj[đích].append((nguồn, float(trọng_số)))

    def các_đỉnh(self) -> list[Any]:
        return list(self._adj.keys())

    def láng_giềng(self, đỉnh: Any) -> list[tuple[Any, float]]:
        return list(self._adj.get(đỉnh, []))

    def bfs(self, bắt_đầu: Any) -> list[Any]:
        if bắt_đầu not in self._adj:
            return []
        visited: set[Any] = {bắt_đầu}
        order: list[Any] = []
        queue: deque[Any] = deque([bắt_đầu])
        while queue:
            u = queue.popleft()
            order.append(u)
            for v, _ in self._adj[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        return order

    def dfs(self, bắt_đầu: Any) -> list[Any]:
        if bắt_đầu not in self._adj:
            return []
        visited: set[Any] = set()
        order: list[Any] = []
        stack: list[Any] = [bắt_đầu]
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            order.append(u)
            for v, _ in reversed(self._adj[u]):
                if v not in visited:
                    stack.append(v)
        return order

    def dijkstra(self, bắt_đầu: Any, đích: Any | None = None) -> tuple[dict[Any, float], dict[Any, Any | None]]:
        if bắt_đầu not in self._adj:
            return {}, {}
        dist: dict[Any, float] = {u: float("inf") for u in self._adj}
        prev: dict[Any, Any | None] = {u: None for u in self._adj}
        dist[bắt_đầu] = 0.0
        pq: list[tuple[float, int, Any]] = [(0.0, 0, bắt_đầu)]
        counter = 1
        while pq:
            d, _, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if đích is not None and u == đích:
                break
            for v, w in self._adj[u]:
                if w < 0:
                    raise ValueError("Dijkstra không hỗ trợ trọng số âm.")
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, counter, v))
                    counter += 1
        return dist, prev

    def đường_đi_ngắn_nhất(self, bắt_đầu: Any, đích: Any) -> tuple[float, list[Any]]:
        dist, prev = self.dijkstra(bắt_đầu, đích)
        if đích not in dist or dist[đích] == float("inf"):
            return float("inf"), []
        path: list[Any] = []
        cur: Any | None = đích
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return dist[đích], path

    def sắp_xếp_topo(self) -> list[Any]:
        if not self.có_hướng:
            raise ValueError("Sắp xếp topo chỉ áp dụng cho đồ thị có hướng.")
        indeg: dict[Any, int] = {u: 0 for u in self._adj}
        for u in self._adj:
            for v, _ in self._adj[u]:
                indeg[v] += 1
        q: deque[Any] = deque(u for u, deg in indeg.items() if deg == 0)
        order: list[Any] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v, _ in self._adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(self._adj):
            raise ValueError("Đồ thị có chu trình, không thể sắp xếp topo.")
        return order


__all__ = ["ĐồThị"]
