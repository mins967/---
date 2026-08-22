# -*- coding: utf-8 -*-
"""
실험 절차 6번:
완성한 지하철 그래프에서 표본 출발역-도착역 쌍의 최단경로를 계산한다.

ChatGPT 공유 대화 기준:
- 가중 그래프의 최단경로는 간선 수가 아니라 가중치(분)의 합이 최소인 경로이다.
- 이동시간이 모두 음수가 아니므로 다익스트라가 최단경로를 보장한다.
- 환승역은 노선별 노드가 분리되어 있으므로, 환승 시간이 경로에 자동 포함된다.
- 물리적 역 A→B는 해당 역의 모든 노선 노드 쌍 중 가장 빠른 경로를 택한다.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
GRAPH_PATH = PROCESSED / "metro_graph.gpickle"
WRITE_ENCODING = "utf-8-sig"

# 보고서 2-4: 환승 유무, 동서, 종점 등을 섞은 표본 10~20쌍
SAMPLE_PAIRS: List[Tuple[str, str, str]] = [
    ("서울", "청량리", "환승없음-1호선"),
    ("지축", "오금", "환승없음-3호선"),
    ("당고개", "남태령", "환승없음-4호선종점"),
    ("장암", "온수", "환승없음-7호선종점"),
    ("암사역사공원", "모란", "환승없음-8호선종점"),
    ("강남", "홍대입구", "환승없음-2호선"),
    ("강남", "종로3가", "환승포함"),
    ("사당", "건대입구", "환승포함"),
    ("교대", "시청", "환승포함"),
    ("이수", "고속터미널", "환승포함"),
    ("방화", "하남검단산", "동서-5호선본선"),
    ("방화", "마천", "동서-5호선지선"),
    ("김포공항", "천호", "동서-환승가능"),
    ("까치산", "왕십리", "동서-환승포함"),
    ("강남", "신설동", "2호선지선"),
    ("성수", "까치산", "2호선지선"),
]


def load_graph(path: Path = GRAPH_PATH) -> nx.Graph:
    with path.open("rb") as f:
        return pickle.load(f)


def station_nodes(g: nx.Graph, station: str) -> List[str]:
    nodes = [
        n
        for n, d in g.nodes(data=True)
        if d.get("physical_station") == station or d.get("station") == station
    ]
    if not nodes:
        raise KeyError(f"역을 찾을 수 없음: {station}")
    return sorted(nodes)


def dijkstra(g: nx.Graph, source: str, target: str) -> Tuple[float, List[str]]:
    """
    비음수 가중치 그래프에서 source → target 최단경로.

    원리:
    1. 아직 확정하지 않은 노드 중 지금까지 가장 가까운 노드를 고른다.
    2. 그 노드를 거쳐 이웃으로 가는 시간이 더 짧으면 갱신한다.
    3. 목표 노드가 확정될 때까지 반복한다.
    """
    dist: Dict[str, float] = {source: 0.0}
    prev: Dict[str, Optional[str]] = {source: None}
    heap: List[Tuple[float, str]] = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == target:
            break
        for v, data in g[u].items():
            nd = d + float(data["weight"])
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if target not in dist:
        return math.inf, []

    path: List[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return dist[target], path


def count_transfers(g: nx.Graph, path: Sequence[str]) -> int:
    n = 0
    for a, b in zip(path, path[1:]):
        if g[a][b].get("edge_type") == "transfer":
            n += 1
    return n


def format_path(g: nx.Graph, path: Sequence[str]) -> str:
    parts: List[str] = []
    for i, node in enumerate(path):
        parts.append(node)
        if i + 1 < len(path) and g[node][path[i + 1]].get("edge_type") == "transfer":
            minutes = g[node][path[i + 1]]["weight"]
            parts.append(f"[환승 {minutes:.2f}분]")
    return " → ".join(parts)


def shortest_station_path(
    g: nx.Graph, origin: str, destination: str
) -> dict:
    """물리적 역 사이 최단경로: 모든 노선 노드 쌍 중 최소 시간."""
    origins = station_nodes(g, origin)
    dests = station_nodes(g, destination)

    best_time = math.inf
    best_path: List[str] = []
    best_pair = ("", "")
    for src in origins:
        for dst in dests:
            minutes, path = dijkstra(g, src, dst)
            if minutes < best_time:
                best_time = minutes
                best_path = path
                best_pair = (src, dst)

    return {
        "origin": origin,
        "destination": destination,
        "origin_node": best_pair[0],
        "dest_node": best_pair[1],
        "minutes": None if math.isinf(best_time) else round(best_time, 4),
        "n_transfers": count_transfers(g, best_path) if best_path else None,
        "n_nodes": len(best_path) if best_path else None,
        "path": format_path(g, best_path) if best_path else "",
    }


def compute_samples(g: nx.Graph) -> pd.DataFrame:
    rows = []
    for origin, dest, category in SAMPLE_PAIRS:
        row = shortest_station_path(g, origin, dest)
        row["category"] = category
        rows.append(row)
        print(
            f"{origin:8s} → {dest:10s}  {row['minutes']:7.2f}분  "
            f"환승 {row['n_transfers']}회  [{category}]"
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="지하철 가중 그래프 최단경로 (다익스트라)")
    parser.add_argument("origin", nargs="?", help="출발 역명 (예: 강남)")
    parser.add_argument("destination", nargs="?", help="도착 역명 (예: 종로3가)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=PROCESSED / "sample_shortest_paths.csv",
        help="표본 결과 CSV 경로",
    )
    args = parser.parse_args()

    g = load_graph()
    if args.origin and args.destination:
        result = shortest_station_path(g, args.origin, args.destination)
        print(f"{result['origin']} → {result['destination']}")
        print(f"시간: {result['minutes']}분  환승: {result['n_transfers']}회")
        print(f"경로: {result['path']}")
        return

    df = compute_samples(g)
    df.to_csv(args.output, index=False, encoding=WRITE_ENCODING, quoting=csv.QUOTE_MINIMAL)
    print(f"saved {len(df)} pairs -> {args.output}")


if __name__ == "__main__":
    main()
