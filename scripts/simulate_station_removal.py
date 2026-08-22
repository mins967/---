# -*- coding: utf-8 -*-
"""
실험 절차 9~11번:
물리적 역의 모든 노드를 동시에 제거하고,
남은 네트워크의 최단경로·피해 지표를 계산한다.

ChatGPT 공유 대화 기준:
- '교대역 폐쇄'는 교대_2만 빼는 것이 아니라 교대_2와 교대_3을 함께 제거한다.
- 주요 피해 지표는 네트워크 효율 감소율 D = 1 - E_after / E_before
- 연결이 끊긴 쌍은 1/d = 0 으로 처리한다.
- 보조 지표: 단절 역 쌍 비율, 연결된 쌍의 평균 이동시간 증가율
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
GRAPH_PATH = PROCESSED / "metro_graph.gpickle"
WRITE_ENCODING = "utf-8-sig"

DistMap = Dict[str, Dict[str, float]]


def load_graph() -> nx.Graph:
    with GRAPH_PATH.open("rb") as f:
        return pickle.load(f)


def physical_station_nodes(g: nx.Graph) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for node, data in g.nodes(data=True):
        station = str(data.get("physical_station") or data.get("station"))
        grouped.setdefault(station, []).append(node)
    return {k: sorted(v) for k, v in grouped.items()}


def all_pairs_times(g: nx.Graph) -> DistMap:
    return {
        src: dict(lengths)
        for src, lengths in nx.all_pairs_dijkstra_path_length(g, weight="weight")
    }


def efficiency(nodes: Sequence[str], dist: DistMap) -> float:
    n = len(nodes)
    if n < 2:
        return 0.0
    total = 0.0
    for u in nodes:
        du = dist.get(u, {})
        for v in nodes:
            if u == v:
                continue
            d = du.get(v)
            if d is not None and d > 0:
                total += 1.0 / d
    return total / (n * (n - 1))


def pair_metrics(
    remaining: Sequence[str], before: DistMap, after: DistMap
) -> Tuple[float, float, int, int]:
    """단절 비율, 평균 이동시간 증가율, 단절 쌍 수, 비교 가능한 쌍 수."""
    disconnected = 0
    comparable = 0
    still_connected = 0
    increase_sum = 0.0

    nodes = list(remaining)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1 :]:
            d0 = before.get(u, {}).get(v)
            if d0 is None or d0 <= 0:
                continue
            comparable += 1
            d1 = after.get(u, {}).get(v)
            if d1 is None:
                disconnected += 1
            else:
                still_connected += 1
                increase_sum += (d1 - d0) / d0

    disconnect_ratio = disconnected / comparable if comparable else 0.0
    time_increase = increase_sum / still_connected if still_connected else 0.0
    return disconnect_ratio, time_increase, disconnected, comparable


def remove_station(g: nx.Graph, station: str, station_nodes: Dict[str, List[str]]) -> Tuple[nx.Graph, List[str]]:
    if station not in station_nodes:
        raise KeyError(f"물리적 역을 찾을 수 없음: {station}")
    nodes = station_nodes[station]
    g2 = g.copy()
    g2.remove_nodes_from(nodes)
    return g2, nodes


def evaluate_removal(g: nx.Graph, station: str) -> dict:
    station_nodes = physical_station_nodes(g)
    g_after, removed = remove_station(g, station, station_nodes)
    remaining = sorted(g_after.nodes)

    before = all_pairs_times(g)
    after = all_pairs_times(g_after)

    e_before = efficiency(remaining, before)
    e_after = efficiency(remaining, after)
    damage = 1.0 - (e_after / e_before) if e_before > 0 else 0.0
    disconnect_ratio, time_increase, n_disc, n_pairs = pair_metrics(
        remaining, before, after
    )

    return {
        "station": station,
        "removed_nodes": removed,
        "n_removed_nodes": len(removed),
        "n_remaining_nodes": len(remaining),
        "efficiency_before": round(e_before, 8),
        "efficiency_after": round(e_after, 8),
        "damage_D": round(damage, 8),
        "damage_percent": round(damage * 100, 4),
        "disconnect_ratio": round(disconnect_ratio, 8),
        "n_disconnected_pairs": n_disc,
        "n_comparable_pairs": n_pairs,
        "mean_time_increase_ratio": round(time_increase, 8),
        "mean_time_increase_percent": round(time_increase * 100, 4),
    }


def print_result(result: dict) -> None:
    print(f"폐쇄 역: {result['station']}")
    print(f"제거 노드({result['n_removed_nodes']}): {', '.join(result['removed_nodes'])}")
    print(f"남은 노드: {result['n_remaining_nodes']}")
    print(
        f"E_before={result['efficiency_before']:.6f}  "
        f"E_after={result['efficiency_after']:.6f}"
    )
    print(
        f"피해도 D={result['damage_D']:.6f}  "
        f"({result['damage_percent']:.4f}% 효율 감소)"
    )
    print(
        f"단절 쌍 비율={result['disconnect_ratio']:.6f}  "
        f"({result['n_disconnected_pairs']}/{result['n_comparable_pairs']})"
    )
    print(
        f"평균 이동시간 증가율={result['mean_time_increase_percent']:.4f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="물리적 역 폐쇄 시뮬레이션 (노드 동시 제거 + 피해 지표)"
    )
    parser.add_argument(
        "station",
        nargs="?",
        default="교대",
        help="폐쇄할 물리적 역명 (기본: 교대)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="결과 JSON 경로",
    )
    args = parser.parse_args()

    g = load_graph()
    result = evaluate_removal(g, args.station)
    print_result(result)

    out = args.output or PROCESSED / f"removal_{args.station}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
