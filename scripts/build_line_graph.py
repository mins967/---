# -*- coding: utf-8 -*-
"""
실험 절차 3번:
각 노선의 역을 노드로 만들고, 인접한 역을 간선으로 연결한다.

노드 = (역명, 호선)
간선 = 같은 호선의 인접 구간 (환승 간선은 5번 단계에서 추가)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
WRITE_ENCODING = "utf-8-sig"

# 원본 CSV가 본선 다음에 지선을 이어 붙여서 생기는 잘못된 연결을 바로잡는다.
# (호선, 잘못된 출발, 잘못된 도착, 올바른 출발)
BRANCH_REWIRES: List[Tuple[str, str, str, str]] = [
    ("2", "시청", "용답", "성수"),        # 성수지선
    ("2", "신설동", "도림천", "신도림"),  # 신정지선
    ("5", "하남검단산", "둔촌동", "강동"),  # 마천지선
]


def node_id(station: str, line: str) -> str:
    return f"{station}_{line}"


def build_nodes(stations: pd.DataFrame) -> pd.DataFrame:
    nodes = (
        stations[["line", "station", "physical_station", "lat", "lon"]]
        .drop_duplicates(subset=["line", "station"])
        .copy()
    )
    nodes["node_id"] = [
        node_id(row.station, row.line) for row in nodes.itertuples(index=False)
    ]
    return nodes[
        ["node_id", "station", "line", "physical_station", "lat", "lon"]
    ].reset_index(drop=True)


def rewire_branches(edges: pd.DataFrame) -> pd.DataFrame:
    edges = edges.copy()
    notes: List[str] = []
    for line, wrong_from, wrong_to, correct_from in BRANCH_REWIRES:
        mask = (
            (edges["line"].astype(str) == line)
            & (edges["from_station"] == wrong_from)
            & (edges["to_station"] == wrong_to)
        )
        n = int(mask.sum())
        if n == 0:
            notes.append(f"skip {line}: {wrong_from}-{wrong_to} not found")
            continue
        edges.loc[mask, "from_station"] = correct_from
        notes.append(
            f"line {line}: {wrong_from}-{wrong_to} -> {correct_from}-{wrong_to}"
        )
    print("topology fixes:")
    for note in notes:
        print(f"  {note}")
    return edges


def build_edges(segments: pd.DataFrame) -> pd.DataFrame:
    edges = rewire_branches(segments)
    edges["from_node"] = [
        node_id(a, line) for a, line in zip(edges["from_station"], edges["line"])
    ]
    edges["to_node"] = [
        node_id(b, line) for b, line in zip(edges["to_station"], edges["line"])
    ]
    edges["edge_type"] = "run"
    return edges[
        [
            "from_node",
            "to_node",
            "line",
            "from_station",
            "to_station",
            "edge_type",
            "minutes",
            "distance_km",
        ]
    ].reset_index(drop=True)


def summarize(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    print(f"nodes: {len(nodes)}")
    print(f"run edges: {len(edges)}")
    print("nodes by line:")
    print(nodes.groupby("line").size().to_string())
    print("edges by line:")
    print(edges.groupby("line").size().to_string())

    node_set = set(nodes["node_id"])
    missing = sorted(
        (set(edges["from_node"]) | set(edges["to_node"])) - node_set
    )
    if missing:
        print(f"WARNING missing nodes referenced by edges: {missing}")
    else:
        print("all edge endpoints exist as nodes")


def main() -> None:
    stations = pd.read_csv(PROCESSED / "stations.csv", encoding=WRITE_ENCODING)
    segments = pd.read_csv(PROCESSED / "segments.csv", encoding=WRITE_ENCODING)

    nodes = build_nodes(stations)
    edges = build_edges(segments)

    nodes.to_csv(PROCESSED / "graph_nodes.csv", index=False, encoding=WRITE_ENCODING)
    edges.to_csv(PROCESSED / "graph_edges.csv", index=False, encoding=WRITE_ENCODING)

    summarize(nodes, edges)
    print(f"output -> {PROCESSED / 'graph_nodes.csv'}")
    print(f"output -> {PROCESSED / 'graph_edges.csv'}")


if __name__ == "__main__":
    main()
