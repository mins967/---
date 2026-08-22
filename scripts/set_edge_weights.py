# -*- coding: utf-8 -*-
"""
실험 절차 4번:
간선 가중치에 역간 표준 운행시간을 넣는다.

ChatGPT 공유 대화 기준:
- 연결 여부만이 아니라 "몇 분"이 중요하므로 가중 그래프를 쓴다.
- 가중치 = 표준 운행시간(분). 무방향이므로 A→B와 B→A는 같다.
- 음수가 아니므로 이후 다익스트라를 쓸 수 있다.
- 환승 간선은 5번 단계에서 추가한다.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
WRITE_ENCODING = "utf-8-sig"
GRAPHML_PATH = PROCESSED / "line_graph_weighted.graphml"
PICKLE_PATH = PROCESSED / "line_graph_weighted.gpickle"


def assign_weights(edges: pd.DataFrame) -> pd.DataFrame:
    edges = edges.copy()
    edges["weight"] = pd.to_numeric(edges["minutes"], errors="coerce")
    bad = edges["weight"].isna() | (edges["weight"] <= 0)
    if bad.any():
        print("invalid weights:")
        print(edges.loc[bad].to_string(index=False))
        raise ValueError("모든 운행 구간 가중치는 양수(분)여야 한다.")
    return edges


def build_weighted_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    for row in nodes.itertuples(index=False):
        attrs = {
            "station": str(row.station),
            "line": str(row.line),
            "physical_station": str(row.physical_station),
        }
        if pd.notna(row.lat) and pd.notna(row.lon):
            attrs["lat"] = float(row.lat)
            attrs["lon"] = float(row.lon)
        g.add_node(row.node_id, **attrs)
    for row in edges.itertuples(index=False):
        g.add_edge(
            row.from_node,
            row.to_node,
            weight=float(row.weight),
            minutes=float(row.minutes),
            distance_km=float(row.distance_km),
            line=str(row.line),
            edge_type=row.edge_type,
        )
    return g


def summarize(g: nx.Graph, edges: pd.DataFrame) -> None:
    weights = edges["weight"]
    isolates = list(nx.isolates(g))
    components = list(nx.connected_components(g))
    print(f"nodes: {g.number_of_nodes()}")
    print(f"weighted run edges: {g.number_of_edges()}")
    print(
        "weight(min): "
        f"{weights.min():.4f}  mean: {weights.mean():.4f}  "
        f"max: {weights.max():.4f}  (minutes)"
    )
    print(f"undirected: {not g.is_directed()}")
    print(f"connected components (no transfers yet): {len(components)}")
    print(f"isolated nodes: {len(isolates)}")
    if isolates:
        print(f"  {isolates}")
    negative = [d["weight"] for *_, d in g.edges(data=True) if d["weight"] < 0]
    print(f"negative weights: {len(negative)} (must be 0 for Dijkstra)")


def main() -> None:
    nodes = pd.read_csv(PROCESSED / "graph_nodes.csv", encoding=WRITE_ENCODING)
    edges = pd.read_csv(PROCESSED / "graph_edges.csv", encoding=WRITE_ENCODING)
    edges = assign_weights(edges)

    g = build_weighted_graph(nodes, edges)

    import pickle

    edges.to_csv(PROCESSED / "graph_edges.csv", index=False, encoding=WRITE_ENCODING)
    nx.write_graphml(g, GRAPHML_PATH)
    with PICKLE_PATH.open("wb") as f:
        pickle.dump(g, f)

    summarize(g, edges)
    print(f"output -> {PROCESSED / 'graph_edges.csv'}  (weight column added)")
    print(f"output -> {GRAPHML_PATH}")
    print(f"output -> {PICKLE_PATH}")


if __name__ == "__main__":
    main()
