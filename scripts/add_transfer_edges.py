# -*- coding: utf-8 -*-
"""
실험 절차 5번:
환승역은 노선별 별도 노드로 두고, 환승소요시간을 가진 환승 간선을 추가한다.

ChatGPT 공유 대화 기준:
- 교대_2와 교대_3처럼 노선마다 노드를 분리한다.
- 환승 시간을 간선 가중치로 연결해야 최단경로에 환승이 포함된다.
- 하나의 점으로 합치면 환승 시간이 0이 되어 결과가 왜곡된다.
- 이후 '교대역 폐쇄'는 교대_2와 교대_3을 동시에 제거한다.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
WRITE_ENCODING = "utf-8-sig"
LINE_GRAPH_PATH = PROCESSED / "line_graph_weighted.gpickle"
GRAPHML_PATH = PROCESSED / "metro_graph.graphml"
PICKLE_PATH = PROCESSED / "metro_graph.gpickle"


def node_id(station: str, line: str) -> str:
    return f"{station}_{line}"


def build_transfer_edges(transfers: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    node_set = set(nodes["node_id"])
    rows = []
    missing = []
    for row in transfers.itertuples(index=False):
        a = node_id(row.station, str(row.line_a))
        b = node_id(row.station, str(row.line_b))
        if a not in node_set or b not in node_set:
            missing.append((row.station, row.line_a, row.line_b, a, b))
            continue
        if a == b:
            continue
        minutes = float(row.minutes)
        if minutes <= 0:
            raise ValueError(f"환승 시간이 0 이하: {row.station} {row.line_a}-{row.line_b}")
        rows.append(
            {
                "from_node": a,
                "to_node": b,
                "line": f"{row.line_a}-{row.line_b}",
                "from_station": row.station,
                "to_station": row.station,
                "edge_type": "transfer",
                "minutes": minutes,
                "distance_km": float(row.distance_m) / 1000.0,
                "weight": minutes,
            }
        )
    if missing:
        print("skipped transfers (node missing):")
        for item in missing:
            print(f"  {item}")
    return pd.DataFrame(rows)


def add_transfers_to_graph(g: nx.Graph, transfer_edges: pd.DataFrame) -> nx.Graph:
    g = g.copy()
    for row in transfer_edges.itertuples(index=False):
        g.add_edge(
            row.from_node,
            row.to_node,
            weight=float(row.weight),
            minutes=float(row.minutes),
            distance_km=float(row.distance_km),
            line=str(row.line),
            edge_type="transfer",
        )
    return g


def physical_station_map(nodes: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        nodes.groupby("physical_station")["node_id"]
        .apply(lambda s: "|".join(sorted(s)))
        .reset_index()
        .rename(columns={"node_id": "node_ids"})
    )
    grouped["n_nodes"] = grouped["node_ids"].str.count(r"\|") + 1
    return grouped.sort_values(["n_nodes", "physical_station"], ascending=[False, True])


def summarize(g: nx.Graph, run_n: int, transfer_n: int, mapping: pd.DataFrame) -> None:
    components = list(nx.connected_components(g))
    transfer_w = [
        d["weight"] for *_, d in g.edges(data=True) if d.get("edge_type") == "transfer"
    ]
    print(f"nodes: {g.number_of_nodes()}  (unchanged; not merged)")
    print(f"run edges: {run_n}")
    print(f"transfer edges: {transfer_n}")
    print(f"total edges: {g.number_of_edges()}")
    print(f"connected components: {len(components)}")
    if transfer_w:
        print(
            "transfer weight(min): "
            f"{min(transfer_w):.4f}  mean: {sum(transfer_w)/len(transfer_w):.4f}  "
            f"max: {max(transfer_w):.4f}  (minutes)"
        )
    multi = mapping[mapping["n_nodes"] > 1]
    print(f"physical stations with 2+ line nodes: {len(multi)}")
    print("example 교대:")
    for n, d in g.nodes(data=True):
        if d.get("station") == "교대":
            print(f"  {n}")
    if g.has_edge("교대_2", "교대_3"):
        print(f"  교대_2 -- {g['교대_2']['교대_3']['weight']:.2f}분 -- 교대_3")


def main() -> None:
    nodes = pd.read_csv(PROCESSED / "graph_nodes.csv", encoding=WRITE_ENCODING)
    run_edges = pd.read_csv(PROCESSED / "graph_edges.csv", encoding=WRITE_ENCODING)
    transfers = pd.read_csv(PROCESSED / "transfers.csv", encoding=WRITE_ENCODING)

    with LINE_GRAPH_PATH.open("rb") as f:
        line_graph = pickle.load(f)

    transfer_edges = build_transfer_edges(transfers, nodes)
    g = add_transfers_to_graph(line_graph, transfer_edges)
    mapping = physical_station_map(nodes)

    full_edges = pd.concat([run_edges, transfer_edges], ignore_index=True)
    full_edges.to_csv(
        PROCESSED / "graph_edges_full.csv", index=False, encoding=WRITE_ENCODING
    )
    mapping.to_csv(
        PROCESSED / "physical_station_nodes.csv", index=False, encoding=WRITE_ENCODING
    )
    nx.write_graphml(g, GRAPHML_PATH)
    with PICKLE_PATH.open("wb") as f:
        pickle.dump(g, f)

    summarize(g, len(run_edges), len(transfer_edges), mapping)
    print(f"output -> {PROCESSED / 'graph_edges_full.csv'}")
    print(f"output -> {PROCESSED / 'physical_station_nodes.csv'}")
    print(f"output -> {GRAPHML_PATH}")
    print(f"output -> {PICKLE_PATH}")


if __name__ == "__main__":
    main()
