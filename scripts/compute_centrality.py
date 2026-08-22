# -*- coding: utf-8 -*-
"""
실험 절차 8번:
모든 노드의 연결·근접·매개중심성을 계산하고, 물리적 역 단위로 순위를 만든다.

ChatGPT 공유 대화 기준:
- 연결중심성: 바로 갈 수 있는 방향이 얼마나 많은가
- 근접중심성: 1~8호선 전체에 얼마나 빨리 갈 수 있는 위치인가
- 매개중심성: 다른 사람들이 이동할 때 얼마나 자주 이 역을 거쳐야 하는가
- 핵심 질문("많은 경로가 지나가는 중심적인 역")은 매개중심성과 가장 직접 대응
- 세 지표를 모두 계산하되, 매개중심성을 주요 비교 대상으로 둔다
- 환승역은 노선별 노드가 있으므로, 같은 물리적 역은 대표값(최댓값)으로 묶는다
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List

import networkx as nx
import pandas as pd

PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
GRAPH_PATH = PROCESSED / "metro_graph.gpickle"
WRITE_ENCODING = "utf-8-sig"


def load_graph() -> nx.Graph:
    with GRAPH_PATH.open("rb") as f:
        return pickle.load(f)


def compute_node_centralities(g: nx.Graph) -> pd.DataFrame:
    degree = nx.degree_centrality(g)
    closeness = nx.closeness_centrality(g, distance="weight")
    betweenness = nx.betweenness_centrality(g, weight="weight", normalized=True)

    rows = []
    for node, data in g.nodes(data=True):
        rows.append(
            {
                "node_id": node,
                "station": data.get("station", ""),
                "line": data.get("line", ""),
                "physical_station": data.get("physical_station", data.get("station", "")),
                "degree": degree[node],
                "closeness": closeness[node],
                "betweenness": betweenness[node],
            }
        )
    return pd.DataFrame(rows)


def rank_descending(series: pd.Series) -> pd.Series:
    return series.rank(method="min", ascending=False).astype(int)


def aggregate_stations(node_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        node_df.groupby("physical_station", as_index=False)
        .agg(
            n_nodes=("node_id", "nunique"),
            lines=("line", lambda s: "|".join(sorted(set(map(str, s))))),
            degree=("degree", "max"),
            closeness=("closeness", "max"),
            betweenness=("betweenness", "max"),
        )
        .rename(columns={"physical_station": "station"})
    )
    grouped["degree_rank"] = rank_descending(grouped["degree"])
    grouped["closeness_rank"] = rank_descending(grouped["closeness"])
    grouped["betweenness_rank"] = rank_descending(grouped["betweenness"])
    return grouped.sort_values(
        ["betweenness_rank", "station"]
    ).reset_index(drop=True)


def print_top(df: pd.DataFrame, col: str, rank_col: str, title: str, k: int = 10) -> None:
    print(f"=== {title} Top {k} ===")
    top = df.sort_values([rank_col, "station"]).head(k)
    for _, row in top.iterrows():
        print(
            f"{int(row[rank_col]):3d}. {row['station']:12s}  "
            f"{col}={row[col]:.6f}  노선={row['lines']}"
        )
    print()


def main() -> None:
    g = load_graph()
    print(f"nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")

    node_df = compute_node_centralities(g)
    station_df = aggregate_stations(node_df)

    node_path = PROCESSED / "centrality_nodes.csv"
    station_path = PROCESSED / "centrality_stations.csv"
    node_df.to_csv(node_path, index=False, encoding=WRITE_ENCODING)
    station_df.to_csv(station_path, index=False, encoding=WRITE_ENCODING)

    print_top(station_df, "betweenness", "betweenness_rank", "매개중심성 (주요 비교)")
    print_top(station_df, "closeness", "closeness_rank", "근접중심성")
    print_top(station_df, "degree", "degree_rank", "연결중심성")

    print(f"physical stations ranked: {len(station_df)}")
    print(f"output -> {node_path}")
    print(f"output -> {station_path}")


if __name__ == "__main__":
    main()
