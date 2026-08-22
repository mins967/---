# -*- coding: utf-8 -*-
"""
실험 절차 15번:
중심성 순위와 피해 순위가 크게 다른 역을 고르고,
노선 구조·지도로 원인을 분석한다.

ChatGPT 공유 대화 기준:
- 숫자표만 내지 말고 산점도와 불일치 역 지도를 만든다.
- 중심성은 높지만 우회가 많은 역 vs 중심성은 낮지만 병목인 역을 구분한다.
- 단절 때문인지, 우회 시간이 늘었기 때문인지를 지표로 나눈다.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from simulate_station_removal import PROCESSED, WRITE_ENCODING, load_graph

FIG_DIR = PROCESSED / "figures"
N_EACH = 5
PINNED = ["홍대입구", "신촌", "가락시장", "강동", "상왕십리"]


def korean_font() -> None:
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False


def classify(row: pd.Series) -> str:
    if row["betweenness_rank"] + 20 < row["damage_rank"]:
        return "과대평가"  # 이론은 중요, 실제 피해는 작음
    if row["damage_rank"] + 20 < row["betweenness_rank"]:
        return "과소평가"  # 이론은 덜 중요, 실제 피해는 큼
    return "대체로 일치"


def damage_cause(row: pd.Series) -> str:
    if row["disconnect_ratio"] >= 0.01 and row["mean_time_increase_ratio"] < 0.01:
        return "단절 우세"
    if row["disconnect_ratio"] < 0.001 and row["mean_time_increase_ratio"] >= 0.01:
        return "우회시간 우세"
    if row["disconnect_ratio"] >= 0.01:
        return "단절+우회"
    return "영향 작음"


def neighbor_summary(g: nx.Graph, station: str) -> str:
    nodes = [
        n
        for n, d in g.nodes(data=True)
        if d.get("physical_station") == station or d.get("station") == station
    ]
    names = []
    for node in nodes:
        for nb in g.neighbors(node):
            if g.nodes[nb].get("physical_station") == station:
                continue
            edge = g[node][nb]
            kind = "환승" if edge.get("edge_type") == "transfer" else "운행"
            names.append(f"{nb}({kind})")
    return "; ".join(sorted(set(names)))


def is_cut_station(g: nx.Graph, station: str) -> bool:
    nodes = [
        n
        for n, d in g.nodes(data=True)
        if d.get("physical_station") == station or d.get("station") == station
    ]
    before = nx.number_connected_components(g)
    g2 = g.copy()
    g2.remove_nodes_from(nodes)
    return nx.number_connected_components(g2) > before


def station_coords(nodes: pd.DataFrame) -> pd.DataFrame:
    return (
        nodes.dropna(subset=["lat", "lon"])
        .groupby("physical_station", as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"))
        .rename(columns={"physical_station": "station"})
    )


def plot_scatter(df: pd.DataFrame, focus: pd.DataFrame, path: Path) -> None:
    korean_font()
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.scatter(
        df["betweenness_rank"],
        df["damage_rank"],
        s=18,
        c="#9aa3ad",
        alpha=0.7,
        label="전체 역",
    )
    colors = {"과대평가": "#d9480f", "과소평가": "#1c7ed6", "대체로 일치": "#2f9e44"}
    for kind, sub in focus.groupby("type"):
        ax.scatter(
            sub["betweenness_rank"],
            sub["damage_rank"],
            s=46,
            c=colors[kind],
            label=kind,
            zorder=3,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["station"],
                (row["betweenness_rank"], row["damage_rank"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )
    n = len(df)
    ax.plot([1, n], [1, n], ls="--", c="#868e96", lw=1, label="순위 일치선")
    ax.set_xlabel("매개중심성 순위 (1=가장 중심적)")
    ax.set_ylabel("폐쇄 피해 순위 (1=피해 최대)")
    ax.set_title("매개중심성 순위와 역 폐쇄 피해 순위")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_map(
    g: nx.Graph, coords: pd.DataFrame, focus: pd.DataFrame, path: Path
) -> None:
    korean_font()
    coord_map = coords.set_index("station")[["lon", "lat"]]
    fig, ax = plt.subplots(figsize=(8.4, 7.2))

    for u, v, data in g.edges(data=True):
        su = g.nodes[u].get("physical_station")
        sv = g.nodes[v].get("physical_station")
        if su not in coord_map.index or sv not in coord_map.index:
            continue
        x1, y1 = coord_map.loc[su]
        x2, y2 = coord_map.loc[sv]
        style = dict(c="#ced4da", lw=0.6, alpha=0.55)
        if data.get("edge_type") == "transfer":
            style = dict(c="#fab005", lw=0.8, alpha=0.7, ls="--")
        ax.plot([x1, x2], [y1, y2], **style)

    ax.scatter(coords["lon"], coords["lat"], s=8, c="#adb5bd", zorder=2, label="1~8호선 역")
    colors = {"과대평가": "#d9480f", "과소평가": "#1c7ed6", "대체로 일치": "#2f9e44"}
    for kind, sub in focus.groupby("type"):
        merged = sub.merge(coords, on="station", how="inner")
        ax.scatter(
            merged["lon"],
            merged["lat"],
            s=70,
            c=colors[kind],
            zorder=4,
            label=kind,
        )
        for _, row in merged.iterrows():
            ax.annotate(row["station"], (row["lon"], row["lat"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

    ax.set_title("순위 불일치 역의 위치")
    ax.set_xlabel("경도")
    ax.set_ylabel("위도")
    ax.legend(frameon=False)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    g = load_graph()
    df = pd.read_csv(PROCESSED / "rank_comparison.csv", encoding=WRITE_ENCODING)
    nodes = pd.read_csv(PROCESSED / "graph_nodes.csv", encoding=WRITE_ENCODING)

    df["type"] = df.apply(classify, axis=1)
    df["cause"] = df.apply(damage_cause, axis=1)
    df["is_cut"] = df["station"].map(lambda s: is_cut_station(g, s))
    df["neighbors"] = df["station"].map(lambda s: neighbor_summary(g, s))

    over = df[df["type"] == "과대평가"].sort_values("rank_gap", ascending=False).head(N_EACH)
    under = df[df["type"] == "과소평가"].sort_values("rank_gap", ascending=False).head(N_EACH)
    pinned = df[df["station"].isin(PINNED)]
    focus = (
        pd.concat([over, under, pinned], ignore_index=True)
        .drop_duplicates(subset=["station"])
        .sort_values(["type", "rank_gap"], ascending=[True, False])
        .reset_index(drop=True)
    )

    focus_path = PROCESSED / "outlier_stations.csv"
    focus.to_csv(focus_path, index=False, encoding=WRITE_ENCODING)

    coords = station_coords(nodes)
    plot_scatter(df, focus, FIG_DIR / "rank_scatter.png")
    plot_map(g, coords, focus, FIG_DIR / "outlier_map.png")

    print("=== 과대평가: 매개중심성은 높은데 피해는 작음 ===")
    for _, row in over.iterrows():
        print(
            f"{row.station:12s}  B={int(row.betweenness_rank):3d}  "
            f"피해={int(row.damage_rank):3d}  절단점={row.is_cut}  "
            f"{row.cause}  D={row.damage_D*100:.3f}%"
        )
    print("\n=== 과소평가: 매개중심성은 낮은데 피해는 큼 ===")
    for _, row in under.iterrows():
        print(
            f"{row.station:12s}  B={int(row.betweenness_rank):3d}  "
            f"피해={int(row.damage_rank):3d}  절단점={row.is_cut}  "
            f"{row.cause}  D={row.damage_D*100:.3f}%"
        )

    print(f"\noutput -> {focus_path}")
    print(f"output -> {FIG_DIR / 'rank_scatter.png'}")
    print(f"output -> {FIG_DIR / 'outlier_map.png'}")


if __name__ == "__main__":
    main()
