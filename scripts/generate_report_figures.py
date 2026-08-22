# -*- coding: utf-8 -*-
"""Generate report figures: network map, rank scatter, outlier map."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "report" / "figures"
GRAPH_PATH = PROCESSED / "metro_graph.gpickle"

LINE_COLORS = {
    "1": "#0D3692",
    "2": "#00A84D",
    "3": "#EF7C1C",
    "4": "#00A5DE",
    "5": "#996CAC",
    "6": "#CD7C2F",
    "7": "#747F00",
    "8": "#E6186C",
}


def korean_font() -> None:
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False


def load_graph():
    with GRAPH_PATH.open("rb") as f:
        return pickle.load(f)


def station_coords(nodes: pd.DataFrame) -> pd.DataFrame:
    return (
        nodes.dropna(subset=["lat", "lon"])
        .groupby("physical_station", as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"))
        .rename(columns={"physical_station": "station"})
    )


def plot_network(g, coords: pd.DataFrame, path: Path) -> None:
    korean_font()
    coord_map = coords.set_index("station")[["lon", "lat"]]
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    drawn = set()
    for u, v, data in g.edges(data=True):
        su = g.nodes[u].get("physical_station")
        sv = g.nodes[v].get("physical_station")
        if su not in coord_map.index or sv not in coord_map.index:
            continue
        x1, y1 = coord_map.loc[su]
        x2, y2 = coord_map.loc[sv]
        if data.get("edge_type") == "transfer":
            ax.plot([x1, x2], [y1, y2], c="#868e96", lw=0.7, ls="--", alpha=0.45, zorder=1)
            continue
        line = str(data.get("line", "1"))
        color = LINE_COLORS.get(line, "#868e96")
        ax.plot([x1, x2], [y1, y2], c=color, lw=1.4, alpha=0.85, zorder=2)
        drawn.add(line)
    ax.scatter(coords["lon"], coords["lat"], s=7, c="#212529", zorder=3, linewidths=0)
    handles = [
        plt.Line2D([0], [0], color=LINE_COLORS[k], lw=2, label=f"{k}호선")
        for k in sorted(drawn, key=int)
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right", ncol=2, fontsize=8)
    ax.set_title("서울교통공사 1~8호선 가중 그래프")
    ax.set_xlabel("경도")
    ax.set_ylabel("위도")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, path: Path) -> None:
    korean_font()
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    ax.scatter(df["betweenness_rank"], df["damage_rank"], s=16, c="#4c6ef5", alpha=0.55)
    n = len(df)
    ax.plot([1, n], [1, n], ls="--", c="#868e96", lw=1)
    labels = {
        "홍대입구": (8, 8),
        "신촌": (8, -10),
        "가락시장": (8, 8),
        "강동": (8, -10),
        "상왕십리": (8, 8),
        "남구로": (8, 8),
        "동대문역사문화공원": (8, 8),
    }
    for name, offset in labels.items():
        row = df[df["station"] == name].iloc[0]
        ax.scatter([row.betweenness_rank], [row.damage_rank], s=42, c="#d9480f", zorder=4)
        ax.annotate(
            name,
            (row.betweenness_rank, row.damage_rank),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
        )
    ax.set_xlabel("매개중심성 순위 (1=가장 중심적)")
    ax.set_ylabel("폐쇄 피해 순위 (1=피해 최대)")
    ax.set_title("매개중심성 순위와 역 폐쇄 피해 순위")
    ax.invert_xaxis()
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_outliers(g, coords: pd.DataFrame, df: pd.DataFrame, path: Path) -> None:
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
        c = "#ced4da"
        lw = 0.55
        if data.get("edge_type") != "transfer":
            c = LINE_COLORS.get(str(data.get("line", "")), "#ced4da")
            lw = 0.9
        ax.plot([x1, x2], [y1, y2], c=c, lw=lw, alpha=0.55)
    ax.scatter(coords["lon"], coords["lat"], s=6, c="#adb5bd", zorder=2)

    over = ["홍대입구", "신촌", "상왕십리"]
    under = ["가락시장", "강동", "남구로"]
    for names, color, label in (
        (over, "#d9480f", "과대평가 (이론↑ 피해↓)"),
        (under, "#1c7ed6", "과소평가 (이론↓ 피해↑)"),
    ):
        sub = coords[coords["station"].isin(names)]
        ax.scatter(sub["lon"], sub["lat"], s=78, c=color, zorder=4, label=label)
        for _, row in sub.iterrows():
            ax.annotate(row["station"], (row["lon"], row["lat"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_title("순위 불일치 역의 지도상 위치")
    ax.set_xlabel("경도")
    ax.set_ylabel("위도")
    ax.legend(frameon=False, loc="lower right")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_damage_hist(df: pd.DataFrame, path: Path) -> None:
    korean_font()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.hist(df["damage_D"] * 100, bins=20, color="#4c6ef5", edgecolor="white")
    ax.set_xlabel("효율 감소율 $D$ (%)")
    ax.set_ylabel("역 수")
    ax.set_title("역 폐쇄 시 피해도 분포")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    g = load_graph()
    nodes = pd.read_csv(PROCESSED / "graph_nodes.csv", encoding="utf-8-sig")
    ranks = pd.read_csv(PROCESSED / "rank_comparison.csv", encoding="utf-8-sig")
    coords = station_coords(nodes)
    plot_network(g, coords, FIG / "network_map.png")
    plot_scatter(ranks, FIG / "rank_scatter.png")
    plot_outliers(g, coords, ranks, FIG / "outlier_map.png")
    plot_damage_hist(ranks, FIG / "damage_hist.png")
    print(f"wrote figures to {FIG}")


if __name__ == "__main__":
    main()
