# -*- coding: utf-8 -*-
"""
실험 절차 12~14번:
모든 물리적 역에 대해 폐쇄 시뮬레이션을 반복하고,
피해 순위와 중심성 순위를 Spearman 순위상관으로 비교한다.

ChatGPT 공유 대화 기준:
- 피해 순위는 네트워크 효율 감소율 D 기준
- 두 '순위'의 관계이므로 Spearman 순위상관계수가 자연스럽다
- 매개중심성을 주요 비교 대상으로 두고, 연결·근접도 함께 본다
- 가설은 아직 단정하지 않고, 양의 관계이지만 완전 일치하지는 않을 가능성을 검증한다
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr

from simulate_station_removal import (
    PROCESSED,
    WRITE_ENCODING,
    all_pairs_times,
    efficiency,
    load_graph,
    pair_metrics,
    physical_station_nodes,
    remove_station,
)


def simulate_all() -> pd.DataFrame:
    g = load_graph()
    station_nodes = physical_station_nodes(g)
    before = all_pairs_times(g)
    stations = sorted(station_nodes)
    rows = []

    for i, station in enumerate(stations, start=1):
        g_after, removed = remove_station(g, station, station_nodes)
        remaining = list(g_after.nodes)
        after = all_pairs_times(g_after)

        e_before = efficiency(remaining, before)
        e_after = efficiency(remaining, after)
        damage = 1.0 - (e_after / e_before) if e_before > 0 else 0.0
        disconnect_ratio, time_increase, n_disc, n_pairs = pair_metrics(
            remaining, before, after
        )

        rows.append(
            {
                "station": station,
                "n_removed_nodes": len(removed),
                "removed_nodes": "|".join(removed),
                "efficiency_before": e_before,
                "efficiency_after": e_after,
                "damage_D": damage,
                "disconnect_ratio": disconnect_ratio,
                "n_disconnected_pairs": n_disc,
                "n_comparable_pairs": n_pairs,
                "mean_time_increase_ratio": time_increase,
            }
        )
        if i % 20 == 0 or i == len(stations):
            print(f"[{i}/{len(stations)}] last={station}  D={damage:.5f}")

    df = pd.DataFrame(rows)
    df["damage_rank"] = (
        df["damage_D"].rank(method="min", ascending=False).astype(int)
    )
    return df.sort_values(["damage_rank", "station"]).reset_index(drop=True)


def correlate(comparison: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("betweenness_rank", "damage_rank", "매개중심성 vs 피해"),
        ("closeness_rank", "damage_rank", "근접중심성 vs 피해"),
        ("degree_rank", "damage_rank", "연결중심성 vs 피해"),
    ]
    rows = []
    for left, right, label in pairs:
        sp = spearmanr(comparison[left], comparison[right])
        kd = kendalltau(comparison[left], comparison[right])
        rows.append(
            {
                "pair": label,
                "spearman_rho": float(sp.statistic),
                "spearman_p": float(sp.pvalue),
                "kendall_tau": float(kd.statistic),
                "kendall_p": float(kd.pvalue),
                "n": int(len(comparison)),
            }
        )
    return pd.DataFrame(rows)


def print_summary(damage: pd.DataFrame, comparison: pd.DataFrame, corr: pd.DataFrame) -> None:
    print("\n=== 피해(효율 감소율 D) Top 10 ===")
    for _, row in damage.head(10).iterrows():
        print(
            f"{int(row.damage_rank):3d}. {row.station:12s}  "
            f"D={row.damage_D*100:7.4f}%  "
            f"단절={row.disconnect_ratio*100:6.3f}%  "
            f"시간증가={row.mean_time_increase_ratio*100:6.3f}%"
        )

    print("\n=== 순위상관계수 ===")
    for _, row in corr.iterrows():
        print(
            f"{row.pair:18s}  "
            f"Spearman ρ={row.spearman_rho:7.4f} (p={row.spearman_p:.4g})  "
            f"Kendall τ={row.kendall_tau:7.4f} (p={row.kendall_p:.4g})"
        )

    print("\n=== 매개중심성 vs 피해 순위 불일치 Top 10 ===")
    outliers = comparison.sort_values("rank_gap", ascending=False).head(10)
    for _, row in outliers.iterrows():
        print(
            f"{row.station:12s}  betweenness={int(row.betweenness_rank):3d}  "
            f"damage={int(row.damage_rank):3d}  gap={int(row.rank_gap):3d}"
        )


def main() -> None:
    print("simulating removal for all physical stations...")
    damage = simulate_all()

    centrality = pd.read_csv(
        PROCESSED / "centrality_stations.csv", encoding=WRITE_ENCODING
    )
    comparison = damage.merge(centrality, on="station", how="inner")
    comparison["rank_gap"] = (
        comparison["betweenness_rank"] - comparison["damage_rank"]
    ).abs()

    corr = correlate(comparison)

    damage_path = PROCESSED / "damage_stations.csv"
    comparison_path = PROCESSED / "rank_comparison.csv"
    corr_path = PROCESSED / "rank_correlation.csv"

    damage.to_csv(damage_path, index=False, encoding=WRITE_ENCODING)
    comparison.to_csv(comparison_path, index=False, encoding=WRITE_ENCODING)
    corr.to_csv(corr_path, index=False, encoding=WRITE_ENCODING)
    corr_path.with_suffix(".json").write_text(
        json.dumps(corr.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print_summary(damage, comparison, corr)
    print(f"\noutput -> {damage_path}")
    print(f"output -> {comparison_path}")
    print(f"output -> {corr_path}")


if __name__ == "__main__":
    main()
