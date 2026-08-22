# -*- coding: utf-8 -*-
"""Seoul Metro public CSV -> cleaned experiment datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = DATA_DIR / "processed"

READ_ENCODING = "cp949"
WRITE_ENCODING = "utf-8-sig"

GLOBAL_ALIASES: Dict[str, str] = {
    "\uc11c\uc6b8\uc5ed": "\uc11c\uc6b8",
    "\uc2e0\ub0b4\uc5ed": "\uc2e0\ub0b4",
    "\ucd1d\uc2e0\ub300\uc785\uad6c": "\uc774\uc218",
}

LINE_ALIASES: Dict[Tuple[str, str], str] = {
    ("7", "\uc790\uc591"): "\ub69d\uc12c\uc720\uc6d0\uc9c0",
}

COL_LINE = "\ud638\uc120"
COL_STATION = "\uc5ed\uba85"
COL_TRAVEL = "\uc18c\uc694\uc2dc\uac04"
COL_DIST = "\uc5ed\uac04\uac70\ub9ac(km)"
COL_CUM = "\ud638\uc120\ubcc4\ub204\uacc4(km)"
COL_TRANS_STATION = "\ud658\uc2b9\uc5ed\uba85"
COL_TRANS_LINE = "\ud658\uc2b9\ub178\uc120"
COL_TRANS_DIST = "\ud658\uc2b9\uac70\ub9ac"
COL_TRANS_TIME = "\ud658\uc2b9\uc18c\uc694\uc2dc\uac04"
COL_LAT = "\uc704\ub3c4"
COL_LON = "\uacbd\ub3c4"
COL_CODE = "\uace0\uc720\uc5ed\ubc88\ud638(\uc678\ubd80\uc5ed\ucf54\ub4dc)"


def find_source_file(suffix: str) -> Path:
    matches = [p for p in DATA_DIR.glob("*.csv") if suffix in p.name and not p.name.startswith("sample")]
    if not matches:
        raise FileNotFoundError(f"Cannot find CSV containing: {suffix}")
    return sorted(matches)[0]


def parse_mmss(value: object) -> float:
    text = str(value).strip()
    if not text or text in {"0", "00:00", "0:00"}:
        return 0.0
    if ":" not in text:
        return float(text)
    minutes, seconds = text.split(":", 1)
    return int(minutes) + int(seconds) / 60.0


def normalize_station(name: object, line: object) -> str:
    text = str(name).strip().replace(" ", "")
    line_str = str(line)

    if (line_str, text) in LINE_ALIASES:
        return LINE_ALIASES[(line_str, text)]
    if text in GLOBAL_ALIASES:
        return GLOBAL_ALIASES[text]
    if text.endswith("\uc5ed") and text != "\ub3d9\ub300\ubb38\uc5ed\uc0ac\ubb38\ud654\uacf5\uc6d0":
        candidate = text[:-1]
        if candidate:
            return candidate
    return text


def physical_station(name: str) -> str:
    return GLOBAL_ALIASES.get(name, name)


def parse_transfer_line(value: object) -> Optional[str]:
    text = str(value).strip()
    suffix = "\ud638\uc120"
    if text.endswith(suffix):
        return text[: -len(suffix)]
    return None


def load_segments(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=READ_ENCODING)
    df["line"] = df[COL_LINE].astype(str)
    df["station"] = df.apply(lambda r: normalize_station(r[COL_STATION], r["line"]), axis=1)
    df["physical_station"] = df["station"].map(physical_station)
    df["minutes_from_prev"] = df[COL_TRAVEL].map(parse_mmss)
    df["distance_km_from_prev"] = pd.to_numeric(df[COL_DIST], errors="coerce").fillna(0)
    df["cumulative_km"] = pd.to_numeric(df[COL_CUM], errors="coerce")
    return df


def build_segments(seg_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for line, group in seg_df.groupby("line", sort=False):
        stations = group.reset_index(drop=True)
        for i in range(1, len(stations)):
            minutes = float(stations.loc[i, "minutes_from_prev"])
            if minutes <= 0:
                continue
            rows.append(
                {
                    "line": line,
                    "from_station": stations.loc[i - 1, "station"],
                    "to_station": stations.loc[i, "station"],
                    "minutes": round(minutes, 4),
                    "distance_km": float(stations.loc[i, "distance_km_from_prev"]),
                }
            )
    return pd.DataFrame(rows)


def build_stations(seg_df: pd.DataFrame, coord_df: pd.DataFrame) -> pd.DataFrame:
    coord_df = coord_df.copy()
    coord_df["line"] = coord_df[COL_LINE].astype(str)
    coord_df["station"] = coord_df.apply(
        lambda r: normalize_station(r[COL_STATION], r["line"]), axis=1
    )
    coord_lookup: Dict[Tuple[str, str], pd.Series] = {}
    for _, crow in coord_df.iterrows():
        coord_lookup[(str(crow["line"]), crow["station"])] = crow

    rows: List[dict] = []
    for line, group in seg_df.groupby("line", sort=False):
        group = group.reset_index(drop=True)
        for order, (_, row) in enumerate(group.iterrows(), start=1):
            key = (str(line), row["station"])
            coord = coord_lookup.get(key)
            rows.append(
                {
                    "line": line,
                    "station": row["station"],
                    "physical_station": row["physical_station"],
                    "line_order": order,
                    "minutes_from_prev": row["minutes_from_prev"],
                    "distance_km_from_prev": row["distance_km_from_prev"],
                    "cumulative_km": row["cumulative_km"],
                    "lat": coord[COL_LAT] if coord is not None else None,
                    "lon": coord[COL_LON] if coord is not None else None,
                    "external_code": coord[COL_CODE] if coord is not None else None,
                }
            )
    return pd.DataFrame(rows)


def build_transfers(path: Path, valid_stations: Set[Tuple[str, str]]) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=READ_ENCODING)
    rows: List[dict] = []
    seen: Set[Tuple[str, str, str]] = set()
    valid_lines = {str(i) for i in range(1, 9)}

    for _, row in df.iterrows():
        line_a = str(row[COL_LINE])
        line_b = parse_transfer_line(row[COL_TRANS_LINE])
        if line_b is None or line_a not in valid_lines or line_b not in valid_lines:
            continue
        if line_a == line_b:
            continue

        station = normalize_station(row[COL_TRANS_STATION], line_a)
        if (line_a, station) not in valid_stations or (line_b, station) not in valid_stations:
            continue

        pair_key = tuple(sorted([line_a, line_b]) + [station])
        if pair_key in seen:
            continue
        seen.add(pair_key)

        rows.append(
            {
                "station": station,
                "physical_station": physical_station(station),
                "line_a": line_a,
                "line_b": line_b,
                "minutes": round(parse_mmss(row[COL_TRANS_TIME]), 4),
                "distance_m": int(row[COL_TRANS_DIST]),
            }
        )
    return pd.DataFrame(rows)


def build_name_mapping(
    seg_df: pd.DataFrame, trans_df: pd.DataFrame, coord_df: pd.DataFrame
) -> pd.DataFrame:
    records: List[dict] = []

    def add(original: object, normalized: str, source: str, line: str = "") -> None:
        original_text = str(original).strip()
        if original_text == normalized:
            return
        records.append(
            {
                "source": source,
                "line": line,
                "original_name": original_text,
                "normalized_name": normalized,
            }
        )

    for _, row in seg_df.iterrows():
        add(row[COL_STATION], row["station"], "segments", row["line"])

    for _, row in trans_df.iterrows():
        add(
            row[COL_TRANS_STATION],
            normalize_station(row[COL_TRANS_STATION], row[COL_LINE]),
            "transfers",
            str(row[COL_LINE]),
        )

    for _, row in coord_df.iterrows():
        line = str(row[COL_LINE])
        add(row[COL_STATION], normalize_station(row[COL_STATION], line), "coordinates", line)

    return (
        pd.DataFrame(records)
        .drop_duplicates()
        .sort_values(["source", "line", "original_name"])
        .reset_index(drop=True)
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    segment_file = find_source_file("_240810")
    transfer_file = find_source_file("_20251231")
    coord_file = find_source_file("_20250814")

    seg_raw = load_segments(segment_file)
    coord_raw = pd.read_csv(coord_file, encoding=READ_ENCODING)
    trans_raw = pd.read_csv(transfer_file, encoding=READ_ENCODING)

    stations = build_stations(seg_raw, coord_raw)
    segments = build_segments(seg_raw)
    valid_nodes = set(zip(stations["line"].astype(str), stations["station"].astype(str)))
    transfers = build_transfers(transfer_file, valid_nodes)
    name_mapping = build_name_mapping(seg_raw, trans_raw, coord_raw)

    stations.to_csv(OUT_DIR / "stations.csv", index=False, encoding=WRITE_ENCODING)
    segments.to_csv(OUT_DIR / "segments.csv", index=False, encoding=WRITE_ENCODING)
    transfers.to_csv(OUT_DIR / "transfers.csv", index=False, encoding=WRITE_ENCODING)
    name_mapping.to_csv(OUT_DIR / "name_mapping.csv", index=False, encoding=WRITE_ENCODING)

    missing_coords = stations[stations["lat"].isna()][["line", "station"]]
    if not missing_coords.empty:
        missing_coords.to_csv(
            OUT_DIR / "missing_coordinates.csv", index=False, encoding=WRITE_ENCODING
        )

    print(f"stations:  {len(stations)} rows")
    print(f"segments:  {len(segments)} rows")
    print(f"transfers: {len(transfers)} rows")
    print(f"renamed:   {len(name_mapping)} entries")
    if not missing_coords.empty:
        print(f"missing coordinates: {len(missing_coords)}")
    print(f"output -> {OUT_DIR}")


if __name__ == "__main__":
    main()
