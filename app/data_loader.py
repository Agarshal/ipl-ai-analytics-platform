"""Data loading and analytics utilities for IPL chatbot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd


@dataclass
class IPLDataStore:
    """Container class for loaded IPL datasets and precomputed stats."""

    matches: pd.DataFrame
    deliveries: pd.DataFrame
    runs_by_batsman_season: pd.DataFrame
    wickets_by_bowler_season: pd.DataFrame
    teams: list[str]


def _default_data_paths() -> Tuple[Path, Path]:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    return data_dir / "matches.csv", data_dir / "deliveries.csv"


def load_ipl_data(
    matches_path: str | Path | None = None,
    deliveries_path: str | Path | None = None,
) -> IPLDataStore:
    """
    Load IPL CSVs and precompute reusable aggregates.

    Expected columns:
    - matches.csv: id, season, team1, team2, winner, date, venue
    - deliveries.csv: match_id, batting_team, bowling_team, batsman, bowler, batsman_runs, total_runs, player_dismissed
    """
    if matches_path is None or deliveries_path is None:
        default_matches, default_deliveries = _default_data_paths()
        matches_path = matches_path or default_matches
        deliveries_path = deliveries_path or default_deliveries

    if matches_path == deliveries_path:
        unified = pd.read_csv(matches_path)
        matches = _build_matches_from_unified(unified)
        deliveries = unified.copy()
    else:
        matches = pd.read_csv(matches_path)
        deliveries = pd.read_csv(deliveries_path)

    matches = _standardize_matches_columns(matches)
    deliveries = _standardize_deliveries_columns(deliveries)

    matches = _clean_matches(matches)
    deliveries = _clean_deliveries(deliveries)

    deliveries_for_agg = deliveries.drop(columns=["season"], errors="ignore")

    runs_merged = deliveries_for_agg.merge(
        matches[["id", "season"]], left_on="match_id", right_on="id", how="left"
    )
    runs_by_batsman_season = (
        runs_merged
        .groupby(["season", "batsman"], as_index=False)["batsman_runs"]
        .sum()
        .rename(columns={"batsman_runs": "runs"})
    )

    wicket_events = deliveries[deliveries["player_dismissed"].notna()].copy()
    wicket_events = wicket_events.drop(columns=["season"], errors="ignore")
    wickets_merged = wicket_events.merge(
        matches[["id", "season"]], left_on="match_id", right_on="id", how="left"
    )
    wickets_by_bowler_season = (
        wickets_merged
        .groupby(["season", "bowler"], as_index=False)["player_dismissed"]
        .count()
        .rename(columns={"player_dismissed": "wickets"})
    )

    teams = sorted(
        set(matches["team1"].dropna().unique()).union(set(matches["team2"].dropna().unique()))
    )

    return IPLDataStore(
        matches=matches,
        deliveries=deliveries,
        runs_by_batsman_season=runs_by_batsman_season,
        wickets_by_bowler_season=wickets_by_bowler_season,
        teams=teams,
    )


def _build_matches_from_unified(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a matches-like dataframe from a single unified ball-by-ball IPL CSV.

    Expected unified columns (common variants supported later in standardization):
    - match_id, season/year, batting_team, bowling_team, match_won_by, venue, date
    """
    temp = df.copy()
    temp.columns = [str(c).strip() for c in temp.columns]
    lowered = {c.lower(): c for c in temp.columns}

    match_id_col = lowered.get("match_id") or lowered.get("id")
    if match_id_col is None:
        raise ValueError("Unified IPL CSV must include 'match_id' (or 'id') column.")

    win_col = lowered.get("match_won_by") or lowered.get("winner")
    season_col = lowered.get("season") or lowered.get("year")
    year_col = lowered.get("year")
    date_col = lowered.get("date")
    venue_col = lowered.get("venue")
    batting_col = lowered.get("batting_team")
    bowling_col = lowered.get("bowling_team")
    if batting_col is None or bowling_col is None:
        raise ValueError(
            "Unified IPL CSV must include 'batting_team' and 'bowling_team' columns."
        )

    # Collect participating teams per match from batting and bowling sides.
    team_pairs = (
        temp[[match_id_col, batting_col, bowling_col]]
        .dropna()
        .drop_duplicates()
        .groupby(match_id_col)
        .first()
        .reset_index()
    )
    team_pairs = team_pairs.rename(
        columns={
            match_id_col: "id",
            batting_col: "team1",
            bowling_col: "team2",
        }
    )

    extras = temp[[match_id_col]].copy()
    extras["id"] = extras[match_id_col]
    extras["season"] = temp[season_col] if season_col else 0
    extras["year"] = temp[year_col] if year_col else pd.NA
    extras["winner"] = temp[win_col] if win_col else "Unknown"
    extras["venue"] = temp[venue_col] if venue_col else "Unknown"
    extras["date"] = temp[date_col] if date_col else pd.NA
    extras = extras[["id", "season", "year", "winner", "venue", "date"]].drop_duplicates(subset=["id"])

    matches = team_pairs.merge(extras, on="id", how="left")
    return matches


def _standardize_matches_columns(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names for common Kaggle IPL matches datasets.

    Normalized output columns include:
    - id, season, team1, team2, winner, venue
    """
    matches = matches.copy()
    rename_map = {
        "match_id": "id",
        "matchid": "id",
        "winner_team": "winner",
    }
    matches.columns = [str(c).strip() for c in matches.columns]
    lowered = {c.lower(): c for c in matches.columns}

    for src_lower, dst in rename_map.items():
        if src_lower in lowered and dst not in matches.columns:
            matches = matches.rename(columns={lowered[src_lower]: dst})

    required = ["id", "season", "team1", "team2", "winner"]
    missing = [c for c in required if c not in matches.columns]
    if missing:
        raise ValueError(
            f"matches.csv is missing required columns: {missing}. "
            "Expected at least id, season, team1, team2, winner."
        )

    if "venue" not in matches.columns:
        matches["venue"] = "Unknown"
    return matches


def _standardize_deliveries_columns(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names for common Kaggle IPL ball-by-ball datasets.

    Handles variants:
    - batter -> batsman
    - batsman_run -> batsman_runs
    - total_run -> total_runs
    - is_wicket (bool/int) -> player_dismissed placeholder when wicket happened
    """
    deliveries = deliveries.copy()
    deliveries.columns = [str(c).strip() for c in deliveries.columns]

    lowered = {c.lower(): c for c in deliveries.columns}
    rename_candidates = {
        "batter": "batsman",
        "striker": "batsman",
        "batsman_run": "batsman_runs",
        "runs_batter": "batsman_runs",
        "total_run": "total_runs",
        "runs_total": "total_runs",
        "matchid": "match_id",
        "player_out": "player_dismissed",
    }
    for src_lower, dst in rename_candidates.items():
        if src_lower in lowered and dst not in deliveries.columns:
            deliveries = deliveries.rename(columns={lowered[src_lower]: dst})

    if "player_dismissed" not in deliveries.columns and "is_wicket" in lowered:
        is_wicket_col = lowered["is_wicket"]
        deliveries["player_dismissed"] = deliveries[is_wicket_col].apply(
            lambda x: "wicket" if pd.notna(x) and int(x) == 1 else pd.NA
        )

    required = ["match_id", "batsman", "bowler", "batsman_runs", "total_runs"]
    missing = [c for c in required if c not in deliveries.columns]
    if missing:
        raise ValueError(
            f"deliveries.csv is missing required columns: {missing}. "
            "Expected at least match_id, batsman, bowler, batsman_runs, total_runs."
        )

    if "player_dismissed" not in deliveries.columns:
        deliveries["player_dismissed"] = pd.NA

    return deliveries


def _clean_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for matches dataframe."""
    matches = matches.copy()
    if "year" in matches.columns:
        year_series = pd.to_numeric(matches["year"], errors="coerce")
    else:
        year_series = pd.Series([pd.NA] * len(matches), index=matches.index, dtype="object")

    # Handle values like "2007/08" by mapping to the second year (2008), which matches IPL season naming.
    season_text = matches["season"].astype(str)
    second_year_2digit = season_text.str.extract(r"^\s*(20\d{2})\s*/\s*(\d{2})\s*$")
    season_from_range = pd.Series(pd.NA, index=matches.index, dtype="object")
    valid_range = second_year_2digit[0].notna() & second_year_2digit[1].notna()
    if valid_range.any():
        first_year = second_year_2digit.loc[valid_range, 0].astype(int)
        second_two = second_year_2digit.loc[valid_range, 1].astype(int)
        season_from_range.loc[valid_range] = (
            (first_year // 100) * 100 + second_two
        ).astype(str)

    season_from_text = season_text.str.extract(r"(20\d{2})", expand=False)
    season_from_text = season_from_range.fillna(season_from_text)
    matches["season"] = season_from_text.fillna(
        year_series.astype("Int64").astype(str).replace("<NA>", pd.NA)
    )
    matches["season"] = pd.to_numeric(matches["season"], errors="coerce").fillna(0).astype(int)
    for col in ["team1", "team2", "winner", "venue"]:
        if col in matches.columns:
            matches[col] = matches[col].fillna("Unknown")
    return matches


def _clean_deliveries(deliveries: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for deliveries dataframe."""
    deliveries = deliveries.copy()
    for col in ["batsman_runs", "total_runs"]:
        deliveries[col] = pd.to_numeric(deliveries[col], errors="coerce").fillna(0).astype(int)
    if "player_dismissed" in deliveries.columns:
        deliveries["player_dismissed"] = deliveries["player_dismissed"].replace("", pd.NA)
    return deliveries
