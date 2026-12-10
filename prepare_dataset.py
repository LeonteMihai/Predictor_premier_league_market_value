"""Download and combine real historical EPL statistics and market values."""

from __future__ import annotations

import re
import unicodedata
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "data" / "premier_league_players.csv"

MARKET_VALUES_URL = (
    "https://raw.githubusercontent.com/shakir5154/"
    "Linear-Regression-to-predict-Market-Value/"
    "85a594403278f7c322c81f8ef9ae1a2f20907dc8/epldata_final.csv"
)
PLAYER_STATS_URL = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
    "7ca01d3821a68ced454cd1f2195be40ed697629b/"
    "data/2016-17/players_raw.csv"
)
GAMEWEEK_URL = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
    "7ca01d3821a68ced454cd1f2195be40ed697629b/"
    "data/2016-17/gws/gw{gameweek}.csv"
)

POSITION_LABELS = {
    1: "Atacant",
    2: "Mijlocas",
    3: "Fundas",
    4: "Portar",
}

NAME_ALIASES = {
    "gabrielpaulista": "gabrielarmandodeabreu",
    "santicazorla": "santiagocazorla",
    "emilianomartinez": "damianemilianomartinez",
    "bradsmith": "bradleysmith",
    "diegocosta": "diegodasilvacosta",
    "marcosalonsomendoza": "marcosalonso",
    "eduardocarvalho": "eduardodosreiscarvalho",
}


def normalize_name(name: str) -> str:
    ascii_name = (
        unicodedata.normalize("NFKD", name)
        .encode("ascii", errors="ignore")
        .decode("ascii")
        .lower()
    )
    return re.sub(r"[^a-z0-9]", "", ascii_name)


def download_csv(url: str, *, encoding: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(BytesIO(response.content), encoding=encoding)


def download_match_appearances() -> pd.DataFrame:
    gameweeks = []
    for gameweek in range(1, 39):
        data = download_csv(
            GAMEWEEK_URL.format(gameweek=gameweek), encoding="latin-1"
        )
        if not {"element", "minutes"}.issubset(data.columns):
            raise ValueError(
                f"Fișierul gameweek {gameweek} nu conține element și minutes."
            )
        columns = ["element", "minutes"]
        for column in (
            "tackles",
            "clearances_blocks_interceptions",
            "recoveries",
        ):
            if column in data.columns:
                columns.append(column)
        gameweeks.append(
            data[columns].rename(columns={"element": "id"})
        )

    appearances = pd.concat(gameweeks, ignore_index=True)
    appearances["id"] = pd.to_numeric(appearances["id"], errors="coerce")
    appearances["minutes"] = pd.to_numeric(
        appearances["minutes"], errors="coerce"
    )
    appearances["played"] = appearances["minutes"].gt(0).astype(int)
    aggregate_columns = ["played"]
    for column in (
        "tackles",
        "clearances_blocks_interceptions",
        "recoveries",
    ):
        if column in appearances.columns:
            appearances[column] = pd.to_numeric(
                appearances[column], errors="coerce"
            ).fillna(0)
            aggregate_columns.append(column)

    result = (
        appearances.dropna(subset=["id"])
        .groupby("id", as_index=False)[aggregate_columns]
        .sum()
    )
    result = result.rename(columns={"played": "matches_played"})
    return result


def merge_player_data(
    market_values: pd.DataFrame,
    player_stats: pd.DataFrame,
    match_appearances: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only players with real stats and a recorded market value."""
    required_market_columns = {
        "name",
        "club",
        "age",
        "position_cat",
        "market_value",
    }
    required_stats_columns = {
        "first_name",
        "second_name",
        "id",
        "goals_scored",
        "assists",
        "minutes",
        "saves",
        "clean_sheets",
        "goals_conceded",
    }
    required_appearance_columns = {
        "id",
        "matches_played",
    }
    missing_market = required_market_columns - set(market_values.columns)
    missing_stats = required_stats_columns - set(player_stats.columns)
    missing_appearances = required_appearance_columns - set(
        match_appearances.columns
    )
    if missing_market or missing_stats or missing_appearances:
        raise ValueError(
            "Sursa nu are coloanele necesare. "
            f"Lipsesc din cotele de piata: {sorted(missing_market)}; "
            f"lipsesc din statistici: {sorted(missing_stats)}; "
            f"lipsesc din apariții: {sorted(missing_appearances)}."
        )

    values = market_values.copy()
    stats = player_stats.copy()
    stats["id"] = pd.to_numeric(stats["id"], errors="coerce")
    appearances = match_appearances.copy()
    appearances["id"] = pd.to_numeric(appearances["id"], errors="coerce")
    stats = stats.merge(
        appearances,
        on="id",
        how="left",
        validate="one_to_one",
    )
    stats["matches_played"] = stats["matches_played"].fillna(0)
    values["player_key"] = values["name"].map(normalize_name)
    stats["player_key"] = (
        stats["first_name"].fillna("")
        + " "
        + stats["second_name"].fillna("")
    ).map(normalize_name)
    values["player_key"] = values["player_key"].replace(NAME_ALIASES)

    if stats["player_key"].duplicated().any():
        raise ValueError("Sursa statisticilor conține nume de jucători duplicate.")

    extra_columns = [
        "points_per_game",
        "total_points",
        "bonus",
        "bps",
        "ict_index",
        "influence",
        "creativity",
        "threat",
        "selected_by_percent",
        "form",
        "tackles",
        "clearances_blocks_interceptions",
        "recoveries",
        "tackles",
        "clearances_blocks_interceptions",
        "recoveries",
    ]
    available_extra_columns = [
        column for column in extra_columns if column in stats.columns
    ]
    merged = values.merge(
        stats[
            [
                "player_key",
                "goals_scored",
                "assists",
                "minutes",
                "saves",
                "clean_sheets",
                "goals_conceded",
                "matches_played",
                *available_extra_columns,
            ]
        ],
        on="player_key",
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError(
            "Nu s-au putut asocia statisticile cu valorile de piață."
        )
    merged = merged.loc[:, ~merged.columns.duplicated()]

    merged["position_cat"] = pd.to_numeric(
        merged["position_cat"], errors="coerce"
    )
    merged["position"] = merged["position_cat"].map(POSITION_LABELS)
    rename_columns = {
        "name": "player",
        "club": "club",
        "age": "age",
        "goals_scored": "goals",
        "assists": "assists",
        "minutes": "minutes",
        "saves": "saves",
        "clean_sheets": "clean_sheets",
        "goals_conceded": "goals_conceded",
        "matches_played": "matches_played",
        "market_value": "market_value_m_eur",
        "points_per_game": "rating",
        "total_points": "total_points",
        "bonus": "bonus",
        "bps": "bps",
        "ict_index": "ict_index",
        "influence": "influence",
        "creativity": "creativity",
        "threat": "threat",
        "selected_by_percent": "selected_by_percent",
        "form": "form",
        "tackles": "tackles",
        "clearances_blocks_interceptions": "clearances_blocks_interceptions",
        "recoveries": "recoveries",
    }
    result = merged.rename(
        columns=rename_columns
    )
    output_extra_columns = [
        column
        for column in (
            "rating",
            "total_points",
            "bonus",
            "bps",
            "ict_index",
            "influence",
            "creativity",
            "threat",
            "selected_by_percent",
            "form",
            "tackles",
            "clearances_blocks_interceptions",
            "recoveries",
        )
        if column in result.columns
    ]
    result = result[
        [
            "player",
            "club",
            "position",
            "age",
            "goals",
            "assists",
            "minutes",
            "saves",
            "clean_sheets",
            "goals_conceded",
            "matches_played",
            "market_value_m_eur",
            *output_extra_columns,
        ]
    ]
    numeric_columns = [
        "age",
        "goals",
        "assists",
        "minutes",
        "market_value_m_eur",
        "rating",
        "total_points",
        "bonus",
        "bps",
        "ict_index",
        "influence",
        "creativity",
        "threat",
        "selected_by_percent",
        "form",
    ]
    for column in numeric_columns:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in (
        "tackles",
        "clearances_blocks_interceptions",
        "recoveries",
    ):
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column], errors="coerce"
            ).fillna(0)
    present_numeric_columns = [
        column for column in numeric_columns if column in result.columns
    ]
    result = result.dropna(subset=present_numeric_columns + ["position"])
    result = result[
        (result["age"] > 0)
        & (result["goals"] >= 0)
        & (result["assists"] >= 0)
        & (result["minutes"] >= 0)
        & (result["saves"] >= 0)
        & (result["clean_sheets"] >= 0)
        & (result["goals_conceded"] >= 0)
        & (result["matches_played"] >= 0)
        & (result["market_value_m_eur"] >= 0)
    ].reset_index(drop=True)

    return result


def main() -> None:
    print("Downloading EPL 2016/17 stats and 2017/18 market values...")
    market_values = download_csv(MARKET_VALUES_URL, encoding="utf-8")
    player_stats = download_csv(PLAYER_STATS_URL, encoding="latin-1")
    match_appearances = download_match_appearances()
    dataset = merge_player_data(market_values, player_stats, match_appearances)
    if len(dataset) < 100:
        raise ValueError(
            "Fewer than 100 players matched between the sources; "
            "check the source files and name matching before training."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_PATH, index=False)

    matched = len(dataset)
    unmatched = len(market_values) - matched
    print(f"Dataset real creat: {OUTPUT_PATH}")
    print(f"Matched players: {matched}; without matching stats: {unmatched}.")
    print("Unmatched values were not filled in or generated.")


if __name__ == "__main__":
    main()