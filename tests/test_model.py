import pandas as pd
import pytest

from player_value_model import make_features, predict_market_value, train_model
from prepare_dataset import merge_player_data


def test_make_features_uses_age_squared_and_per90_rates():
    features = make_features(
        pd.DataFrame(
            [
                {
                    "position": "Atacant",
                    "age": 20,
                    "goals": 10,
                    "assists": 5,
                    "minutes": 900,
                }
            ]
        )
    )

    assert features.iloc[0]["age_squared"] == 400
    assert features.iloc[0]["goals_per90"] == 1
    assert features.iloc[0]["assists_per90"] == 0.5


def test_make_features_handles_zero_minutes_without_inventing_stats():
    features = make_features(
        pd.DataFrame(
            [
                {
                    "position": "Portar",
                    "age": 22,
                    "goals": 0,
                    "assists": 0,
                    "minutes": 0,
                }
            ]
        )
    )

    assert features.iloc[0]["goals_per90"] == 0
    assert features.iloc[0]["assists_per90"] == 0


def test_goalkeeper_features_use_per_match_rates():
    features = make_features(
        pd.DataFrame(
            [
                {
                    "age": 30,
                    "minutes": 2700,
                    "matches_played": 30,
                    "saves": 90,
                    "clean_sheets": 12,
                    "goals_conceded": 30,
                }
            ]
        ),
        goalkeeper=True,
    )

    assert features.iloc[0]["age_squared"] == 900
    assert features.iloc[0]["saves_per_match"] == 3
    assert features.iloc[0]["clean_sheets_per_match"] == 0.4
    assert features.iloc[0]["goals_conceded_per_match"] == 1


def test_goalkeeper_rates_are_zero_without_appearances():
    features = make_features(
        pd.DataFrame(
            [
                {
                    "age": 24,
                    "minutes": 0,
                    "matches_played": 0,
                    "saves": 0,
                    "clean_sheets": 0,
                    "goals_conceded": 0,
                }
            ]
        ),
        goalkeeper=True,
    )

    assert features.iloc[0]["saves_per_match"] == 0
    assert features.iloc[0]["clean_sheets_per_match"] == 0


def test_defender_features_include_clean_sheets_and_defensive_actions():
    features = make_features(
        pd.DataFrame(
            [
                {
                    "position": "Fundas",
                    "age": 28,
                    "goals": 2,
                    "assists": 3,
                    "minutes": 2700,
                    "matches_played": 30,
                    "clean_sheets": 12,
                    "goals_conceded": 30,
                    "tackles": 90,
                    "clearances_blocks_interceptions": 270,
                }
            ]
        )
    )

    assert features.iloc[0]["clean_sheets_per_match"] == 0.4
    assert features.iloc[0]["goals_conceded_per_match"] == 1
    assert features.iloc[0]["tackles_per90"] == 3
    assert features.iloc[0]["clearances_blocks_interceptions_per90"] == 9


def test_merge_keeps_only_players_with_real_stats():
    market_values = pd.DataFrame(
        [
            {
                "name": "Santi Cazorla",
                "club": "Arsenal",
                "age": 32,
                "position_cat": 2,
                "market_value": 12,
            },
            {
                "name": "No Stats Player",
                "club": "Arsenal",
                "age": 21,
                "position_cat": 1,
                "market_value": 4,
            },
        ]
    )
    player_stats = pd.DataFrame(
        [
            {
                "first_name": "Santiago",
                "second_name": "Cazorla",
                "id": 10,
                "goals_scored": 2,
                "assists": 2,
                "minutes": 618,
                "saves": 0,
                "clean_sheets": 0,
                "goals_conceded": 0,
            }
        ]
    )
    match_appearances = pd.DataFrame(
        [{"id": 10, "matches_played": 20}]
    )

    merged = merge_player_data(
        market_values, player_stats, match_appearances
    )

    assert len(merged) == 1
    assert merged.iloc[0]["player"] == "Santi Cazorla"
    assert merged.iloc[0]["position"] == "Mijlocas"
    assert merged.iloc[0]["market_value_m_eur"] == 12
    assert merged.iloc[0]["matches_played"] == 20


def test_model_trains_and_predicts_nonnegative_value():
    positions = ["Atacant", "Mijlocas", "Fundas", "Portar"]
    rows = []
    for index in range(40):
        goals = index % 8
        assists = index % 5
        rows.append(
            {
                "position": positions[index % len(positions)],
                "player": f"Jucator {index}",
                "club": "Test FC",
                "age": 18 + index % 15,
                "goals": goals,
                "assists": assists,
                "minutes": 500 + index * 50,
                "matches_played": index % 20,
                "saves": index * 2,
                "clean_sheets": index % 10,
                "goals_conceded": index * 2,
                "market_value_m_eur": 2 + goals * 2 + assists + index % 4,
            }
        )
    data = pd.DataFrame(rows)

    model, metrics = train_model(data)
    prediction = predict_market_value(
        model,
        position="Atacant",
        age=24,
        goals=8,
        assists=4,
        minutes=2400,
    )
    goalkeeper_prediction = predict_market_value(
        model,
        position="Portar",
        age=30,
        minutes=2700,
        matches_played=30,
        saves=90,
        clean_sheets=12,
        goals_conceded=30,
    )

    assert prediction >= 0
    assert goalkeeper_prediction >= 0
    assert metrics["train_rows"] + metrics["test_rows"] == len(data)
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert len(metrics["players"]) == metrics["test_rows"]
    assert set(metrics["clubs"]) == {"Test FC"}


def test_model_rejects_missing_training_columns():
    with pytest.raises(ValueError, match="Lipsesc coloane"):
        train_model(pd.DataFrame({"age": [20] * 30}))
