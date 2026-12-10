"""Position-aware linear models for historical market values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUTFIELD_REQUIRED_FEATURES = {
    "position",
    "age",
    "goals",
    "assists",
    "minutes",
}
GOALKEEPER_REQUIRED_FEATURES = {
    "age",
    "minutes",
    "matches_played",
    "saves",
    "clean_sheets",
    "goals_conceded",
}
REQUIRED_DATA_COLUMNS = (
    OUTFIELD_REQUIRED_FEATURES
    | GOALKEEPER_REQUIRED_FEATURES
    | {"market_value_m_eur"}
)
OUTFIELD_NUMERIC_FEATURES = [
    "age",
    "age_squared",
    "minutes",
    "goals_per90",
    "assists_per90",
    "rating",
    "total_points_per90",
    "bonus_per90",
    "bps_per90",
    "ict_index_per90",
    "clean_sheets_per_match",
    "goals_conceded_per_match",
    "tackles_per90",
    "clearances_blocks_interceptions_per90",
]
GOALKEEPER_NUMERIC_FEATURES = [
    "age",
    "age_squared",
    "minutes",
    "saves_per_match",
    "clean_sheets_per_match",
    "goals_conceded_per_match",
    "goals_conceded_per_match_squared",
    "rating",
    "total_points_per90",
    "bonus_per90",
    "bps_per90",
]
POSITIONS = {"Atacant", "Mijlocas", "Fundas", "Portar"}


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_DATA_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Lipsesc coloane necesare: {', '.join(sorted(missing))}.")
    if len(data) < 25:
        raise ValueError(
            "Sunt necesare cel puțin 25 de rânduri reale pentru antrenare și testare."
        )

    clean = data.copy()
    numeric_columns = [
        "age",
        "goals",
        "assists",
        "minutes",
        "matches_played",
        "saves",
        "clean_sheets",
        "goals_conceded",
        "market_value_m_eur",
    ]
    for column in numeric_columns:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean["position"] = clean["position"].astype("string").str.strip()

    if clean[numeric_columns].isna().any().any() or clean["position"].isna().any():
        raise ValueError("Datasetul conține valori lipsă sau nenumerice.")
    if clean["position"].eq("").any():
        raise ValueError("Datasetul conține poziții goale.")
    if not clean["position"].isin(POSITIONS).all():
        raise ValueError("Datasetul conține poziții necunoscute.")
    if (clean[numeric_columns] < 0).any().any():
        raise ValueError("Statisticile și valorile de piață nu pot fi negative.")
    if (clean["age"] == 0).any():
        raise ValueError("Vârsta trebuie să fie pozitivă.")
    return clean.reset_index(drop=True)


def _validate_numeric_features(features: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        features[column] = pd.to_numeric(features[column], errors="raise")
    if features[columns].isna().any().any():
        raise ValueError("Caracteristicile numerice nu pot lipsi.")
    if (features[columns] < 0).any().any():
        raise ValueError("Caracteristicile numerice nu pot fi negative.")
    if (features["age"] == 0).any():
        raise ValueError("Vârsta trebuie să fie pozitivă.")


def make_features(
    data: pd.DataFrame, *, goalkeeper: bool = False
) -> pd.DataFrame:
    required = (
        GOALKEEPER_REQUIRED_FEATURES
        if goalkeeper
        else OUTFIELD_REQUIRED_FEATURES
    )
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Lipsesc caracteristici: {', '.join(sorted(missing))}.")

    if goalkeeper:
        numeric_inputs = [
            "age",
            "minutes",
            "matches_played",
            "saves",
            "clean_sheets",
            "goals_conceded",
        ]
        features = data[numeric_inputs].copy()
        _validate_numeric_features(features, numeric_inputs)
        for column in (
            "rating",
            "total_points",
            "bonus",
            "bps",
        ):
            if column in data.columns:
                features[column] = pd.to_numeric(
                    data[column], errors="coerce"
                ).fillna(0)
            else:
                features[column] = 0.0
        appearances = features["matches_played"].to_numpy(dtype=float)
        saves = features["saves"].to_numpy(dtype=float)
        clean_sheets = features["clean_sheets"].to_numpy(dtype=float)
        goals_conceded = features["goals_conceded"].to_numpy(dtype=float)
        minutes = features["minutes"].to_numpy(dtype=float)
        total_points = features["total_points"].to_numpy(dtype=float)
        bonus = features["bonus"].to_numpy(dtype=float)
        bps = features["bps"].to_numpy(dtype=float)
        features["age_squared"] = features["age"] ** 2
        features["saves_per_match"] = np.divide(
            saves,
            appearances,
            out=np.zeros_like(saves),
            where=appearances > 0,
        )
        features["clean_sheets_per_match"] = np.divide(
            clean_sheets,
            appearances,
            out=np.zeros_like(clean_sheets),
            where=appearances > 0,
        )
        features["goals_conceded_per_match"] = np.divide(
            goals_conceded,
            appearances,
            out=np.zeros_like(goals_conceded),
            where=appearances > 0,
        )
        features["goals_conceded_per_match_squared"] = (
            features["goals_conceded_per_match"] ** 2
        )
        features["total_points_per90"] = np.divide(
            total_points * 90,
            minutes,
            out=np.zeros_like(total_points),
            where=minutes > 0,
        )
        features["bonus_per90"] = np.divide(
            bonus * 90,
            minutes,
            out=np.zeros_like(bonus),
            where=minutes > 0,
        )
        features["bps_per90"] = np.divide(
            bps * 90,
            minutes,
            out=np.zeros_like(bps),
            where=minutes > 0,
        )
        return features[GOALKEEPER_NUMERIC_FEATURES]

    features = data[["position", "age", "goals", "assists", "minutes"]].copy()
    _validate_numeric_features(
        features, ["age", "goals", "assists", "minutes"]
    )
    for column in (
        "rating",
        "total_points",
        "bonus",
        "bps",
        "ict_index",
        "matches_played",
        "clean_sheets",
        "goals_conceded",
        "tackles",
        "clearances_blocks_interceptions",
    ):
        if column in data.columns:
            features[column] = pd.to_numeric(
                data[column], errors="coerce"
            ).fillna(0)
        else:
            features[column] = 0.0
    minutes = features["minutes"].to_numpy(dtype=float)
    goals = features["goals"].to_numpy(dtype=float)
    assists = features["assists"].to_numpy(dtype=float)
    total_points = features["total_points"].to_numpy(dtype=float)
    bonus = features["bonus"].to_numpy(dtype=float)
    bps = features["bps"].to_numpy(dtype=float)
    ict_index = features["ict_index"].to_numpy(dtype=float)
    features["age_squared"] = features["age"] ** 2
    features["goals_per90"] = np.divide(
        goals * 90,
        minutes,
        out=np.zeros_like(goals),
        where=minutes > 0,
    )
    features["assists_per90"] = np.divide(
        assists * 90,
        minutes,
        out=np.zeros_like(assists),
        where=minutes > 0,
    )
    features["total_points_per90"] = np.divide(
        total_points * 90,
        minutes,
        out=np.zeros_like(total_points),
        where=minutes > 0,
    )
    features["bonus_per90"] = np.divide(
        bonus * 90,
        minutes,
        out=np.zeros_like(bonus),
        where=minutes > 0,
    )
    features["bps_per90"] = np.divide(
        bps * 90,
        minutes,
        out=np.zeros_like(bps),
        where=minutes > 0,
    )
    features["ict_index_per90"] = np.divide(
        ict_index * 90,
        minutes,
        out=np.zeros_like(ict_index),
        where=minutes > 0,
    )
    appearances = features["matches_played"].to_numpy(dtype=float)
    clean_sheets = features["clean_sheets"].to_numpy(dtype=float)
    goals_conceded = features["goals_conceded"].to_numpy(dtype=float)
    tackles = features["tackles"].to_numpy(dtype=float)
    clearances = features["clearances_blocks_interceptions"].to_numpy(dtype=float)
    features["clean_sheets_per_match"] = np.divide(
        clean_sheets,
        appearances,
        out=np.zeros_like(clean_sheets),
        where=appearances > 0,
    )
    features["goals_conceded_per_match"] = np.divide(
        goals_conceded,
        appearances,
        out=np.zeros_like(goals_conceded),
        where=appearances > 0,
    )
    features["tackles_per90"] = np.divide(
        tackles * 90,
        minutes,
        out=np.zeros_like(tackles),
        where=minutes > 0,
    )
    features["clearances_blocks_interceptions_per90"] = np.divide(
        clearances * 90,
        minutes,
        out=np.zeros_like(clearances),
        where=minutes > 0,
    )
    return features[
        ["position", *OUTFIELD_NUMERIC_FEATURES]
    ]


def build_model(*, goalkeeper: bool = False) -> TransformedTargetRegressor:
    numeric_features = (
        GOALKEEPER_NUMERIC_FEATURES
        if goalkeeper
        else OUTFIELD_NUMERIC_FEATURES
    )
    transformers = [
        ("numeric", StandardScaler(), numeric_features),
    ]
    if not goalkeeper:
        transformers.append(
            (
                "position",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                ["position"],
            )
        )

    regression = Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            ("regression", LinearRegression()),
        ]
    )
    return TransformedTargetRegressor(
        regressor=regression,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def train_model(
    data: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    clean = validate_dataset(data)
    goalkeepers = clean[clean["position"] == "Portar"]
    outfield = clean[clean["position"] != "Portar"]
    if len(goalkeepers) < 10 or len(outfield) < 10:
        raise ValueError(
            "Sunt necesari cel puțin 10 portari și 10 jucători de câmp "
            "pentru antrenare și testare."
        )

    models: dict[str, Any] = {}
    actual_parts = []
    predicted_parts = []
    test_rows = []

    for group_name, group, goalkeeper in (
        ("outfield", outfield, False),
        ("goalkeeper", goalkeepers, True),
    ):
        train_indexes, test_indexes = train_test_split(
            np.arange(len(group)), test_size=0.2, random_state=42
        )
        target = group["market_value_m_eur"].astype(float)
        evaluation_model = build_model(goalkeeper=goalkeeper)
        evaluation_model.fit(
            make_features(group.iloc[train_indexes], goalkeeper=goalkeeper),
            target.iloc[train_indexes],
        )
        actual_parts.append(target.iloc[test_indexes].to_numpy())
        predicted_parts.append(
            np.maximum(
                evaluation_model.predict(
                    make_features(
                        group.iloc[test_indexes], goalkeeper=goalkeeper
                    )
                ),
                0,
            )
        )
        test_rows.append(group.iloc[test_indexes])

        model = build_model(goalkeeper=goalkeeper)
        model.fit(
            make_features(group, goalkeeper=goalkeeper),
            target,
        )
        models[group_name] = model

    actual = np.concatenate(actual_parts)
    predicted = np.concatenate(predicted_parts)
    held_out = pd.concat(test_rows)
    metrics: dict[str, Any] = {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "train_rows": len(clean) - len(held_out),
        "test_rows": len(held_out),
        "actual": actual,
        "predicted": predicted,
        "players": (
            held_out["player"].astype(str).tolist()
            if "player" in held_out.columns
            else ["Player"] * len(held_out)
        ),
        "clubs": (
            held_out["club"].astype(str).tolist()
            if "club" in held_out.columns
            else ["Unknown"] * len(held_out)
        ),
        "positions": held_out["position"].astype(str).tolist(),
        "goalkeeper_rows": len(goalkeepers),
        "outfield_rows": len(outfield),
    }
    return models, metrics


def predict_market_value(
    models: dict[str, Any],
    *,
    position: str,
    age: int,
    goals: int = 0,
    assists: int = 0,
    minutes: int,
    matches_played: int = 0,
    saves: int = 0,
    clean_sheets: int = 0,
    goals_conceded: int = 0,
    rating: float = 0,
    total_points: int = 0,
    bonus: int = 0,
    bps: int = 0,
    ict_index: float = 0,
    tackles: int = 0,
    clearances_blocks_interceptions: int = 0,
) -> float:
    if position == "Portar":
        player = pd.DataFrame(
            [
                {
                    "age": age,
                    "minutes": minutes,
                    "matches_played": matches_played,
                    "saves": saves,
                    "clean_sheets": clean_sheets,
                    "goals_conceded": goals_conceded,
                    "rating": rating,
                    "total_points": total_points,
                    "bonus": bonus,
                    "bps": bps,
                }
            ]
        )
        model = models["goalkeeper"]
        features = make_features(player, goalkeeper=True)
    else:
        player = pd.DataFrame(
            [
                {
                    "position": position,
                    "age": age,
                    "goals": goals,
                    "assists": assists,
                    "minutes": minutes,
                    "rating": rating,
                    "total_points": total_points,
                    "bonus": bonus,
                    "bps": bps,
                    "ict_index": ict_index,
                    "matches_played": matches_played,
                    "clean_sheets": clean_sheets,
                    "goals_conceded": goals_conceded,
                    "tackles": tackles,
                    "clearances_blocks_interceptions": clearances_blocks_interceptions,
                }
            ]
        )
        model = models["outfield"]
        features = make_features(player)

    prediction = float(model.predict(features)[0])
    return max(0.0, prediction)
