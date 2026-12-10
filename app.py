"""Streamlit interface for the historical market-value predictor."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from player_value_model import (
    predict_market_value,
    train_model,
    validate_dataset,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "premier_league_players.csv"
POSITIONS = ["Atacant", "Mijlocas", "Fundas", "Portar"]


def numeric_limits(data: pd.DataFrame, column: str) -> tuple[float, float]:
    if column not in data.columns:
        return 0.0, 0.0
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    if values.empty:
        return 0.0, 0.0
    return float(values.min()), float(values.max())


def build_position_plot_points(
    data: pd.DataFrame,
    model: dict,
    position: str,
    count: int = 25,
) -> pd.DataFrame:
    subset = data[data["position"] == position].copy()
    subset = subset.sort_values("market_value_m_eur").reset_index(drop=True)
    if len(subset) > count:
        indexes = np.unique(
            np.rint(np.linspace(0, len(subset) - 1, count)).astype(int)
        )
        subset = subset.iloc[indexes].copy()

    predicted = []
    for _, row in subset.iterrows():
        predicted.append(
            predict_market_value(
                model,
                position=position,
                age=int(row["age"]),
                goals=int(row["goals"]),
                assists=int(row["assists"]),
                minutes=int(row["minutes"]),
                matches_played=int(row["matches_played"]),
                saves=int(row["saves"]),
                clean_sheets=int(row["clean_sheets"]),
                goals_conceded=int(row["goals_conceded"]),
                rating=float(row["rating"]) if "rating" in row else 0,
                total_points=int(row["total_points"]) if "total_points" in row else 0,
                bonus=int(row["bonus"]) if "bonus" in row else 0,
                bps=int(row["bps"]) if "bps" in row else 0,
                ict_index=float(row["ict_index"]) if "ict_index" in row else 0,
                tackles=int(row["tackles"]) if "tackles" in row else 0,
                clearances_blocks_interceptions=(
                    int(row["clearances_blocks_interceptions"])
                    if "clearances_blocks_interceptions" in row
                    else 0
                ),
            )
        )

    subset["Valoare reală (€ mil.)"] = subset["market_value_m_eur"].astype(float)
    subset["Valoare prezisă (€ mil.)"] = predicted
    return subset


def draw_position_plotly(
    points: pd.DataFrame,
    title: str,
    selected: tuple[float, float, str, str] | None = None,
) -> go.Figure:
    actual = points["Valoare reală (€ mil.)"].to_numpy(dtype=float)
    predicted = points["Valoare prezisă (€ mil.)"].to_numpy(dtype=float)
    names = points["player"].astype(str).tolist()
    clubs = points["club"].astype(str).tolist()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Jucători",
            marker={"size": 9, "opacity": 0.75},
            customdata=np.column_stack([names, clubs]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Club: %{customdata[1]}<br>"
                "Valoare reală: €%{x:.2f} mil.<br>"
                "Valoare prezisă: €%{y:.2f} mil."
                "<extra></extra>"
            ),
        )
    )

    if len(points) >= 2 and np.unique(actual).size >= 2:
        slope, intercept = np.polyfit(actual, predicted, 1)
        line_x = np.linspace(actual.min(), actual.max(), 100)
        figure.add_trace(
            go.Scatter(
                x=line_x,
                y=slope * line_x + intercept,
                mode="lines",
                name="Regresie liniară",
                line={"color": "darkorange"},
            )
        )

    upper_bound = max(actual.max(initial=0), predicted.max(initial=0), 1)
    if selected is not None:
        selected_actual, selected_predicted, _, _ = selected
        upper_bound = max(upper_bound, selected_actual, selected_predicted)
        figure.add_trace(
            go.Scatter(
                x=[selected_actual],
                y=[selected_predicted],
                mode="markers",
                name="Jucător selectat",
                marker={"symbol": "star", "size": 18, "color": "red", "line": {"color": "black", "width": 1}},
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Club: %{customdata[1]}<br>"
                    "Valoare reală: €%{x:.2f} mil.<br>"
                    "Valoare prezisă: €%{y:.2f} mil."
                    "<extra></extra>"
                ),
                customdata=[[selected[2], selected[3]]],
            )
        )

    upper_bound *= 1.05
    figure.add_trace(
        go.Scatter(
            x=[0, upper_bound],
            y=[0, upper_bound],
            mode="lines",
            name="Estimare perfectă",
            line={"color": "gray", "dash": "dash"},
        )
    )
    figure.update_layout(
        title=title,
        xaxis={"title": "Valoare reală (€ mil.)", "range": [0, upper_bound]},
        yaxis={"title": "Valoare prezisă (€ mil.)", "range": [0, upper_bound]},
        legend={"orientation": "h", "y": -0.18},
        height=420,
        margin={"l": 55, "r": 20, "t": 55, "b": 55},
    )
    return figure


def draw_position_plot(axis, points: pd.DataFrame, selected=None) -> None:
    actual_column = "Valoare reală (€ mil.)"
    predicted_column = "Valoare prezisă (€ mil.)"
    if points.empty:
        axis.set_title("Nu există puncte în setul de test")
        return

    actual = points[actual_column].to_numpy(dtype=float)
    predicted = points[predicted_column].to_numpy(dtype=float)
    axis.scatter(actual, predicted, alpha=0.75, label="Jucători din test")

    if len(points) >= 2 and np.unique(actual).size >= 2:
        slope, intercept = np.polyfit(actual, predicted, 1)
        line_x = np.linspace(actual.min(), actual.max(), 100)
        axis.plot(
            line_x,
            slope * line_x + intercept,
            color="darkorange",
            label="Regresie liniară pe poziție",
        )

    upper_bound = max(actual.max(), predicted.max())
    if selected is not None:
        selected_actual, selected_predicted = selected
        upper_bound = max(upper_bound, selected_actual, selected_predicted)
        axis.scatter(
            [selected_actual],
            [selected_predicted],
            color="red",
            edgecolor="black",
            marker="*",
            s=180,
            label="Jucător selectat",
            zorder=3,
        )

    upper_bound = max(upper_bound * 1.05, 1)
    axis.plot(
        [0, upper_bound],
        [0, upper_bound],
        color="gray",
        linestyle="--",
        label="Estimare perfectă",
    )
    axis.set_xlim(left=0, right=upper_bound)
    axis.set_ylim(bottom=0, top=upper_bound)
    axis.set_xlabel(actual_column)
    axis.set_ylabel(predicted_column)
    axis.legend(fontsize="small")


def main() -> None:
    st.set_page_config(page_title="Predictor EPL", page_icon="⚽", layout="wide")
    st.title("Predictor de valoare de piață — Premier League")
    st.warning(
        "Acesta este un model demonstrativ istoric: statisticile sunt din sezonul "
        "2016/17, iar valorile-țintă sunt cele raportate pentru loturile 2017/18. "
        "Estimarea nu reprezintă cota actuală a unui jucător."
    )

    if not DATA_PATH.exists():
        st.error(
            "Datasetul real nu există încă. Din folderul proiectului rulează:"
        )
        st.code("python prepare_dataset.py", language="powershell")
        st.stop()

    data = validate_dataset(pd.read_csv(DATA_PATH))
    model, metrics = train_model(data)

    st.subheader("Evaluare pe date de test")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Jucători", f"{len(data)}")
    metric_columns[1].metric(
        "MAE (eroare absolută medie)",
        f"€{metrics['mae']:.2f} mil.",
    )
    metric_columns[2].metric(
        "RMSE (eroare pătratică medie)",
        f"€{metrics['rmse']:.2f} mil.",
    )
    metric_columns[3].metric(
        "R² (proporția varianței explicate)",
        f"{metrics['r2']:.3f}",
    )
    st.caption(
        f"Împărțire aleatorie reproductibilă: {metrics['train_rows']} jucători "
        f"pentru antrenare, {metrics['test_rows']} pentru test. R² poate fi "
        "negativ; acest lucru indică faptul că modelul nu depășește simpla "
        "predicție bazată pe media testului."
    )

    comparison = pd.DataFrame(
        {
            "Jucător": metrics["players"],
            "Club": metrics["clubs"],
            "Poziție": metrics["positions"],
            "Valoare reală (€ mil.)": metrics["actual"],
            "Valoare prezisă (€ mil.)": metrics["predicted"],
        }
    )
    comparison["Eroare (prezis - real)"] = (
        comparison["Valoare prezisă (€ mil.)"]
        - comparison["Valoare reală (€ mil.)"]
    )
    st.subheader("Valoare reală vs prezisă, pe poziții")
    plot_columns = st.columns(2)
    for index, position in enumerate(POSITIONS):
        points = build_position_plot_points(data, model, position)
        with plot_columns[index % 2]:
            st.plotly_chart(
                draw_position_plotly(points, f"{position} (n={len(points)})"),
                use_container_width=True,
                key=f"position-{index}",
            )
    st.caption(
        "Fiecare grafic afișează exact 25 de jucători selectați determinist pe "
        "intervalul valorilor. Plasează cursorul pe un punct pentru a vedea "
        "jucătorul, clubul și cele două coordonate."
    )
    with st.expander("Lista jucătorilor reprezentați în grafic"):
        st.dataframe(
            comparison.sort_values("Valoare reală (€ mil.)", ascending=False),
            hide_index=True,
            width="stretch",
        )

    st.subheader("Grafic individual")
    player_options = (
        data["player"].astype(str) + " — " + data["club"].astype(str)
    ).tolist()
    with st.form("individual_player_chart"):
        selected_option = st.selectbox("Alege jucătorul", player_options)
        show_individual_chart = st.form_submit_button("Afișează graficul")

    if show_individual_chart:
        selected_player = data.loc[
            (data["player"].astype(str) + " — " + data["club"].astype(str))
            == selected_option
        ].iloc[0]
        position = str(selected_player["position"])
        selected_prediction = predict_market_value(
            model,
            position=position,
            age=int(selected_player["age"]),
            goals=int(selected_player["goals"]),
            assists=int(selected_player["assists"]),
            minutes=int(selected_player["minutes"]),
            matches_played=int(selected_player["matches_played"]),
            saves=int(selected_player["saves"]),
            clean_sheets=int(selected_player["clean_sheets"]),
            goals_conceded=int(selected_player["goals_conceded"]),
            rating=float(selected_player["rating"]) if "rating" in selected_player else 0,
            total_points=int(selected_player["total_points"]) if "total_points" in selected_player else 0,
            bonus=int(selected_player["bonus"]) if "bonus" in selected_player else 0,
            bps=int(selected_player["bps"]) if "bps" in selected_player else 0,
            ict_index=float(selected_player["ict_index"]) if "ict_index" in selected_player else 0,
            tackles=int(selected_player["tackles"]) if "tackles" in selected_player else 0,
            clearances_blocks_interceptions=(
                int(selected_player["clearances_blocks_interceptions"])
                if "clearances_blocks_interceptions" in selected_player
                else 0
            ),
        )
        position_points = build_position_plot_points(data, model, position)
        st.plotly_chart(
            draw_position_plotly(
                position_points,
                f"{selected_player['player']} — {selected_player['club']}",
                selected=(
                    float(selected_player["market_value_m_eur"]),
                    selected_prediction,
                    str(selected_player["player"]),
                    str(selected_player["club"]),
                ),
            ),
            use_container_width=True,
        )
        st.caption(
            "Linia este calculată pentru setul de test al poziției. Steaua roșie "
            "marchează jucătorul selectat, prezis de modelul antrenat pe toate datele."
        )

    st.subheader("Estimează valoarea unui jucător")
    position = st.selectbox("Poziție", POSITIONS)
    age_min, age_max = numeric_limits(data, "age")
    minutes_min, minutes_max = numeric_limits(data, "minutes")
    goals_min, goals_max = numeric_limits(data, "goals")
    assists_min, assists_max = numeric_limits(data, "assists")
    rating_min, rating_max = numeric_limits(data, "rating")
    matches_min, matches_max = numeric_limits(data, "matches_played")
    saves_min, saves_max = numeric_limits(data, "saves")
    clean_sheets_min, clean_sheets_max = numeric_limits(data, "clean_sheets")
    conceded_min, conceded_max = numeric_limits(data, "goals_conceded")
    total_points_min, total_points_max = numeric_limits(data, "total_points")
    bonus_min, bonus_max = numeric_limits(data, "bonus")
    bps_min, bps_max = numeric_limits(data, "bps")
    ict_min, ict_max = numeric_limits(data, "ict_index")
    tackles_min, tackles_max = numeric_limits(data, "tackles")
    clearances_min, clearances_max = numeric_limits(
        data, "clearances_blocks_interceptions"
    )

    with st.form("player_prediction"):
        name = st.text_input("Numele jucătorului", placeholder="Ex.: Alex")
        st.caption(
            f"Valori admise pentru vârstă: {int(age_min)}–{int(age_max)}"
        )
        age = st.number_input("Vârstă", min_value=16, max_value=45, value=25)
        if position == "Portar":
            third, fourth, fifth = st.columns(3)
            third.caption(
                f"Valori admise: {int(minutes_min)}–{int(minutes_max)} minute"
            )
            minutes = third.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=2700, step=90
            )
            fourth.caption(
                f"Valori admise: {int(matches_min)}–{int(matches_max)} meciuri"
            )
            matches_played = fourth.number_input(
                "Meciuri jucate", min_value=0, max_value=38, value=30
            )
            fifth.caption(
                f"Valori admise: {int(saves_min)}–{int(saves_max)} parade"
            )
            saves = fifth.number_input(
                "Parade", min_value=0, max_value=500, value=90
            )
            sixth, seventh = st.columns(2)
            sixth.caption(
                f"Valori admise: {int(clean_sheets_min)}–{int(clean_sheets_max)} meciuri"
            )
            clean_sheets = sixth.number_input(
                "Meciuri fără gol primit", min_value=0, max_value=38, value=10
            )
            seventh.caption(
                f"Valori admise: {int(conceded_min)}–{int(conceded_max)} goluri"
            )
            goals_conceded = seventh.number_input(
                "Goluri primite", min_value=0, max_value=150, value=40
            )
            goals = 0
            assists = 0
            tackles = 0
            clearances_blocks_interceptions = 0
        elif position == "Fundas":
            third, fourth, fifth = st.columns(3)
            third.caption(
                f"Valori admise: {int(goals_min)}–{int(goals_max)} goluri"
            )
            goals = third.number_input(
                "Goluri în sezon", min_value=0, max_value=100, value=2
            )
            fourth.caption(
                f"Valori admise: {int(assists_min)}–{int(assists_max)} assisturi"
            )
            assists = fourth.number_input(
                "Assisturi în sezon", min_value=0, max_value=100, value=1
            )
            fifth.caption(
                f"Valori admise: {int(minutes_min)}–{int(minutes_max)} minute"
            )
            minutes = fifth.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=2700, step=90
            )
            sixth, seventh, eighth = st.columns(3)
            sixth.caption(
                f"Valori admise: {int(matches_min)}–{int(matches_max)} meciuri"
            )
            matches_played = sixth.number_input(
                "Meciuri jucate", min_value=0, max_value=38, value=30
            )
            seventh.caption(
                f"Valori admise: {int(clean_sheets_min)}–{int(clean_sheets_max)} meciuri"
            )
            clean_sheets = seventh.number_input(
                "Meciuri fără gol primit", min_value=0, max_value=38, value=10
            )
            eighth.caption(
                f"Valori admise: {int(conceded_min)}–{int(conceded_max)} goluri"
            )
            goals_conceded = eighth.number_input(
                "Goluri primite", min_value=0, max_value=150, value=40
            )
            ninth, tenth = st.columns(2)
            ninth.caption(
                f"Valori admise: {int(tackles_min)}–{int(tackles_max)} tackleuri"
            )
            tackles = ninth.number_input(
                "Tackleuri în sezon",
                min_value=0,
                max_value=500,
                value=int(data["tackles"].median()) if "tackles" in data else 50,
            )
            tenth.caption(
                f"Valori admise: {int(clearances_min)}–{int(clearances_max)} acțiuni"
            )
            clearances_blocks_interceptions = tenth.number_input(
                "Clearări, blocaje și interceptări",
                min_value=0,
                max_value=1000,
                value=(
                    int(data["clearances_blocks_interceptions"].median())
                    if "clearances_blocks_interceptions" in data
                    else 150
                ),
            )
        else:
            third, fourth, fifth = st.columns(3)
            third.caption(
                f"Valori admise: {int(goals_min)}–{int(goals_max)} goluri"
            )
            goals = third.number_input(
                "Goluri în sezon", min_value=0, max_value=100, value=5
            )
            fourth.caption(
                f"Valori admise: {int(assists_min)}–{int(assists_max)} assisturi"
            )
            assists = fourth.number_input(
                "Assisturi în sezon", min_value=0, max_value=100, value=3
            )
            fifth.caption(
                f"Valori admise: {int(minutes_min)}–{int(minutes_max)} minute"
            )
            minutes = fifth.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=1800, step=90
            )
            matches_played = 0
            saves = 0
            clean_sheets = 0
            goals_conceded = 0
            tackles = 0
            clearances_blocks_interceptions = 0

        with st.expander("Statistici suplimentare folosite de model"):
            rating_col, points_col, bonus_col = st.columns(3)
            rating_col.caption(
                f"Valori admise: {rating_min:.1f}–{rating_max:.1f} puncte/meci"
            )
            rating = rating_col.number_input(
                "Rating mediu (puncte FPL pe meci)",
                min_value=0.0,
                max_value=10.0,
                value=float(round(float(data["rating"].median()), 1))
                if "rating" in data.columns
                else 2.0,
                step=0.1,
            )
            points_col.caption(
                f"Valori admise: {int(total_points_min)}–{int(total_points_max)} puncte"
            )
            total_points = points_col.number_input(
                "Puncte totale (puncte FPL acumulate în sezon)",
                min_value=0,
                max_value=500,
                value=int(data["total_points"].median())
                if "total_points" in data.columns
                else 50,
            )
            bonus_col.caption(
                f"Valori admise: {int(bonus_min)}–{int(bonus_max)} bonus"
            )
            bonus = bonus_col.number_input(
                "Puncte bonus (1–3 acordate celor mai performanți jucători)",
                min_value=0,
                max_value=100,
                value=int(data["bonus"].median())
                if "bonus" in data.columns
                else 5,
            )
            bps_col, ict_col = st.columns(2)
            bps_col.caption(
                f"Valori admise: {int(bps_min)}–{int(bps_max)} BPS"
            )
            bps = bps_col.number_input(
                "Total BPS (Bonus Points System: scor pentru acțiuni)",
                min_value=0,
                max_value=5000,
                value=int(data["bps"].median())
                if "bps" in data.columns
                else 500,
            )
            ict_col.caption(
                f"Valori admise: {ict_min:.1f}–{ict_max:.1f} ICT"
            )
            ict_index = ict_col.number_input(
                "Index ICT (Influence, Creativity & Threat)",
                min_value=0.0,
                max_value=1000.0,
                value=float(round(float(data["ict_index"].median()), 1))
                if "ict_index" in data.columns
                else 100.0,
                step=0.1,
            )
        submitted = st.form_submit_button("Estimează")

    if submitted:
        value = predict_market_value(
            model,
            position=position,
            age=int(age),
            goals=int(goals),
            assists=int(assists),
            minutes=int(minutes),
            matches_played=int(matches_played),
            saves=int(saves),
            clean_sheets=int(clean_sheets),
            goals_conceded=int(goals_conceded),
            rating=float(rating),
            total_points=int(total_points),
            bonus=int(bonus),
            bps=int(bps),
            ict_index=float(ict_index),
            tackles=int(tackles),
            clearances_blocks_interceptions=int(
                clearances_blocks_interceptions
            ),
        )
        label = f"Estimare pentru {name.strip()}" if name.strip() else "Estimare"
        st.metric(label, f"€{value:.2f} milioane")

    st.caption(
        "Jucătorii de câmp folosesc poziția, vârsta, minutele, golurile/assisturile "
        "la 90 de minute și statisticile FPL. Fundașii pot include în plus meciuri "
        "fără gol primit/meci, goluri primite/meci, tackleuri/90 și "
        "clearări+blocaje+interceptări/90. Portarii au un model separat. "
        "Taxa de transfer nu este confundată cu valoarea de piață."
    )


if __name__ == "__main__":
    main()
