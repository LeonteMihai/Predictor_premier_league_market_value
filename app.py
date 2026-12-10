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


def render_header() -> None:
    st.markdown(
        """
        <style>
            .stMainBlockContainer {
                max-width: 76rem;
                padding-top: clamp(2.5rem, 5vw, 4.25rem);
            }
            .epl-header {
                position: relative;
                isolation: isolate;
                overflow: hidden;
                background: linear-gradient(110deg, #102d26 12%, #174e3f 100%);
                color: #f5faf7;
                border: 1px solid #256452;
                border-radius: 1rem;
                padding: clamp(1.5rem, 4.2vw, 3.5rem);
            }
            .epl-header .epl-season {
                color: #b6e3cf;
                font-size: 0.85rem;
                font-weight: 650;
                margin-bottom: 0.85rem;
            }
            .epl-header h1 {
                color: inherit;
                font-size: clamp(2rem, 4.9vw, 3.55rem);
                letter-spacing: -0.045em;
                line-height: 1.06;
                max-width: 15ch;
                margin: 0 0 0.9rem;
                padding: 0;
            }
            .epl-header p:last-child {
                color: #d1e8de;
                max-width: 45ch;
                margin: 0;
            }
            .epl-pitch {
                position: absolute;
                z-index: -1;
                right: -3rem;
                top: 50%;
                width: min(41%, 29rem);
                aspect-ratio: 1.5;
                transform: translateY(-50%) rotate(-12deg);
                border: 1px solid currentColor;
                color: rgba(209, 250, 229, 0.25);
                background: linear-gradient(90deg, transparent calc(50% - 0.5px),
                    currentColor 50%, transparent calc(50% + 0.5px));
            }
            .epl-pitch::before, .epl-pitch::after {
                content: "";
                position: absolute;
                top: 50%;
                transform: translateY(-50%);
                border: 1px solid currentColor;
            }
            .epl-pitch::before {
                left: 39%;
                width: 22%;
                aspect-ratio: 1;
                border-radius: 50%;
            }
            .epl-pitch::after {
                left: -1px;
                width: 15%;
                height: 48%;
            }
            .stApp [role="tablist"] {
                gap: clamp(0.65rem, 2vw, 1.65rem);
                margin-bottom: 0.4rem;
            }
            .stApp [role="tab"][aria-selected="true"] {
                font-weight: 650;
                color: inherit;
                border-bottom-color: #3c9275;
            }
            .stApp [data-baseweb="tab-highlight"] { background-color: #278667; }
            .stApp :is([data-testid="stBaseButton-primary"],
                       [data-testid="stBaseButton-primaryFormSubmit"]) {
                background-color: #17684f;
                border-color: #17684f;
                color: #fff;
            }
            .stApp :is([data-testid="stBaseButton-primary"],
                       [data-testid="stBaseButton-primaryFormSubmit"]):hover {
                background-color: #10513c;
                border-color: #10513c;
            }
            .epl-guide {
                border: 1px solid rgba(72, 143, 116, 0.30);
                border-top: 3px solid #3c9275;
                border-radius: 0.8rem;
                padding: 1.2rem 1.15rem;
                background: rgba(72, 143, 116, 0.08);
            }
            .epl-guide h3 { font-size: 1.1rem; padding: 0; margin: 0 0 0.85rem; }
            .epl-guide dt { font-weight: 650; margin-bottom: 0.25rem; }
            .epl-guide dd { margin: 0 0 0.85rem; line-height: 1.5; }
            .epl-guide dd:last-child { margin-bottom: 0; }
            .st-key-prediction_result [data-testid="stMetricValue"] {
                font-weight: 700;
                letter-spacing: -0.04em;
            }
            .st-key-metric_formulas .katex {
                font-size: clamp(0.9rem, 1.65vw, 1.15rem);
            }
            @media (max-width: 740px) {
                .epl-pitch { display: none; }
                .epl-header h1 { max-width: 18ch; }
            }
        </style>
        <header class="epl-header">
            <div class="epl-pitch" aria-hidden="true"></div>
            <p class="epl-season">Premier League · 2016/17–2017/18</p>
            <h1>Predictor de valoare de piață</h1>
            <p>Din statisticile sezonului 2016/17, estimează cota unui jucător
            și compar-o cu valorile de piață raportate în 2017/18.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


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
            marker={"size": 9, "color": "#27867a", "opacity": 0.8},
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
                name="Tendința predicțiilor",
                line={"color": "#c47735", "width": 2},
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
                marker={
                    "symbol": "star",
                    "size": 18,
                    "color": "#bc4a63",
                    "line": {"color": "white", "width": 1},
                },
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
            line={"color": "#788680", "dash": "dash", "width": 1.5},
        )
    )
    figure.update_layout(
        title={"text": title, "x": 0.03, "xanchor": "left"},
        xaxis={
            "title": "Valoare raportată (€ mil.)",
            "range": [0, upper_bound],
            "gridcolor": "rgba(113, 143, 130, 0.19)",
        },
        yaxis={
            "title": "Valoare estimată (€ mil.)",
            "range": [0, upper_bound],
            "gridcolor": "rgba(113, 143, 130, 0.19)",
        },
        legend={"orientation": "h", "y": -0.24, "font": {"size": 11}},
        hoverlabel={"namelength": -1},
        height=375,
        margin={"l": 55, "r": 20, "t": 48, "b": 72},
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


def render_evaluation(data: pd.DataFrame, model: dict, metrics: dict) -> None:
    st.subheader("Evaluare pe date de test")
    st.caption(
        f"{metrics['train_rows']} de jucători pentru antrenare și "
        f"{metrics['test_rows']} pentru test, dintr-un total de {len(data)}."
    )
    mae, rmse, r2 = st.columns(3)
    with mae.container(border=True):
        st.metric("MAE", f"€{metrics['mae']:.2f} mil.")
        st.caption("Cu cât diferă în medie o estimare de valoarea raportată.")
    with rmse.container(border=True):
        st.metric("RMSE", f"€{metrics['rmse']:.2f} mil.")
        st.caption("O măsură care dă mai multă greutate erorilor mari.")
    with r2.container(border=True):
        st.metric("R²", f"{metrics['r2']:.3f}")
        st.caption("Cât de bine urmărește modelul variația cotelor. 1 este scorul ideal.")

    with st.expander("Cum se calculează MAE, RMSE și R²?"):
        st.markdown(
            """
            **Exemplu cu doi jucători** · valori în milioane de euro

            | Jucător | Cotă raportată | Estimare | Eroare |
            | :--- | ---: | ---: | ---: |
            | A | 10 | 12 | +2 |
            | B | 30 | 24 | −6 |
            """
        )
        mae_example, rmse_example, r2_example = st.container(key="metric_formulas").columns(3)
        with mae_example:
            st.markdown("**MAE** · media erorilor absolute")
            st.latex(r"\frac{|2| + |-6|}{2} = 4\ \text{mil. €}")
        with rmse_example:
            st.markdown("**RMSE** · erorile mari cântăresc mai mult")
            st.latex(r"\sqrt{\frac{2^2 + (-6)^2}{2}} \approx 4{,}47\ \text{mil. €}")
        with r2_example:
            st.markdown("**R²** · comparație cu media cotelor")
            st.latex(r"1 - \frac{2^2 + (-6)^2}{200} = 0{,}80")
        st.caption(
            "La R², reperul estimează 20 pentru ambii jucători, adică media cotelor. "
            "Suma erorilor lui la pătrat este (10 − 20)² + (30 − 20)² = 200. "
            "R² = 1 înseamnă estimări perfecte, 0 înseamnă același rezultat ca "
            "reperul, iar sub 0 înseamnă un rezultat mai slab."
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
    with st.expander("Predicțiile din setul de test"):
        st.dataframe(
            comparison.sort_values("Valoare reală (€ mil.)", ascending=False),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.subheader("Comparație pe poziții")
    st.markdown(
        "Diagonala arată unde estimarea ar fi egală cu valoarea raportată. "
        "Un punct deasupra ei indică o supraestimare. Linia portocalie arată "
        "tendința punctelor."
    )
    st.caption(
        "Graficele folosesc modelul antrenat pe toate datele și afișează până la "
        "25 de jucători pe poziție, de la cote mici la cote mari. "
        "Ține cursorul pe un punct pentru a vedea jucătorul și valorile sale."
    )
    plot_columns = st.columns(2)
    for index, position in enumerate(POSITIONS):
        points = build_position_plot_points(data, model, position)
        with plot_columns[index % 2].container(border=True):
            st.plotly_chart(
                draw_position_plotly(points, f"{position} (n={len(points)})"),
                use_container_width=True,
                key=f"position-{index}",
            )


def render_player_explorer(data: pd.DataFrame, model: dict) -> None:
    st.subheader("Explorează un jucător")
    st.markdown("Compară cota unui jucător din dataset cu estimarea modelului.")
    player_options = (
        data["player"].astype(str) + " — " + data["club"].astype(str)
    ).tolist()
    with st.form("individual_player_chart"):
        selected_option = st.selectbox("Alege jucătorul", player_options)
        show_individual_chart = st.form_submit_button("Afișează graficul", type="primary")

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
            "Steaua marchează jucătorul ales. Celelalte puncte arată estimări "
            "pentru jucători de pe aceeași poziție, făcute cu modelul antrenat "
            "pe toate datele."
        )


def render_prediction_form(data: pd.DataFrame, model: dict) -> None:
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
        identity_col, age_col = st.columns(2)
        name = identity_col.text_input("Numele jucătorului (opțional)", placeholder="Ex.: Alex")
        age = age_col.number_input(
            "Vârstă", min_value=16, max_value=45, value=25,
            help=f"În datele istorice, vârstele sunt între {int(age_min)} și {int(age_max)} de ani.",
        )
        if position == "Portar":
            third, fourth, fifth = st.columns(3)
            minutes = third.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=2700, step=90,
                help=f"Interval observat în date: {int(minutes_min)}–{int(minutes_max)} minute.",
            )
            matches_played = fourth.number_input(
                "Meciuri jucate", min_value=0, max_value=38, value=30,
                help=f"Interval observat în date: {int(matches_min)}–{int(matches_max)} meciuri.",
            )
            saves = fifth.number_input(
                "Parade", min_value=0, max_value=500, value=90,
                help=f"Interval observat în date: {int(saves_min)}–{int(saves_max)} parade.",
            )
            sixth, seventh = st.columns(2)
            clean_sheets = sixth.number_input(
                "Meciuri fără gol primit", min_value=0, max_value=38, value=10,
                help=f"Interval observat în date: {int(clean_sheets_min)}–{int(clean_sheets_max)} meciuri.",
            )
            goals_conceded = seventh.number_input(
                "Goluri primite", min_value=0, max_value=150, value=40,
                help=f"Interval observat în date: {int(conceded_min)}–{int(conceded_max)} goluri.",
            )
            goals = 0
            assists = 0
            tackles = 0
            clearances_blocks_interceptions = 0
        elif position == "Fundas":
            saves = 0
            third, fourth, fifth = st.columns(3)
            goals = third.number_input(
                "Goluri în sezon", min_value=0, max_value=100, value=2,
                help=f"Interval observat în date: {int(goals_min)}–{int(goals_max)} goluri.",
            )
            assists = fourth.number_input(
                "Assisturi în sezon", min_value=0, max_value=100, value=1,
                help=f"Interval observat în date: {int(assists_min)}–{int(assists_max)} assisturi.",
            )
            minutes = fifth.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=2700, step=90,
                help=f"Interval observat în date: {int(minutes_min)}–{int(minutes_max)} minute.",
            )
            sixth, seventh, eighth = st.columns(3)
            matches_played = sixth.number_input(
                "Meciuri jucate", min_value=0, max_value=38, value=30,
                help=f"Interval observat în date: {int(matches_min)}–{int(matches_max)} meciuri.",
            )
            clean_sheets = seventh.number_input(
                "Meciuri fără gol primit", min_value=0, max_value=38, value=10,
                help=f"Interval observat în date: {int(clean_sheets_min)}–{int(clean_sheets_max)} meciuri.",
            )
            goals_conceded = eighth.number_input(
                "Goluri primite", min_value=0, max_value=150, value=40,
                help=f"Interval observat în date: {int(conceded_min)}–{int(conceded_max)} goluri.",
            )
            ninth, tenth = st.columns(2)
            tackles = ninth.number_input(
                "Tackleuri în sezon",
                help=f"Interval observat în date: {int(tackles_min)}–{int(tackles_max)} tackleuri.",
                min_value=0,
                max_value=500,
                value=int(data["tackles"].median()) if "tackles" in data else 50,
            )
            clearances_blocks_interceptions = tenth.number_input(
                "Clearări, blocaje și interceptări",
                help=f"Interval observat în date: {int(clearances_min)}–{int(clearances_max)} acțiuni.",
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
            goals = third.number_input(
                "Goluri în sezon", min_value=0, max_value=100, value=5,
                help=f"Interval observat în date: {int(goals_min)}–{int(goals_max)} goluri.",
            )
            assists = fourth.number_input(
                "Assisturi în sezon", min_value=0, max_value=100, value=3,
                help=f"Interval observat în date: {int(assists_min)}–{int(assists_max)} assisturi.",
            )
            minutes = fifth.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=1800, step=90,
                help=f"Interval observat în date: {int(minutes_min)}–{int(minutes_max)} minute.",
            )
            matches_played = 0
            saves = 0
            clean_sheets = 0
            goals_conceded = 0
            tackles = 0
            clearances_blocks_interceptions = 0

        with st.expander("Statistici suplimentare folosite de model"):
            st.caption(
                "FPL înseamnă Fantasy Premier League. Câmpurile din această secțiune "
                "au valori implicite, pe care le poți înlocui cu cifrele jucătorului."
            )
            rating_col, points_col, bonus_col = st.columns(3)
            rating = rating_col.number_input(
                "Rating mediu (puncte FPL pe meci)",
                help=f"Interval observat în date: {rating_min:.1f}–{rating_max:.1f} puncte/meci.",
                min_value=0.0,
                max_value=10.0,
                value=float(round(float(data["rating"].median()), 1))
                if "rating" in data.columns
                else 2.0,
                step=0.1,
            )
            total_points = points_col.number_input(
                "Puncte totale (puncte FPL acumulate în sezon)",
                help=f"Interval observat în date: {int(total_points_min)}–{int(total_points_max)} puncte.",
                min_value=0,
                max_value=500,
                value=int(data["total_points"].median())
                if "total_points" in data.columns
                else 50,
            )
            bonus = bonus_col.number_input(
                "Puncte bonus (1–3 acordate celor mai performanți jucători)",
                help=f"Interval observat în date: {int(bonus_min)}–{int(bonus_max)} bonus.",
                min_value=0,
                max_value=100,
                value=int(data["bonus"].median())
                if "bonus" in data.columns
                else 5,
            )
            bps_col, ict_col = st.columns(2)
            bps = bps_col.number_input(
                "Total BPS (Bonus Points System: scor pentru acțiuni)",
                help=f"Interval observat în date: {int(bps_min)}–{int(bps_max)} BPS.",
                min_value=0,
                max_value=5000,
                value=int(data["bps"].median())
                if "bps" in data.columns
                else 500,
            )
            ict_index = ict_col.number_input(
                "Index ICT (Influence, Creativity & Threat)",
                help=f"Interval observat în date: {ict_min:.1f}–{ict_max:.1f} ICT.",
                min_value=0.0,
                max_value=1000.0,
                value=float(round(float(data["ict_index"].median()), 1))
                if "ict_index" in data.columns
                else 100.0,
                step=0.1,
            )
        submitted = st.form_submit_button("Estimează", type="primary")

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
        with st.container(border=True, key="prediction_result"):
            st.metric(label, f"€{value:.2f} milioane")
            st.caption("Valoare de piață estimată pentru perioada 2017/18.")


def render_methodology() -> None:
    st.subheader("De la statistici la o cotă estimată")
    st.markdown(
        "Modelul învață din două surse istorice. Fiecare jucător asociat în ambele "
        "surse are statistici din 2016/17 și o valoare de piață raportată pentru "
        "loturile din 2017/18. Cota este exprimată în milioane de euro."
    )

    per_ninety, per_match = st.columns(2)
    with per_ninety.container(border=True):
        st.markdown("**Statistici la 90 de minute**")
        st.latex(r"\text{Goluri la 90} = \frac{\text{goluri} \times 90}{\text{minute jucate}}")
        st.markdown(
            "Un jucător cu 6 goluri în 900 de minute are **0,6 goluri la 90**. "
            "Așa poți compara jucători cu timpi de joc diferiți. "
            "Modelul aplică aceeași idee assisturilor și unor statistici FPL."
        )
    with per_match.container(border=True):
        st.markdown("**Statistici pe apariție**")
        st.latex(r"\text{Parade pe meci} = \frac{\text{parade}}{\text{meciuri jucate}}")
        st.markdown(
            "Un portar cu 60 de parade în 20 de meciuri are **3 parade pe meci**. "
            "Modelul calculează rate similare pentru golurile primite și pentru "
            "meciurile fără gol primit."
        )

    st.markdown(
        "**Ce intră în model.** Jucătorii de câmp au un model comun, care ține cont "
        "de poziție. Pentru fundași, intră și date defensive, cum ar fi tackle-urile. "
        "Portarii au un model separat. Ambele folosesc vârsta și vârsta², pentru ca "
        "relația dintre vârstă și cotă să poată avea formă de curbă."
    )
    with st.expander("Ce face regresia liniară?"):
        st.markdown(
            "Regresia învață câtă greutate să dea fiecărei statistici. "
            "Ea pornește de la o constantă și adună contribuțiile statisticilor, "
            "fiecare înmulțită cu greutatea învățată."
        )
        st.latex(r"s = b + w_1 x_1 + w_2 x_2 + \dots")
        st.markdown(
            "În formulă, **x** este o caracteristică prelucrată, **w** este greutatea "
            "ei, **b** este constanta, iar **s** este scorul prezis. Modelul învață "
            "pe logaritmul cotei, pentru a reduce diferența de scară dintre cotele "
            "obișnuite și cele foarte mari. La final, transformă scorul înapoi în "
            "milioane de euro."
        )
        st.latex(r"\text{Cotă estimată} = \max(0, e^{s} - 1)")

    st.caption(
        "Jucătorii de test provin din aceeași perioadă istorică. Evaluarea măsoară "
        "performanța pe acea perioadă, iar rezultatul din formular se interpretează "
        "tot în contextul ei."
    )


def main() -> None:
    st.set_page_config(page_title="Predictor EPL", page_icon="⚽", layout="wide")
    render_header()

    if not DATA_PATH.exists():
        st.error("Datasetul lipsește. Din folderul proiectului rulează comanda de mai jos.")
        st.code("python prepare_dataset.py", language="powershell")
        st.stop()

    data = validate_dataset(pd.read_csv(DATA_PATH))
    model, metrics = train_model(data)

    estimate, players, evaluation, method = st.tabs(
        ["Estimează", "Jucători", "Evaluare", "Cum funcționează"]
    )
    with estimate:
        st.subheader("Estimează cota unui jucător")
        form_column, guide_column = st.columns([2, 1], gap="large")
        with form_column:
            render_prediction_form(data, model)
        with guide_column:
            st.markdown(
                """
                <aside class="epl-guide" aria-labelledby="epl-guide-title">
                    <h3 id="epl-guide-title">Ghid de estimare</h3>
                    <dl>
                        <dt>Ce valori introduci?</dt>
                        <dd>Totalurile dintr-un singur sezon. Modelul calculează ratele
                        la 90 de minute sau pe meci, în funcție de statistică.</dd>
                        <dt>Cum citești rezultatul?</dt>
                        <dd>Estimarea este în milioane de euro și reflectă piața din
                        perioada 2017/18.</dd>
                    </dl>
                </aside>
                """,
                unsafe_allow_html=True,
            )
    with players:
        render_player_explorer(data, model)
    with evaluation:
        render_evaluation(data, model, metrics)
    with method:
        render_methodology()


if __name__ == "__main__":
    main()
