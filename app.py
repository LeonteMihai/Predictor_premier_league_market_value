"""Streamlit interface for the historical market-value predictor."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from player_value_model import predict_market_value, train_model, validate_dataset

DATA_PATH = Path(__file__).resolve().parent / "data" / "premier_league_players.csv"
POSITIONS = ["Atacant", "Mijlocas", "Fundas", "Portar"]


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
    metric_columns[1].metric("MAE", f"€{metrics['mae']:.2f} mil.")
    metric_columns[2].metric("RMSE", f"€{metrics['rmse']:.2f} mil.")
    metric_columns[3].metric("R²", f"{metrics['r2']:.3f}")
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
    figure, axes = plt.subplots(2, 2, figsize=(13, 10))
    for axis, position in zip(axes.flat, POSITIONS, strict=True):
        points = comparison[comparison["Poziție"] == position]
        draw_position_plot(axis, points)
        axis.set_title(f"{position} (n={len(points)})")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption(
        "Punctele sunt jucătorii din setul de test; linia colorată este regresia "
        "liniară pentru poziția respectivă, iar linia gri întreruptă indică "
        "predicția perfectă."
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
        )
        position_points = comparison[comparison["Poziție"] == position]
        figure, axis = plt.subplots(figsize=(8, 6))
        draw_position_plot(
            axis,
            position_points,
            selected=(
                float(selected_player["market_value_m_eur"]),
                selected_prediction,
            ),
        )
        axis.set_title(f"{selected_player['player']} — {selected_player['club']}")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
        st.caption(
            "Linia este calculată pentru setul de test al poziției. Steaua roșie "
            "marchează jucătorul selectat, prezis de modelul antrenat pe toate datele."
        )

    st.subheader("Estimează valoarea unui jucător")
    position = st.selectbox("Poziție", POSITIONS)
    with st.form("player_prediction"):
        name = st.text_input("Numele jucătorului", placeholder="Ex.: Alex")
        age = st.number_input("Vârstă", min_value=16, max_value=45, value=25)
        if position == "Portar":
            third, fourth, fifth = st.columns(3)
            minutes = third.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=2700, step=90
            )
            matches_played = fourth.number_input(
                "Meciuri jucate", min_value=0, max_value=38, value=30
            )
            saves = fifth.number_input(
                "Parade", min_value=0, max_value=500, value=90
            )
            sixth, seventh = st.columns(2)
            clean_sheets = sixth.number_input(
                "Meciuri fără gol primit", min_value=0, max_value=38, value=10
            )
            goals_conceded = seventh.number_input(
                "Goluri primite", min_value=0, max_value=150, value=40
            )
            goals = 0
            assists = 0
        else:
            third, fourth, fifth = st.columns(3)
            goals = third.number_input(
                "Goluri în sezon", min_value=0, max_value=100, value=5
            )
            assists = fourth.number_input(
                "Assisturi în sezon", min_value=0, max_value=100, value=3
            )
            minutes = fifth.number_input(
                "Minute jucate", min_value=0, max_value=5000, value=1800, step=90
            )
            matches_played = 0
            saves = 0
            clean_sheets = 0
            goals_conceded = 0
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
        )
        label = f"Estimare pentru {name.strip()}" if name.strip() else "Estimare"
        st.metric(label, f"€{value:.2f} milioane")

    st.caption(
        "Jucătorii de câmp folosesc poziția, vârsta, minutele și golurile/assisturile "
        "la 90 de minute. Portarii au un model separat, bazat pe vârstă, minute, "
        "parade/meci, meciuri fără gol primit/meci și goluri primite/meci. "
        "Taxa de transfer nu este confundată cu valoarea de piață."
    )


if __name__ == "__main__":
    main()
