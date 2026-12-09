import matplotlib.pyplot as plt
import pandas as pd

from app import draw_position_plot


def test_position_plot_includes_regression_and_selected_player():
    points = pd.DataFrame(
        {
            "Valoare reală (€ mil.)": [1.0, 2.0, 3.0],
            "Valoare prezisă (€ mil.)": [1.2, 1.8, 3.1],
        }
    )
    figure, axis = plt.subplots()
    try:
        draw_position_plot(axis, points, selected=(2.0, 2.1))

        line_labels = {line.get_label() for line in axis.lines}
        assert "Regresie liniară pe poziție" in line_labels
        assert "Estimare perfectă" in line_labels
        assert len(axis.collections) == 2
    finally:
        plt.close(figure)
