"""Draw the dataset-level confusion matrix without a display server."""

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .logging_utils import atomic_file


def save_confusion_matrix(path, classes, matrix, *, title='Test confusion matrix'):
    counts = np.asarray(matrix, dtype=np.int64)
    support = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * counts, support, out=np.full(counts.shape, np.nan), where=support > 0)

    figure = Figure(figsize=(8, 6.5), constrained_layout=True, facecolor='white')
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    colors = colormaps['Blues'].with_extremes(bad='#eeeeee')
    heatmap = axes.imshow(percentages, cmap=colors, vmin=0, vmax=100, origin='upper', interpolation='nearest')
    ticks = range(len(classes))
    labels = [name.replace('_', ' ') for name in classes]
    axes.set_xticks(ticks, labels, rotation=35, ha='right')
    axes.set_yticks(ticks, labels)
    axes.set(xlabel='Predicted class', ylabel='Ground-truth class', title=title)
    figure.colorbar(heatmap, ax=axes, label='Share of ground-truth class (%)')

    for (row, column), percentage in np.ndenumerate(percentages):
        text = f'{counts[row, column]:,}\n{percentage:.1f}%' if support[row, 0] else 'N/A'
        axes.text(column, row, text, ha='center', va='center', fontsize=8,
                  color='white' if percentage >= 60 else '#17263b')

    with atomic_file(path, 'wb') as stream:
        figure.savefig(stream, format='png', dpi=300)
