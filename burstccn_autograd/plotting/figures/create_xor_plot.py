import numpy as np
from matplotlib import pyplot as plt, gridspec
from matplotlib.gridspec import GridSpec

from plotting.figures.figure_manager import FigureManager
from plotting.analysis.xor import XORResultsStore
from plotting.plot_specs.xor import XORPlotDetails
from plotting.plotters.xor import XORPlotter

from plotting.utils import init_global_matplotlib_constants, draw_vertical_rect_across_axes

init_global_matplotlib_constants()

plot_width = 14.5
aspect_ratio = 0.5

fig = plt.figure(figsize=(plot_width, aspect_ratio*plot_width), constrained_layout=True)

# Create a 3x4 GridSpec
gs = gridspec.GridSpec(
    nrows=3,
    ncols=4,
    figure=fig,
    height_ratios=[3, 3, 3],
    wspace=0.1,
    hspace=0.15
)

# Create axes with shared y-axes as needed
axes = np.empty((3, 4), dtype=object)

for r in range(3):
    for c in range(4):
        if c == 1:
            ax = fig.add_subplot(gs[r, c], sharey=axes[r, 0])  # sharey with col 0
            ax.tick_params(labelleft=False)
        elif c == 3:
            ax = fig.add_subplot(gs[r, c], sharey=axes[r, 2])  # sharey with col 2
            ax.tick_params(labelleft=False)
        else:
            ax = fig.add_subplot(gs[r, c])
        axes[r, c] = ax


fig_manager = FigureManager(fig, axes=axes, axis_labels=['' for ax in axes])

results = XORResultsStore()
plot_details = XORPlotDetails()
plotter = XORPlotter(results, plot_details)

col_order = [
    ("burstprop", "two_phase"),
    ("burstccn", "two_phase"),
    ("burstprop", "one_phase"),
    ("burstccn", "one_phase"),
]

# Define the row plot functions and their order
row_plotters = [
    plotter.plot_event_rate,
    plotter.plot_burst_probability,
    plotter.plot_weight_changes
]

# Loop through rows and columns to plot
for col_idx, (model_type, phase_mode) in enumerate(col_order):
    for row_idx, plot_func in enumerate(row_plotters):
        ax = axes[row_idx][col_idx]
        plot_func(ax, model_type=model_type, phase_mode=phase_mode, show_y_label=col_idx == 0 or col_idx == 2)

# ax6.set_xlim([10000, 90000 + 2])

fig_draw_callbacks = []
fig_draw_callbacks.extend([(draw_vertical_rect_across_axes, {"x_low": 0.0 + ex * 8.0, "x_high": 8.0 + ex * 8.0,
                                                             "ax_low": axes[2][col], "ax_high": axes[0][col],
                                                             "colour": '#f2f2f2' if ex in [0, 2] else '#dadada'})
                           for col in range(4) for ex in range(4)])

fig_manager.finalise_figure(filename=f"xor.pdf", fig_draw_callbacks=fig_draw_callbacks)


