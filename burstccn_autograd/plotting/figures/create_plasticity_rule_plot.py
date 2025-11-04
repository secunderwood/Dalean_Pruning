from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

from plotting.figures.figure_manager import FigureManager
from plotting.analysis.plasticity_rule import PlasticityRuleResultsStore
from plotting.plot_specs.plasticity_rule import PlasticityRulePlotDetails
from plotting.plotters.plasticity_rule import PlasticityRulePlotter

from plotting.utils import init_global_matplotlib_constants, draw_vertical_rect_across_axes

init_global_matplotlib_constants()

plot_height = 1.732 * 3
plot_width = 1.22 * 3
# fig = plt.figure(figsize=(15, 10), constrained_layout=True)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(plot_width, plot_height), constrained_layout=True, sharex=True)

fig_manager = FigureManager(fig, axes=[ax1, ax2, ax3], axis_labels=['', '', ''])

results = PlasticityRuleResultsStore()
plot_details = PlasticityRulePlotDetails()
plotter = PlasticityRulePlotter(results, plot_details)

plotter.plot_delta_W(ax1)
plotter.plot_burst_probability(ax2)
plotter.plot_event_burst_rates(ax3)

box_half_width = 1.5
fig_draw_callbacks = [(draw_vertical_rect_across_axes, {"x_low": 20-box_half_width, "x_high": 20+box_half_width, "ax_low": ax3, "ax_high": ax1, "colour": "#e5ffe5"}),
                      (draw_vertical_rect_across_axes, {"x_low": 60-box_half_width, "x_high": 60+box_half_width, "ax_low": ax3, "ax_high": ax1, "colour": "#dcd4ec"})
                      ]

fig_manager.finalise_figure(wspace=0.02, filename=f"plasticity_rule.pdf", fig_draw_callbacks=fig_draw_callbacks)