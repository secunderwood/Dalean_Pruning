from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

from plotting.figures.figure_manager import FigureManager
from plotting.analysis.stationary_target_spiking import StationaryTargetSpikingResultsStore
from plotting.plot_specs.stationary_target_spiking import StationaryTargetSpikingPlotDetails
from plotting.plotters.stationary_target_spiking import StationaryTargetSpikingPlotter

from plotting.utils import init_global_matplotlib_constants, draw_vertical_rect_across_axes

init_global_matplotlib_constants()

plot_height = 4.88 * 2
plot_width = 3.66 * 2

fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6, 1, figsize=(plot_width, plot_height), sharex='col', sharey='row', gridspec_kw={'width_ratios': [1], 'height_ratios': [1.0, 1.0, 0.6, 1.0, 1.0, 1.0]}, constrained_layout=True)

fig_manager = FigureManager(fig, axes=[ax1, ax2, ax3, ax4, ax5, ax6], axis_labels=['', '', ''])

results = StationaryTargetSpikingResultsStore()
plot_details = StationaryTargetSpikingPlotDetails()
plotter = StationaryTargetSpikingPlotter(results, plot_details)

# plotter.plot_delta_W(ax1)
# plotter.plot_burst_probability(ax2)
plotter.plot_event_burst_rates(ax1)
plotter.plot_burst_probabilities(ax2)
plotter.plot_spike_trains(ax3)
plotter.plot_input_currents(ax4)
plotter.plot_dendritic_potentials(ax5)
plotter.plot_input_weight(ax6)

# ax6.set_xlim([10000, 90000 + 2])

fig_draw_callbacks = [(plotter.draw_inset_connection, {"ax_top": ax2, "ax_bottom": ax3}),
                      (draw_vertical_rect_across_axes, {"x_low": 20000, "x_high": 40000, "ax_low": ax6, "ax_high": ax1, "colour": "#f0edea"}),
                      (draw_vertical_rect_across_axes, {"x_low": 60000, "x_high": 80000, "ax_low": ax6, "ax_high": ax1, "colour": "#f0edea"})
                      ]

fig_manager.finalise_figure(wspace=0.02, filename=f"stationary_target_spiking.pdf", fig_draw_callbacks=fig_draw_callbacks)


