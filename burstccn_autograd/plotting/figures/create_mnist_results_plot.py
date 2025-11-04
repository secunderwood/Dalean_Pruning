from matplotlib import pyplot as plt

from plotting.figures.figure_manager import FigureManager

from plotting.analysis.mnist_performance import MNISTResultsStore
from plotting.plot_specs.mnist_performance import MNISTPlotDetails
from plotting.plotters.mnist_performance import MNISTPlotter

from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)

fig_manager = FigureManager(fig, axes=[ax1, ax2, ax3, ax4], axis_labels=['a', 'b', 'c', 'd'])

results_identifier = 'rui_tmp'
mnist_results = MNISTResultsStore(update_all_wandb_data=False)
mnist_results.update_wandb_data(results_identifier=results_identifier)
mnist_plot_details = MNISTPlotDetails()
mnist_plotter = MNISTPlotter(mnist_results, results_identifier, mnist_plot_details)

mnist_plotter.plot_test_errors(ax1)
mnist_plotter.plot_best_test_errors(ax2)
mnist_plotter.plot_backprop_angles(ax3)
mnist_plotter.plot_backprop_angles_best_epoch(ax4)

fig_manager.finalise_figure(filename=f"mnist_results_{results_identifier}.pdf")