from matplotlib import pyplot as plt

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.figures.figure_manager import FigureManager

from plotting.analysis.feedback_learning import FeedbackLearningResultsStore
from plotting.plot_specs.feedback_learning import FeedbackLearningPlotDetails
from plotting.plotters.feedback_learning import FeedbackLearningPlotter

from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()
fig, ((ax11, ax12, ax13, ax14), (ax21, ax22, ax23, ax24)) = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)

fig_manager = FigureManager(fig, axes=[ax11, ax12, ax13, ax14, ax21, ax22, ax23, ax24], axis_labels=['a', 'b', 'c', 'd','e', 'f', 'g', 'h'])

results_identifier = 'Y_learning'
results = FeedbackLearningResultsStore(update_all_wandb_data=False)
plot_details = FeedbackLearningPlotDetails()
plotter = FeedbackLearningPlotter(results, results_identifier, plot_details)

# Row 1 — no_teacher
plotter.plot_data(fig, ax11, with_teacher=False, ax_name='QY_alignment', use_legend=True)
plotter.plot_mean_apical_magnitude(fig, ax12, with_teacher=False)
plotter.plot_data(fig, ax13, with_teacher=False, ax_name='backprop_alignment')
plotter.plot_data(fig, ax14, with_teacher=False, ax_name='FA_alignment')

# Row 2 — with_teacher
plotter.plot_data(fig, ax21, with_teacher=True, ax_name='QY_alignment')
plotter.plot_mean_apical_magnitude(fig, ax22, with_teacher=True)
plotter.plot_data(fig, ax23, with_teacher=True, ax_name='backprop_alignment')
plotter.plot_data(fig, ax24, with_teacher=True, ax_name='FA_alignment')

ax21.set_xlabel(" ")
fig.add_subplot(111, frameon=False).set(
    xticks=[], yticks=[],
    xlabel="Iterations ($\\times10^5$)"
)

fig_manager.finalise_figure(filename=f"feedback_learning_results_{results_identifier}.pdf")

# print(mnist_results)

# mnist_plot_details = FeedbackLearningPlotDetails(plot_type)
# mnist_plotter = FeedbackLearningPlotter(mnist_results, mnist_plot_details)
#
# mnist_plotter.plot_test_errors(fig, ax1)
# mnist_plotter.plot_best_test_errors(fig, ax2)
# mnist_plotter.plot_backprop_angles(fig, ax3)
# mnist_plotter.plot_backprop_angles_best_epoch(fig, ax4)
#
# finalise_figure(fig, filename=f"mnist_results_{plot_type}.pdf")