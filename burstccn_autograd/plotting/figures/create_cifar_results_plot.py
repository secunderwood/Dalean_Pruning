from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

from plotting.figures.figure_manager import FigureManager
from plotting.analysis.cifar import CIFARResultsStore
from plotting.plot_specs.cifar import ImageTaskPlotDetails
from plotting.plotters.image_tasks import CIFARPlotter

from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()

fig = plt.figure(figsize=(15, 10), constrained_layout=True)
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1])

ax_top = fig.add_subplot(gs[0, :])
ax_bottom_left = fig.add_subplot(gs[1, 0])
ax_bottom_right = fig.add_subplot(gs[1, 1])

fig_manager = FigureManager(fig, axes=[ax_top, ax_bottom_left, ax_bottom_right], axis_labels=['a', 'b', 'c'])

results = CIFARResultsStore(update_all_wandb_data=False)
plot_details = ImageTaskPlotDetails()
plotter = CIFARPlotter(results, plot_details)

plotter.plot_test_errors(ax_bottom_left)
plotter.plot_backprop_angles(ax_bottom_right)

pdf_axes = [{"ax": ax_top, "pdf_file": "pdf_resources/cifar_figure.pdf", "ax_label": "A"}]
# pdf_axes = []

# add_ax_label(fig, ax_top, ax_label='A')

fig_manager.finalise_figure(wspace=0.02, filename=f"cifar_results.pdf", pdf_axes=pdf_axes)