from matplotlib import pyplot as plt

from plotting.analysis.cifar import CIFARResultsStore
from plotting.analysis.imagenet_performance import ImageNetResultsStore
from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode
from plotting.plot_specs.cifar import CIFARPlotDetails
from plotting.plot_specs.imagenet import ImageNetPlotDetails
from plotting.plotters.image_tasks import ImageTaskPlotter
from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()

plot_width = 11
aspect_ratio = 0.6
fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio))
fig_manager = FigureManager(fig)

# Define layout tree
root = ContainerNode(layout="column", spacings=[0.025], weights=[1, 1], children=[
    ContainerNode(layout="row", spacings=[0.02, 0.02], weights=[1, 1, 1], children=[
        PanelNode("cifar_data", inner_pad=(0.0, 0.7, 0.0, 0.0)),
        PanelNode("cifar_performance", inner_pad=(0.8, 0.7, 0.1, 0.1)),
        PanelNode("cifar_alignment", inner_pad=(0.8, 0.7, 0.1, 0.1)),
    ]),
    ContainerNode(layout="row", spacings=[0.02, 0.02], weights=[1, 1, 1], children=[
        PanelNode("imagenet_data", inner_pad=(0.0, 0.7, 0.0, 0.0)),
        PanelNode("imagenet_performance", inner_pad=(0.8, 0.7, 0.1, 0.1)),
        PanelNode("imagenet_alignment", inner_pad=(0.8, 0.7, 0.1, 0.1)),
    ]),
])

fig_manager.resolve_layout(root)

fig_manager.insert_pdf("cifar_data", "image_tasks/cifar-10_grid.pdf")
fig_manager.insert_pdf("imagenet_data", "image_tasks/imagenet_grid.pdf")

# Create axes
ax_cifar_performance = fig_manager.create_axes("cifar_performance")
ax_cifar_alignment = fig_manager.create_axes("cifar_alignment")
ax_imagenet_performance = fig_manager.create_axes("imagenet_performance")
ax_imagenet_alignment = fig_manager.create_axes("imagenet_alignment")

# Add labels (shuffled to match new layout)
fig_manager.add_label("cifar_data", "a")
fig_manager.add_label("cifar_performance", "b")
fig_manager.add_label("cifar_alignment", "c")
fig_manager.add_label("imagenet_data", "d")
fig_manager.add_label("imagenet_performance", "e")
fig_manager.add_label("imagenet_alignment", "f")

cifar_results = CIFARResultsStore()
cifar_plot_specs = CIFARPlotDetails()
cifar_plotter = ImageTaskPlotter(cifar_results, cifar_plot_specs)

imagenet_results = ImageNetResultsStore()
imagenet_plot_specs = ImageNetPlotDetails()
imagenet_plotter = ImageTaskPlotter(imagenet_results, imagenet_plot_specs)

cifar_plotter.plot_test_errors(ax_cifar_performance, show_legend=True)
cifar_plotter.plot_backprop_angles(ax_cifar_alignment)
imagenet_plotter.plot_test_errors(ax_imagenet_performance)
imagenet_plotter.plot_backprop_angles(ax_imagenet_alignment)

fig_manager.finalise_figure(output_filename="image_task_results.pdf", draw_debug=False)
