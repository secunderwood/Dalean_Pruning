from matplotlib import pyplot as plt

from plotting.analysis.dalean import DaleanResultsStore
from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode
from plotting.plot_specs.dalean_ablation import DaleanAblationPlotDetails
from plotting.plot_specs.dalean_mnist import DaleanPlotDetails
from plotting.plotters.dalean_ablation import DaleanAblationPlotter
from plotting.plotters.dalean import DaleanPlotter
from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()

plot_width = 9
aspect_ratio = 0.9
fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio))
fig_manager = FigureManager(fig)

# Define layout tree
root = ContainerNode(layout="row", spacings=[0.06, 0.02], weights=[3.0, 1], children=[
    # Left column: schematic spans both rows
    PanelNode("dalean_schematic", inner_pad=(0.2, 0.2, 0.1, 0.1)),

    # Middle column: model_ablation over data_ablation
    ContainerNode(layout="column", spacings=[0.01, 0.01], weights=[1, 1, 1], children=[
        PanelNode("data_ablation", inner_pad=(0.7, 0.8, 0.1, 0.1)),
        PanelNode("model_ablation", inner_pad=(0.7, 1.1, 0.1, 0.1)),
        PanelNode("mnist_test_error", inner_pad=(0.2, 0.3, 0.1, 0.1)),
    ]),

    # # Right column: model_burst_prob over mnist_test_error
    # ContainerNode(layout="column", spacings=[0.02], weights=[1, 1], children=[
    #     PanelNode("model_burst_prob", inner_pad=(0.7, 0.8, 0.1, 0.1)),
    # ]),
])


fig_manager.resolve_layout(root)

fig_manager.insert_pdf("dalean_schematic", "dalean/dalean_schematic_clipped.pdf")

# # Add labels (shuffled to match new layout)
# fig_manager.add_label("dalean_schematic", "a")
# fig_manager.add_label("data_ablation", "b")
# fig_manager.add_label("model_ablation", "c")
# fig_manager.add_label("model_burst_prob", "d")
# fig_manager.add_label("mnist_test_error", "e")

ax_mnist_performance = fig_manager.create_axes('mnist_test_error')
ax_data_ablation = fig_manager.create_axes('data_ablation')
ax_model_ablation = fig_manager.create_axes('model_ablation')

plot_details = DaleanAblationPlotDetails()
plotter = DaleanAblationPlotter(plot_details)

plotter.plot_ablation_data(ax_data_ablation)
plotter.plot_ablation_model(ax_model_ablation)

results = DaleanResultsStore()
plot_specs = DaleanPlotDetails()
plotter = DaleanPlotter(results, plot_specs)

plotter.plot_test_accuracy_bars(ax_mnist_performance)

fig_manager.finalise_figure(output_filename="dalean.pdf", draw_debug=False)
