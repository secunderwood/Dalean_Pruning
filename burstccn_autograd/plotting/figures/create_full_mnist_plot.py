from matplotlib import pyplot as plt

from plotting.analysis.feedback_learning import FeedbackLearningResultsStore
from plotting.analysis.mnist_representation import MNISTRepresentationResultsStore
from plotting.figures.figure_manager_2 import FigureManager

from plotting.analysis.mnist_performance import MNISTResultsStore
from plotting.figures.figure_manager_2 import ContainerNode, PanelNode
from plotting.plot_specs.feedback_learning import FeedbackLearningPlotDetails
from plotting.plot_specs.mnist_performance import MNISTPlotDetails
from plotting.plot_specs.mnist_representation import MNISTRepresentationPlotDetails
from plotting.plotters.feedback_learning import FeedbackLearningPlotter
from plotting.plotters.mnist_performance import MNISTPlotter
from plotting.plotters.mnist_representation import MNISTRepresentationPlotter

from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)

plot_width = 13.0
aspect_ratio = 0.7

fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio))

fig_manager = FigureManager(fig)

root = ContainerNode(layout="column", spacings=[0.05, 0.05], children=[
    ContainerNode(name="QY_alignment", layout="row", spacings=[0.03, 0.03, 0.03], children=[
        PanelNode("qy_plot1", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        ContainerNode(name="qy_plot2", layout="column", spacings=[0.02], children=[
            PanelNode("qy_plot2a", inner_pad=(0.5, 0.5, 0.1, 0.05)),
            PanelNode("qy_plot2b", inner_pad=(0.5, 0.5, 0.1, 0.05)),
        ]),
        PanelNode("qy_plot3", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("qy_plot4", inner_pad=(0.5, 0.5, 0.2, 0.05))
    ]),
    ContainerNode(name="mnist_results", layout="row", spacings=[0.03, 0.03, 0.03], children=[
        ContainerNode(name="mnist_plot1", layout="column", spacings=[0.02], children=[
            PanelNode("mnist_plot1a", inner_pad=(0.5, 0.5, 0.1, 0.05)),
            PanelNode("mnist_plot1b", inner_pad=(0.5, 0.5, 0.1, 0.05)),
        ]),
        PanelNode("mnist_plot2", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("mnist_plot3", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("mnist_plot4", inner_pad=(0.5, 0.5, 0.2, 0.05))
    ]),
    ContainerNode(name="representation_analysis", layout="row", spacings=[0.03, 0.03, 0.03], children=[
        PanelNode("rep_plot1", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("rep_plot2", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("rep_plot3", inner_pad=(0.5, 0.5, 0.2, 0.05)),
        PanelNode("rep_plot4", inner_pad=(0.5, 0.5, 0.2, 0.05))
    ])
])

fig_manager.resolve_layout(root)

fig_manager.add_label("qy_plot1", "a")
fig_manager.add_label("qy_plot2", "b")
fig_manager.add_label("qy_plot3", "c")
fig_manager.add_label("qy_plot4", "d")
fig_manager.add_label("mnist_plot1", "e")
fig_manager.add_label("mnist_plot2", "f")
fig_manager.add_label("mnist_plot3", "g")
fig_manager.add_label("mnist_plot4", "h")
fig_manager.add_label("rep_plot1", "i")
fig_manager.add_label("rep_plot2", "j")
fig_manager.add_label("rep_plot3", "k")
fig_manager.add_label("rep_plot4", "l")


# qy_plot_ax1 = fig_manager.create_axes("qy_plot1")
qy_plot_ax2a = fig_manager.create_axes("qy_plot2a")
qy_plot_ax2b = fig_manager.create_axes("qy_plot2b")
qy_plot_ax3 = fig_manager.create_axes("qy_plot3")
qy_plot_ax4 = fig_manager.create_axes("qy_plot4")
mnist_plot_ax1a = fig_manager.create_axes("mnist_plot1a")
mnist_plot_ax1b = fig_manager.create_axes("mnist_plot1b")
mnist_plot_ax2 = fig_manager.create_axes("mnist_plot2")
mnist_plot_ax3 = fig_manager.create_axes("mnist_plot3")
mnist_plot_ax4 = fig_manager.create_axes("mnist_plot4")
rep_plot_ax1 = fig_manager.create_axes("rep_plot1")
rep_plot_ax2 = fig_manager.create_axes("rep_plot2")
rep_plot_ax3 = fig_manager.create_axes("rep_plot3")
rep_plot_ax4 = fig_manager.create_axes("rep_plot4")

fig_manager.insert_pdf("qy_plot1", "Q_Y_input_schematic.pdf")

fb_results_identifier = 'Y_learning'
fb_results = FeedbackLearningResultsStore(update_all_wandb_data=False)
fb_plot_details = FeedbackLearningPlotDetails()
fb_plotter = FeedbackLearningPlotter(fb_results, fb_results_identifier, fb_plot_details)

# mnist_results_identifier = 'rui_tmp'
mnist_results_identifier = 'Y_learning'
mnist_results = MNISTResultsStore(update_all_wandb_data=False)
# mnist_results.update_wandb_data(results_identifier=mnist_results_identifier)
mnist_plot_details = MNISTPlotDetails()
mnist_plotter = MNISTPlotter(mnist_results, mnist_results_identifier, mnist_plot_details)

representation_results = MNISTRepresentationResultsStore()
representation_plot_details = MNISTRepresentationPlotDetails()
representation_plotter = MNISTRepresentationPlotter(representation_results, representation_plot_details)

fb_plotter.plot_mean_apical_magnitude(fig, qy_plot_ax2b, with_teacher=False)
fb_plotter.plot_data(fig, qy_plot_ax3, with_teacher=False, ax_name='QY_alignment', use_legend=False)
fb_plotter.plot_data(fig, qy_plot_ax4, with_teacher=False, ax_name='backprop_alignment')
fb_plotter.plot_data(fig, qy_plot_ax4, with_teacher=False, ax_name='FA_alignment')

mnist_plotter.plot_test_errors(mnist_plot_ax1a, show_legend=True)
mnist_plotter.plot_test_errors(mnist_plot_ax1b)
mnist_plot_ax1b.set_xlim([0, 5])
mnist_plotter.plot_best_test_errors(mnist_plot_ax2)
mnist_plotter.plot_backprop_angles_best_epoch(mnist_plot_ax3)
# mnist_plotter.plot_burst_prob_variance(mnist_plot_ax4)

representation_plotter.plot_TSNE_with_labels(rep_plot_ax1, model_name='fa', show_legend=True)
representation_plotter.plot_TSNE_with_labels(rep_plot_ax2, model_name='fa_burstccn')
representation_plotter.plot_TSNE_with_burst_coloring(rep_plot_ax3, model_name='fa_burstccn')
representation_plotter.plot_MDS(rep_plot_ax4)

fig_manager.finalise_figure(output_filename='mnist_full.pdf')
