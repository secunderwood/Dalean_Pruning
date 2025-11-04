from matplotlib import pyplot as plt

from plotting.analysis.correlation_analysis import CorrelationAnalysisResultsStore
from plotting.analysis.sst_density import SSTDensityDataResultsStore, SSTDensityTrainingResultsStore
from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode
from plotting.plot_specs.correlation_analysis import CorrelationAnalysisPlotDetails
from plotting.plot_specs.sst_density import SSTDensityPlotDetails
from plotting.plotters.correlation_analysis import CorrelationAnalysisPlotter
from plotting.plotters.sst_density import SSTDensityPlotter
from plotting.utils import init_global_matplotlib_constants

init_global_matplotlib_constants()

plot_width = 7
aspect_ratio = 1.5
fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio))
fig_manager = FigureManager(fig)

# # Define layout tree
# root = ContainerNode(layout="row", spacings=[0.02, 0.02], weights=[1, 1, 1.4], children=[
#     PanelNode("sst_density_data", inner_pad=(1.25, 0.7, 0.1, 0.1)),
#     PanelNode("sst_network", inner_pad=(0.6, 0.7, 0.3, 0.1)),
#     ContainerNode(layout="column", spacings=[0.025], children=[
#         PanelNode("sst_test_acc", inner_pad=(0.8, 0.7, 0.1, 0.1)),
#         PanelNode("sst_align_bp", inner_pad=(0.8, 0.7, 0.1, 0.1)),
#     ])
# ])

root = ContainerNode(layout="column", spacings=[0.02], weights=[3, 1], children=[
    ContainerNode(layout="row", spacings=[0.02], weights=[1, 1], children=[
        PanelNode("sst_density_data", inner_pad=(0.8, 0.7, 0.1, 0.1)),
        PanelNode("sst_network", inner_pad=(0.8, 0.7, 0.3, 0.1)),
    ]),
    ContainerNode(layout="row", spacings=[0.02], weights=[1, 1], children=[
        PanelNode("sst_test_acc", inner_pad=(0.8, 0.7, 0.1, 0.1)),
        PanelNode("sst_align_bp", inner_pad=(0.8, 0.7, 0.1, 0.1)),
    ]),
])

# root = ContainerNode(name="right_column", layout="column", spacings=[0.05], children=[
#     ContainerNode(layout="row", spacings=[0.03], children=[
#         ContainerNode(layout="column", spacings=[0.02], weights=[0.3, 1], children=[
#             PanelNode("schematic_burst", inner_pad=(0.2, 0.2, 0.2, 0.2)),
#             PanelNode("event_burst_corr", inner_pad=(0.4, 0.4, 0.3, 0.1)),
#         ]),
#         ContainerNode(layout="column", spacings=[0.02], weights=[0.3, 1], children=[
#             PanelNode("schematic_Q_Y", inner_pad=(0.2, 0.2, 0.2, 0.2)),
#             PanelNode("Q_Y_corr", inner_pad=(0.4, 0.4, 0.3, 0.1)),
#         ]),
#     ]),
#     ContainerNode(layout="row", spacings=[0.03], children=[
#         ContainerNode(layout="column", spacings=[0.02], weights=[0.3, 1], children=[
#             PanelNode("schematic_mean_events", inner_pad=(0.2, 0.2, 0.2, 0.2)),
#             PanelNode("event_mean_events_corr", inner_pad=(0.4, 0.4, 0.3, 0.1)),
#         ]),
#         ContainerNode(layout="column", spacings=[0.02], weights=[0.3, 1], children=[
#             PanelNode("schematic_mean_bursts", inner_pad=(0.2, 0.2, 0.2, 0.2)),
#             PanelNode("event_mean_bursts_corr", inner_pad=(0.4, 0.4, 0.3, 0.1)),
#         ]),
#     ]),
# ])

# root = ContainerNode(layout="row", spacings=[0.05], weights=[1, 1], children=[
#     # Left column: SST-related plots
#     ContainerNode(name="left_column", layout="column", spacings=[0.03], weights=[2.5, 1], children=[
#         # Top row: SST data and network
#         ContainerNode(layout="row", spacings=[0.02], weights=[1, 1], children=[
#             PanelNode("sst_density_data", inner_pad=(1.25, 0.7, 0.1, 0.1)),
#             PanelNode("sst_network", inner_pad=(0.6, 0.7, 0.3, 0.1)),
#         ]),
#         # Bottom row: test accuracy and BP alignment
#         ContainerNode(layout="row", spacings=[0.02], weights=[1, 1], children=[
#             PanelNode("sst_test_acc", inner_pad=(0.8, 0.7, 0.1, 0.1)),
#             PanelNode("sst_align_bp", inner_pad=(0.8, 0.7, 0.1, 0.1)),
#         ])
#     ]),
#
#     # Right column: correlation plots and schematics
#     ContainerNode(name="right_column", layout="column", spacings=[0.05], weights=[1, 1], children=[
#         # Top row: burst and Q vs Y
#         ContainerNode(layout="row", spacings=[0.03], weights=[1, 1], children=[
#             ContainerNode(layout="column", spacings=[0.00], weights=[0.3, 1], children=[
#                 PanelNode("schematic_event_burst", inner_pad=(2.0, 0.0, 0.0, 0.0)),
#                 PanelNode("event_burst_corr", inner_pad=(0.4, 0.6, 0.3, 0.1)),
#             ]),
#             ContainerNode(layout="column", spacings=[0.00], weights=[0.3, 1], children=[
#                 PanelNode("schematic_Q_Y_inputs", inner_pad=(2.0, 0.0, 0.0, 0.0)),
#                 PanelNode("Q_Y_inputs_corr", inner_pad=(0.4, 0.6, 0.3, 0.1)),
#             ]),
#         ]),
#         # Bottom row: mean event/burst correlations
#         ContainerNode(layout="row", spacings=[0.03], weights=[1, 1], children=[
#             ContainerNode(layout="column", spacings=[0.00], weights=[0.3, 1], children=[
#                 PanelNode("schematic_mean_events", inner_pad=(2.0, 0.0, 0.0, 0.0)),
#                 PanelNode("event_mean_events_corr", inner_pad=(0.4, 0.6, 0.3, 0.1)),
#             ]),
#             ContainerNode(layout="column", spacings=[0.00], weights=[0.3, 1], children=[
#                 PanelNode("schematic_mean_bursts", inner_pad=(2.0, 0.0, 0.0, 0.0)),
#                 PanelNode("event_mean_bursts_corr", inner_pad=(0.4, 0.6, 0.3, 0.1)),
#             ]),
#         ])
#     ])
# ])

fig_manager.resolve_layout(root)

# fig_manager.insert_pdf("schematic_event_burst", "correlation/correlation_schematic_event_burst.pdf")
# fig_manager.insert_pdf("schematic_Q_Y_inputs", "correlation/correlation_schematic_Q_Y_inputs.pdf")
# fig_manager.insert_pdf("schematic_mean_events", "correlation/correlation_schematics_event_mean_events.pdf")
# fig_manager.insert_pdf("schematic_mean_bursts", "correlation/correlation_schematics_event_mean_bursts.pdf")

ax_sst_density_data = fig_manager.create_axes("sst_density_data")
ax_sst_network = fig_manager.create_axes("sst_network")
ax_sst_test_acc = fig_manager.create_axes("sst_test_acc")
ax_sst_align_bp = fig_manager.create_axes("sst_align_bp")

# ax_event_burst_corr = fig_manager.create_axes("event_burst_corr")
# ax_Q_Y_inputs_corr = fig_manager.create_axes("Q_Y_inputs_corr")
# ax_event_mean_events_corr = fig_manager.create_axes("event_mean_events_corr")
# ax_event_mean_bursts_corr = fig_manager.create_axes("event_mean_bursts_corr")


sst_density_data_results = SSTDensityDataResultsStore()
sst_density_training_results = SSTDensityTrainingResultsStore()
sst_density_plot_specs = SSTDensityPlotDetails()
sst_density_plotter = SSTDensityPlotter(sst_density_data_results,
                                        sst_density_training_results,
                                        sst_density_plot_specs)

sst_density_plotter.plot_brain_area_density(ax_sst_density_data)
sst_density_plotter.plot_layerwise_sst_distribution(ax_sst_network)
sst_density_plotter.plot_final_test_error(ax_sst_test_acc)
sst_density_plotter.plot_bp_alignment_across_layers(ax_sst_align_bp)


# corr_results = CorrelationAnalysisResultsStore()
# corr_plot_specs = CorrelationAnalysisPlotDetails()
# corr_plotter = CorrelationAnalysisPlotter(corr_results, corr_plot_specs)
#
# corr_plotter.plot_event_burst_correlation(ax_event_burst_corr, show_legend=True)
# corr_plotter.plot_Q_Y_inputs_correlation(ax_Q_Y_inputs_corr)
# corr_plotter.plot_event_mean_events_correlation(ax_event_mean_events_corr)
# corr_plotter.plot_event_mean_bursts_correlation(ax_event_mean_bursts_corr)

# Add labels
# fig_manager.add_label("sst_density_data", "a")
# fig_manager.add_label("sst_test_acc", "b")
# fig_manager.add_label("sst_align_bp", "c")
# fig_manager.add_label("schematic_event_burst", "d")
# fig_manager.add_label("schematic_Q_Y_inputs", "e")
# fig_manager.add_label("schematic_mean_events", "f")
# fig_manager.add_label("schematic_mean_bursts", "g")

# Axis labels
# setup_axis(fig, axes["sst_density_data"], x_label='Mean SST density (cells per $mm^3$)', y_label='Brain area')
# setup_axis(fig, axes["sst_network"], x_label='Percentage of SST population (%)', y_label='Layer')
# setup_axis(fig, axes["sst_test_acc"], y_label='Test error (%)')
# setup_axis(fig, axes["sst_align_bp"], x_label='Layer', y_label='BP alignment ($\\theta_{BP}$)')

# corr_y_label = 'Total $\Delta\\mathbf{W}$'
# setup_axis(fig, axes["event_burst_corr"], x_label='Correlation of event and burst rates', y_label=corr_y_label)
# setup_axis(fig, axes["Q_Y_corr"], x_label='Correlation of Q and Y inputs', y_label=corr_y_label)
# setup_axis(fig, axes["event_mean_events_corr"], x_label='Correlation of event and mean layer event rate', y_label=corr_y_label)
# setup_axis(fig, axes["event_mean_bursts_corr"], x_label='Correlation of event and mean layer burst rate', y_label=corr_y_label)

# Add legends
# axes["event_burst_corr"].legend()
# axes["Q_Y_corr"].legend()
# axes["event_mean_events_corr"].legend()
# axes["event_mean_bursts_corr"].legend()

fig_manager.finalise_figure(output_filename="SST_plot.pdf", draw_debug=False)
