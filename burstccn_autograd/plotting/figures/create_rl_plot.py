import matplotlib.pyplot as plt

from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode

from plotting.analysis.rl import RLWandbResultsStore, RLResultsStore
from plotting.plot_specs.rl import RLPlotDetails
from plotting.plotters.rl import RLPlotter

from plotting.utils import init_global_matplotlib_constants, strip_axis

init_global_matplotlib_constants()

plot_width = 19
aspect_ratio = 0.34
fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio))
fig_manager = FigureManager(fig)

# root = ContainerNode(layout="column", spacings=[0.04], weights=[1, 1], children=[
#     ContainerNode(layout="row", spacings=[0.02, 0.05, 0.02, 0.02], weights=[1]*5, children=[
#         PanelNode("avg_test_score", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#
#         ContainerNode(name="task_visualisation", layout="column", spacings=[0.0], weights=[1, 1],
#                       padding=(0.0, 0.0, 0.0, 0.0), children=[
#             ContainerNode(layout="row", spacings=[0.002], weights=[1, 1],children=[
#                 PanelNode("task_vis_1", inner_pad=(0.0, 0.0, 0.0, 0.0)),
#                 PanelNode("task_vis_2", inner_pad=(0.0, 0.0, 0.0, 0.0)),
#             ]),
#             ContainerNode(layout="row", spacings=[0.002], weights=[1, 1], children=[
#                 PanelNode("task_vis_3", inner_pad=(0.0, 0.0, 0.0, 0.0)),
#                 PanelNode("task_vis_4", inner_pad=(0.0, 0.0, 0.0, 0.0)),
#             ]),
#         ]),
#         PanelNode("decoding_untrained_Q", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#         PanelNode("decoding_optimal_Q", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#         PanelNode("decoding_hole_locations", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#     ]),
#
#     # Second row of 5 panels
#     ContainerNode(layout="row", spacings=[0.02, 0.05, 0.02, 0.02], weights=[1]*5, children=[
#         PanelNode("Q_Y_input_angle", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#         PanelNode("apical_variance", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#         PanelNode("decoding_Q_prediction_error", inner_pad=(0.8, 0.7, 0.2, 0.2)),
#         PanelNode("tsne_agent_location", inner_pad=(0.8, 0.5, 0.2, 0.2)),
#         PanelNode("tsne_hole_location", inner_pad=(0.8, 0.5, 0.2, 0.2)),
#     ])
# ])
#
# fig_manager.resolve_layout(root)
#
# fig_manager.add_label("avg_test_score", "a")
# fig_manager.add_label("task_visualisation", "b")
# fig_manager.add_label("decoding_untrained_Q", "c")
# fig_manager.add_label("decoding_optimal_Q", "d")
# fig_manager.add_label("decoding_hole_locations", "e")
# fig_manager.add_label("Q_Y_input_angle", "f")
# fig_manager.add_label("apical_variance", "g")
# fig_manager.add_label("decoding_Q_prediction_error", "h")
# fig_manager.add_label("tsne_agent_location", "i")
# fig_manager.add_label("tsne_hole_location", "j")

root = ContainerNode(layout="row", spacings=[0.01], weights=[0.3, 1], children=[
    PanelNode("rl_task_schematic", inner_pad=(0.0, 0.0, 0.0, 0.0)),
    ContainerNode(layout="column", spacings=[0.04], weights=[1, 1], children=[
        ContainerNode(layout="row", spacings=[0.02, 0.02, 0.02], weights=[1] * 4, children=[
            PanelNode("avg_test_score", inner_pad=(0.8, 0.7, 0.2, 0.2)),

            PanelNode(name="frozen_lake_Q_value_grid"),
            PanelNode("decoding_rl_variables", inner_pad=(0.8, 0.7, 0.2, 0.2)),
            PanelNode("decoding_task_variables", inner_pad=(0.8, 0.7, 0.2, 0.2)),
        ]),

        # Second row of 5 panels
        ContainerNode(layout="row", spacings=[0.02, 0.02, 0.02], weights=[1] * 4, children=[
            PanelNode("Q_Y_input_angle", inner_pad=(0.8, 0.7, 0.2, 0.2)),
            PanelNode("apical_variance", inner_pad=(0.8, 0.7, 0.2, 0.2)),
            PanelNode("tsne_agent_location", inner_pad=(0.5, 0.5, 0.2, 0.2)),
            PanelNode("tsne_hole_location", inner_pad=(0.5, 0.5, 0.2, 0.2)),
        ])
    ])
])

fig_manager.resolve_layout(root)

fig_manager.add_label("rl_task_schematic", "a")
fig_manager.add_label("avg_test_score", "b")
fig_manager.add_label("frozen_lake_Q_value_grid", "c")
# fig_manager.add_label("decoding_untrained_Q", "c")
# fig_manager.add_label("decoding_optimal_Q", "d")
# fig_manager.add_label("decoding_hole_locations", "e")
fig_manager.add_label("decoding_rl_variables", "d")
fig_manager.add_label("decoding_task_variables", "e")
fig_manager.add_label("Q_Y_input_angle", "f")
fig_manager.add_label("apical_variance", "g")
# fig_manager.add_label("decoding_Q_prediction_error", "h")
fig_manager.add_label("tsne_agent_location", "h")
fig_manager.add_label("tsne_hole_location", "i")

wandb_results = RLWandbResultsStore()
results = RLResultsStore()
plot_details = RLPlotDetails()

fig_manager.insert_pdf("rl_task_schematic", "RL/RL_model_schematic.pdf")
fig_manager.insert_pdf("frozen_lake_Q_value_grid", "RL/frozen_lake_Q_value_grid.pdf")

ax_avg_test_score = fig_manager.create_axes("avg_test_score")

ax_decoding_rl_variables = fig_manager.create_axes("decoding_rl_variables")
ax_decoding_task_variables = fig_manager.create_axes("decoding_task_variables")

ax_Q_Y_input_angle = fig_manager.create_axes("Q_Y_input_angle")
ax_apical_variance = fig_manager.create_axes("apical_variance")
ax_tsne_agent_location = fig_manager.create_axes("tsne_agent_location")
ax_tsne_hole_location = fig_manager.create_axes("tsne_hole_location")

plotter = RLPlotter(wandb_results, results, plot_details)
plotter.plot_avg_test_score(ax_avg_test_score)

model_type = 'burstccn_fa'

plotter.plot_layer_data(ax_Q_Y_input_angle, model_type, 'Q_Y_input_angle', show_legend=True)
plotter.plot_layer_data(ax_apical_variance, model_type, 'apical_variance')

plotter.plot_decoding_accuracy_states_bar(ax_decoding_rl_variables, model_type,
                                          decoder_target_type_group='rl_variables')

plotter.plot_decoding_accuracy_states_bar(ax_decoding_task_variables, model_type,
                                          decoder_target_type_group='task_variables',
                                          show_legend=False)

plotter.plot_tsne_data(ax_tsne_agent_location, model_type,
                       colour_data_type='agent_location', show_legend=True)

plotter.plot_tsne_data(ax_tsne_hole_location, model_type,
                       colour_data_type='relative_hole_locations', show_legend=True)

fig_manager.finalise_figure(output_filename="RL_plot.pdf", draw_debug=False)
