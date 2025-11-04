from matplotlib import pyplot as plt

from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode
from plotting.analysis.xor import XORResultsStore
from plotting.plot_specs.xor import XORPlotDetails
from plotting.plotters.xor import XORPlotter

from plotting.utils import init_global_matplotlib_constants, add_vertical_span_across_axes, \
    add_vertical_line_across_axes

init_global_matplotlib_constants()

plot_width = 7.0
aspect_ratio = 1.0

fig = plt.figure(figsize=(plot_width, aspect_ratio * plot_width), constrained_layout=False)

fig_manager = FigureManager(fig)

root = ContainerNode(layout="row", spacings=[0.01], weights=[1.0], children=[
    # # LEFT COLUMN
    # ContainerNode(layout="column", spacings=[0.03], weights=[4.5, 1], children=[
    #     PanelNode("burstccn_schematic", inner_pad=(0.0, 0.0, 0.0, 0.0)),
    #     PanelNode("xor_phases", inner_pad=(0.0, 0.0, 0.0, 0.0)),
    # ]),

    # RIGHT COLUMN
    ContainerNode(layout="column", spacings=[0.03], weights=[1, 1], children=[
        # # Top right row: 1 row, 2 columns
        # ContainerNode(layout="row", spacings=[0.03], weights=[1, 1], children=[
        #     PanelNode("top_right_ax_1", inner_pad=(0.8, 0.1, 0.2, 0.05)),
        #     PanelNode("top_right_ax_2", inner_pad=(0.8, 0.1, 0.2, 0.05)),
        # ]),

        # MIDDLE RIGHT: BurstProp → 3 rows × 2 columns (2-phase/one-phase × 3 metrics)
        ContainerNode(name="burstprop_results", layout="column", spacings=[0.001], weights=[1, 1], children=[
            ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
                PanelNode("burstprop_two_phase_event_rate", inner_pad=(0.9, 0.1, 0.2, 0.05)),
                PanelNode("burstprop_one_phase_event_rate", inner_pad=(0.5, 0.1, 0.2, 0.05)),
            ]),
            ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
                PanelNode("burstprop_two_phase_burst_probability", inner_pad=(0.9, 0.3, 0.2, 0.05)),
                PanelNode("burstprop_one_phase_burst_probability", inner_pad=(0.5, 0.3, 0.2, 0.05)),
            ]),
            # ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
            #     PanelNode("burstprop_two_phase_weight_change", inner_pad=(0.9, 0.3, 0.2, 0.05)),
            #     PanelNode("burstprop_one_phase_weight_change", inner_pad=(0.5, 0.3, 0.2, 0.05)),
            # ]),
        ]),

        # BOTTOM RIGHT: BurstCCN → 3 rows × 2 columns
        ContainerNode(name="burstccn_results", layout="column", spacings=[0.001], weights=[1, 1], children=[
            ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
                PanelNode("burstccn_two_phase_event_rate", inner_pad=(0.9, 0.1, 0.2, 0.05)),
                PanelNode("burstccn_one_phase_event_rate", inner_pad=(0.5, 0.1, 0.2, 0.05)),
            ]),
            ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
                PanelNode("burstccn_two_phase_burst_probability", inner_pad=(0.9, 0.3, 0.2, 0.05)),
                PanelNode("burstccn_one_phase_burst_probability", inner_pad=(0.5, 0.3, 0.2, 0.05)),
            ]),
            # ContainerNode(layout="row", spacings=[0.000], weights=[1, 1], children=[
            #     PanelNode("burstccn_two_phase_weight_change", inner_pad=(0.9, 0.3, 0.2, 0.05)),
            #     PanelNode("burstccn_one_phase_weight_change", inner_pad=(0.5, 0.3, 0.2, 0.05)),
            # ]),
        ]),
    ]),
])

fig_manager.resolve_layout(root)

# fig_manager.add_label("burstccn_schematic", "a")
# fig_manager.add_label("xor_phases", "b")
# fig_manager.add_label("burstprop_results", "c")
# fig_manager.add_label("burstccn_results", "d")


# fig_manager.insert_pdf("burstccn_schematic", "xor/xor_burstccn_schematic3.pdf")
# fig_manager.insert_pdf("xor_phases", "xor/xor_phases2.pdf")

results = XORResultsStore()
plot_details = XORPlotDetails()
plotter = XORPlotter(results, plot_details)

# Maps each row index to the corresponding plotting function
row_plotters = [
    ("event_rate", plotter.plot_event_rate),
    ("burst_probability", plotter.plot_burst_probability),
    # ("weight_change", plotter.plot_weight_changes),
]

# Phase modes and model types
col_order = [
    ("burstprop", "two_phase"),
    ("burstccn", "two_phase"),
    ("burstprop", "one_phase"),
    ("burstccn", "one_phase"),
]

axes = dict()
for model_type, phase_mode in col_order:
    for row_name, plot_func in row_plotters:
        panel_name = f"{model_type}_{phase_mode}_{row_name}"

        # Determine counterpart for y-axis sharing
        counterpart_phase = "two_phase" if phase_mode == "one_phase" else "one_phase"
        counterpart_name = f"{model_type}_{counterpart_phase}_{row_name}"

        ax = fig_manager.create_axes(panel_name, sharey=axes.get(counterpart_name, None))
        axes[panel_name] = ax
        show_y = (phase_mode == "two_phase")
        plot_func(ax, model_type=model_type, phase_mode=phase_mode, show_y_label=show_y)


for model_type, phase_mode in col_order:
    # ax_low = axes[f"{model_type}_{phase_mode}_weight_change"]
    ax_low = axes[f"{model_type}_{phase_mode}_burst_probability"]
    ax_high = axes[f"{model_type}_{phase_mode}_event_rate"]
    for ex in range(4):
        add_vertical_span_across_axes(
            fig=fig_manager.fig,
            x_low=0.0 + ex * 8.0,
            x_high=8.0 + ex * 8.0,
            ax_low=ax_low,
            ax_high=ax_high,
            colour='#f0f0f0' if ex % 2 == 0 else '#d9d9d9',
            zorder=-2
        )
        # if phase_mode == 'two_phase':
        #     add_vertical_span_across_axes(
        #         fig=fig_manager.fig,
        #         x_low=7.2 + ex * 8.0 - 0.4,
        #         x_high=8.0 + ex * 8.0,
        #         ax_low=ax_low,
        #         ax_high=ax_high,
        #         colour='#eec2d7' #pink
        #     )

        # add_vertical_line_across_axes(
        #     fig=fig_manager.fig,
        #     x=0.0 + ex * 8.0,
        #     ax_low=ax_low,
        #     ax_high=ax_high,
        #     colour='#f0f0f0' if ex % 2 == 0 else '#d9d9d9'
        # )
        if phase_mode == 'two_phase':
            add_vertical_line_across_axes(
                fig=fig_manager.fig,
                x=7.2 + ex * 8.0 - 0.4,
                ax_low=ax_low,
                ax_high=ax_high,
                colour='#eec2d7', #pink
                zorder=-1
            )

fig_manager.finalise_figure("xor_full.pdf", draw_debug=False)