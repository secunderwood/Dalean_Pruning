import matplotlib.pyplot as plt

from plotting.utils import init_global_matplotlib_constants, draw_vertical_rect_across_axes, \
    add_vertical_span_across_axes
from plotting.figures.figure_manager_2 import FigureManager, ContainerNode, PanelNode

from plotting.analysis.plasticity_rule import PlasticityRuleResultsStore
from plotting.plot_specs.plasticity_rule import PlasticityRulePlotDetails
from plotting.plotters.plasticity_rule import PlasticityRulePlotter

from plotting.analysis.stationary_target_spiking import StationaryTargetSpikingResultsStore
from plotting.plot_specs.stationary_target_spiking import StationaryTargetSpikingPlotDetails
from plotting.plotters.stationary_target_spiking import StationaryTargetSpikingPlotter

init_global_matplotlib_constants()

plot_width = 14.5
aspect_ratio = 0.7

fig = plt.figure(figsize=(plot_width, plot_width * aspect_ratio), constrained_layout=False)
fig_manager = FigureManager(fig)

# Define layout tree
root = ContainerNode(layout="row", spacings=[0.015] * 2, weights=[0.5, 0.55, 1.0], children=[
    # LEFT column: header + 3 stacked plots
    ContainerNode(name="left_column", layout="column", spacings=[0.03], weights=[1.0, 1.0], children=[
        PanelNode("plasticity_rule_schematic", inner_pad=(0, 0, 0, 0)),
        ContainerNode(name="plasticity_rule_results", layout="column", spacings=[0.01] * 2, weights=[1.0, 1.0, 1.0],
                      children=[
                          PanelNode("delta_W", inner_pad=(0.8, 0.2, 0.1, 0.1)),
                          PanelNode("burst_probability", inner_pad=(0.8, 0.2, 0.1, 0.1)),
                          PanelNode("event_burst_rates", inner_pad=(0.8, 0.7, 0.1, 0.1)),
                      ])
    ]),
    PanelNode("spiking_schematic", inner_pad=(0, 0, 0, 0)),
    # RIGHT column: 6 stacked panels
    ContainerNode(name="spiking_results", layout="column", spacings=[0.01] * 5, weights=[1.0, 1.0, 0.6, 1.0, 1.0, 1.0],
                  children=[
                      PanelNode("output_event_burst_rates", inner_pad=(1.1, 0.2, 0.1, 0.1)),
                      PanelNode("output_burst_probabilities", inner_pad=(1.1, 0.2, 0.1, 0.1)),
                      PanelNode("spike_trains", inner_pad=(1.1, 0.2, 0.1, 0.1)),
                      PanelNode("input_currents", inner_pad=(1.1, 0.2, 0.1, 0.1)),
                      PanelNode("dendritic_potentials", inner_pad=(1.1, 0.2, 0.1, 0.1)),
                      PanelNode("input_weight", inner_pad=(1.1, 0.6, 0.1, 0.1)),
                  ])
])

fig_manager.resolve_layout(root)

fig_manager.insert_pdf("plasticity_rule_schematic", "spiking/plasticity_rule_low_high.pdf")
fig_manager.insert_pdf("spiking_schematic", "spiking/spiking_schematic.pdf")

ax_delta_W = fig_manager.create_axes("delta_W")
ax_burst_probability = fig_manager.create_axes("burst_probability", sharex=ax_delta_W)
ax_event_burst_rates = fig_manager.create_axes("event_burst_rates", sharex=ax_delta_W)

ax_output_event_burst_rates = fig_manager.create_axes("output_event_burst_rates")
ax_output_burst_probabilities = fig_manager.create_axes("output_burst_probabilities",
                                                        sharex=ax_output_event_burst_rates)
ax_spike_trains = fig_manager.create_axes("spike_trains", sharex=ax_output_event_burst_rates)
ax_input_currents = fig_manager.create_axes("input_currents", sharex=ax_output_event_burst_rates)
ax_dendritic_potentials = fig_manager.create_axes("dendritic_potentials", sharex=ax_output_event_burst_rates)
ax_input_weight = fig_manager.create_axes("input_weight", sharex=ax_output_event_burst_rates)

pr_results = PlasticityRuleResultsStore()
pr_plot_details = PlasticityRulePlotDetails()
pr_plotter = PlasticityRulePlotter(pr_results, pr_plot_details)

pr_plotter.plot_event_burst_rates(ax_event_burst_rates)
pr_plotter.plot_burst_probability(ax_burst_probability)
pr_plotter.plot_delta_W(ax_delta_W)

st_results = StationaryTargetSpikingResultsStore()
st_plot_details = StationaryTargetSpikingPlotDetails()
st_plotter = StationaryTargetSpikingPlotter(st_results, st_plot_details)

st_plotter.plot_event_burst_rates(ax_output_event_burst_rates)
st_plotter.plot_burst_probabilities(ax_output_burst_probabilities)
st_plotter.plot_spike_trains(ax_spike_trains)
st_plotter.plot_input_currents(ax_input_currents)
st_plotter.plot_dendritic_potentials(ax_dendritic_potentials)
st_plotter.plot_input_weight(ax_input_weight)

axes_to_strip = [
    ax_delta_W,
    ax_burst_probability,
    ax_output_event_burst_rates,
    ax_output_burst_probabilities,
    ax_spike_trains,
    ax_input_currents,
    ax_dendritic_potentials,
]

for ax in axes_to_strip:
    ax.tick_params(labelbottom=False)
    # ax.set_xlabel("")

st_plotter.draw_inset_connection(
    fig_manager.fig,
    ax_top=ax_output_burst_probabilities,
    ax_bottom=ax_spike_trains,
)

# # Callback utilities
# def make_box(x_center, ax_low, ax_high, colour, half_width=1.5):
#     return (draw_vertical_rect_across_axes, {
#         "x_low": x_center - half_width,
#         "x_high": x_center + half_width,
#         "ax_low": ax_low,
#         "ax_high": ax_high,
#         "colour": colour
#     })


# # Get references to axes for annotations
# left_axes = [fig_manager.axes["event_burst_rates"], fig_manager.axes["burst_probability"], fig_manager.axes["delta_W"]]
# right_axes = [fig_manager.axes["right_event_burst_rates"], fig_manager.axes["right_burst_probabilities"],
#               fig_manager.axes["spike_trains"], fig_manager.axes["input_currents"],
#               fig_manager.axes["dendritic_potentials"], fig_manager.axes["input_weight"]]
#
# fig_draw_callbacks = [
#     make_box(20, left_axes[0], left_axes[2], "#e5ffe5"),
#     make_box(60, left_axes[0], left_axes[2], "#dcd4ec"),
#     (st_plotter.draw_inset_connection, {"ax_top": right_axes[1], "ax_bottom": right_axes[2]}),
#     make_box(30000, right_axes[-1], right_axes[0], "#f0edea", half_width=10000),
#     make_box(70000, right_axes[-1], right_axes[0], "#f0edea", half_width=10000),
# ]

fig_manager.add_label("plasticity_rule_schematic", "a")
fig_manager.add_label("plasticity_rule_results", "b")
fig_manager.add_label("spiking_schematic", "c")
fig_manager.add_label("spiking_results", "d")

add_vertical_span_across_axes(fig_manager.fig, x_low=20 - 1.5, x_high=20 + 1.5,
                              ax_low=ax_event_burst_rates, ax_high=ax_delta_W, colour='#e5ffe5')

add_vertical_span_across_axes(fig_manager.fig, x_low=60 - 1.5, x_high=60 + 1.5,
                              ax_low=ax_event_burst_rates, ax_high=ax_delta_W, colour='#dcd4ec')

add_vertical_span_across_axes(fig_manager.fig, x_low=20000, x_high=40000,
                              ax_low=ax_input_weight, ax_high=ax_output_event_burst_rates, colour='#f0edea')

add_vertical_span_across_axes(fig_manager.fig, x_low=60000, x_high=80000,
                              ax_low=ax_input_weight, ax_high=ax_output_event_burst_rates, colour='#f0edea')

fig_manager.finalise_figure("spiking.pdf", draw_debug=False)
