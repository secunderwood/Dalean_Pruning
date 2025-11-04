from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class RLPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "avg_test_score": {
                "x_label": "Episode ($\\times 10^3$)",
                "y_label": "Test score",
            },
            "Q_Y_input_angle": {
                "x_label": "Episode ($\\times 10^3$)",
                "y_label": r"$\mathbf{QY}$ input alignment",
            },
            "apical_variance": {
                "x_label": "Episode ($\\times 10^3$)",
                "y_label": "Apical potential variance",
            },
            "burst_probability_variance": {
                "x_label": "Episode ($\\times 10^3$)",
                "y_label": "Burst probability variance",
            },
            "delta_burst_variance": {
                "x_label": "Episode ($\\times 10^3$)",
                "y_label": r"$\Delta\mathbf{b}$ variance",
            },
            "decoding_before_after_somatic_potentials_untrained_Q_values": {
                "y_label": r"$R^2$ score (untrained Q)",
                "legend_location": "lower left"
            },
            "decoding_before_after_somatic_potentials_trained_Q_values": {
                "y_label": r"$R^2$ score (trained Q)",
                "legend_location": "upper left"
            },
            "decoding_before_after_somatic_potentials_optimal_Q_values": {
                "y_label": r"$R^2$ score (optimal Q)",
            },
            "decoding_before_after_relative_hole_locations": {
                "y_label": r"Decoding accuracy (hole location)",
            },
            "decoding_states": {
                "y_label": "Decoding accuracy"
            },

            "tsne_agent_location": {
                "x_label": "TSNE Dimension 1",
                "y_label": "TSNE Dimension 2",
                "x_ticks": [],
                "y_ticks": [],
            },
            "tsne_relative_hole_locations": {
                "x_label": "TSNE Dimension 1",
                "y_label": "TSNE Dimension 2",
                "x_ticks": [],
                "y_ticks": [],
            },
            "decoding_rl_variables": {
                "y_label": r"$R^2$ score",
                "legend_location": "upper right"
            },
            "decoding_task_variables": {
                "y_label": r"Decoding accuracy"
            },
        }

        ax_overrides = {
        }

        line_metadata = {
            "burstccn": {
                "display_name": "burstccn",
                "line_colour": PlotColours.ANN,
            },
            "burstccn_fa": {
                "display_name": "burstccn (FA)",
                "line_colour": PlotColours.BURSTCCN,
                # "line_style": '--'
            },
            "layer 1": {
                "display_name": "layer 1",
                "line_colour": PlotColours.LAYER1
            },
            "layer 2": {
                "display_name": "layer 2",
                "line_colour": PlotColours.LAYER2
            },
            "layer 3": {
                "display_name": "layer 3",
                "line_colour": PlotColours.LAYER3
            },
            "layer 4": {
                "display_name": "layer 4",
                "line_colour": PlotColours.LAYER4
            },

            "somatic_potentials" : {
                "display_name": "Somatic potentials",
                "line_colour": "#009e9d"
            },
            "event_rates": {
                "display_name": "Event rates",
                "line_colour": PlotColours.EVENT
            },
            "burst_rates": {
                "display_name": "Burst rates",
                "line_colour": PlotColours.BURST
            },
            "apical_potentials": {
                "display_name": "Apical potentials",
                "line_colour": "#7b3f99"
            },
            "burst_probabilities": {
                "display_name": "Burst probabilities",
                "line_colour": PlotColours.BURST_PROB
            },
            "delta_b": {
                # "display_name": r"$\Delta\mathbf{b}$",
                "display_name": r"Burst rate change",
                "line_colour": "#DE85B0"
            },

            "Q_value_prediction_errors": {
                "display_name": "Q-value\nprediction errors"
            },
            "state_value": {
                "display_name": "state\nvalue"
            },
            "action": {
                "display_name": "action"
            },
            "agent_location": {
                "display_name": "agent\nlocation"
            },
            "relative_hole_locations": {
                "display_name": "ice hole\nlocations"
            },
            "distance_to_goal": {
                "display_name": "goal\ndistance"
            },
            "action_Q_value": {
                "display_name": "action\nQ-value"
            }
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
