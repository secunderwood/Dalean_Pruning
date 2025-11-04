from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class ContinuousBurstCCNPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "loss": {
                "x_label": "Time [s]",
                "y_label": "Loss (MSE)",
                "y_lims": [1e-4, 1e-1]
            },
            "outputs_targets": {
                "x_label": "Time [s]",
                "y_label": "Event Rate [Hz]",
            },
            "burst_probability": {
                "x_label": "Time [s]",
                "y_label": "Burst\nProbability [%]",
            }
        }

        ax_overrides = {
            "sin_wave": {
                "outputs_targets": {
                    "x_ticks": [5, 10],
                    "y_lims": [0.0, 1.0]
                },
                "burst_probability": {
                    "x_ticks": [5, 10],
                    "y_lims": [0.4, 0.65]
                }
            },
            "catcam": {
                "outputs_targets": {
                    "x_ticks": [10, 20, 30],
                    "legend_location": "lower right"
                },
                "burst_probability": {
                    "x_ticks": [10, 20, 30],
                    "y_lims": [0.4, 0.9],
                    "legend_location": "center right"
                }
            },
        }

        line_metadata = {
            "loss": {
                "display_name": "Loss",
                "line_colour": "black",
                # "sigma": 1.0
            },
            "before_event_rate": {
                "display_name": "before",
                "line_colour": PlotColours.EVENT,
                "line_style": "dashed",
            },
            "after_event_rate": {
                "display_name": "after",
                "line_colour": PlotColours.EVENT,
            },
            "target_event_rate": {
                "display_name": "target",
                "line_colour": "black",
            },
            "before_burst_prob": {
                "display_name": "before",
                "line_colour": PlotColours.BURST_PROB,
                "line_style": "dashed",
            },
            "after_burst_prob": {
                "display_name": "after",
                "line_colour": PlotColours.BURST_PROB,
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
