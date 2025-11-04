from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class XORPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "event_rate": {
                # "x_label": "Time [s]",
                "y_label": "Event\nRate [Hz]",
                # "y_lims": [0, 100.0],
                "x_ticks": [i * 8 for i in range(5)],
                "x_tick_labels": [],
                "included_lines": ["output_event_rate"],
            },
            "burst_probability": {
                # "x_label": "Time [s]",
                "y_label": "Burst\nProbability [%]",
                "x_ticks": [i * 8 for i in range(5)],
                "x_tick_labels": [],
                "x_tick_between_labels": [(0, 0), (0, 1), (1, 0), (1, 1)],
                "x_tick_between_labels_fontweight": "bold",
                # "y_lims": [0, 100.0],
                "included_lines": ["output_burst_probability", "baseline_burst_probability"]
            },
            "weight_changes": {
                # "x_label": "Time [s]",
                "y_label": r"$\Delta \mathbf{W}$ [$\times10^{3}$]",
                "x_ticks": [i * 8 for i in range(5)],
                "x_tick_labels": [],
                "x_tick_between_labels": [(0, 0), (0, 1), (1, 0), (1, 1)],
                "x_tick_between_labels_fontweight": "bold",
                "included_lines": ["hidden1_delta_W", "hidden2_delta_W"],
                "y_lims": [-5.5, 5.5]
            }
        }

        ax_overrides = {
        }

        line_metadata = {
            "event_rate": {
                "display_name": "$\mathbf{e}$",
                "line_colour": PlotColours.EVENT,
            },
            "burst_probability": {
                "display_name": "$\mathbf{p}$",
                "line_colour": PlotColours.BURST_PROB,
            },
            "ma_burst_probability": {
                "display_name": "$\overline{\mathbf{p}}$",
                "line_colour": "#f76825",
                "line_style": "--"
            },
            "baseline_burst_probability": {
                "display_name": "$\mathbf{p}_b$",
                "line_colour": "#f76825",
                "line_style": "--"
            },
            "hidden1_delta_W": {
                "display_name": "$\mathbf{W}_{hid1}$",
                "line_colour": "purple",
            },
            "hidden2_delta_W": {
                "display_name": "$\mathbf{W}_{hid2}$",
                "line_colour": "darkgreen",
            }
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
