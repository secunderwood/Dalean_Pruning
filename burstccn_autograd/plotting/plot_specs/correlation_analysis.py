from plotting.plot_specs.plot_specs_base import PlotDetails


class CorrelationAnalysisPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "event_burst_corr": {
                "x_label": "Correlation of event and burst rates",
                "y_label": r"Total $\Delta \mathbf{W}$",
            },
            "Q_Y_inputs_corr": {
                "x_label": "Correlation of Q and Y inputs",
                "y_label": r"Total $\Delta \mathbf{W}$",
            },
            "event_mean_events_corr": {
                "x_label": "Correlation of event and mean layer event rate",
                "y_label": r"Total $\Delta \mathbf{W}$",
            },
            "event_mean_bursts_corr": {
                "x_label": "Correlation of event and mean layer burst rate",
                "y_label": r"Total $\Delta \mathbf{W}$",
            },
        }

        ax_overrides = {}

        line_metadata = {
            "fc1": {
                "display_name": "Layer 1",
                "line_colour": "#ef767a",  # pink-red
            },
            "fc2": {
                "display_name": "Layer 2",
                "line_colour": "#456990",  # blue
            },
            "fc3": {
                "display_name": "Layer 3",
                "line_colour": "#49beaa",  # teal
            },
            "fc4": {
                "display_name": "Layer 4",
                "line_colour": "#00FF00",  # green
            },
        }

        line_overrides = {}

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)