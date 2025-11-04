from plotting.plot_specs.plot_specs_base import PlotDetails


class PlasticityRulePlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "delta_W": {
                "y_label": "$\Delta \mathbf{W}$",
                "y_lims": [-0.15, 0.65],
                "included_lines": ["delta_W"]
            },
            "burst_probability": {
                "y_label": "Burst\nProbability [%]",
                "y_lims": [0, 100.0],
                "included_lines": ["burst_probability"]
            },
            "event_burst_rates": {
                "x_label": "Pre/post firing rate [Hz]",
                "y_label": "Rate [Hz]",
                # "y_lims": [0, 100.0],
                "included_lines": ["event_rate", "burst_rate"],
                "x_ticks": [0, 20, 40, 60, 80]
            },
        }

        ax_overrides = {
        }

        line_metadata = {
            "event_rate": {
                "display_name": "$\mathbf{e}$",
                "line_colour": "#0975b3",
            },
            "burst_rate": {
                "display_name": "$\mathbf{b}$",
                "line_colour": "#e39700",
            },
            "burst_probability": {
                "display_name": "$\mathbf{p}$",
                "line_colour": "#9c2321",
            },
            "baseline_burst_probability": {
                "display_name": "$\mathbf{p}_b$",
                "line_colour": "#9c2321",
                "line_style": "--"
            },
            "delta_W": {
                "display_name": "$\Delta \mathbf{W}$",
                "line_colour": "gray",
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
