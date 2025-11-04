from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class ImageNetPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "test_errors": {
                "x_label": "Epoch",
                "y_label": "Top-5 test error (%)",
                "x_lims": [-1, 41],
                "y_lims": [0, 100.0],
                "excluded_lines": ["ann"]
            },
            "backprop_angles": {
                "x_label": "Epoch",
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [-5, 100.0],
                "excluded_lines": ["ann"]
            },
        }

        ax_overrides = {
            # "default": {
                # "backprop_angles": {"y_lims": [-5, 100.0]},
            # },
        }

        line_metadata = {
            "ann": {
                "display_name": "ann",
                "line_colour": PlotColours.ANN,
                # "line_style": "--"
            },
            "burstccn": {
                "display_name": r"burstccn ($\mathbf{Q}$$\mathbf{Y}$-sym)",
                "line_colour": PlotColours.BURSTCCN_0Q,
                # "line_style": "--"
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
