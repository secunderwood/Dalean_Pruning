from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class CIFARPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "test_errors": {
                "x_label": "Epoch",
                "y_label": "Top-1 test error (%)",
                "x_lims": [-10, 410],
                "y_lims": [0, 100.0]
            },
            "backprop_angles": {
                "x_label": "Epoch",
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [-5, 100.0],
                "excluded_lines": ["ann_sym"]
            },
        }

        ax_overrides = {
            # "default": {
                # "backprop_angles": {"y_lims": [-5, 100.0]},
            # },
        }

        line_metadata = {
            "ann_fa": {
                "display_name": "ann",
                "line_colour": PlotColours.ANN,
                "line_style": "--"
            },
            "ann_sym": {
                "display_name": "ann",
                "line_colour": PlotColours.ANN,
                # "line_style": "--"
            },
            "burstccn_fa": {
                "display_name": "burstccn",
                "line_colour": PlotColours.BURSTCCN,
                "line_style": "--"
            },
            # "burstccn_sym": {
            #     "display_name": "burstccn",
            #     "line_colour": PlotColours.BURSTCCN,
            #     "line_style": "--"
            # },
            "burstccn_0q_fa": {
                "display_name": r"burstccn ($\mathbf{Q}$$\mathbf{Y}$-sym)",
                "line_colour": PlotColours.BURSTCCN_0Q,
                "line_style": "--"
            },
            "burstccn_0q_sym": {
                "display_name": r"burstccn ($\mathbf{Q}$$\mathbf{Y}$-sym)",
                "line_colour": PlotColours.BURSTCCN_0Q,
                # "line_style": "--"
            },
            "burstprop_fa": {
                "display_name": "burstprop",
                "line_colour": PlotColours.BURSTPROP,
                "line_style": "--"
            },
            "burstprop_sym": {
                "display_name": "burstprop",
                "line_colour": PlotColours.BURSTPROP,
                # "line_style": "--"
            }
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
