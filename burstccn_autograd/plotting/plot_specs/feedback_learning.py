from plotting.plot_specs.plot_specs_base import PlotDetails


class FeedbackLearningPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "QY_alignment": {
                "y_label": "$\mathbf{Q}\mathbf{Y}$ alignment ($\\theta_{\mathbf{QY}}$)",
                "x_lims": [-0.8, 16],
                "y_lims": [0, 100.0],
                "x_tick_frequency": 5,
                # "excluded_lines": ["random"]
            },
            "apical_magnitude": {
                "y_label": "Apical magnitude ($\\bar{\mathbf{u}})$",
                # "y_lims": [0, 0.6],
                "y_lims": [0, 0.2],
                # "excluded_lines": ["random"]
            },
            "backprop_alignment": {
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [0, 100.0],
                "excluded_lines": ["random"]
            },
            "FA_alignment": {
                "y_label": "FA alignment ($\\theta_{FA}$)",
                "y_lims": [0, 100.0],
                "excluded_lines": ["symmetric"]
            }
        }

        ax_overrides = {}

        line_metadata = {
            "random": {
                "display_name": "random",
                "line_colour": "#6881D8",
                "line_style": "solid"
            },
            "symmetric": {
                "display_name": "symmetric",
                "line_colour": "#6881D8",
                # "line_style": "solid",
                "line_style": "--"
            },
        }

        line_overrides = {}

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
