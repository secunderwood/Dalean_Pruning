from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class DaleanPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "test_errors": {
                "x_label": "Epoch",
                "y_label": "Test error (%)",
                "y_lims": [0, 100.0],
                "legend_location": "center right"
            },
            "backprop_angles": {
                "x_label": "Epoch",
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [-5, 100.0],
                "excluded_lines": ["ann_sym"]
            },
            "test_accuracy_bars": {
                "y_label": "Test error (%)",
                "y_lims": [80.0, 100.0],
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
                "bar_colour": 'gray',
            },
            "dalean_burstccn": {
                "display_name": "burstccn (Dalean)",
                "line_colour": PlotColours.BURSTCCN,
                "bar_colour": PlotColours.BURSTCCN,
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
