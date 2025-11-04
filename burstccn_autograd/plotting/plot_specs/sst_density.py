from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class SSTDensityPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "sst_density_data": {
                "x_label": "Mean SST density (cells per $mm^3$)",
                "y_label": "Brain area"
            },
            "sst_network": {
                "x_label": "Percentage of SST population (%)",
                "y_label": "Layer",
                # "x_ticks": list(range(1, 5))
            },
            "sst_test_acc": {
                "x_label": "Density of SST cells across layers",
                "y_label": "Test error (%)",

            },
            "sst_align_bp": {
                "x_label": "Layer",
                "y_label": r"BP alignment ($\theta_{BP}$)",
                "x_ticks": list(range(1, 5))
            },
        }

        ax_overrides = {
        }

        line_metadata = {
            "increasing": {
                "display_name": "Increasing",
                "line_colour": "#346ABB",
                "marker_style": "o"
            },
            "decreasing": {
                "display_name": "Decreasing",
                "line_colour": "#B03FCC",
                "marker_style": "o"
            },
            "equal": {
                "display_name": "Equal",
                "line_colour": "#808080",
                "marker_style": "o"
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
