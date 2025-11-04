from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class MNISTRepresentationPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "tsne": {
                "x_label": "TSNE Dimension 1",
                "y_label": "TSNE Dimension 2",
                "x_ticks": [],
                "y_ticks": [],
            },
            "mds": {
                "x_label": "MDS Dimension 1",
                "y_label": "MDS Dimension 2",
                "x_ticks": [],
                "y_ticks": [],
            }
        }

        ax_overrides = {
        }

        line_metadata = {
            "fa": {
                "display_name": "ann",
                "line_colour": PlotColours.ANN,
                "marker_style": 'o'
            },
            "fa_burstccn": {
                "display_name": "burstccn",
                "line_colour": PlotColours.BURSTCCN,
                "marker_style": 'o'
            },
            "fa_burstprop": {
                "display_name": "burstprop",
                "line_colour": PlotColours.BURSTPROP,
                "marker_style": 'o'
            },
            "fa_edn": {
                "display_name": "edn",
                "line_colour": PlotColours.EDN,
                "marker_style": 'o'
            },
            "node_perturb": {
                "display_name": "np",
                "line_colour": PlotColours.NODE_PERTURBATION,
                "marker_style": 'o'
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
