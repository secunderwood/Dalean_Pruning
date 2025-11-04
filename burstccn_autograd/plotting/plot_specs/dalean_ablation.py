from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class DaleanAblationPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "ablation_data": {
                "y_label": r"pairwise $\dfrac{RPS_{post} - RPS_{pre}}{RPS_{pre}}$",
                "y_lim": (-1.5, 1.5),
            },
            "ablation_model": {
                "y_label": r"Weight change ($\Delta \mathbf{W}$)",
                "y_lim": (-1.5, 1.5),
            },
        }

        ax_overrides = {
        }

        line_metadata = {
            "none": {
                "display_name": "control",
                "bar_color": "#999999",  # neutral gray
            },
            "PV": {
                "display_name": "PV",
                "bar_color": "#85caa0",  # updated mint green
            },
            "VIP": {
                "display_name": "VIP",
                "bar_color": "#f58d73",  # updated coral/salmon
            },
            "SST": {
                "display_name": "SST",
                "bar_color": "#7d9ed2",  # updated periwinkle blue
            },
            "NDNF": {
                "display_name": "NDNF",
                "bar_color": "#d6a8cd"
            },
            # Model ablations (reusing same colors)
            "W via PV": {
                "display_name": "W via PV",
                "bar_color": "#85caa0",  # same as PV
            },
            "Y via VIP-SST": {
                "display_name": "Y via VIP-SST",
                "bar_color": "#f58d73",  # same as VIP
            },
            "Y via SST": {
                "display_name": "Y via SST",
                "bar_color": "#7d9ed2",  # same as SST
            },
            "Q via NDNF": {
                "display_name": "Q via NDNF",
                "bar_color": "#d6a8cd",  # updated lavender pink
            },
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
