from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class StationaryTargetSpikingPlotDetails(PlotDetails):
    def __init__(self):
        base_ax_metadata = {
            "event_burst_rates": {
                "y_label": "Rate [Hz]",
                "y_lims": [0.0, 12.0],
                "y_ticks": [0.0, 4.0, 8.0, 12.0],
            },
            "output_burst_probability": {
                "y_label": "Burst\nprobability [%]",
                "y_lims": [0.0, 80.0],
                "y_ticks": [0.0, 25.0, 50.0, 75.0],
            },
            "output_spike_trains": {
                "remove_spines": True
            },
            "input_currents": {
                "y_label": "Input\ncurrent [nA]",
                "y_lims": [-0.85, 0.85],
                "y_ticks": [-0.75, 0.0, 0.75],
            },
            "dendritic_potentials": {
                "y_label": "Dendritic\npotential [mV]",
                "y_lims": [-85.0, -35.0],
                "y_ticks": [-80.0, -60.0, -40.0],
            },
            "input_weight": {
                "x_label": "Time (s)",
                "y_label": "Input weight",
                "y_lims": [0.0, 1.5],
                "x_lims": [10000, 90002],
                # "x_lims": [0, 80.02],
                # "x_tick_frequency": 10,
                "x_tick_frequency": 10000,
            }
        }

        ax_overrides = {
        }

        line_metadata = {
            "output_event_rates": {
                "display_name": "event",
                "line_colour": PlotColours.EVENT,
            },
            "output_burst_rates": {
                "display_name": "burst",
                "line_colour": PlotColours.BURST,
            },
            "target_rates": {
                "display_name": "target",
                "line_colour": "black",
                "line_style": "--",
            },
            "output_burst_prob": {
                "display_name": r"$\mathbf{p}$",
                "line_colour": PlotColours.BURST_PROB,
            },
            "output_burst_prob_baseline": {
                "display_name": r"$\mathbf{p}_b$",
                "line_colour": PlotColours.BURST_PROB,
                "line_style": "--",
            },
            "input_events": {
                "display_name": "events",
                "line_colour": PlotColours.EVENT,
            },
            "input_bursts": {
                "display_name": "bursts",
                "line_colour": PlotColours.BURST,
            },
            "Y_input_current": {
                "display_name": "Y input",
                "line_colour": PlotColours.BURST,
            },
            "Q_input_current": {
                "display_name": "Q input",
                "line_colour": PlotColours.EVENT,
            },
            "zero_input_current_line": {
                "display_name": None,
                "line_colour": "black",
                "line_style": "--",
            },
            "dendritic_potentials": {
                "display_name": None,
                "line_colour": "black",
            },
            "dendritic_reversal_potential": {
                "display_name": "reversal potential",
                "line_colour": "gray",
                "line_style": "--",
            },
            "input_weight": {
                "display_name": "input weight",
                "line_colour": "black",
            }
        }

        line_overrides = {
        }

        super().__init__(base_ax_metadata, ax_overrides, line_metadata, line_overrides)
