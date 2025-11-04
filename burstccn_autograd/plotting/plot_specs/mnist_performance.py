from plotting.plot_specs.plot_specs_base import PlotDetails, PlotColours


class MNISTPlotDetails(PlotDetails):
    def __init__(self):
        base_model_lines = ["ann", "burstccn", "burstccn_0q", "burstprop", "new_edn", "new_edn_full_sym"]
        base_ax_metadata = {
            "test_errors": {
                "x_label": "Epoch",
                "y_label": "Test error (%)",
                "y_lims": [0, 100.0],
                "included_lines": base_model_lines
            },
            "best_test_errors": {
                "x_label": "Number of layers",
                "y_label": "Test error (%)",
                "y_lims": [0, 60.0],
                "included_lines": base_model_lines
            },
            "backprop_angles": {
                "x_label": "Epoch",
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [0, 100.0],
                "included_lines": base_model_lines,
                "excluded_lines": ["ann"],
            },
            "backprop_angles_best_epoch": {
                "x_label": "Number of layers",
                "y_label": "BP alignment ($\\theta_{BP}$)",
                "y_lims": [15.0, 100.0],
                "included_lines": base_model_lines,
                "excluded_lines": ["ann"],
            },
            "burst_prob_variance": {
                "x_label": "Epoch",
                "y_label": "Burst prob variance",
                "included_lines": ['hidden1', 'hidden2', 'hidden3', 'hidden4', 'output'],
            }
        }

        ax_overrides = {
            "fa": {
            },
            "sym": {
                "backprop_angles": {"y_lims": [-5, 100.0]},
                "backprop_angles_best_epoch": {"y_lims": [-5, 100.0]}
            },
            "Y_learning": {
                "test_errors": {"excluded_lines": ["new_edn_full_sym"]},
                "best_test_errors": {"excluded_lines": ["new_edn_full_sym"]},
                "backprop_angles": {
                    "y_lims": [0, 100.0],
                    "excluded_lines": ["new_edn_full_sym"]
                },
                "backprop_angles_best_epoch": {
                    "y_lims": [15.0, 100.0],
                    "excluded_lines": ["new_edn_full_sym"]
                },
            },
            "Y_learning_sym": {
                "test_errors": {"excluded_lines": ["burstccn"]},
                "best_test_errors": {"excluded_lines": ["burstccn"]},
                "backprop_angles": {"excluded_lines": ["ann", "burstccn"]},
                "backprop_angles_best_epoch": {"excluded_lines": ["ann", "burstccn"]},
            },
            "rui_tmp": {
                "test_errors": {"excluded_lines": ["new_edn"]},
                "best_test_errors": {"excluded_lines": ["new_edn"], "y_lims": [0, 10.0]},
                "backprop_angles": {"excluded_lines": ["ann", "new_edn"]},
                "backprop_angles_best_epoch": {"excluded_lines": ["ann", "new_edn"], "y_lims": [0, 100.0]},
            }
        }

        base_line_metadata = {
            "ann": {
                "display_name": "ann",
                "line_colour": PlotColours.ANN,
            },
            "burstccn": {
                "display_name": "burstccn",
                "line_colour": PlotColours.BURSTCCN,
            },
            "burstccn_0q": {
                "display_name": r"burstccn ($\mathbf{Q}$$\mathbf{Y}$-sym)",
                "line_colour": PlotColours.BURSTCCN_0Q,
            },
            "burstprop": {
                "display_name": "burstprop",
                "line_colour": PlotColours.BURSTPROP,
            },
            # "edn": {
            #     "display_name": "edn",
            #     "line_colour": "#50B47B",
            # },
            "new_edn": {
                "display_name": "edn",
                "line_colour": PlotColours.EDN,
            },
            # "new_edn_fb_sym": {
            #     "display_name": "edn (fb-sym)",
            #     "line_colour": "#50B46E",
            # },
            "new_edn_full_sym": {
                "display_name": "edn (full sym)",
                "line_colour": PlotColours.EDN, #"tomato",
            },

            #LAYERS
            "hidden1": {
                "display_name": "fc1",
            },
            "hidden2": {
                "display_name": "fc2",
            },
            "hidden3": {
                "display_name": "fc3",
            },
            "hidden4": {
                "display_name": "fc4",
            },
            "output": {
                "display_name": "fc5",
            },
        }

        line_overrides = {}

        super().__init__(base_ax_metadata, ax_overrides, base_line_metadata, line_overrides)
