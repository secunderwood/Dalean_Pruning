from enum import Enum


class PlotColours(str, Enum):
    EVENT = '#0975b3'
    BURST = '#e39700'
    BURST_PROB = '#9e2423'

    ANN = '#000000'
    BURSTCCN = '#6881D8'
    BURSTCCN_0Q = '#2ec4ff'
    BURSTPROP = '#B84C3E'
    EDN = '#50B47B'
    NODE_PERTURBATION = '#A684C7'

    LAYER1 = '#7b9fe0'
    LAYER2 = '#f2a541'
    LAYER3 = '#c95f5f'
    LAYER4 = '#6bcf8e'

    @staticmethod
    def from_layer_index(index):
        return getattr(PlotColours, f"LAYER{index+1}")


class PlotDetails:
    def __init__(self, base_ax_metadata, ax_overrides, base_line_metadata, line_overrides):
        # self.ax_metadata = ax_metadata
        self.base_ax_metadata = base_ax_metadata
        self.ax_overrides = ax_overrides
        self.base_line_metadata = base_line_metadata
        self.line_overrides = line_overrides

    # def get_ax_metadata(self, plot_name):
    #     return self.ax_metadata.get(plot_name, {})

    def get_ax_metadata(self, plot_name, results_identifier=None, extra_overrides=None):
        base = self.base_ax_metadata.get(plot_name, {})
        override = self.ax_overrides.get(results_identifier, {}).get(plot_name, {}) if results_identifier else {}
        return {**base, **override, **(extra_overrides or {})}

    # def get_line_names(self, ax_name, results_identifier):
    #     excluded = self.get_ax_metadata(ax_name, results_identifier).get("excluded_lines", [])
    #     return [k for k in self.base_line_metadata if k not in excluded]

    def get_line_names(self, plot_name, results_identifier=None):
        ax_metadata = self.get_ax_metadata(plot_name, results_identifier=results_identifier)
        included = ax_metadata.get("included_lines") or list(self.base_line_metadata.keys())
        excluded = ax_metadata.get("excluded_lines", [])

        return [k for k in included if k not in excluded]

    # def get_line_metadata(self, line_name):
    #     base = self.base_line_metadata.get(line_name, {})
    #     override = self.line_overrides.get(plot_type, {}).get(line_name, {}) if plot_type else {}
    #     return {**base, **override}

    def get_line_metadata(self, line_name, results_identifier=None):
        return self.base_line_metadata.get(line_name, {})