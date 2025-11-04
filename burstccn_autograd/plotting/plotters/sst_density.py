import numpy as np

import matplotlib.patches as mpatches

from plotting.utils import setup_axis, plot_line, add_random_update_line


class SSTDensityPlotter:
    def __init__(self, data_results, network_results, plot_details):
        self.data_results = data_results
        self.network_results = network_results
        self.plot_details = plot_details

    def plot_brain_area_density(self, ax, ax_name='sst_density_data'):
        labels, means, errors = self.data_results.get_sst_density_data()
        sorted_indices = np.argsort(means)
        sorted_means = np.array(means)[sorted_indices]
        sorted_errors = np.array(errors)[sorted_indices]
        sorted_labels = np.array(labels)[sorted_indices]

        line_metadata = self.plot_details.get_line_metadata("increasing")
        ax.errorbar(
            sorted_means,
            range(len(sorted_means)),
            xerr=sorted_errors,
            marker='o',
            linestyle='-',
            color=line_metadata["line_colour"],
            ecolor=line_metadata["line_colour"],
            lw=2.0
        )

        ax.set_yticks(ticks=range(len(sorted_labels)))
        ax.set_yticklabels(sorted_labels)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)

        # Color-code y-axis tick labels
        color_map = {
            'medial_lateral': ['AIp', 'TEa', 'ECT', 'PERI', 'AIv', 'GU', 'VISC', 'AId', 'ILA', 'PL', 'ORBm'],
            'association': ['RSPagl', 'AUDv', 'VISpm', 'VISam', 'ORBvl', 'RSPv', 'ACAv', 'PTLp', 'VISpl',
                            'ACAd', 'VISl', 'VISp', 'AUDp', 'AUDd', 'RSPd', 'VISal', 'ORBl'],
        }
        tick_labels = ax.get_yticklabels()
        for label in tick_labels:
            name = label.get_text()
            if name in color_map['medial_lateral']:
                label.set_color('#ff1e4f')
            elif name in color_map['association']:
                label.set_color('#ff8742')
            else:
                label.set_color('#159c76')
            label.set_size(8)

        # Add legend
        patches = [
            mpatches.Patch(color='#ff1e4f', label='Medial prefrontal\nand lateral areas'),
            mpatches.Patch(color='#ff8742', label='Medial associations\nand audio/visual areas'),
            mpatches.Patch(color='#159c76', label='Motor and somato-\nsensory areas')
        ]
        ax.legend(handles=patches, loc='lower right', bbox_to_anchor=(1.15, 0.0))

    def plot_layerwise_sst_distribution(self, ax, ax_name='sst_network'):
        configs = ['equal', 'increasing', 'decreasing']
        layer_indices = [1, 2, 3, 4]

        for config in configs:
            if config == 'equal':
                config_key = 'full'
            else:
                config_key = config
            values = self.network_results.get_sst_density_across_layers(config_key)
            line_meta = self.plot_details.get_line_metadata(config)
            plot_line(ax, values, layer_indices, **line_meta)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)
        ax.set_yticks(ticks=layer_indices)
        ax.legend(loc='lower center')

    def plot_final_test_error(self, ax, ax_name='sst_test_acc'):
        configs = ['equal', 'increasing', 'decreasing']
        labels = {'equal': 'Equal', 'increasing': 'Increasing', 'decreasing': 'Decreasing'}

        means = []
        errors = []
        colors = []

        for config in configs:
            final_error = self.network_results.get_final_test_acc(config)  # Single float
            means.append(final_error)
            errors.append(0.0)  # No variability if you're only using one run

            bar_metadata = self.plot_details.get_line_metadata(config)
            colors.append(bar_metadata['line_colour'])

        ax.bar(
            [labels[cfg] for cfg in configs],
            means,
            # yerr=errors,
            capsize=5,
            color=colors
        )

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)

    def plot_bp_alignment_across_layers(self, ax, ax_name='sst_align_bp'):
        configs = ['increasing', 'decreasing', 'equal']
        layer_indices = np.array([1, 2, 3, 4])  # x-axis positions (1-indexed)

        for config in configs:
            values = np.array([
                self.network_results.get_final_bp_alignment(config, layer)
                for layer in range(4)
            ])

            # Replace this with real variability if you have it
            yerr = np.zeros_like(values)

            line_metadata = self.plot_details.get_line_metadata(config)
            plot_line(ax, layer_indices, values, yerr=yerr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)
        add_random_update_line(ax)
        # ax.legend()

