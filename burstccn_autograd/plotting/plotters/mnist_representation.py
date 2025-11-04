import numpy as np
from matplotlib import pyplot as plt, cm
import matplotlib.colors as mcolors

import matplotlib.patheffects as path_effects

from plotting.analysis.mnist_representation import MNISTRepresentationResultsStore
from plotting.plot_specs.mnist_representation import MNISTRepresentationPlotDetails
from plotting.utils import setup_axis, plot_line, plot_fill_between


class MNISTRepresentationPlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_TSNE_with_burst_coloring(self, ax, model_name, ax_name='tsne'):
        ref_model_name = 'fa'
        layer_name = 'fc2'
        epoch = 30
        max_per_class = 200

        tsne_coords = self.results.get_tsne_coords(model_name, ref_model_name, max_per_class=max_per_class)
        target_labels = self.results.get_data(ref_model_name, 1, 'target_labels', max_per_class=max_per_class)
        burst_prob = self.results.get_data(model_name, 1, 'burst_prob', layer_name=layer_name, epoch=epoch,
                                           max_per_class=max_per_class)
        # burst_prob_mag = np.abs(burst_prob - 0.5).sum(axis=1)
        # delta_burst_prob_var = np.var(burst_prob - 0.5, axis=1)
        # delta_burst_prob_std = np.std(burst_prob - 0.5, axis=1)
        delta_burst_prob_mag = np.abs(burst_prob - 0.5).mean(axis=1)


        norm = mcolors.Normalize(vmin=np.min(delta_burst_prob_mag), vmax=np.max(delta_burst_prob_mag))
        cmap = cm.get_cmap('viridis')
        point_size = 4

        for digit in range(10):
            indices = np.where(target_labels == digit)
            x, y = tsne_coords[indices, 0], tsne_coords[indices, 1]
            ax.scatter(x, y, c=delta_burst_prob_mag[indices], cmap=cmap, norm=norm, s=point_size)

        fig = ax.figure
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r'Mean $|\Delta \mathbf{p}|$')

        ax_meta = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_meta)

    def plot_TSNE_with_labels(self, ax, model_name, show_legend=False, ax_name='tsne'):
        ref_model_name = 'fa'
        max_per_class = 200

        tsne_coords = self.results.get_tsne_coords(model_name, ref_model_name, max_per_class=max_per_class)
        target_labels = self.results.get_data(ref_model_name, 1, 'target_labels', max_per_class=max_per_class)
        point_size = 4

        for digit in range(10):
            indices = np.where(target_labels == digit)
            x, y = tsne_coords[indices, 0], tsne_coords[indices, 1]
            ax.scatter(x, y, s=point_size, label=str(digit))

        if show_legend:
            ax.legend(
                title='Digit',
                bbox_to_anchor=(1.02, 0.5),
                loc='center left',
                borderaxespad=0.0
            )

        ax_meta = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_meta)

    def plot_MDS(self, ax, ax_name='mds'):
        models = [
            ('fa', [1, 2, 3], 'event_rate'),
            ('fa_burstccn', [1, 2, 3], 'event_rate'),
            ('fa_burstprop', [1, 2, 3], 'event_rate'),
            ('fa_edn', [1, 2, 3], 'event_rate'),
            ('node_perturb', [1, 2, 3], 'event_rate'),
        ]

        layer_names = ['inputs', 'fc1', 'fc2', 'fc3', 'fc4']
        epoch = 30
        # rdm = self.results.get_combined_rdvs(models, layer_names, epoch)

        coords = self.results.get_MDS_coords(models, layer_names, epoch)

        n_layers = len(layer_names)
        x_range = np.max(coords[:, 0]) - np.min(coords[:, 0])

        for i, (model_type, _, data_type) in enumerate(models):
            segment = coords[i * n_layers:(i + 1) * n_layers]
            line_meta = self.plot_details.get_line_metadata(model_type)
            line = plot_line(ax, segment[:, 0], segment[:, 1], **line_meta)

            if i == 0:
                ax.plot(
                    segment[0, 0], segment[0, 1],
                    marker=line_meta['marker_style'],
                    color=line_meta['line_colour'],
                    zorder=100
                )

            # line = ax.plot(segment[:, 0], segment[:, 1], 'o-', label=line_meta['display_name'], color=color, linewidth=2)
            for j, (x, y, label) in enumerate(zip(segment[:, 0], segment[:, 1], layer_names)):
                if i != 0 and j == 0:
                    continue  # Skip annotating the first layer for non-first models

                ax.annotate(label, (x + 0.02 * x_range, y), color=line_meta['line_colour'],
                            path_effects=[path_effects.Stroke(linewidth=0.35, foreground='black'),
                                          path_effects.Normal()])

        # ax.set_xticks([])
        # ax.set_yticks([])
        # ax.set_xlabel('MDS Dimension 1')
        # ax.set_ylabel('MDS Dimension 2')
        # ax.legend()
        ax_meta = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_meta)
        ax.legend()


if __name__ == '__main__':
    results = MNISTRepresentationResultsStore()
    plot_details = MNISTRepresentationPlotDetails()
    plotter = MNISTRepresentationPlotter(results, plot_details)

    fig, ax = plt.subplots(figsize=(6, 6))

    plotter.plot_MDS(ax)
    plt.savefig("tmp_test.pdf")
    plt.show()