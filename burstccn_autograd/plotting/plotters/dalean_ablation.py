import numpy as np

from plotting.utils import setup_axis  # Assuming you have this available


class DaleanAblationPlotter:
    def __init__(self, plot_details):
        self.ablation_data = {
            "none": [[0.69, 0.80, 1.13, 1.13, 1.45, 1.67, 1.73, 2.76],
                     [1.59, 1.88, 1.30, 4.66, 0.90, 2.63, 2.88, 7.06]],
            "PV": [[1.82, 2.73, 2.99, 3.36, 3.59, 4.15, 4.32],
                   [1.54, 5.04, 2.97, 2.70, 4.62, 3.87, 8.34]],
            "VIP": [[0.49, 0.72, 0.91, 0.99, 0.99, 1.47, 2.35],
                    [0.49, 0.91, 0.81, 0.63, 0.81, 1.05, 1.74]],
            "SST": [[0.72, 0.78, 1.1, 1.39, 1.7, 1.7, 2.82],
                    [1.6, 1.78, 4.64, 0.93, 2.63, 2.76, 7.03]],
        }

        # Patrick's
        # self.ablation_model = {
        #     'none': -0.015285969,
        #     'W via PV': 0.0038146973,
        #     'Y via VIP-SST': -1.573668,
        #     'Y via SST': 1.8093386,
        #     # 'Q direct': -2.466134,
        #     'Q via NDNF': 2.1781893,
        # }

        # Re-run
        self.ablation_model = {
            'none': 0.04107344,
            'PV': -0.00083016,
            'VIP': -0.23379812,
            'SST': 0.36998379,
            'NDNF': 0.32924903,
        }


        self.plot_details = plot_details
        self.pairwise_changes = self._compute_pairwise_changes()
        self.averages = {key: np.mean(val) for key, val in self.pairwise_changes.items()}

    def _compute_pairwise_changes(self):
        pairwise_changes = {}
        for key, values in self.ablation_data.items():
            changes = []
            for a, b in zip(values[0], values[1]):
                mean_val = (a + b) / 2
                change = (b - a) / mean_val
                changes.append(change)
            pairwise_changes[key] = changes
        return pairwise_changes

    def plot_ablation_data(self, ax, show_legend=False):
        ax_name = "ablation_data"
        labels = list(self.pairwise_changes.keys())
        x = np.arange(len(labels))
        width = 0.5

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        display_names = [self.plot_details.get_line_metadata(label).get("display_name", label) for label in labels]
        bar_colors = [self.plot_details.get_line_metadata(label).get("bar_color", "gray") for label in labels]

        # Fill mean values, using np.nan if missing
        mean_values = [self.averages.get(key, np.nan) for key in labels]

        # Plot bars (bars with NaN heights will not show)
        bars = ax.bar(x, mean_values, width, color=bar_colors, edgecolor="black", linewidth=1)

        # Scatter individual values for present keys
        rng = np.random.default_rng(seed=0)
        for i, key in enumerate(labels):
            if key in self.pairwise_changes:
                y_vals = self.pairwise_changes[key]
                jittered_x = x[i] + rng.normal(0, 0.05, size=len(y_vals))
                ax.scatter(jittered_x, y_vals, color="black", s=10, zorder=5, alpha=0.8)

        # Horizontal line at zero
        ax.axhline(0, color="black")

        # X-axis label setup
        ax.set_xticks(x)
        ax.set_xticklabels(display_names, rotation=30, ha="right")

        # Ensure x-limits accommodate the full bar width
        ax.set_xlim(-0.5, len(labels) + 1 - 0.5)

        # Apply axis label and limits
        setup_axis(ax, **ax_metadata)

        if show_legend:
            ax.legend(bars, labels, loc=ax_metadata.get("legend_location", "best"))

    def plot_ablation_model(self, ax, show_legend=False):
        ax_name = "ablation_model"
        labels = list(self.ablation_model.keys())
        x = np.arange(len(labels))
        width = 0.5

        # Get metadata-driven display names and colors
        display_names = [self.plot_details.get_line_metadata(label).get("display_name", label) for label in labels]
        bar_colors = [self.plot_details.get_line_metadata(label).get("bar_color", "gray") for label in labels]
        values = [self.ablation_model[label] for label in labels]

        # Plot bars
        bars = ax.bar(x, values, width, color=bar_colors, edgecolor="black", linewidth=1)

        # Optional: scatter markers at each bar center
        # ax.scatter(x, values, color="black", zorder=5, s=20)

        # Add zero-line
        ax.axhline(0, color="black")

        # Axis ticks and labels
        ax.set_xticks(x)
        ax.set_xticklabels(display_names, rotation=30, ha="right")
        ax.set_xlim(-0.5, len(labels) - 0.5)

        # Apply axis formatting
        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)

        if show_legend:
            ax.legend(bars, display_names, loc=ax_metadata.get("legend_location", "best"))

