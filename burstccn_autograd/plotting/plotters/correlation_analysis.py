
import numpy as np

from plotting.utils import setup_axis


class CorrelationAnalysisPlotter:
    def __init__(self, results_store, plot_details, epoch=5, layer_range=None):
        self.store = results_store
        self.plot_details = plot_details
        self.epoch = epoch
        self.layer_range = layer_range or [0, 1, 2]  # Defaults to fc2 and fc3

    def _plot_scatter(self, ax, results, ax_name, show_legend=False):
        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        min_x, max_x = np.inf, -np.inf
        min_y, max_y = np.inf, -np.inf
        fit_lines = []

        # First pass: collect data, scatter, store fit
        for r in results:
            x = r["correlations"]
            y = r["targets"]
            label = r["display"]
            layer = r["layer"]  # e.g., 'fc2', 'fc3'

            line_meta = self.plot_details.get_line_metadata(layer)
            colour = line_meta["line_colour"]  # fallback to black

            ax.scatter(x, y, alpha=0.5, label=label, color=colour)

            if len(x) > 1:
                coef = np.polyfit(x, y, 1)
                fit_lines.append((coef, label, colour))

            min_x = min(min_x, np.min(x))
            max_x = max(max_x, np.max(x))
            min_y = min(min_y, np.min(y))
            max_y = max(max_y, np.max(y))

        # Padding and axis limits
        pad_x = 0.05 * (max_x - min_x) if max_x > min_x else 0.1
        pad_y = 0.05 * (max_y - min_y) if max_y > min_y else 0.1
        final_min_x = min_x - pad_x
        final_max_x = max_x + pad_x
        final_min_y = min_y - pad_y
        final_max_y = max_y + pad_y

        ax.set_xlim(final_min_x, final_max_x)
        ax.set_ylim(final_min_y, final_max_y)

        # Plot best-fit lines across full x-axis range
        line_x = np.linspace(final_min_x, final_max_x, 200)
        for coef, label, colour in fit_lines:
            poly_fn = np.poly1d(coef)
            ax.plot(line_x, poly_fn(line_x), linewidth=2.0, color=colour)

        setup_axis(ax, **ax_metadata)

        if show_legend:
            ax.legend(loc=ax_metadata.get("legend_location", "best"))

    def plot_event_burst_correlation(self, ax, show_legend=False):
        results = self.store.analyze_all(
            epoch=self.epoch,
            quantity1="event_rates",
            quantity2="burst_rates",
            target_quantity="total_absolute_delta_Ws",
            layer_range=self.layer_range
        )
        self._plot_scatter(ax, results, ax_name="event_burst_corr", show_legend=show_legend)

    def plot_Q_Y_inputs_correlation(self, ax, show_legend=False):
        results = self.store.analyze_all(
            epoch=self.epoch,
            quantity1="Q_inputs",
            quantity2="Y_inputs",
            target_quantity="total_absolute_delta_Ws",
            layer_range=self.layer_range
        )
        self._plot_scatter(ax, results, ax_name="Q_Y_inputs_corr", show_legend=show_legend)

    def plot_event_mean_events_correlation(self, ax, show_legend=False):
        results = self.store.analyze_all(
            epoch=self.epoch,
            quantity1="event_rates",
            quantity2="mean_curr_layer_event_rates",
            target_quantity="total_absolute_delta_Ws",
            layer_range=self.layer_range
        )
        self._plot_scatter(ax, results, ax_name="event_mean_events_corr", show_legend=show_legend)

    def plot_event_mean_bursts_correlation(self, ax, show_legend=False):
        results = self.store.analyze_all(
            epoch=self.epoch,
            quantity1="event_rates",
            quantity2="mean_curr_layer_burst_rates",
            target_quantity="total_absolute_delta_Ws",
            layer_range=self.layer_range
        )
        self._plot_scatter(ax, results, ax_name="event_mean_bursts_corr", show_legend=show_legend)


# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     from plotting.analysis.correlation_analysis import CorrelationAnalysisResultsStore
#     from plotting.plot_specs.correlation_analysis import CorrelationAnalysisPlotDetails
#     results = CorrelationAnalysisResultsStore()
#     plot_specs = CorrelationAnalysisPlotDetails()
#     plotter = CorrelationAnalysisPlotter(results, plot_specs)
#
#
#     fig, ax = plt.subplots(figsize=(6, 5))
#     plotter.plot_Q_Y_input_correlation(ax, show_legend=True)
#     ax.set_title("Event vs Burst Rate Correlation")
#     plt.tight_layout()
#     plt.show()
