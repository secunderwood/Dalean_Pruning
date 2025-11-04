import numpy as np

from plotting.utils import setup_axis, add_line_aligned_label


class PlasticityRulePlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_delta_W(self, ax, ax_name='delta_W'):
        poisson_rates = self.results.get_data('poisson_rate')
        delta_W = self.results.get_data('delta_W')

        line_metadata = self.plot_details.get_line_metadata('delta_W')
        line, = ax.plot(poisson_rates, delta_W, label=line_metadata['display_name'], color=line_metadata['line_colour'])

        ax.plot(poisson_rates, np.zeros(poisson_rates.shape), '--', color='black')
        add_line_aligned_label(ax, 0, "LTP\u2191", x_offset=-5, y_offset=0.00)
        add_line_aligned_label(ax, 0, "LTD\u2193", x_offset=-5, y_offset=0.02, above=False,)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier='default')
        setup_axis(ax, y_label=ax_metadata['y_label'], y_lims=ax_metadata['y_lims'])

    def plot_burst_probability(self, ax, ax_name='burst_probability'):
        poisson_rates = self.results.get_data('poisson_rate')
        burst_probability = self.results.get_data('burst_probability')

        bp_line_metadata = self.plot_details.get_line_metadata('burst_probability')
        baseline_bp_line_metadata = self.plot_details.get_line_metadata('baseline_burst_probability')

        bp_line, = ax.plot(poisson_rates, 100.0 * burst_probability, label=bp_line_metadata['display_name'],
                           color=bp_line_metadata['line_colour'])

        baseline_bp, = ax.plot(poisson_rates, 50.0 * np.ones(poisson_rates.shape),
                              label=baseline_bp_line_metadata['display_name'],
                              color=baseline_bp_line_metadata['line_colour'],
                              linestyle=baseline_bp_line_metadata['line_style'])

        ax.legend(handles=[bp_line, baseline_bp], loc=0)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier='default')
        setup_axis(ax, y_label=ax_metadata['y_label'], y_lims=ax_metadata['y_lims'])

    def plot_event_burst_rates(self, ax, ax_name='event_burst_rates'):
        poisson_rates = self.results.get_data('poisson_rate')
        event_rate = self.results.get_data('event_rate')
        burst_rate = self.results.get_data('burst_rate')

        event_line_metadata = self.plot_details.get_line_metadata('event_rate')
        burst_line_metadata = self.plot_details.get_line_metadata('burst_rate')

        event_rate_line, = ax.plot(poisson_rates, event_rate, label=event_line_metadata['display_name'],
                                   color=event_line_metadata['line_colour'])
        burst_rate_line, = ax.plot(poisson_rates, burst_rate, label=burst_line_metadata['display_name'],
                                   color=burst_line_metadata['line_colour'])

        ax.legend(handles=[event_rate_line, burst_rate_line], loc=0)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier='default')
        setup_axis(ax, x_label=ax_metadata['x_label'], y_label=ax_metadata['y_label'], x_ticks=ax_metadata['x_ticks'])
