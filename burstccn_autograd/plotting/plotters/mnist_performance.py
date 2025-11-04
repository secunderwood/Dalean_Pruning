from plotting.utils import setup_axis, add_random_update_line, circle_ticklabel, plot_line


class MNISTPlotter:
    def __init__(self, results, results_identifier, plot_details):
        self.results = results
        self.results_identifier = results_identifier
        self.plot_details = plot_details

    def plot_test_errors(self, ax, show_legend=False, ax_name="test_errors"):
        model_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)
        lines = []

        for model_type in model_types:
            epochs, test_error_mean, test_error_stderr = self.results.get_mean_test_error_by_epoch(
                results_identifier=self.results_identifier,
                model_type=model_type,
                hidden_layers=4)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type, results_identifier=self.results_identifier)
            # line, = ax.plot(epochs, test_error_mean,
            #                 label=line_metadata['display_name'],
            #                 color=line_metadata['line_colour'],
            #                 lw=2.0,
            #                 linestyle=line_metadata['line_style'])
            #
            # ax.fill_between(epochs, test_error_mean - test_error_stderr, test_error_mean + test_error_stderr, alpha=0.2,
            #                 color=line_metadata['line_colour'])

            line = plot_line(ax, epochs, test_error_mean, test_error_stderr, **line_metadata)

            lines.append(line)

        if show_legend:
            ax.legend(handles=lines, loc=1)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, self.results_identifier)
        setup_axis(ax, **ax_metadata)

    def plot_best_test_errors(self, ax, ax_name="best_test_errors"):
        model_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)
        n_layers_list = range(2, 10)

        for model_type in model_types:
            best_test_error_means, best_test_error_stderrs = self.results.get_best_test_error_stats_by_layers(
                results_identifier=self.results_identifier,
                model_type=model_type,
                n_layers_list=n_layers_list)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type, results_identifier=self.results_identifier)
            ax.errorbar(n_layers_list, best_test_error_means, yerr=best_test_error_stderrs,
                        color=line_metadata['line_colour'], lw=2.0, fmt='o', mfc=line_metadata['line_colour'],
                        markersize=8,
                        capsize=6)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, self.results_identifier)

        setup_axis(ax, x_ticks=n_layers_list, **ax_metadata)
        circle_ticklabel(ax, tick_label=5)

    def plot_backprop_angles(self, ax, ax_name="backprop_angles"):
        model_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)

        for model_type in model_types:
            epochs, test_error_mean, test_error_stderr = self.results.get_smoothed_backprop_angles_by_epoch(
                results_identifier=self.results_identifier,
                model_type=model_type,
                hidden_layers=4, sigma=1)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type, results_identifier=self.results_identifier)
            line = plot_line(ax, epochs, test_error_mean, test_error_stderr)
            # line, = ax.plot(epochs, test_error_mean,
            #                 label=line_metadata['display_name'],
            #                 color=line_metadata['line_colour'],
            #                 lw=2.0,
            #                 linestyle=line_metadata['line_style'])
            #
            # ax.fill_between(epochs, test_error_mean - test_error_stderr, test_error_mean + test_error_stderr, alpha=0.2,
            #                 color=line_metadata['line_colour'])

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, self.results_identifier)

        setup_axis(ax, **ax_metadata)

        add_random_update_line(ax)

    def plot_backprop_angles_best_epoch(self, ax, ax_name="backprop_angles_best_epoch"):
        model_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)
        n_layers_list = range(2, 10)

        for model_type in model_types:
            backprop_angles_means, backprop_angles_stderrs = self.results.get_min_bp_angle_by_layer(results_identifier=self.results_identifier,
                                                                                                    model_type=model_type,
                                                                                                    n_layers_list=n_layers_list)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type, results_identifier=self.results_identifier)
            ax.errorbar(n_layers_list, backprop_angles_means, yerr=backprop_angles_stderrs,
                        color=line_metadata['line_colour'], lw=2.0, fmt='o', mfc=line_metadata['line_colour'],
                        markersize=8, capsize=6)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, self.results_identifier)

        add_random_update_line(ax)

        setup_axis(ax, x_ticks=n_layers_list, **ax_metadata)

        circle_ticklabel(ax, tick_label=5)

    def plot_burst_prob_variance(self, ax, ax_name="burst_prob_variance"):
        for i in range(1, 5):  # hidden1 to hidden4
            layer_name = f'hidden{i}'
            epochs, smoothed_mean, smoothed_stderr = self.results.get_smoothed_burst_prob_variances_by_epoch(
                results_identifier='rui_tmp',
                model_type='burstccn',
                hidden_layers=4,
                layer_name=layer_name,
            )

            line_metadata = self.plot_details.get_line_metadata(line_name=layer_name, results_identifier=self.results_identifier)
            line = plot_line(ax, epochs, smoothed_mean, smoothed_stderr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, self.results_identifier)

        setup_axis(ax, **ax_metadata)
        ax.legend(title="Layer")
