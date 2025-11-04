from plotting.utils import setup_axis, add_random_update_line, plot_line


class DaleanPlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_test_errors(self, ax, show_legend=False):
        ax_name = "test_errors"
        model_types = self.plot_details.get_line_names(ax_name)
        lines = []

        for model_type in model_types:
            epochs, test_error_mean, test_error_stderr = self.results.get_mean_test_error_by_epoch(
                model_type=model_type)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            line = plot_line(ax, epochs, test_error_mean, test_error_stderr, **line_metadata)

            lines.append(line)

        solid_lines = [line for line in lines if line.get_linestyle() in ['-', 'solid']]

        if show_legend: ax.legend(handles=solid_lines, loc=1)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        setup_axis(ax, **ax_metadata)

    def plot_backprop_angles(self, ax):
        ax_name = "backprop_angles"
        model_types = self.plot_details.get_line_names(ax_name)

        for model_type in model_types:
            epochs, bp_angle_mean, bp_angle_stderr = self.results.get_smoothed_backprop_angles_by_epoch(
                model_type=model_type, sigma=1)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            line = plot_line(ax, epochs, bp_angle_mean, bp_angle_stderr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        setup_axis(ax, **ax_metadata)

        add_random_update_line(ax)

    def plot_test_accuracy_bars(self, ax):
        ax_name = "test_accuracy_bars"
        model_types = self.plot_details.get_line_names(ax_name)

        y_means = []
        y_errs = []
        bar_colors = []

        for model_type in model_types:
            if model_type == 'ann':
                final_accuracies = 98.07
                final_stderr = 0.0657267069006208
            else:
                epochs, test_error_mean, test_error_stderr = self.results.get_mean_test_error_by_epoch(
                    model_type=model_type)

                final_accuracies = 100.0 - test_error_mean[-1]
                final_stderr = test_error_stderr[-1]

            y_means.append(final_accuracies)
            y_errs.append(final_stderr)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            bar_colors.append(line_metadata.get('bar_colour'))

        x_labels = ["ANN", "BurstCCN"]

        ax.bar(x_labels, y_means, yerr=y_errs, color=bar_colors, zorder=1, capsize=3)

        # Add text labels above bars
        for i, (mean, err) in enumerate(zip(y_means, y_errs)):
            ax.text(i, mean + 0.8, f'{mean:.2f}%', color='black', fontweight='bold', ha='center')

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)