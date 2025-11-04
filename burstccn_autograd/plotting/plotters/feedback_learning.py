from plotting.utils import add_random_update_line, setup_axis


class FeedbackLearningPlotter:
    def __init__(self, results, results_identifier, plot_details):
        self.results = results
        self.results_identifier = results_identifier
        self.plot_details = plot_details

    def plot_data(self, fig, ax, with_teacher, ax_name, ax_label=None, use_legend=False):
        data_key_dict = {"QY_alignment": "overall_batch_index.global_Q_Y_angle",
                         "backprop_alignment": "overall_batch_index.global_bp_angle",
                         "FA_alignment": "overall_batch_index.global_fa_angle"}
        data_key = data_key_dict[ax_name]
        feedback_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)
        lines = []

        for feedback_type in feedback_types:
            batch_index, data_mean, data_stderr = self.results.get_mean_stderr_data(results_identifier=self.results_identifier,
                                                                                    feedback_type=feedback_type,
                                                                                    with_teacher=with_teacher,
                                                                                    data_key=data_key)

            line_metadata = self.plot_details.get_line_metadata(line_name=feedback_type)
            x = batch_index / 10**5

            line, = ax.plot(x, data_mean,
                            label=line_metadata['display_name'],
                            color=line_metadata['line_colour'],
                            lw=2.0,
                            linestyle=line_metadata['line_style'])

            ax.fill_between(x, data_mean - data_stderr, data_mean + data_stderr, alpha=0.2,
                            color=line_metadata['line_colour'])

            lines.append(line)

        if use_legend: ax.legend(handles=lines, loc=1)

        if ax_name in ['backprop_alignment', 'FA_alignment']: add_random_update_line(ax)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier=self.results_identifier)

        setup_axis(ax, ax_label=ax_label, **ax_metadata)

    def plot_mean_apical_magnitude(self, fig, ax, with_teacher, ax_label=None, use_legend=False):
        ax_name = "apical_magnitude"
        feedback_types = self.plot_details.get_line_names(ax_name, results_identifier=self.results_identifier)
        lines = []

        for feedback_type in feedback_types:
            batch_index, data_mean, data_stderr = self.results.get_mean_apical_magnitude(results_identifier=self.results_identifier,
                                                                                         feedback_type=feedback_type,
                                                                                         with_teacher=with_teacher)

            line_metadata = self.plot_details.get_line_metadata(line_name=feedback_type)
            x = batch_index / 10 ** 5

            line, = ax.plot(x, data_mean,
                            label=line_metadata['display_name'],
                            color=line_metadata['line_colour'],
                            lw=2.0,
                            linestyle=line_metadata['line_style'])

            ax.fill_between(x, data_mean - data_stderr, data_mean + data_stderr, alpha=0.2,
                            color=line_metadata['line_colour'])

            lines.append(line)

        if use_legend: ax.legend(handles=lines, loc=1)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier=self.results_identifier)

        setup_axis(ax, ax_label=ax_label, **ax_metadata)