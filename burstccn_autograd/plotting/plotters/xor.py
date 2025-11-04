from plotting.utils import setup_axis, plot_line, plot_fill_between


class XORPlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_event_rate(self, ax, model_type, phase_mode, ax_name='event_rate', show_y_label=False):
        time, event_rate_mean, event_rate_std = self.results.get_data(model_type=model_type, phase_mode=phase_mode,
                                                                      data_type='output_event_rate')

        time -= time[0]
        half_bin_offset = 0.2
        time += half_bin_offset

        event_line_metadata = self.plot_details.get_line_metadata('event_rate')

        event_rate_line = plot_line(ax, time, event_rate_mean, yerr=event_rate_std, **event_line_metadata)

        # ax.legend(handles=[event_rate_line], loc=0)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name,
                                                        extra_overrides={"y_label": ""} if not show_y_label else None)

        setup_axis(ax, **ax_metadata)
        # if not show_y_label: ax.tick_params(labelleft=False)

    def plot_burst_probability(self, ax, model_type, phase_mode, ax_name='burst_probability', show_y_label=False):
        time, bp_mean, bp_std, baseline_bp_mean, baseline_bp_std = self.results.get_data(model_type=model_type,
                                                                                         phase_mode=phase_mode,
                                                                                         data_type='output_burst_probability')

        bp_mean_pct = bp_mean * 100.0
        bp_std_pct = bp_std * 100.0
        baseline_bp_mean_pct = baseline_bp_mean * 100.0
        baseline_bp_std_pct = baseline_bp_std * 100.0

        time -= time[0]
        half_bin_offset = 0.2
        time += half_bin_offset

        bp_line_metadata = self.plot_details.get_line_metadata('burst_probability')

        if model_type == 'burstprop':
            baseline_bp_line_metadata = self.plot_details.get_line_metadata('ma_burst_probability')
        elif model_type == 'burstccn':
            baseline_bp_line_metadata = self.plot_details.get_line_metadata('baseline_burst_probability')

        bp_line = plot_line(ax, time, bp_mean_pct, yerr=bp_std_pct, **bp_line_metadata)
        baseline_bp_line = plot_line(ax, time, baseline_bp_mean_pct, yerr=baseline_bp_std_pct, **baseline_bp_line_metadata)

        # plot_fill_between(ax, time, bp_mean, bp_std_pct, **bp_line_metadata)
        # plot_fill_between(ax, time, baseline_bp_mean, baseline_bp_std, **baseline_bp_line_metadata)

        # if model_type == 'burstprop' and phase_mode == "two_phase":
        if phase_mode == "two_phase":
            ax.legend(handles=[bp_line, baseline_bp_line], loc='lower center')

        ax_metadata = self.plot_details.get_ax_metadata(ax_name,
                                                        extra_overrides={"y_label": ""} if not show_y_label else None)
        setup_axis(ax, **ax_metadata)
        # if not show_y_label: ax.tick_params(labelleft=False)

    def plot_weight_changes(self, ax, model_type, phase_mode, ax_name='weight_changes', show_y_label=False):
        time, delta_w1, delta_w2 = self.results.get_data(model_type=model_type,
                                                         phase_mode=phase_mode,
                                                         data_type='weight_changes')

        scaling_factor = 1000
        scaled_delta_w1 = delta_w1 * scaling_factor
        scaled_delta_w2 = delta_w2 * scaling_factor

        time -= time[0]
        half_bin_offset = 0.2
        time += half_bin_offset

        hidden1_line_metadata = self.plot_details.get_line_metadata('hidden1_delta_W')
        hidden2_line_metadata = self.plot_details.get_line_metadata('hidden2_delta_W')

        hidden1_line = plot_line(ax, time, scaled_delta_w1, **hidden1_line_metadata)
        hidden2_line = plot_line(ax, time, scaled_delta_w2, **hidden2_line_metadata)

        ax.axhline(y=0, color='black', linestyle='--', linewidth=hidden1_line.get_linewidth() * 0.8, zorder=-1)

        if model_type == 'burstprop' and phase_mode == "two_phase":
            ax.legend(handles=[hidden1_line, hidden2_line], loc='lower center')

        ax_metadata = self.plot_details.get_ax_metadata(ax_name,
                                                        extra_overrides={"y_label": ""} if not show_y_label else None)
        setup_axis(ax, **ax_metadata)
        # if not show_y_label: ax.tick_params(labelleft=False)
