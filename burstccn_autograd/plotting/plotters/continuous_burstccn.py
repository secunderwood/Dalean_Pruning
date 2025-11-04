import numpy as np

from plotting.utils import setup_axis, plot_line, plot_fill_between


class ContinuousBurstCCNPlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_loss(self, ax, task, block_size, seeds, ax_name='loss'):
        loss_line_metadata = self.plot_details.get_line_metadata('loss')
        smoothed_loss_mean, smoothed_loss_mean_stderr = self.results.get_train_loss(task, seeds=seeds)
        dt = 0.01
        time = np.arange(len(smoothed_loss_mean)) * block_size * dt

        loss_line = plot_line(ax, time, smoothed_loss_mean, yerr=smoothed_loss_mean_stderr, **loss_line_metadata)
        ax.set_yscale("log")

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)

    def plot_output_comparison(self, ax, task, start_step, end_step, neuron_id, start, end, seed, ax_name='outputs_targets'):
        outputs_before = self.results.get_eval_state(task, "outputs", start_step, neuron_id=neuron_id, start=start, end=end, seed=seed)
        outputs_after = self.results.get_eval_state(task, "outputs", end_step, neuron_id=neuron_id, start=start, end=end, seed=seed)
        targets = self.results.get_eval_state(task, "targets", end_step, neuron_id=neuron_id, start=start, end=end, seed=seed)

        dt = 0.01
        ms_conversion = 1000
        time = np.arange(len(outputs_before)) * dt #* ms_conversion
        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier=task)

        target_meta = self.plot_details.get_line_metadata('target_event_rate')
        before_meta = self.plot_details.get_line_metadata('before_event_rate')
        after_meta = self.plot_details.get_line_metadata('after_event_rate')

        plot_line(ax, time, targets, **target_meta)
        plot_line(ax, time, outputs_before, **before_meta)
        plot_line(ax, time, outputs_after, **after_meta)

        ax.legend(loc=ax_metadata.get('legend_location', 'lower right'))

        setup_axis(ax, **ax_metadata)

    def plot_burst_probability(self, ax, task, start_step, end_step, neuron_id, start, end, seed, ax_name='burst_probability'):
        bp_before = self.results.get_eval_state(task, "output_burst_prob", start_step, neuron_id=neuron_id, start=start, end=end, seed=seed)
        bp_after = self.results.get_eval_state(task, "output_burst_prob", end_step, neuron_id=neuron_id, start=start, end=end, seed=seed)

        dt = 0.01
        ms_conversion = 1000
        time = np.arange(len(bp_before)) * dt #* ms_conversion
        ax_metadata = self.plot_details.get_ax_metadata(ax_name, results_identifier=task)

        before_meta = self.plot_details.get_line_metadata('before_burst_prob')
        after_meta = self.plot_details.get_line_metadata('after_burst_prob')

        ax.axhline(y=0.5, color='black', linestyle='dashed')
        plot_line(ax, time, bp_before, **before_meta)
        plot_line(ax, time, bp_after, **after_meta)

        ax.legend(loc=ax_metadata.get('legend_location', 'lower right'))

        setup_axis(ax, **ax_metadata)
