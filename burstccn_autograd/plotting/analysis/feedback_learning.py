from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.analysis.results_store_base import WandbResultsStore, file_cache_decorator


class FeedbackLearningResultsStore(WandbResultsStore):
    def __init__(self, update_all_wandb_data=True):
        wandb_interface = WandbPandasInterface(project_entity='burstyboys', project_name='burstccn', base_data_path=Path(__file__).parent)

        required_data = ['overall_batch_index.epoch_current',
                         'overall_batch_index.global_Q_Y_angle',
                         'overall_batch_index.global_bp_angle',
                         'overall_batch_index.global_fa_angle',
                         'overall_batch_index.hidden1.apical_magnitude',
                         'overall_batch_index.hidden2.apical_magnitude',
                         'overall_batch_index.hidden3.apical_magnitude',
                         'overall_batch_index.hidden4.apical_magnitude']

        super().__init__(wandb_interface, required_data, cache_path='feedback_learning_results_cache.pkl', update_all_wandb_data=update_all_wandb_data)

    def _generate_plot_metadata(self):
        results_map = {
            "Q_learning": {
                ("random", False): "burstccn_Q_learning_fa_no_teacher_5seeds_2",
                ("random", True): "burstccn_Q_learning_fa_with_teacher_5seeds",
                ("symmetric", False): "burstccn_Q_learning_sym_no_teacher_5seeds_2",
                ("symmetric", True): "burstccn_Q_learning_sym_with_teacher_5seeds",
            },
            "Y_learning": {
                ("random", False): "burstccn_Y_learning_fa_no_teacher_5seeds",
                ("random", True): "burstccn_Y_learning_fa_with_teacher_5seeds",
                ("symmetric", False): "burstccn_Y_learning_sym_no_teacher_5seeds",
                ("symmetric", True): "burstccn_Y_learning_sym_with_teacher_5seeds",
            },
        }
        # if self.results_identifier not in results_map:
        #     raise ValueError(f"Unknown plot_type: {self.results_identifier}")
        #
        # selected_results = results_map[self.results_identifier]
        #
        # metadata = []
        # for (model_type, with_teacher), run_name in selected_results.items():
        #     metadata.append({
        #         "model_type": model_type,
        #         "with_teacher": with_teacher,
        #         "run_name": run_name
        #     })
        #
        # return pd.DataFrame(metadata)

        metadata = []

        for results_identifier, model_map in results_map.items():
            for (feedback_type, with_teacher), run_name in model_map.items():
                metadata.append({
                    "results_identifier": results_identifier,
                    "feedback_type": feedback_type,
                    "with_teacher": with_teacher,
                    "run_name": run_name
                })

        return pd.DataFrame(metadata)

    # def get_run_name(self, model_type, with_teacher):
    #     run_filter = (self.plot_metadata['model_type'] == model_type) & (
    #                 self.plot_metadata['with_teacher'] == with_teacher)
    #     run_name = self.plot_metadata.loc[run_filter, 'run_name'].squeeze()
    #
    #     if run_name is None or run_name == '':
    #         raise ValueError(f"No run found for model_type={model_type}")
    #     return run_name

    @file_cache_decorator()
    def get_data(self, results_identifier, feedback_type, with_teacher, data_key):
        run_name = self.get_run_name(results_identifier=results_identifier, feedback_type=feedback_type, with_teacher=with_teacher)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             [data_key],
                                                             sort_by=['overall_batch_index'])
        return run_data

    @file_cache_decorator()
    def get_apical_data(self, results_identifier, feedback_type, with_teacher):
        run_name = self.get_run_name(results_identifier=results_identifier, feedback_type=feedback_type, with_teacher=with_teacher)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['overall_batch_index.hidden1.apical_magnitude',
                                                              'overall_batch_index.hidden2.apical_magnitude',
                                                              'overall_batch_index.hidden3.apical_magnitude',
                                                              'overall_batch_index.hidden4.apical_magnitude'],
                                                             sort_by=['overall_batch_index'])
        return run_data

    def get_mean_stderr_data(self, results_identifier, feedback_type, with_teacher, data_key, sigma=10.0):
        df = self.get_data(results_identifier, feedback_type, with_teacher, data_key)

        grouped = df.groupby(data_key.split('.')[0])[data_key].agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()

        x_vals = grouped[data_key.split('.')[0]].to_numpy()
        y_mean = grouped['mean'].to_numpy()
        y_stderr = grouped['stderr'].to_numpy()

        y_mean_smooth = gaussian_filter1d(y_mean, sigma=sigma)
        y_stderr_smooth = gaussian_filter1d(y_stderr, sigma=sigma)

        return x_vals, y_mean_smooth, y_stderr_smooth

    def get_mean_apical_magnitude(self, results_identifier, feedback_type, with_teacher, sigma=5.0):
        df = self.get_apical_data(results_identifier, feedback_type, with_teacher)

        apical_keys = [
            'overall_batch_index.hidden1.apical_magnitude',
            'overall_batch_index.hidden2.apical_magnitude',
            'overall_batch_index.hidden3.apical_magnitude',
            'overall_batch_index.hidden4.apical_magnitude',
        ]

        df['apical_mean'] = df[apical_keys].mean(axis=1)

        index_col = 'overall_batch_index'

        grouped = df.groupby(index_col)['apical_mean'].agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()

        x_vals = grouped[index_col].to_numpy()
        y_mean = grouped['mean'].to_numpy()
        y_stderr = grouped['stderr'].to_numpy()

        y_mean_smooth = gaussian_filter1d(y_mean, sigma=sigma)
        y_stderr_smooth = gaussian_filter1d(y_stderr, sigma=sigma)

        return x_vals, y_mean_smooth, y_stderr_smooth