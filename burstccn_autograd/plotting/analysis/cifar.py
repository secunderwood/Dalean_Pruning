from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.analysis.results_store_base import file_cache_decorator, WandbResultsStore


class CIFARResultsStore(WandbResultsStore):
    def __init__(self, update_all_wandb_data=True):
        wandb_interface = WandbPandasInterface(project_entity='burstyboys', project_name='burstccn', base_data_path=Path(__file__).parent)

        required_data = ['epoch.top1_test_error',
                         'epoch.best_top1_test_error',
                         'epoch.best_top1_test_error_epoch',
                         'batch_index.epoch_current',
                         'batch_index.global_bp_angle']

        super().__init__(wandb_interface, required_data, cache_path='cifar_results_cache.pkl', update_all_wandb_data=update_all_wandb_data)

    def _generate_plot_metadata(self):
        results_map = {
            "ann_fa": "cifar10_fa_5seeds_5",
            "burstccn_fa": "cifar10_burstccn_fa_5seeds",
            "burstccn_0q_fa": "cifar10_burstccn_0q_fa_5seeds",
            "burstprop_fa": "cifar10_burstprop_fa_5seeds",
            "ann_sym": f"cifar10_backprop_5seeds_5",
            "burstccn_0q_sym": "cifar10_burstccn_0q_tied_5seeds_2",
            "burstprop_sym": "cifar10_burstprop_tied_5seeds_2"
        }

        metadata = []

        for model_type, run_name in results_map.items():
            metadata.append({
                "model_type": model_type,
                "run_name": run_name
            })

        return pd.DataFrame(metadata)

    @file_cache_decorator()
    def get_test_error(self, model_type):
        run_name = self.get_run_name(model_type=model_type)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['epoch.top1_test_error'],
                                                             sort_by=['epoch'])
        return run_data

    @file_cache_decorator()
    def get_backprop_angles(self, model_type):
        run_name = self.get_run_name(model_type=model_type)
        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['batch_index.epoch_current',
                                                              'batch_index.global_bp_angle'],
                                                             sort_by=['batch_index.epoch_current', 'batch_index'])
        return run_data

    def get_mean_test_error_by_epoch(self, model_type, sigma=None):
        df = self.get_test_error(model_type)
        grouped = df.groupby('epoch')["epoch.top1_test_error"].agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()

        epochs = grouped['epoch'].to_numpy()
        test_error_mean = grouped['mean'].to_numpy()
        test_error_stderr = grouped['stderr'].to_numpy()

        if sigma is not None:
            test_error_mean = gaussian_filter1d(test_error_mean, sigma=sigma)
            test_error_stderr = gaussian_filter1d(test_error_stderr, sigma=sigma)

        return epochs, test_error_mean, test_error_stderr

    def get_smoothed_backprop_angles_by_epoch(self, model_type, sigma=1):
        df = self.get_backprop_angles(model_type=model_type)

        # Average over seeds within runs
        seed_agg = df.groupby(['batch_index.epoch_current', 'run_id'])['batch_index.global_bp_angle'].mean()

        # Then average across runs
        epoch_agg = seed_agg.groupby('batch_index.epoch_current').agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(x.count())  # SEM
        ).reset_index()

        # Smooth
        smoothed_mean = gaussian_filter1d(epoch_agg["mean"].to_numpy(), sigma=sigma)
        smoothed_stderr = gaussian_filter1d(epoch_agg["stderr"].to_numpy(), sigma=sigma)
        epochs = epoch_agg["batch_index.epoch_current"].to_numpy()

        return epochs, smoothed_mean, smoothed_stderr
