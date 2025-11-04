from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.analysis.results_store_base import WandbResultsStore, file_cache_decorator


class MNISTResultsStore(WandbResultsStore):
    def __init__(self, cache_overwrite=False, update_all_wandb_data=True):
        wandb_interface = WandbPandasInterface(project_entity='burstyboys', project_name='burstccn', base_data_path=Path(__file__).parent)

        required_data = ['epoch.top1_test_error',
                         'epoch.best_top1_test_error',
                         'epoch.best_top1_test_error_epoch',
                         'batch_index.epoch_current',
                         'batch_index.angle_bp (0)',
                         'batch_index.global_bp_angle']

        super().__init__(wandb_interface, required_data, cache_path='mnist_results_cache.pkl', cache_overwrite=cache_overwrite, update_all_wandb_data=update_all_wandb_data)

    def _generate_plot_metadata(self):
        format_map = {
            "fa": {
                "ann": lambda i: f"mnist_ann_{i}h_5seeds" if i == 4 else f"mnist_ann_{i}h_5seeds_2",
                "burstccn": lambda i: f"mnist_burstccn_{i}h_5seeds" if i == 4 else f"mnist_burstccn_{i}h_5seeds_2",
                "burstccn_0q": lambda i: f"mnist_burstccn_0q_copy{i}h_5seeds_2",
                "burstprop": lambda i: f"mnist_burstprop_{i}h_5seeds" if i == 4 else f"mnist_burstprop_{i}h_5seeds_2",
                "edn": lambda i: f"mnist_edn_{i}h_5seeds",
                "new_edn": lambda i: f"mnist_edn_fa_{i}h_5seeds",
            },
            "sym": {
                "ann": lambda i: f"mnist_ann_{i}h_5seeds_sym",
                "burstccn": lambda i: f"mnist_burstccn_{i}h_5seeds_sym",
                "burstccn_0q": lambda i: f"mnist_burstccn_0q_{i}h_5seeds_sym",
                "burstprop": lambda i: f"mnist_burstprop_{i}h_5seeds_sym",
                "edn": lambda i: f"mnist_edn_{i}h_5seeds_sym",
                "new_edn": lambda i: f"mnist_edn_sym_{i}h_5seeds",
            },
            "Y_learning": {
                "ann": lambda i: f"mnist_ann_{i}h_5seeds" if i == 4 else f"mnist_ann_{i}h_5seeds_2",
                "burstccn": lambda i: f"mnist_burstccn_Y_learning_{i}h_5seeds_2",
                "burstccn_0q": lambda i: f"mnist_burstccn_0q_copy{i}h_5seeds_2",
                "burstprop": lambda i: f"mnist_burstprop_{i}h_5seeds" if i == 4 else f"mnist_burstprop_{i}h_5seeds_2",
                "edn": lambda i: f"mnist_edn_{i}h_5seeds_sym",
                "new_edn": lambda i: f"mnist_edn_fa_{i}h_5seeds",
                "new_edn_full_sym": lambda i: f"mnist_edn_fa_full_sym_{i}h_5seeds"
            },
            "Y_learning_sym": {
                "ann": lambda i: f"mnist_ann_{i}h_5seeds_sym",
                # "burstccn": lambda i: f"mnist_burstccn_Y_learning_sym_{i}h_5seeds",
                "burstccn_0q": lambda i: f"mnist_burstccn_0q_{i}h_5seeds_sym",
                "burstprop": lambda i: f"mnist_burstprop_{i}h_5seeds_sym",
                "edn": lambda i: f"mnist_edn_{i}h_5seeds_sym",
                "new_edn": lambda i: f"mnist_edn_sym_{i}h_5seeds",
                "new_edn_full_sym": lambda i: f"mnist_edn_fa_full_sym_{i}h_5seeds"
            },
            "rui_tmp": {
                "ann": lambda i: f"mnist_ann_{i}h_5seeds_sym",
                "burstccn": lambda i: f"mnist_burstccn_Y_learning_{i}h_5seeds_2",
                "burstccn_0q": lambda i: f"mnist_burstccn_0q_{i}h_5seeds_sym",
                "burstprop": lambda i: f"mnist_burstprop_{i}h_5seeds_sym",
                "new_edn_full_sym": lambda i: f"mnist_edn_fa_full_sym_{i}h_5seeds"
            }
        }

        run_name_overrides = {
            ("fa", "burstccn_0q", 4): "mnist_burstccn_0q_copy4h_5seeds_2",
        }

        metadata = []

        for results_identifier, layer_map in format_map.items():
            for model_type, formatter in layer_map.items():
                for i in range(1, 9):
                    run_name = run_name_overrides.get((results_identifier, model_type, i), formatter(i))

                    metadata.append({
                        "results_identifier": results_identifier,
                        "model_type": model_type,
                        "hidden_layers": i,
                        "run_name": run_name
                    })

        return pd.DataFrame(metadata)

    @file_cache_decorator()
    def get_test_error(self, results_identifier, model_type, hidden_layers):
        run_name = self.get_run_name(results_identifier=results_identifier,
                                     model_type=model_type, hidden_layers=hidden_layers)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['epoch.top1_test_error'],
                                                             sort_by=['epoch'])
        return run_data

    @file_cache_decorator()
    def get_final_epoch_data(self, results_identifier, model_type, hidden_layers, data_key):
        run_name = self.get_run_name(results_identifier=results_identifier,
                                     model_type=model_type, hidden_layers=hidden_layers)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             [data_key],
                                                             sort_by=['epoch'])

        return run_data.loc[run_data['epoch'] == run_data['epoch'].max()]

    @file_cache_decorator()
    def get_backprop_angles(self, results_identifier, model_type, hidden_layers):
        run_name = self.get_run_name(results_identifier=results_identifier,
                                     model_type=model_type, hidden_layers=hidden_layers)

        # self.wandb_interface.update_run_data_by_name(run_name, 'batch_index.angle_bp (0)')

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['batch_index.epoch_current',
                                                              'batch_index.global_bp_angle',
                                                              'batch_index.angle_bp (0)'],
                                                             sort_by=['batch_index.epoch_current', 'batch_index'])
        return run_data

    # @file_cache_decorator()
    def get_burst_prob_variance(self, results_identifier, model_type, hidden_layers, layer_name):
        run_name = self.get_run_name(results_identifier=results_identifier,
                                     model_type=model_type, hidden_layers=hidden_layers)
        # self.wandb_interface.update_run_data_by_name(run_name, f'batch_index.{layer_name}.burst_prob_var')
        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['batch_index.epoch_current',
                                                              f'batch_index.{layer_name}.burst_prob_var'],
                                                             sort_by=['batch_index.epoch_current', 'batch_index'])
        return run_data

    @file_cache_decorator()
    def get_backprop_angles_best_epoch(self, results_identifier, model_type, hidden_layers):
        angle_data = self.get_backprop_angles(results_identifier=results_identifier,
                                              model_type=model_type, hidden_layers=hidden_layers)
        best_test_error_epoch_data = self.get_final_epoch_data(results_identifier, model_type, hidden_layers,
                                                               'epoch.best_top1_test_error_epoch')

        merged_df = angle_data.merge(best_test_error_epoch_data[['run_id', 'epoch.best_top1_test_error_epoch']],
                                     on='run_id',
                                     how='inner')

        backprop_angles_best_epoch = merged_df[
            merged_df['batch_index.epoch_current'] == merged_df['epoch.best_top1_test_error_epoch']]
        backprop_angles_best_epoch = backprop_angles_best_epoch.sort_values(by=['seed', 'batch_index'])

        return backprop_angles_best_epoch

    def get_mean_test_error_by_epoch(self, results_identifier, model_type, hidden_layers):
        df = self.get_test_error(results_identifier, model_type, hidden_layers)
        grouped = df.groupby('epoch')["epoch.top1_test_error"].agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()

        epochs = grouped.index.to_numpy()
        test_error_mean = grouped['mean'].to_numpy()
        test_error_stderr = grouped['stderr'].to_numpy()

        return epochs, test_error_mean, test_error_stderr

    def get_best_test_error_stats_by_layers(self, results_identifier, model_type, n_layers_list):
        means = []
        stderrs = []

        for n_layers in n_layers_list:
            df = self.get_final_epoch_data(
                results_identifier=results_identifier,
                model_type=model_type,
                hidden_layers=n_layers - 1,
                data_key='epoch.best_top1_test_error'
            )
            best_test_error = df['epoch.best_top1_test_error']
            means.append(best_test_error.mean())
            stderrs.append(best_test_error.std() / np.sqrt(best_test_error.count()))

        return np.array(means), np.array(stderrs)

    def get_smoothed_backprop_angles_by_epoch(self, results_identifier, model_type, hidden_layers, sigma=1):
        df = self.get_backprop_angles(results_identifier=results_identifier,
                                      model_type=model_type, hidden_layers=hidden_layers)

        # Average over seeds within runs
        # seed_agg = df.groupby(['batch_index.epoch_current', 'run_id'])['batch_index.global_bp_angle'].mean()
        seed_agg = df.groupby(['batch_index.epoch_current', 'run_id'])['batch_index.angle_bp (0)'].mean()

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

    def get_smoothed_burst_prob_variances_by_epoch(self, results_identifier, model_type, hidden_layers, layer_name, sigma=1):
        df = self.get_burst_prob_variance(results_identifier=results_identifier,
                                      model_type=model_type, hidden_layers=hidden_layers, layer_name=layer_name)

        # Average over seeds within runs
        seed_agg = df.groupby(['batch_index.epoch_current', 'run_id'])[f'batch_index.{layer_name}.burst_prob_var'].mean()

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

    def get_min_bp_angle_by_layer(self, results_identifier, model_type, n_layers_list):
        means = []
        stderrs = []

        for n_layers in n_layers_list:
            df = self.get_backprop_angles_best_epoch(
                results_identifier=results_identifier,
                model_type=model_type,
                hidden_layers=n_layers - 1
            )
            # min_angles = df.groupby('seed')['batch_index.global_bp_angle'].min()
            min_angles = df.groupby('seed')['batch_index.angle_bp (0)'].min()
            means.append(min_angles.mean())
            stderrs.append(min_angles.std() / np.sqrt(min_angles.count()))

        return np.array(means), np.array(stderrs)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    results = MNISTResultsStore(cache_overwrite=False, update_all_wandb_data=False)
    fig, ax = plt.subplots()

    for i in range(1, 5):  # hidden1 to hidden4
        layer_name = f'hidden{i}'
        epochs, smoothed_mean, smoothed_stderr = results.get_smoothed_burst_prob_variances_by_epoch(
            results_identifier='rui_tmp',
            model_type='burstccn',
            hidden_layers=4,
            layer_name=layer_name
        )
        ax.plot(epochs, smoothed_mean, label=layer_name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smoothed Burst Prob Variance")
    ax.legend(title="Layer")
    plt.show()


