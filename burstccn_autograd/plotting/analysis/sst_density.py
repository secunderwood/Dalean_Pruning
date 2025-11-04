from pathlib import Path

import numpy as np
import pandas as pd

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.analysis.results_store_base import ResultsStore, WandbResultsStore, file_cache_decorator


class SSTDensityDataResultsStore(ResultsStore):
    def __init__(self):
        super().__init__(cache_path=f'sst_density_data.pkl')

        self.base_path = Path(r"C:\Users\willg\PycharmProjects\burstccn\plotting\analysis\alexia_data")

    @file_cache_decorator()
    def get_sst_density_data(self):
        excel_file = self.base_path / 'mmc3.xlsx'
        data = pd.read_excel(excel_file)
        labels = ['AIp', 'ILA', 'TEa', 'PL', 'ECT', 'ORBm', 'PERI', 'AIv', 'GU', 'RSPagl', 'VISC', 'AUDv', 'VISpm', 'AId', 'VISam', 'ORBvl', 'RSPv', 'ACAv', 'PTLp', 'VISpl', 'ACAd', 'VISl', 'MOs', 'VISp', 'AUDp', 'AUDd', 'RSPd', 'MOp', 'SSp-ll', 'VISal', 'SSp-tr', 'SSs', 'SSp-ul', 'ORBl', 'SSp-bfd', 'SSp-m', 'SSp-n']

        df_filtered = data[data['Unnamed: 0'].isin(labels)].copy()
        df_filtered['Unnamed: 0'] = pd.Categorical(df_filtered['Unnamed: 0'], categories=labels, ordered=True)
        df_filtered.sort_values(by='Unnamed: 0', inplace=True)

        mean_between_columns = df_filtered[['SST (N = 5), male', 'SST (N = 5), female']].mean(axis=1)
        errors = df_filtered[['Unnamed: 8', 'Unnamed: 10']].mean(axis=1)

        return labels, mean_between_columns, errors


class SSTDensityTrainingResultsStore(WandbResultsStore):
    def __init__(self, cache_overwrite=False, update_all_wandb_data=False):
        wandb_interface = WandbPandasInterface(project_entity='burstyboys', project_name='burstccn', base_data_path=Path(__file__).parent)
        required_data = (['epoch.top1_test_error', 'batch_index.epoch_current'] +
                         [f'batch_index.angle_bp ({i})' for i in range(4)])

        super().__init__(wandb_interface, required_data, cache_path='sst_density_training.pkl',
                         cache_overwrite=cache_overwrite, update_all_wandb_data=update_all_wandb_data)

    def _generate_plot_metadata(self):
        results_map = {
            "equal": "mnist_burstccn_hrch_all",
            "decreasing": "mnist_burstccn_hrch_decreasing",
            "increasing": "mnist_burstccn_hrch_increasing"
        }

        metadata = []

        for config, run_name in results_map.items():
            metadata.append({
                "config": config,
                "run_name": run_name
            })

        return pd.DataFrame(metadata)

    def get_sst_density_across_layers(self, config):
        sst_ascending = [50, 60, 70, 100]
        sst_full = [100, 100, 100, 100]

        config_dict = {"increasing": sst_ascending, "decreasing": sst_ascending[::-1], "full": sst_full}

        return config_dict[config]

    @file_cache_decorator()
    def get_test_acc(self, config):
        run_name = self.get_run_name(config=config)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['epoch.top1_test_error'],
                                                             sort_by=['epoch'])

        return run_data

    def get_final_test_acc(self, config):
        run_data = self.get_test_acc(config)
        return run_data.loc[run_data['epoch'] == run_data['epoch'].max(), 'epoch.top1_test_error'].values[0]

    @file_cache_decorator()
    def get_SST_layer_bp_alignment(self, config, layer_index):
        run_name = self.get_run_name(config=config)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             ['batch_index.epoch_current',
                                                              f'batch_index.angle_bp ({layer_index})'],
                                                              sort_by=['batch_index.epoch_current', 'batch_index'])
        return run_data

    def get_final_bp_alignment(self, config, layer_index):
        run_data = self.get_SST_layer_bp_alignment(config, layer_index)

        return run_data.loc[run_data['batch_index.epoch_current'] == run_data['batch_index.epoch_current'].max(), f'batch_index.angle_bp ({layer_index})'].mean()

    def get_final_bp_alignment_across_layers(self, config):
        return np.array([self.get_final_bp_alignment(config, layer_index) for layer_index in range(4)])
