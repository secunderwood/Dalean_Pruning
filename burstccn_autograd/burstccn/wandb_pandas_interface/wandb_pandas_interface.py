import warnings
from pathlib import Path

import pandas as pd
import wandb
from tqdm import tqdm

from burstccn.wandb_pandas_interface.utils import compute_batches_per_epoch

api = wandb.Api(timeout=30)

# @staticmethod
# def get_base_key(run_data_type):
#     if run_data_type == 'epochs':
#         return 'epoch'
#     elif run_data_type == 'batches':
#         return 'batch_index'
#     elif run_data_type == 'batch_idx':
#         return 'batch_idx'
#     elif run_data_type == 'total_examples':
#         return 'total_examples'
#     elif run_data_type == 'example_id':
#         return 'example_id'
#     else:
#         return '_step'


# class RunData:
#     def __init__(self, run_id, name, config, summary):
#         self.run_id = run_id
#         self.name = name
#         self.config = config
#         self.summary = summary
#
#         self.data_types = []
#         self.sub_data_types_dict = defaultdict(list)
#
#         self.local_data = dict()
#
#     def update_data_type_dict(self, data_type_list):
#         for data_type in data_type_list:
#             if "." not in data_type:
#                 self.data_types.append(data_type)
#             else:
#                 base_type, sub_data_type = data_type.split(".", 1)
#                 self.sub_data_types_dict[base_type].append(sub_data_type)
#
#     def update_data(self, wandb_dataframe):
#         for data_type in self.data_types:
#             self.local_data[data_type] = wandb_dataframe[data_type]
#
#         for base_type, sub_data_type in self.sub_data_types_dict.items():
#             self.local_data[data_type]

RUN_ID_BLACKLIST = ['mvwb2stj', 'c73cgzhc', '4fkaurjp', 'y48ksefa', 'eforh26a',
                    'o9lzc2og', 'h7ecd50y', 'lhhlf5bq', '0j53yef6', 'b4qmk861',
                    'm0zea84e', '6pyjisue', 'l468tpvh', 'g3sbcbic', 'b4pmgu9l',
                    'nmclp49r', 'yq8k7r79', 'xjny3458', 'p069bf24', 'v0zap66w',
                    '34auclja', 'y38w3t55', 'cmwt15iy', 'b6wrmirt', '7zsba4cc',
                    '8q2liesl', '2es9ezpg', 'r4okr0j0', '07t1m6jg', 'toqhmnj2',
                    '4ex2rrxj', 'bjft5u4n', 'vmac4n3w', 'fa4qyhqb', 'y4mw2sz0']


class WandbPandasInterface:
    def __init__(self, project_entity, project_name, base_data_path):
        self.project_entity = project_entity
        self.project_name = project_name

        self.base_data_path = Path(base_data_path) / 'wandb_run_data'
        self.run_data_path = self.base_data_path / f'{project_entity}_{project_name}'

        self.run_data_path.mkdir(parents=True, exist_ok=True)

        self.metadata_file = self.run_data_path / 'run_metadata.pkl'

        if self.metadata_file.exists():
            self.run_metadata = pd.read_pickle(self.metadata_file)
        else:
            self.run_metadata = pd.DataFrame(columns=["run_id"]).set_index("run_id", drop=False)

    @staticmethod
    def parse_data_type(data_type):
        if '.' in data_type:
            return data_type.split('.', 1)
        else:
            return '_step', data_type  # Default to '_step' if no base_key

    def get_file_path(self, run_id, base_key):
        return self.run_data_path / f"{run_id}_{base_key}_data.pkl"

    def check_missing_columns(self, run_data, required_columns):
        missing_columns = [col for col in required_columns if col not in run_data.columns]
        if missing_columns:
            raise ValueError(f"Missing columns: {missing_columns}")
        return missing_columns

    @staticmethod
    def build_filters(run_names, required_config_keys=None, only_finished=True, ignore_sweeps=True,
                      apply_blacklist=True,
                      additional_filters=None):
        # Build a filter that handles multiple run names
        filters = {"display_name": {"$in": run_names}}

        if required_config_keys:
            filters.update({f"config.{key}": {"$ne": None} for key in required_config_keys})
        if only_finished:
            filters["state"] = {"$eq": "finished"}
        if ignore_sweeps:
            filters["sweep"] = {"$eq": None}
        if apply_blacklist:
            filters.update({"name": {"$nin": RUN_ID_BLACKLIST}})
        if additional_filters:
            filters.update(additional_filters)
        return filters

    def update_metadata(self, run_name_or_names, required_config_keys=None, only_finished=True,
                        ignore_sweeps=True, apply_blacklist=True, additional_filters=None, force_update=False,
                        expected_max_count_per_name=5):
        # Ensure run_names is a list
        run_names = [run_name_or_names] if isinstance(run_name_or_names, str) else run_name_or_names

        # Build a single filter for multiple run names
        filters = self.build_filters(run_names=run_names, required_config_keys=required_config_keys,
                                     only_finished=only_finished, ignore_sweeps=ignore_sweeps,
                                     apply_blacklist=apply_blacklist,
                                     additional_filters=additional_filters)

        # Fetch runs with a single API call
        runs = api.runs(f"{self.project_entity}/{self.project_name}", filters=filters)

        expected_max_count = expected_max_count_per_name * len(run_names)
        if len(runs) > expected_max_count:
            warnings.warn(f"More runs than expected, found {len(runs)} and expected {expected_max_count}.")
            return

        new_rows = []
        for run in runs:
            run_id = run.id
            if run_id in self.run_metadata['run_id'].values and not force_update:
                continue

            metadata = {
                "run_id": run_id,
                "display_name": run.display_name,
                "state": run.state,
                "sweep": run.sweep,
            }

            for config_key, config_value in run.config.items():
                metadata[f"config.{config_key}"] = config_value

            new_rows.append(metadata)

        if new_rows:
            new_df = pd.DataFrame(new_rows).set_index("run_id", drop=False)
            self.run_metadata = pd.concat([self.run_metadata, new_df], ignore_index=False)
            self.run_metadata = self.run_metadata[~self.run_metadata.index.duplicated(keep='last')]

            self.run_metadata.to_pickle(self.metadata_file)
            print(f"Metadata updated and saved to {self.metadata_file}")

    def get_run_ids_by_name(self, run_name):
        run_ids = self.run_metadata[self.run_metadata['display_name'] == run_name]['run_id'].tolist()
        if not run_ids:
            raise ValueError(f"No runs found for run_name '{run_name}'.")
        return run_ids

    def update_run_data_by_name(self, run_name_or_names, data_type_or_types, force_update=False):
        run_names = [run_name_or_names] if isinstance(run_name_or_names, str) else run_name_or_names

        for run_name in run_names:
            run_ids = self.get_run_ids_by_name(run_name)
            self.update_run_data_by_id(run_ids, data_type_or_types, force_update)

    def get_wandb_run_data(self, run_id, modify_for_backwards_compatibility=True):
        run = api.run(f"{self.project_entity}/{self.project_name}/{run_id}")
        # wandb_run_data = pd.DataFrame(run.scan_history())

        # data = list(tqdm(run.scan_history(), desc="Loading history"))
        # wandb_run_data = pd.DataFrame(data)

        # Try fast method
        wandb_run_data = run.history(pandas=True, keys=None, samples=100000)
        if len(wandb_run_data) >= 100000:
            print("Hit 100k row limit, falling back to scan_history()...")
            data = list(tqdm(run.scan_history(), desc="Loading history"))
            wandb_run_data = pd.DataFrame(data)

        if modify_for_backwards_compatibility:
            if 'epoch' in wandb_run_data.columns and wandb_run_data.at[0, 'epoch'] != 0:
                wandb_run_data.at[0, 'epoch'] = 0

            renamed_data_types = {'test_error': 'top1_test_error',
                                  'best_test_error': 'best_top1_test_error',
                                  'best_test_error_epoch': 'best_top1_test_error_epoch',
                                  'batch_idx': 'batch_index',
                                  'global_grad_angle': 'global_bp_angle'}
            for old_name, new_name in renamed_data_types.items():
                if old_name in wandb_run_data.columns and new_name not in wandb_run_data.columns:
                    wandb_run_data[new_name] = wandb_run_data[old_name]

            # Dalean model specific
            if 'batch_index' in wandb_run_data.columns and 'dataset' not in run.config:
                run.config['dataset'] = 'mnist'
                run.config['use_validation'] = True

            # RL model specific
            if 'episode' in wandb_run_data.columns and 'avg_test_score' in wandb_run_data.columns:
                wandb_run_data['log_episode'] = wandb_run_data['episode'].where(
                    wandb_run_data['avg_test_score'].notna()
                )

        if 'epoch' in wandb_run_data.columns:
            wandb_run_data['epoch_current'] = wandb_run_data['epoch'].bfill()

            if 'batch_index' in wandb_run_data.columns and run.config['dataset'] in ['mnist', 'cifar10']:
                batches_per_epoch = compute_batches_per_epoch(run.config['dataset'], run.config['use_validation'],
                                                              run.config['batch_size'])
                completed_epochs = wandb_run_data['epoch_current']-1
                wandb_run_data['overall_batch_index'] = completed_epochs * batches_per_epoch + wandb_run_data['batch_index']

        return wandb_run_data

    def update_run_data_by_id(self, run_id_or_ids, data_type_or_types, force_update=False):
        run_ids = [run_id_or_ids] if isinstance(run_id_or_ids, str) else run_id_or_ids
        data_types = [data_type_or_types] if isinstance(data_type_or_types, str) else data_type_or_types

        base_key_map = {}
        for data_type in data_types:
            base_key, sub_data_type = self.parse_data_type(data_type)

            if base_key not in base_key_map:
                base_key_map[base_key] = []
            base_key_map[base_key].append(sub_data_type)

        for run_id in run_ids:
            run_data_files = {
                base_key: self.get_file_path(run_id, base_key)
                for base_key in base_key_map
            }

            missing_data_types = {base_key: set(sub_data_types) for base_key, sub_data_types in base_key_map.items()}
            for base_key, file_path in run_data_files.items():
                if file_path.exists():
                    run_data = pd.read_pickle(file_path)
                    # Find missing sub_data_types for this base_key
                    missing_data_types[base_key] = {
                        sub_data_type for sub_data_type in base_key_map[base_key]
                        if f"{base_key}.{sub_data_type}" not in run_data.columns
                    }
                else:
                    missing_data_types[base_key] = set(base_key_map[base_key])

            if all(len(missing) == 0 for missing in missing_data_types.values()) and not force_update:
                continue

            wandb_run_data = self.get_wandb_run_data(run_id)

            for base_key, file_path in run_data_files.items():
                # Prepare or load existing data file
                if file_path.exists():
                    base_key_data = pd.read_pickle(file_path)
                else:
                    base_key_data = pd.DataFrame()

                # Get missing sub_data_types for this base_key
                missing_sub_data_types = missing_data_types[base_key]
                if not missing_sub_data_types:
                    continue

                # Filter non-NaN base_key values and add base_key column if missing
                if base_key in wandb_run_data.columns:
                    filtered_data = wandb_run_data[wandb_run_data[base_key].notna()]
                    if base_key not in base_key_data.columns:
                        base_key_data[base_key] = filtered_data[base_key]
                else:
                    raise KeyError(f"{base_key} not found in wandb data for run {run_id}")

                for sub_data_type in missing_sub_data_types:
                    if sub_data_type in filtered_data.columns:
                        base_key_data[f"{base_key}.{sub_data_type}"] = filtered_data[sub_data_type]
                    else:
                        print(f"sub_data_type {sub_data_type} not found in {filtered_data.columns}")

                base_key_data.to_pickle(file_path)
                print(f"Updated {file_path} for run_id '{run_id}'.")

    def get_run_data_by_id(self, run_id, data_types):
        # Allow single string for data_type for backward compatibility
        if isinstance(data_types, str):
            data_types = [data_types]

        # Extract base keys and sub-data types for all data types
        base_keys = set()
        all_required_columns = []
        for data_type in data_types:
            base_key, _ = self.parse_data_type(data_type)
            base_keys.add(base_key)
            all_required_columns.append(data_type)

        # Check if there is only one unique base_key
        if len(base_keys) != 1:
            raise ValueError(f"Multiple base keys detected: {base_keys}. Expected only one.")

        # Construct file path
        base_key = base_keys.pop()  # Extract the single unique base_key
        file_path = self.get_file_path(run_id, base_key)
        if not file_path.exists():
            raise FileNotFoundError(f"Data file '{file_path}' not found for run_id '{run_id}'.")

        # Load data and check for columns
        run_data = pd.read_pickle(file_path)

        # Ensure all required columns exist
        required_columns = [base_key] + all_required_columns
        self.check_missing_columns(run_data, required_columns)

        # Return DataFrame with base_key and requested data_types
        return run_data[required_columns]

    def get_run_data_by_name(self, run_name, data_types, sort_by=None):
        # Allow single string for data_type for backward compatibility
        if isinstance(data_types, str):
            data_types = [data_types]

        # Get all run_ids for the given run_name
        run_ids = self.get_run_ids_by_name(run_name)
        all_data = []

        # Extract base keys and check consistency
        base_keys = set()
        for data_type in data_types:
            base_key, _ = self.parse_data_type(data_type)
            base_keys.add(base_key)

        # Ensure only one base_key is used
        if len(base_keys) != 1:
            raise ValueError(f"Multiple base keys detected: {base_keys}. Expected only one.")
        base_key = base_keys.pop()  # Extract the single unique base_key

        # Fetch data for each run_id
        for run_id in run_ids:
            run_data = self.get_run_data_by_id(run_id, data_types)
            run_data['run_id'] = run_id

            if "config.seed" in self.run_metadata.columns:
                seed_value = self.run_metadata.loc[run_id, "config.seed"]
                if pd.notna(seed_value):
                    run_data['seed'] = seed_value

            all_data.append(run_data)

        # Combine all data into a single DataFrame
        combined_data = pd.concat(all_data)

        if sort_by:
            if isinstance(sort_by, str):
                sort_by = [sort_by]
            combined_data = combined_data.sort_values(by=sort_by)
        elif base_key in combined_data.columns:
            combined_data = combined_data.sort_values(by=base_key)

        # Return the clean DataFrame with `base_key` as a normal column
        return combined_data

    # def get_run_data_by_id(self, run_id, data_type):
    #     base_key, _ = self.parse_data_type(data_type)
    #
    #     # Construct file path
    #     file_path = self.get_file_path(run_id, base_key)
    #     if not os.path.isfile(file_path):
    #         raise FileNotFoundError(f"Data file '{file_path}' not found for run_id '{run_id}'.")
    #
    #     # Load data and check for columns
    #     run_data = pd.read_pickle(file_path)
    #
    #     # Ensure both base_key and sub_data_type columns exist
    #     required_columns = [base_key, data_type]
    #     self.check_missing_columns(run_data, required_columns)
    #
    #     # Return both base_key and sub_data_type columns
    #     return run_data[required_columns]
    #
    # def get_run_data_by_name(self, run_name, data_type):
    #     # Get all run_ids for the given run_name
    #     run_ids = self.get_run_ids_by_name(run_name)
    #     all_data = []
    #
    #     base_key, sub_data_type = self.parse_data_type(data_type)
    #
    #     # Iterate over run_ids and fetch data
    #     for run_id in run_ids:
    #         run_data = self.get_run_data_by_id(run_id, data_type)
    #         run_data['run_id'] = run_id  # Keep run_id for traceability
    #         all_data.append(run_data)
    #
    #     # Combine all data into a single DataFrame
    #     combined_data = pd.concat(all_data)
    #
    #     # Sort by `epoch` if it exists as a column
    #     if base_key in combined_data.columns:
    #         combined_data = combined_data.sort_values(by=base_key)
    #
    #     # Return the clean DataFrame with `epoch` as a normal column
    #     return combined_data

    # def get_run_ids(self, run_name, required_config_keys=None, only_finished=True, ignore_sweeps=True, additional_filters=None):
    #     filters = {}
    #     # filters.update({"config.run_name": run_name})
    #     filters.update({"display_name": run_name})
    #
    #     if required_config_keys:
    #         for required_config_key in required_config_keys:
    #             filters.update({f"config.{required_config_key}": {"$ne": None}})
    #
    #     if only_finished: filters.update({"state": {"$eq": "finished"}})
    #     if ignore_sweeps: filters.update({"sweep": {"$eq": None}})
    #     if additional_filters: filters.update(additional_filters)
    #
    #     runs = api.runs(f"{self.project_entity}/{self.project_name}", filters=filters)
    #     run_ids = [run.id for run in runs]
    #
    #     return run_ids

    # def download_wandb_data(self, run_ids, data_types):
    #     if isinstance(run_ids, str):
    #         run_ids = [run_ids]
    #
    #     # data_type_dict = get_data_type_dict(data_type_list)
    #
    #     for run_id in run_ids:
    #         run = api.run(f"{self.project_entity}/{self.project_name}/{run_id}")
    #         assert run.id == run_id
    #
    #         name = run.name
    #         config = run.config
    #         summary = run.summary._json_dict
    #
    #         assert len(set.intersection(set(config.keys()), set(summary.keys()))) == 0
    #
    #         run_data = RunData(run_id, name, config, summary)
    #         run_data.update_data_type_dict(data_types)
    #
    #         scan_history = run.scan_history()
    #         data = pd.DataFrame(scan_history)
    #
    #         run_data.update_data(data)

# if __name__ == '__main__':
#     interface = WandbPandasInterface('burstyboys', 'burstccn')
#     existing_run_ids = ['k0tvuq7a', 'zzu4bn6t', '4bgiyekk', '7gqdb356', '9oo6yr3l', '7dy9lgbv']
#     run_name = 'mnist_edn_fa_sgds'
#     full_run_step_count = 1376
#     error_threshold = 9.0
#
#     run_ids = interface.get_run_ids(run_name=run_name, required_config_keys=['perform_batch_evaluation'])
#     interface.download_wandb_data(run_ids, data_types=['epoch.top1_test_error'])
#
#     # run_ids = interface.get_run_ids(lambda row: row['run_id'] in existing_run_ids and row['name'] == run_name and row['_step'] == full_run_step_count and row['batch_val_error'] <= error_threshold, nan_filter_keys=['perform_batch_evaluation'], )
#     # run_details = interface.get_run_details(run_ids)
#
#     # run_ids = interface.get_run_ids()
#     interface.update_run_data(run_ids, run_data_type='epochs', run_data_keys=['top1_val_error'])
#
#     run_data_grouped = interface.get_run_data(run_ids, columns=['run_id', 'seed', 'epochs.epoch', 'epochs.top1_val_error'], group_by_column='run_id')
#     # run_data2 = interface.get_run_data(run_ids.iloc[1], columns=['epochs.epoch', 'epochs.top1_val_error'])
#     # run_data3 = interface.get_run_data(run_ids.iloc[2], columns=['epochs.epoch', 'epochs.top1_val_error'])
#
#     for run_id, run_id_seed_data in run_data_grouped:
#         print(run_id)
#
#     print(len(run_ids))
