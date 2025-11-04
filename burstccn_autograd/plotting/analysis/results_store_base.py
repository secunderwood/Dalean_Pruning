import functools
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


class PandasFileCache:
    def __init__(self, cache_filename):
        self.cache_path = Path(__file__).parent / 'results_caches' / cache_filename
        if self.cache_path.exists():
            with self.cache_path.open('rb') as f:
                self._cache = pickle.load(f)
        else:
            self._cache = {}

    def get(self, key):
        return self._cache.get(key)

    def set(self, key, value):
        self._cache[key] = value
        with open(self.cache_path, 'wb') as f:
            pickle.dump(self._cache, f)

    def clear(self):
        """Remove all cached data and optionally delete file."""
        self._cache = {}
        try:
            self.cache_path.unlink()
        except FileNotFoundError:
            pass


def make_hashable(obj):
    """Recursively convert unhashable types (lists, dicts, sets) to hashable equivalents."""
    if isinstance(obj, (tuple, list)):
        return tuple(make_hashable(x) for x in obj)
    elif isinstance(obj, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
    elif isinstance(obj, set):
        return frozenset(make_hashable(x) for x in obj)
    elif isinstance(obj, np.ndarray):
        return (obj.dtype.str, obj.shape, obj.tobytes())
    else:
        return obj  # Assume hashable


def file_cache_decorator(cache_attr='cache', cache_overwrite_attr='cache_overwrite'):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            # Build a key from plot_type, function name, positional arguments, and keyword arguments.
            # The idea: (plot_type, method_name, args, sorted_kwargs).
            # The sorting/tuple/frozenset ensures the key is hashable and consistent.
            # Convert args and kwargs to hashable form
            key_args = make_hashable(args)
            key_kwargs = make_hashable(kwargs)
            key = (func.__name__, key_args, key_kwargs)

            # Get cache (e.g. self.cache)
            cache = getattr(self, cache_attr)
            cache_overwrite = getattr(self, cache_overwrite_attr)

            # Check cache
            cached_result = cache.get(key)
            # cached_result = None
            if cached_result is not None:
                return cached_result

            # If not found, compute and store
            result = func(self, *args, **kwargs)
            cache.set(key, result)
            return result

        return wrapper

    return decorator


class ResultsStore:
    def __init__(self, cache_path, cache_overwrite=False):
        self.cache = PandasFileCache(cache_path)
        self.cache_overwrite = cache_overwrite

        self.plot_metadata = self._generate_plot_metadata()

    def _generate_plot_metadata(self):
        self.plot_metadata = pd.DataFrame([{"run_name": "default"}])

    def get_run_name(self, **kwargs):
        run_filter = pd.Series(True, index=self.plot_metadata.index)

        # Apply all key-value filters
        for key, value in kwargs.items():
            if key not in self.plot_metadata.columns:
                raise ValueError(f"Invalid metadata key: {key}")
            run_filter &= self.plot_metadata[key] == value

        matching = self.plot_metadata.loc[run_filter, 'run_name']

        if matching.empty:
            raise ValueError(f"No run found matching filters: {kwargs}")

        return matching.squeeze()

    def get_all_run_names(self):
        return self.plot_metadata['run_name'].tolist()


class WandbResultsStore(ResultsStore):
    def __init__(self, wandb_interface, required_data, cache_path, cache_overwrite=False, update_all_wandb_data=True):
        super().__init__(cache_path, cache_overwrite=cache_overwrite)
        self.wandb_interface = wandb_interface
        self.required_data = required_data

        if update_all_wandb_data: self.update_wandb_data()

    def update_wandb_data(self, required_config_keys=None, only_finished=True, ignore_sweeps=True, apply_blacklist=True,
                          additional_filters=None, **kwargs):
        # Start with a filter of all True
        run_filter = pd.Series(True, index=self.plot_metadata.index)

        # Apply all key-value filters
        for key, value in kwargs.items():
            if key not in self.plot_metadata.columns:
                raise ValueError(f"Invalid metadata key: {key}")
            run_filter &= self.plot_metadata[key] == value

        matching_run_names = self.plot_metadata.loc[run_filter, 'run_name'].tolist()
        self.wandb_interface.update_metadata(matching_run_names, required_config_keys=required_config_keys,
                                             only_finished=only_finished, ignore_sweeps=ignore_sweeps,
                                             apply_blacklist=apply_blacklist, additional_filters=additional_filters)

        self.wandb_interface.update_run_data_by_name(matching_run_names, self.required_data)