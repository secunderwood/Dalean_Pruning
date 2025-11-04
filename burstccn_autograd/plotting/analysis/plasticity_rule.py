import numpy as np
import pandas as pd

from plotting.analysis.results_store_base import ResultsStore, file_cache_decorator


class PlasticityRuleResultsStore(ResultsStore):
    def __init__(self):
        super().__init__(cache_path='plasticity_rule_results_cache.pkl')

    @file_cache_decorator()
    def calculate_plasticity_rule_results(self, rate_start=1.0, rate_stop=80.0, rate_steps=100, duration=100.0, alpha=1.0, seeds=2):
        poisson_rates = np.linspace(rate_start, rate_stop, rate_steps)

        all_weight_changes = []

        all_event_rates = []
        all_burst_rates = []
        all_single_spike_rates = []
        all_burst_probabilites = []

        for seed in range(seeds):
            time = 0
            weight_changes = []

            event_counts = []
            burst_counts = []
            single_spike_counts = []
            for rate in poisson_rates:
                spike_number = int(rate * duration)
                isis = np.random.exponential(1.0 / rate, spike_number)

                spike_times = []
                event_times = []
                burst_times = []
                single_spike_times = []

                total_weight_change = 0.0
                eta = 0.00001 * alpha
                in_burst = False
                for isi in isis:
                    time += isi

                    if isi > 0.016:
                        in_burst = False
                        event_times.append(time)
                        single_spike_times.append(time)
                        total_weight_change -= eta * 0.5 * rate
                    elif not in_burst:
                        in_burst = True
                        burst_times.append(time)
                        if len(single_spike_times) != 0:
                            single_spike_times.pop()
                        total_weight_change += eta * rate

                    spike_times.append(time)

                weight_changes.append(total_weight_change)

                event_counts.append(len(event_times))
                burst_counts.append(len(burst_times))
                single_spike_counts.append(len(single_spike_times))

            all_event_rates.append(np.array(event_counts) / duration)
            all_burst_rates.append(np.array(burst_counts) / duration)
            all_single_spike_rates.append(np.array(single_spike_counts) / duration)
            all_burst_probabilites.append(np.array(burst_counts) / np.array(event_counts))
            all_weight_changes.append(weight_changes)

        return {"poisson_rate": poisson_rates,
                "event_rate": all_event_rates[0],
                "burst_rate": all_burst_rates[0],
                "single_spike_rate": all_single_spike_rates[0],
                "burst_probability": all_burst_probabilites[0],
                "delta_W": all_weight_changes[0]
                }

    def get_data(self, data_id):
        data = self.calculate_plasticity_rule_results()
        return data[data_id]