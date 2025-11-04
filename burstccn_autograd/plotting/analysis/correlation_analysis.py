from pathlib import Path
import numpy as np
from scipy.stats import pearsonr


class CorrelationAnalysisResultsStore:
    def __init__(self, base_path=None, run_name=None):
        self.base_path = Path(base_path or r"C:\Users\willg\PycharmProjects\burstccn\plotting\analysis\activity_data_correlation")
        self.run_name = run_name or "mnist_burstccn_4h_sym_correlation_analysis_fully_connect_seed1"

        self.layer_names = ['fc1', 'fc2', 'fc3', 'fc4']
        self.display_names = {'fc1': 'Layer 1', 'fc2': 'Layer 2', 'fc3': 'Layer 3', 'fc4': 'Layer 4'}

    def load_data(self, layer_name, epoch, data_type):
        file_path = self.base_path / self.run_name / f"{layer_name}_{data_type}_{epoch}.npy"
        return np.load(file_path, allow_pickle=True)

    def get_valid_mask(self, event_rates, burst_rates, apical_potentials, min_event=0.0, max_event=1.0, max_apical_corr=np.inf):
        mean_event = event_rates.mean(axis=0)
        valid = (mean_event >= min_event) & (mean_event <= max_event)

        burst_prob = (burst_rates / (event_rates + 1e-8)).mean(axis=0)
        valid &= (burst_prob >= 0.0) & (burst_prob <= 1.0)

        apical_corr = np.array([pearsonr(event_rates[:, i], apical_potentials[:, i])[0] for i in range(event_rates.shape[1])])
        valid &= np.abs(apical_corr) <= max_apical_corr

        return valid

    def analyze_layer(self, layer_index, epoch, quantity1, quantity2, target_quantity):
        layer = self.layer_names[layer_index]
        if layer_index + 1 >= len(self.layer_names):
            raise IndexError("Layer index too high for analysis with next-layer quantities.")

        event_rates = self.load_data(layer, epoch, 'event_rates')
        burst_rates = self.load_data(layer, epoch, 'burst_rates')
        apical_potentials = self.load_data(layer, epoch, 'apical_potentials')

        valid = self.get_valid_mask(event_rates, burst_rates, apical_potentials)

        q1 = self.load_data(layer, epoch, quantity1)[:, valid]

        if quantity2 == "mean_curr_layer_event_rates":
            mean_vals = np.mean(event_rates, axis=1, keepdims=True)
            q2 = np.tile(mean_vals, (1, np.sum(valid)))
        elif quantity2 == "mean_curr_layer_burst_rates":
            mean_vals = np.mean(burst_rates, axis=1, keepdims=True)
            q2 = np.tile(mean_vals, (1, np.sum(valid)))
        else:
            q2 = self.load_data(layer, epoch, quantity2)[:, valid]

        if target_quantity == "total_absolute_delta_Ws":
            delta_W = self.load_data(layer, epoch, "delta_W_weights")[:, valid]
            target_vals = np.sum(np.abs(delta_W), axis=0)
        else:
            target = self.load_data(layer, epoch, target_quantity)[:, valid]
            target_vals = np.sum(np.abs(target), axis=0)

        correlations = np.array([pearsonr(q1[:, i], q2[:, i])[0] for i in range(q1.shape[1])])
        return correlations, target_vals

    def analyze_all(self, epoch, quantity1, quantity2, target_quantity, layer_range=None):
        results = []
        if layer_range is None:
            layer_range = range(1, len(self.layer_names) - 1)

        for idx in layer_range:
            try:
                corr, target = self.analyze_layer(idx, epoch, quantity1, quantity2, target_quantity)
                results.append({
                    "layer": self.layer_names[idx],
                    "display": self.display_names[self.layer_names[idx]],
                    "correlations": corr,
                    "targets": target,
                })
            except Exception as e:
                print(f"Error analyzing layer {self.layer_names[idx]}: {e}")
                continue
        return results