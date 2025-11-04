from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional

import torch
from omegaconf import DictConfig

from torch import nn

from burstccn.optimisers import CombinedOptimiser


class NetworkBase(nn.Module, ABC):
    optimiser_info: Dict[str, Optional[DictConfig]]

    def __init__(self):
        super().__init__()
        pass
        # self.loggable_state_types = set()

    @abstractmethod
    def get_layers(self):
        pass

    def get_dtype(self):
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return torch.float32

    def get_parameters(self, parameter_name, exclude_layers=None):
        exclude_layers = exclude_layers or []
        parameters = []
        layers = self.get_layers()
        for i, layer in enumerate(layers):
            if i in exclude_layers:
                continue
            param = getattr(layer, parameter_name, None)
            if param is not None:
                parameters.append(param)

        return parameters

    def create_optimiser(self):
        return CombinedOptimiser([
            self._create_sub_optimiser(param_prefix, cfg)
            for param_prefix, cfg in self.optimiser_info.items()
            if cfg is not None
        ])

    def _create_sub_optimiser(self, param_prefix, cfg):
        fixed_layers = getattr(cfg, "fixed_layers", None)
        weight_params = self.get_parameters(f"{param_prefix}_weight", exclude_layers=fixed_layers)
        bias_params = self.get_parameters(f"{param_prefix}_bias", exclude_layers=fixed_layers)

        if not weight_params and not weight_params:
            return None

        if "type" not in cfg:
            raise ValueError("optimiser_config must include 'type' ('sgd' or 'adam').")

        param_groups = []
        if weight_params:
            param_groups.append({
                "params": weight_params,
                "weight_decay": cfg.weight_decay
            })
        if bias_params:
            param_groups.append({
                "params": bias_params,
                "weight_decay": 0.0
            })

        if cfg.type == "sgd":
            momentum = getattr(cfg, "momentum", 0.0)
            return torch.optim.SGD(param_groups, lr=cfg.lr, momentum=momentum)
        elif cfg.type == "adam":
            return torch.optim.Adam(param_groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
        else:
            raise ValueError(f"Unsupported optimiser type: {cfg.type}")

    def backward_bp(self, target):
        layers = self.get_layers()
        delta_bp = layers[-1].backward_bp(target)
        for layer in layers[-2::-1]:
            delta_bp = layer.backward_bp(delta_bp)

    def backward_fa(self, target):
        layers = self.get_layers()
        next_delta_fa = layers[-1].backward_fa(target)
        for layer in layers[-2::-1]:
            next_delta_fa = layer.backward_fa(next_delta_fa)

    def zero_grad_bp(self):
        layers = self.get_layers()
        for layer in layers:
            if hasattr(layer, 'W_weight'): layer.W_weight.grad_bp = None
            if hasattr(layer, 'W_bias'): layer.W_bias.grad_bp = None

    def zero_grad_fa(self):
        layers = self.get_layers()
        for layer in layers:
            if hasattr(layer, 'W_weight'): layer.W_weight.grad_fa = None
            if hasattr(layer, 'W_bias'): layer.W_bias.grad_fa = None


class AutogradNetwork(NetworkBase, ABC):
    def set_store_grad_bp(self, store_grad_bp):
        layers = self.get_layers()
        for layer in layers:
            layer.store_grad_bp = store_grad_bp


class ManualGradNetwork(NetworkBase, ABC):
    pass


class FullyConnectedNetworkBase(NetworkBase, ABC):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.n_inputs = cfg.n_inputs
        self.n_outputs = cfg.n_outputs
        self.n_hidden_layers = cfg.n_hidden_layers
        self.n_hidden_units = cfg.n_hidden_units
        self.classification_layers = nn.ModuleList()
        self._build_layers()

    def _build_layers(self):
        layer_sizes = [self.n_inputs] + [self.n_hidden_units] * self.n_hidden_layers + [self.n_outputs]

        # Build hidden layers only (exclude last layer which is for output)
        for layer_index in range(len(layer_sizes) - 2):
            in_size = layer_sizes[layer_index]
            out_size = layer_sizes[layer_index + 1]
            next_size = layer_sizes[layer_index + 2]
            self.classification_layers.append(self._create_hidden_layer(in_size, out_size, next_size,
                                                                        layer_index=layer_index))

        self.classification_layers.append(self._create_output_layer(layer_sizes[-2], self.n_outputs))

    def get_layers(self):
        return self.classification_layers

    def get_layer(self, layer_index):
        return self.classification_layers[layer_index]

    def get_named_layers(self):
        layers = self.get_layers()
        hidden_layers = [(f"hidden{i}", layer) for i, layer in enumerate(layers[:-1])]
        return hidden_layers + [("output", layers[-1])]

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        raise NotImplementedError

    def _create_output_layer(self, in_features, out_features):
        raise NotImplementedError

    def _load_parameters(self, param_prefix, model_filename):
        model_path = Path("saved_models") / model_filename
        loaded_state_dict = torch.load(model_path, map_location='cpu')

        weight_params = self.get_parameters(f"{param_prefix}_weight")
        bias_params = self.get_parameters(f"{param_prefix}_bias")

        param_ids = set(id(p) for p in weight_params + bias_params)

        param_name_map = dict(self.named_parameters())
        param_names = [n for n, p in param_name_map.items() if id(p) in param_ids]

        filtered_state_dict = {
            n: loaded_state_dict[n]
            for n in param_names
            if n in loaded_state_dict
        }

        # Error check for missing parameters
        missing = [n for n in param_names if n not in loaded_state_dict]
        if missing:
            raise KeyError(
                f"Missing parameters in {model_path}: {missing} "
                f"(found: {list(filtered_state_dict.keys())})"
            )

        print(f"Loading parameters: {list(filtered_state_dict.keys())} from {model_path}")
        self.load_state_dict(filtered_state_dict, strict=False)

    def _init_W_parameters(self):
        if self.W_mode == 'random_init':
            self._init_W_parameters_random()
        elif self.W_mode == 'load_init':
            self._load_parameters('W', self.W_load_file)
        else:
            raise ValueError('Unknown weight mode: ' + self.W_mode)

    def _init_W_parameters_random(self):
        layers = self.get_layers()
        for layer_index, layer in enumerate(layers):
            if layer.activation_function == 'sigmoid':
                nn.init.xavier_normal_(layer.W_weight, gain=self.W_scale)
                nn.init.constant_(layer.W_bias, 0)
            elif layer.activation_function == 'relu':
                nn.init.kaiming_normal_(layer.W_weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(layer.W_bias, 0)
            elif layer.activation_function == 'softmax':
                nn.init.xavier_normal_(layer.W_weight, gain=self.W_scale)
                nn.init.constant_(layer.W_bias, 0)
            else:
                raise NotImplementedError(layer.activation_function)

    def forward(self, x, forward_noise=None):
        x = x.to(self.get_dtype())
        x = x.view(x.size()[0], -1)

        for layer in self.get_layers():
            x = layer.forward(x, forward_noise=forward_noise)

        return x