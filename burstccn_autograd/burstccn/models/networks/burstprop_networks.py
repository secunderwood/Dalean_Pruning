from pathlib import Path

from omegaconf import DictConfig

import torch
import torch.nn as nn

from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.burstprop_base import BaseBurstprop
from burstccn.models.networks.layers.burstprop_layers import BurstpropHiddenLayer, BurstpropOutputLayer


class FullyConnectedBurstprop(FullyConnectedNetworkBase, BaseBurstprop, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        self._init_parameters()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        return BurstpropHiddenLayer(in_features, out_features, next_features, **self.hidden_layer_kwargs)

    def _create_output_layer(self, in_features, out_features):
        return BurstpropOutputLayer(in_features, out_features, **self.output_layer_kwargs)

    # def forward(self, x, forward_noise=None):
    #     # x = x.double()
    #     x = x.view(x.size()[0], -1)
    #
    #     for layer in self.get_layers():
    #         x = layer.forward(x, forward_noise=forward_noise)
    #
    #     return x

    def _init_Y_parameters(self):
        if self.Y_mode in ["sym_W", "tied_W"]:
            self._init_Y_parameters_sym()
        elif self.Y_mode == 'random_init':
            self._init_Y_parameters_random()
        elif self.Y_mode == 'load_init':
            self._load_parameters('Y', self.Y_load_file)

    def _init_Y_parameters_sym(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                layer.Y_weight.copy_(next_layer.W_weight)

    def _init_Y_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                # nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
                nn.init.xavier_normal_(layer.Y_weight, gain=self.W_scale * self.Y_scale)

    def _init_rec_parameters(self):
        if self.rec_mode == "random_init":
            self._init_rec_parameters_random()
        elif self.rec_mode == "load_init":
            self._load_parameters('rec', self.rec_load_file)

    def _init_rec_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                nn.init.normal_(layer.rec_weight, 0, self.rec_scale)

    # def _load_rec_weights(self):
    #     model_path = Path("saved_models") / self.rec_load_file
    #     print(f"Loading rec weights from: {model_path}")
    #
    #     # 1. Load state_dict from file
    #     loaded_state_dict = torch.load(model_path, map_location='cpu')
    #
    #     # 2. Identify rec weights and biases in this model
    #     layers = self.get_layers()
    #     rec_weights = [layer.rec_weight for layer in layers if hasattr(layer, 'rec_weight') and layer.rec_weight is not None]
    #     rec_weight_params = set(id(p) for p in rec_weights)
    #     param_name_map = dict(self.named_parameters())
    #
    #     rec_weight_names = [n for n, p in param_name_map.items() if id(p) in rec_weight_params]
    #
    #     # 4. Filter loaded state_dict to rec weights
    #     filtered_state_dict = {
    #         n: loaded_state_dict[n]
    #         for n in rec_weight_names
    #         if n in loaded_state_dict
    #     }
    #
    #     print(f"Loading parameters: {list(filtered_state_dict.keys())}")
    #
    #     # 5. Load them into the model
    #     self.load_state_dict(filtered_state_dict, strict=False)

    def apply_weight_constraints(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                if self.Y_mode == 'tied_W':
                    layer.Y_weight.copy_(next_layer.W_weight.detach())