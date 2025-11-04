from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.ann_base import BaseANN
from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.layers.ann_layers import ANNOutputLayer, ANNHiddenLayer


class FullyConnectedANN(FullyConnectedNetworkBase, BaseANN, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        self._init_parameters()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        return ANNHiddenLayer(in_features, out_features, next_features, **self.hidden_layer_kwargs)

    def _create_output_layer(self, in_features, out_features):
        return ANNOutputLayer(in_features, out_features, **self.output_layer_kwargs)

    def _init_Y_parameters(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                if self.Y_mode in ["sym_W", "tied_W"]:
                    layer.Y_weight.copy_(next_layer.W_weight)
                elif self.Y_mode == "random_init":
                    # nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
                    nn.init.xavier_normal_(layer.Y_weight, gain=self.W_scale * self.Y_scale)

    def apply_weight_constraints(self):
        if self.Y_mode == 'tied_W':
            with torch.no_grad():
                layers = self.get_layers()
                for layer, next_layer in zip(layers[:-1], layers[1:]):
                        layer.Y_weight.copy_(next_layer.W_weight.detach())