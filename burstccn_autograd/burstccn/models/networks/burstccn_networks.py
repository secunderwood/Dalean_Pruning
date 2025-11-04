from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.burstccn_base import BaseBurstCCN
from burstccn.models.networks.layers.burstccn_layers import BurstCCNHiddenLayer, BurstCCNOutputLayer


class FullyConnectedBurstCCN(FullyConnectedNetworkBase, BaseBurstCCN, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        self._init_parameters()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        return BurstCCNHiddenLayer(in_features, out_features, next_features, **self.hidden_layer_kwargs)

    def _create_output_layer(self, in_features, out_features):
        return BurstCCNOutputLayer(in_features, out_features, **self.output_layer_kwargs)

    def _init_Q_Y_parameters(self):
        # First pass without cross-dependencies
        if self.Q_mode in ["sym_W", "tied_W"]:
            self._init_Q_parameters_sym_W()
        elif self.Q_mode == 'random_init':
            self._init_Q_parameters_random()
        elif self.Q_mode == 'load_init':
            self._load_parameters('Q', self.Q_load_file)

        if self.Y_mode in ["sym_W", "tied_W"]:
            self._init_Y_parameters_sym_W()
        elif self.Y_mode == 'random_init':
            self._init_Y_parameters_random()
        elif self.Y_mode == 'load_init':
            self._load_parameters('Y', self.Y_load_file)

        # Second pass with cross-dependencies
        if self.Q_mode in ["sym_Y", "tied_Y"]:
            self._init_Q_parameters_sym_Y()
        if self.Y_mode in ["sym_Q", "tied_Q"]:
            self._init_Y_parameters_sym_Q()

    def _init_Q_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                # nn.init.normal_(layer.Q_weight, 0, self.Q_scale)
                nn.init.xavier_normal_(layer.Q_weight, gain=self.W_scale * self.Q_scale * next_layer.p_baseline)

    def _init_Q_parameters_sym_W(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                layer.Q_weight.copy_(-next_layer.W_weight * next_layer.p_baseline)

    def _init_Q_parameters_sym_Y(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer in layers[:-1]:
                layer.Q_weight.copy_(-layer.Y_weight * layer.p_baseline)

    def _init_Y_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                # nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
                nn.init.xavier_normal_(layer.Y_weight, gain=self.W_scale * self.Y_scale)

    def _init_Y_parameters_sym_W(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                layer.Y_weight.copy_(next_layer.W_weight)

    def _init_Y_parameters_sym_Q(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer in layers[:-1]:
                layer.Y_weight.copy_(-layer.Q_weight / layer.p_baseline)

        # with torch.no_grad():
        #     layers = self.get_layers()
        #     # First pass: initialize Q and Y without cross-dependencies
        #     for layer, next_layer in zip(layers[:-1], layers[1:]):
        #         if self.Q_mode in ["sym_W", "tied_W"]:
        #             layer.Q_weight.copy_(-next_layer.p_baseline * next_layer.W_weight)
        #         elif self.Q_mode == "random_init":
        #             nn.init.normal_(layer.Q_weight, 0, self.Q_scale)
        #
        #         if self.Y_mode in ["sym_W", "tied_W"]:
        #             layer.Y_weight.copy_(next_layer.W_weight)
        #         elif self.Y_mode == "random_init":
        #             nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
        #
        #             # if layer.Y_weight.shape[0] != 10:
        #             #     Y_to_SST, Y_from_SST = matrix_factorization(layer.Y_weight, 0.20)
        #             #     layer.Y_weight.data = Y_to_SST @ Y_from_SST
        #
        #     # Second pass: initialize Q and Y with cross-dependencies
        #     for layer in layers[:-1]:
        #         if self.Q_mode in ["sym_Y", "tied_Y"]:
        #             layer.Q_weight.copy_(-layer.Y_weight * layer.p_baseline)
        #
        #         if self.Y_mode in ["sym_Q", "tied_Q"]:
        #             layer.Y_weight.copy_(-layer.Q_weight / layer.p_baseline)

    def apply_weight_constraints(self):
        with torch.no_grad():
            layers = self.get_layers()

            for layer, next_layer in zip(layers[:-1], layers[1:]):
                if self.Q_mode == 'tied_W':
                    layer.Q_weight.copy_(-next_layer.p_baseline * next_layer.W_weight.detach())
                if self.Y_mode == 'tied_W':
                    layer.Y_weight.copy_(next_layer.W_weight.detach())

                if self.Q_mode == 'tied_Y':
                    layer.Q_weight.copy_(-layer.Y_weight.detach() * layer.p_baseline)
                if self.Y_mode == 'tied_Q':
                    layer.Y_weight.copy_(-layer.Q_weight.detach() / layer.p_baseline)