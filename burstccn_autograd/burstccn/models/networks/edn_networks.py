from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.edn_base import BaseEDN
from burstccn.models.networks.layers.edn_layers import EDNHiddenLayer, EDNOutputLayer, EDNIdealOutputLayer


class FullyConnectedEDN(FullyConnectedNetworkBase, BaseEDN, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        self._init_parameters()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        return EDNHiddenLayer(in_features, out_features, next_features, **self.hidden_layer_kwargs)

    def _create_output_layer(self, in_features, out_features):
        return EDNIdealOutputLayer(in_features, out_features, **self.output_layer_kwargs)

    # def forward(self, x, forward_noise=None):
    #     x = x.double()
    #     x = x.view(x.size()[0], -1)
    #
    #     for layer in self.get_layers():
    #         x = layer.forward(x, forward_noise=forward_noise)
    #
    #     return x

    # def _init_intn_parameters(self):
    #     with torch.no_grad():
    #         layers = self.get_layers()
    #         for layer, next_layer in zip(layers[:-1], layers[1:]):
    #             if self.pyr_intn_mode in ["sym_W", "tied_W"]:
    #                 layer.pyr_intn_weight.copy_(next_layer.W_weight)
    #                 layer.pyr_intn_bias.copy_(next_layer.W_bias)
    #             elif self.pyr_intn_mode == "random_init":
    #                 nn.init.normal_(layer.pyr_intn_weight, 0, self.pyr_intn_scale)
    #                 nn.init.constant_(layer.pyr_intn_bias, 0)
    #
    #             if self.Y_mode in ["sym_W", "tied_W"]:
    #                 layer.Y_weight.copy_(next_layer.W_weight)
    #             elif self.Y_mode == "random_init":
    #                 nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
    #
    #             if self.intn_pyr_mode in ["sym_Y", "tied_Y"]:
    #                 layer.intn_pyr_weight.copy_(layer.Y_weight)
    #             elif self.intn_pyr_mode == "random_init":
    #                 nn.init.normal_(layer.intn_pyr_weight, 0, self.intn_pyr_scale)

    def _init_Y_parameters(self):
        if self.Y_mode in ["sym_W", "tied_W"]:
            self._init_Y_parameters_sym_W()
        elif self.Y_mode == "random_init":
            self._init_Y_parameters_random()

    def _init_Y_parameters_sym_W(self):
        with torch.no_grad():
            for layer, next_layer in zip(self.get_layers()[:-1], self.get_layers()[1:]):
                layer.Y_weight.copy_(next_layer.W_weight)

    def _init_Y_parameters_random(self):
        with torch.no_grad():
            for layer in self.get_layers()[:-1]:
                # nn.init.normal_(layer.Y_weight, 0, self.Y_scale)
                nn.init.xavier_normal_(layer.Y_weight, gain=self.W_scale * self.Y_scale)

    def _init_intn_parameters(self):
        if self.pyr_intn_mode in ["sym_W", "tied_W"]:
            self._init_pyr_intn_parameters_sym_W()
        elif self.pyr_intn_mode == "random_init":
            self._init_pyr_intn_parameters_random()

        if self.intn_pyr_mode in ["sym_Y", "tied_Y"]:
            self._init_intn_pyr_parameters_sym_Y()
        elif self.intn_pyr_mode == "random_init":
            self._init_intn_pyr_parameters_random()

    def _init_pyr_intn_parameters_sym_W(self):
        with torch.no_grad():
            for layer, next_layer in zip(self.get_layers()[:-1], self.get_layers()[1:]):
                layer.pyr_intn_weight.copy_(next_layer.W_weight)
                layer.pyr_intn_bias.copy_(next_layer.W_bias)

    def _init_pyr_intn_parameters_random(self):
        with torch.no_grad():
            for layer in self.get_layers()[:-1]:
                if layer.activation_function == 'sigmoid':
                    nn.init.xavier_normal_(layer.pyr_intn_weight, gain=self.pyr_intn_scale)
                    nn.init.constant_(layer.pyr_intn_bias, 0)
                elif layer.activation_function == 'relu':
                    nn.init.kaiming_normal_(layer.pyr_intn_weight, mode='fan_out', nonlinearity='relu')
                    nn.init.constant_(layer.pyr_intn_bias, 0)
                elif layer.activation_function == 'softmax':
                    nn.init.xavier_normal_(layer.pyr_intn_weight, gain=self.W_scale)
                    nn.init.constant_(layer.pyr_intn_bias, 0)
                else:
                    raise NotImplementedError(layer.activation_function)

                # nn.init.normal_(layer.pyr_intn_weight, 0, self.pyr_intn_scale)
                # nn.init.constant_(layer.pyr_intn_bias, 0)

    def _init_intn_pyr_parameters_sym_Y(self):
        with torch.no_grad():
            for layer in self.get_layers()[:-1]:
                layer.intn_pyr_weight.copy_(layer.Y_weight)

    def _init_intn_pyr_parameters_random(self):
        with torch.no_grad():
            for layer in self.get_layers()[:-1]:
                # nn.init.normal_(layer.intn_pyr_weight, 0, self.intn_pyr_scale)
                nn.init.xavier_normal_(layer.pyr_intn_weight, gain=self.W_scale * self.intn_pyr_scale)

    def apply_weight_constraints(self):
        with torch.no_grad():
            layers = self.get_layers()

            for layer, next_layer in zip(layers[:-1], layers[1:]):
                if self.pyr_intn_mode == 'tied_W':
                    layer.pyr_intn_weight.copy_(next_layer.W_weight)
                    layer.pyr_intn_bias.copy_(next_layer.W_bias)
                if self.Y_mode == 'tied_W':
                    layer.Y_weight.copy_(next_layer.W_weight)
                if self.intn_pyr_mode == 'tied_Y':
                    layer.intn_pyr_weight.copy_(layer.Y_weight)
