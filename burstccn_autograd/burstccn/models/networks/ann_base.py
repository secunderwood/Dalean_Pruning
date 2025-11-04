from abc import ABC, abstractmethod

from omegaconf import DictConfig

import torch
from torch import nn

from burstccn.optimisers import CombinedOptimiser


class BaseANN(ABC):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        assert cfg.W.mode in ["random_init", "load_init"]
        assert cfg.Y.mode in ["sym_W", "tied_W", "random_init", "load_init"]

        self.W_mode = cfg.W.mode
        if self.W_mode == "random_init":
            self.W_scale = cfg.W.scale
        elif self.W_mode == "load_init":
            self.W_load_file = cfg.W.load_file

        self.Y_mode = cfg.Y.mode
        if self.Y_mode in ["sym_Y", "tied_Y", "sym_W", "tied_W", "random_init"]:
            self.Y_scale = cfg.Y.scale
        elif self.Y_mode == "load_init":
            self.Y_load_file = cfg.Y.load_file

        self.hidden_activation_function = cfg.hidden_activation_function
        self.output_activation_function = cfg.output_activation_function

        self.always_use_backprop = False

        self.forward_noise = getattr(cfg, "forward_noise", None)
        self.use_teacher = cfg.use_teacher

        self.optimiser_info = {
            prefix: cfg
            for prefix, cfg in [
                ("W", getattr(self.cfg.W, "optimiser", None)),
                ("Y", getattr(self.cfg.Y, "optimiser", None)),
            ]
        }
        self.W_learning = self.optimiser_info['W'] is not None
        self.Y_learning = self.optimiser_info['Y'] is not None

        self.hidden_layer_kwargs = dict(Y_learning=self.Y_learning, activation_function=self.hidden_activation_function)
        self.output_layer_kwargs = dict(activation_function=self.output_activation_function)

        self.loggable_state_types = {'angle_bp', 'angle_fa', 'angle_WY',
                                     'grad_norm', 'grad_norm_bp', 'grad_norm_ratio_bp',
                                     'grad_norm_fa', 'grad_norm_ratio_fa',
                                     'event_rate_variance', 'event_rate_derivative_mean', 'event_rate_saturation_factor'}
    # def get_loggable_state_types(self):
    #     return self.loggable_state_types
    #
    # def W_weight_parameters(self):
    #     layers = self.get_layers()
    #     return [
    #         layer.W_weight
    #         for layer in layers
    #         if hasattr(layer, 'W_weight') and layer.W_weight is not None
    #     ]
    #
    # def W_bias_parameters(self):
    #     layers = self.get_layers()
    #     return [
    #         layer.W_bias
    #         for layer in layers
    #         if hasattr(layer, 'W_bias') and layer.W_bias is not None
    #     ]
    #
    # def Y_weight_parameters(self):
    #     layers = self.get_layers()
    #     return [layer.Y_weight for layer in layers
    #             if hasattr(layer, 'Y_weight') and layer.Y_weight is not None]
    #
    # def create_optimiser(self):
    #     optimiser_list = []
    #
    #     if self.W_learning:
    #         W_cfg = self.cfg.W.optimiser
    #
    #         if W_cfg.type == 'sgd':
    #             W_optimiser = torch.optim.SGD([
    #                 {'params': self.W_weight_parameters(), 'weight_decay': W_cfg.weight_decay},
    #                 {'params': self.W_bias_parameters(), 'weight_decay': 0.0}
    #             ], lr=W_cfg.lr, momentum=W_cfg.momentum)
    #
    #         elif W_cfg.type == 'adam':
    #             W_optimiser = torch.optim.Adam([
    #                 {'params': self.W_weight_parameters(), 'weight_decay': W_cfg.weight_decay},
    #                 {'params': self.W_bias_parameters(), 'weight_decay': 0.0}
    #             ], lr=W_cfg.optimiser.lr, betas=(W_cfg.optimiser.beta1, W_cfg.optimiser.beta2))
    #         else:
    #             raise ValueError(f'Unknown optimiser type: {W_cfg.type}')
    #
    #         optimiser_list.append(W_optimiser)
    #
    #     if self.Y_learning:
    #         Y_optimiser = torch.optim.SGD(self.Y_weight_parameters(), lr=self.cfg.Y.optimiser.lr)
    #         optimiser_list.append(Y_optimiser)
    #
    #     return CombinedOptimiser(optimiser_list)

    def _init_parameters(self):
        self._init_W_parameters()
        self._init_Y_parameters()

    # def _init_W_weights(self):
    #     layers = self.get_layers()
    #
    #     for layer in layers:
    #         if layer.activation_function == 'sigmoid':
    #             nn.init.xavier_normal_(layer.W_weight, gain=self.W_scale)
    #             nn.init.constant_(layer.W_bias, 0)
    #         elif layer.activation_function == 'relu':
    #             nn.init.kaiming_normal_(layer.W_weight, mode='fan_out', nonlinearity='relu')
    #             nn.init.constant_(layer.W_bias, 0)
    #         elif layer.activation_function == 'softmax':
    #             nn.init.xavier_normal_(layer.W_weight, gain=self.W_scale)
    #             nn.init.constant_(layer.W_bias, 0)
    #         else:
    #             raise NotImplementedError(layer.activation_function)

    @abstractmethod
    def _init_W_parameters(self):
        pass

    @abstractmethod
    def _init_Y_parameters(self):
        pass

    def backward(self, target):
        layers = self.get_layers()
        delta = layers[-1].backward(target)
        for layer in layers[-2::-1]:
            delta = layer.backward(delta)
