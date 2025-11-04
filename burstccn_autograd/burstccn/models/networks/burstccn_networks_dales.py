from omegaconf import DictConfig

import torch
import torch.nn as nn

from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.burstccn_base import BaseDalesBurstCCN
from burstccn.models.networks.layers.burstccn_layers_dales import DalesBurstCCNHiddenLayer, DalesBurstCCNOutputLayer
from burstccn.utils import matrix_factorization


class FullyConnectedDalesBurstCCN(FullyConnectedNetworkBase, BaseDalesBurstCCN, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        self.feedback_bottleneck_sizes = list(cfg.feedback_bottleneck_sizes) if "feedback_bottleneck_sizes" in cfg else None
        super().__init__(cfg)

        if self.feedback_bottleneck_sizes is not None:
            assert len(self.feedback_bottleneck_sizes) == self.n_hidden_layers

        self._init_parameters()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        feedback_bottleneck_size = (
            self.feedback_bottleneck_sizes[layer_index]
            if self.feedback_bottleneck_sizes is not None
            else None
        )
        return DalesBurstCCNHiddenLayer(
            in_features, out_features, next_features, **self.hidden_layer_kwargs,
            feedback_bottleneck_size=feedback_bottleneck_size
        )

    def _create_output_layer(self, in_features, out_features):
        return DalesBurstCCNOutputLayer(in_features, out_features, **self.output_layer_kwargs)

    # def forward(self, x, forward_noise=None):
    #     x = x.view(x.size()[0], -1)
    #     x = x.double()
    #
    #     for layer in self.get_layers():
    #         x = layer.forward(x, forward_noise=forward_noise)
    #
    #     return x

    # def _init_W_weights(self):
    #     if self.W_mode == "load_init":
    #         self._load_W_weights()
    #     elif self.W_mode == "random_init":
    #         self._init_W_weights_random()
    #     else:
    #         raise ValueError("Invalid W_mode: {self.W_mode}")

    # def _load_W_weights(self):
    #     model_path = Path("saved_models") / self.W_load_file
    #     print(f"Loading W weights from: {model_path}")
    #
    #     # 1. Load state_dict from file
    #     loaded_state_dict = torch.load(model_path, map_location='cpu')
    #
    #     # 2. Identify W weights and biases in *this* model
    #     layers = self.get_layers()
    #     W_direct_weights = [layer.W_direct_weight for layer in layers
    #                         if hasattr(layer, 'W_direct_weight') and layer.W_direct_weight is not None]
    #     W_to_PV_weights = [layer.W_to_PV_weight for layer in layers
    #                          if hasattr(layer, 'W_to_PV_weight') and layer.W_to_PV_weight is not None]
    #
    #     W_from_PV_weights = [layer.W_from_PV_weight for layer in layers
    #                          if hasattr(layer, 'W_from_PV_weight') and layer.W_from_PV_weight is not None]
    #     W_direct_biases = [layer.W_direct_bias for layer in layers
    #                        if hasattr(layer, 'W_direct_bias') and layer.W_weight is not None]
    #
    #     w_weight_params = set(id(p) for p in W_direct_weights + W_to_PV_weights + W_from_PV_weights)
    #     w_bias_params = set(id(p) for p in W_direct_biases)
    #     param_name_map = dict(self.named_parameters())
    #
    #     # 3. Get names corresponding to those parameters
    #     w_weight_names = [n for n, p in param_name_map.items() if id(p) in w_weight_params]
    #     w_bias_names = [n for n, p in param_name_map.items() if id(p) in w_bias_params]
    #
    #     # 4. Filter loaded state_dict to W weights and biases only
    #     filtered_state_dict = {
    #         n: loaded_state_dict[n]
    #         for n in w_weight_names + w_bias_names
    #         if n in loaded_state_dict
    #     }
    #
    #     print(f"Loading parameters: {list(filtered_state_dict.keys())}")
    #
    #     # 5. Load them into the model
    #     self.load_state_dict(filtered_state_dict, strict=False)
    #
    #     # 6. Fill W weights with 1.0 and W biases with 0.0
    #     for name in w_weight_names:
    #         param = param_name_map[name]
    #         if "W_direct_weight" in name:
    #             print(f"Overriding {name} to 4.0")
    #             param.data.fill_(4.0)
    #         elif "W_from_PV_weight" in name:
    #             print(f"Overriding {name} to 1.0")
    #             param.data.fill_(1.0)
    #         elif "W_to_PV_weight" in name:
    #             print(f"Overriding {name} to 1.0")
    #             param.data.fill_(1.0)
    #         else:
    #             print(f"Skipping unrecognized weight: {name}")
    #
    #     for name in w_bias_names:
    #         param = param_name_map[name]
    #         bias_value = -1.0
    #         print(f"Overriding {name} to {bias_value}")
    #         param.data.fill_(bias_value)

    def _init_W_parameters(self):
        if self.W_mode == 'random_init':
            self._init_W_parameters_random()
        elif self.W_mode == 'load_init':
            self._load_parameters('W_direct', self.W_load_file)
            self._load_parameters('W_from_PV', self.W_load_file)
        else:
            raise ValueError('Unknown weight mode: ' + self.W_mode)

    def _init_W_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer in layers:
                assert layer.activation_function == 'sigmoid'

                # Initialize effective weight matrix
                effective_W_weight = torch.zeros_like(layer.W_weight)
                nn.init.xavier_normal_(effective_W_weight, gain=self.W_scale)

                # Apply positive and negative masks
                pos_mask_W = effective_W_weight >= 0.0
                neg_mask_W = ~pos_mask_W

                # Assign masked values to the correct paths
                layer.W_direct_weight.masked_scatter_(pos_mask_W, effective_W_weight[pos_mask_W])
                layer.W_from_PV_weight.masked_scatter_(neg_mask_W, -effective_W_weight[neg_mask_W])

                layer.W_direct_weight.add_(0.1)
                layer.W_from_PV_weight.add_(0.1)

                # Set interneuron feedback weights to identity
                layer.W_to_PV_weight.copy_(torch.eye(layer.n_PV, device=layer.W_to_PV_weight.device))

                # Initialize bias
                nn.init.constant_(layer.W_direct_bias, 0.0)

                # verify effective_W_weight equals full composite W_weight
                assert torch.allclose(layer.W_weight, effective_W_weight)

    # def _init_W_weights_random(self):
    #     with torch.no_grad():
    #         layers = self.get_layers()
    #         for layer in layers:
    #             assert layer.activation_function == 'sigmoid'
    #
    #             # Initialize effective weight matrix
    #             effective_W_weight = torch.zeros_like(layer.W_weight)
    #             nn.init.xavier_normal_(effective_W_weight, gain=self.W_scale)
    #
    #             # Apply positive and negative masks
    #             pos_mask_W = effective_W_weight >= 0.0
    #             neg_mask_W = ~pos_mask_W
    #
    #             # Assign masked values to the correct paths
    #             layer.W_direct_weight.masked_scatter_(pos_mask_W, effective_W_weight[pos_mask_W])
    #             layer.W_from_PV_weight.masked_scatter_(neg_mask_W, -effective_W_weight[neg_mask_W])
    #
    #             layer.W_direct_weight.add_(0.1)
    #             layer.W_from_PV_weight.add_(0.1)
    #
    #             # Set interneuron feedback weights to identity
    #             layer.W_to_PV_weight.copy_(torch.eye(layer.n_PV, device=layer.W_to_PV_weight.device))
    #
    #             # Initialize bias
    #             nn.init.constant_(layer.W_direct_bias, 0.0)
    #
    #             # verify effective_W_weight equals full composite W_weight
    #             assert torch.allclose(layer.W_weight, effective_W_weight)
    #
    # def _init_Q_Y_weights(self):
    #     with torch.no_grad():
    #         layers = self.get_layers()
    #
    #         # Allocate storage for effective weights per layer
    #         effective_Q_weights = [None] * len(layers)
    #         effective_Y_weights = [None] * len(layers)
    #
    #         # First pass: initialize Q and Y without cross-dependencies
    #         for i, (layer, next_layer) in enumerate(zip(layers[:-1], layers[1:])):
    #             if self.Q_mode in ["sym_W", "tied_W"]:
    #                 effective_Q_weights[i] = -next_layer.p_baseline * next_layer.W_weight
    #             elif self.Q_mode == "random_init":
    #                 Q_weight = torch.zeros_like(layer.Q_weight)
    #                 nn.init.normal_(Q_weight, 0, self.Q_scale)
    #                 effective_Q_weights[i] = Q_weight
    #
    #             if self.Y_mode in ["sym_W", "tied_W"]:
    #                 effective_Y_weights[i] = next_layer.W_weight
    #             elif self.Y_mode == "random_init":
    #                 Y_weight = torch.zeros_like(layer.Y_weight)
    #                 nn.init.normal_(Y_weight, 0, self.Y_scale)
    #                 effective_Y_weights[i] = Y_weight
    #
    #         # Second pass: apply cross-dependencies and assign
    #         for i, layer in enumerate(layers[:-1]):
    #
    #             effective_Y = effective_Y_weights[i]
    #             # reduction_factor = 1.0 if effective_Y.shape[0] == 10 else 1.0 # 0.1
    #             # new_rank = max(1, int(rank_reduction * effective_Y.shape[0]))
    #             old_rank = layer.next_features
    #             new_rank = layer.feedback_bottleneck_size
    #             if new_rank == old_rank:
    #                 effective_Y1 = torch.eye(old_rank, device=effective_Y.device)
    #                 effective_Y2 = effective_Y
    #             elif 0 < new_rank < old_rank:
    #                 effective_Y1, effective_Y2 = matrix_factorization(effective_Y, new_rank=new_rank)
    #                 effective_Y = effective_Y1 @ effective_Y2
    #             else:
    #                 raise ValueError(f"Invalid feedback bottleneck size: {layer.feedback_bottleneck_size}")
    #
    #             effective_Q = effective_Q_weights[i]
    #
    #             if self.Q_mode in ["sym_Y", "tied_Y"]:
    #                 effective_Q = -effective_Y * layer.p_baseline
    #             if self.Y_mode in ["sym_Q", "tied_Q"]:
    #                 raise NotImplementedError
    #                 effective_Y = -effective_Q / layer.p_baseline
    #
    #             # effective_Y1, effective_Y2 = torch.eye(layer.n_VIP1, device=layer.Y_VIP1_to_SST1_weight.device), effective_Y
    #
    #             # Update masks
    #             pos_mask_Y1 = effective_Y1 >= 0.0
    #             neg_mask_Y1 = ~pos_mask_Y1
    #             layer.Y_to_SST1_weight.masked_scatter_(pos_mask_Y1, effective_Y1[pos_mask_Y1])
    #             layer.Y_to_SST2_weight.masked_scatter_(neg_mask_Y1, -effective_Y1[neg_mask_Y1])
    #
    #             layer.Y_to_VIP2_weight.masked_scatter_(pos_mask_Y1, effective_Y1[pos_mask_Y1])
    #             layer.Y_to_VIP1_weight.masked_scatter_(neg_mask_Y1, -effective_Y1[neg_mask_Y1])
    #
    #             layer.Y_VIP1_to_SST1_weight.copy_(torch.eye(layer.n_VIP1, device=layer.Y_VIP1_to_SST1_weight.device))
    #             layer.Y_VIP2_to_SST2_weight.copy_(torch.eye(layer.n_VIP2, device=layer.Y_VIP2_to_SST2_weight.device))
    #
    #             pos_mask_Y2 = effective_Y2 >= 0.0
    #             neg_mask_Y2 = ~pos_mask_Y2
    #
    #             layer.Y_from_SST2_weight.masked_scatter_(pos_mask_Y2, effective_Y2[pos_mask_Y2])
    #             layer.Y_from_SST1_weight.masked_scatter_(neg_mask_Y2, -effective_Y2[neg_mask_Y2])
    #
    #             layer.sst1_bias.copy_(-((layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) * (
    #                         (layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) < 0)).sum(dim=0))
    #             layer.sst2_bias.copy_(-((layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) * (
    #                         (layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) < 0)).sum(dim=0))
    #
    #             layer.apical_bias_input.copy_(layer.sst1_bias @ layer.Y_from_SST1_weight + layer.sst2_bias @ layer.Y_from_SST2_weight)
    #
    #             # layer.Y_to_SST1_weight.masked_scatter_(pos_mask_Y2, effective_Y[pos_mask_Y2])
    #             # layer.Y_to_SST2_weight.masked_scatter_(neg_mask_Y2, -effective_Y[neg_mask_Y2])
    #             # layer.Y_from_SST2_weight.add_(1.0)
    #             # layer.Y_from_SST1_weight.add_(1.0)
    #
    #             # layer.Y_to_SST1_weight.copy_(torch.eye(layer.n_SST1, device=layer.Y_to_SST1_weight.device))
    #             # layer.Y_to_VIP_weight.copy_(torch.eye(layer.n_VIP, device=layer.Y_to_VIP_weight.device))
    #             # layer.Y_VIP_to_SST2_weight.copy_(torch.eye(layer.n_SST2, device=layer.Y_VIP_to_SST2_weight.device))
    #
    #             pos_mask_Q = effective_Q >= 0.0
    #             neg_mask_Q = ~pos_mask_Q
    #             layer.Q_direct_weight.masked_scatter_(pos_mask_Q, effective_Q[pos_mask_Q])
    #             layer.Q_from_NDNF_weight.masked_scatter_(neg_mask_Q, -effective_Q[neg_mask_Q])
    #
    #             layer.Q_direct_weight.add_(0.5)
    #             layer.Q_from_NDNF_weight.add_(0.5)
    #             layer.Q_to_NDNF_weight.copy_(torch.eye(layer.n_NDNF, device=layer.Q_to_NDNF_weight.device))
    #
    #             # assert torch.allclose(layer.Y_weight, effective_Y, atol=1e-05)
    #             assert torch.allclose(layer.Q_weight, effective_Q, atol=1e-07)

    def _init_Q_Y_parameters(self):
        # First pass without cross-dependencies
        if self.Q_mode in ["sym_W", "tied_W"]:
            self._init_Q_parameters_sym_W()
        elif self.Q_mode == 'random_init':
            self._init_Q_parameters_random()
        elif self.Q_mode == 'load_init':
            self._load_parameters('Q_direct', self.Q_load_file)
            self._load_parameters('Q_from_NDNF', self.Q_load_file)

        if self.Y_mode in ["sym_W", "tied_W"]:
            self._init_Y_parameters_sym_W()
        elif self.Y_mode == 'random_init':
            self._init_Y_parameters_random()
        elif self.Y_mode == 'load_init':
            self._load_parameters('Y_from_SST1', self.Y_load_file)
            self._load_parameters('Y_from_SST2', self.Y_load_file)

        # Second pass with cross-dependencies
        if self.Q_mode in ["sym_Y", "tied_Y"]:
            self._init_Q_parameters_sym_Y()
        if self.Y_mode in ["sym_Q", "tied_Q"]:
            self._init_Y_parameters_sym_Q()

    def _init_Q_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            effective_Qs = []
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Q = torch.zeros_like(layer.Q_weight)
                # nn.init.normal_(effective_Q, 0, self.Q_scale)
                nn.init.xavier_normal_(effective_Q, gain=self.W_scale * self.Q_scale * next_layer.p_baseline)
                effective_Qs.append(effective_Q)

            self._init_Q_parameters_from_effective_Qs(effective_Qs)

    def _init_Q_parameters_sym_W(self):
        with torch.no_grad():
            layers = self.get_layers()
            effective_Qs = []
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Q = -next_layer.W_weight * next_layer.p_baseline
                effective_Qs.append(effective_Q)

            self._init_Q_parameters_from_effective_Qs(effective_Qs)

    def _init_Q_parameters_sym_Y(self):
        with torch.no_grad():
            layers = self.get_layers()
            effective_Qs = []
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Q = -layer.Y_weight * layer.p_baseline
                effective_Qs.append(effective_Q)

            self._init_Q_parameters_from_effective_Qs(effective_Qs)

    def _init_Q_parameters_from_effective_Qs(self, effective_Qs):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, effective_Q in zip(layers[:-1], effective_Qs):
                pos_mask_Q = effective_Q >= 0.0
                neg_mask_Q = ~pos_mask_Q
                layer.Q_direct_weight.masked_scatter_(pos_mask_Q, effective_Q[pos_mask_Q])
                layer.Q_from_NDNF_weight.masked_scatter_(neg_mask_Q, -effective_Q[neg_mask_Q])

                layer.Q_direct_weight.add_(0.5)
                layer.Q_from_NDNF_weight.add_(0.5)
                layer.Q_to_NDNF_weight.copy_(torch.eye(layer.n_NDNF, device=layer.Q_to_NDNF_weight.device))

                # assert torch.allclose(layer.Y_weight, effective_Y, atol=1e-05)
                assert torch.allclose(layer.Q_weight, effective_Q, atol=1e-07)

    def _init_Y_parameters_random(self):
        with torch.no_grad():
            layers = self.get_layers()
            effective_Ys = []
            for layer in layers[:-1]:
                effective_Y = torch.zeros_like(layer.Y_weight)
                # nn.init.normal_(effective_Y, 0, self.Y_scale)
                nn.init.xavier_normal_(effective_Y, gain=self.W_scale * self.Y_scale)
                effective_Ys.append(effective_Y)

            self._init_Y_parameters_from_effective_Ys(effective_Ys)

    def _init_Y_parameters_sym_W(self):
        with torch.no_grad():
            layers = self.get_layers()
            effective_Ys = []
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Y = next_layer.W_weight
                effective_Ys.append(effective_Y)

            self._init_Y_parameters_from_effective_Ys(effective_Ys)

    def _init_Y_parameters_sym_Q(self):
        raise NotImplementedError

    def _init_Y_parameters_from_effective_Ys(self, effective_Ys):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, effective_Y in zip(layers[:-1], effective_Ys):
                # reduction_factor = 1.0 if effective_Y.shape[0] == 10 else 1.0 # 0.1
                # new_rank = max(1, int(rank_reduction * effective_Y.shape[0]))

                old_rank = layer.next_features
                new_rank = layer.feedback_bottleneck_size

                if new_rank == old_rank:
                    effective_Y1 = torch.eye(old_rank, device=effective_Y.device)
                    effective_Y2 = effective_Y
                elif 0 < new_rank < old_rank:
                    effective_Y1, effective_Y2 = matrix_factorization(effective_Y, new_rank=new_rank)
                    effective_Y = effective_Y1 @ effective_Y2
                else:
                    raise ValueError(f"Invalid feedback bottleneck size: {layer.feedback_bottleneck_size}")

                # Y1_scale = 1.0 / 25.0
                # Y2_scale = 1.0 / Y1_scale

                Y1_scale = 1.0
                Y2_scale = 1.0 / Y1_scale

                effective_Y1 *= Y1_scale
                effective_Y2 *= Y2_scale

                pos_mask_Y1 = effective_Y1 >= 0.0
                neg_mask_Y1 = ~pos_mask_Y1
                layer.Y_to_SST1_weight.masked_scatter_(pos_mask_Y1, effective_Y1[pos_mask_Y1])
                layer.Y_to_SST2_weight.masked_scatter_(neg_mask_Y1, -effective_Y1[neg_mask_Y1])

                layer.Y_to_VIP2_weight.masked_scatter_(pos_mask_Y1, effective_Y1[pos_mask_Y1])
                layer.Y_to_VIP1_weight.masked_scatter_(neg_mask_Y1, -effective_Y1[neg_mask_Y1])

                layer.Y_VIP1_to_SST1_weight.copy_(torch.eye(layer.n_VIP1, device=layer.Y_VIP1_to_SST1_weight.device))
                layer.Y_VIP2_to_SST2_weight.copy_(torch.eye(layer.n_VIP2, device=layer.Y_VIP2_to_SST2_weight.device))

                pos_mask_Y2 = effective_Y2 >= 0.0
                neg_mask_Y2 = ~pos_mask_Y2

                layer.Y_from_SST2_weight.masked_scatter_(pos_mask_Y2, effective_Y2[pos_mask_Y2])
                layer.Y_from_SST1_weight.masked_scatter_(neg_mask_Y2, -effective_Y2[neg_mask_Y2])

                positive_weight_shift = 0.0 # Can set to e.g. 2.0
                layer.Y_from_SST1_weight.add_(positive_weight_shift)
                layer.Y_from_SST2_weight.add_(positive_weight_shift)

                layer.sst1_bias.copy_(-((layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) * (
                        (layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) < 0)).sum(dim=0))
                layer.sst2_bias.copy_(-((layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) * (
                        (layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) < 0)).sum(dim=0))

                layer.apical_bias_input.copy_(
                    layer.sst1_bias @ layer.Y_from_SST1_weight + layer.sst2_bias @ layer.Y_from_SST2_weight)

    def apply_weight_constraints(self):
        with torch.no_grad():
            layers = self.get_layers()

            for layer in layers:
                layer.W_direct_weight.clamp_(min=0.0)
                layer.W_from_PV_weight.clamp_(min=0.0)
                layer.W_to_PV_weight.clamp_(min=0.0)

            for i, (layer, next_layer) in enumerate(zip(layers[:-1], layers[1:])):

                layer.Q_direct_weight.clamp_(min=0.0)
                layer.Q_from_NDNF_weight.clamp_(min=0.0)

                layer.Y_from_SST1_weight.clamp_(min=0.0)
                layer.Y_from_SST2_weight.clamp_(min=0.0)

                if self.Q_mode == "tied_W":
                    raise NotImplementedError
                elif self.Q_mode == "tied_Y":
                    raise NotImplementedError

                if self.Y_mode == "tied_W":
                    raise NotImplementedError
                elif self.Y_mode == "tied_Q":
                    raise NotImplementedError

                layer.apical_bias_input.copy_(layer.sst1_bias @ layer.Y_from_SST1_weight + layer.sst2_bias @ layer.Y_from_SST2_weight)

    def zero_grad_bp(self):
        layers = self.get_layers()
        for layer in layers:
            if hasattr(layer, 'W_direct_weight'): layer.W_direct_weight.grad_bp = None
            if hasattr(layer, 'W_from_PV_weight'): layer.W_from_PV_weight.grad_bp = None
            if hasattr(layer, 'W_direct_bias'): layer.W_direct_bias.grad_bp = None

    def zero_grad_fa(self):
        layers = self.get_layers()
        for layer in layers:
            if hasattr(layer, 'W_direct_weight'): layer.W_direct_weight.grad_fa = None
            if hasattr(layer, 'W_from_PV_weight'): layer.W_from_PV_weight.grad_fa = None
            if hasattr(layer, 'W_direct_bias'): layer.W_direct_bias.grad_fa = None