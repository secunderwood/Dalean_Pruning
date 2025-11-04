from pathlib import Path

from omegaconf import DictConfig

import torch
import torch.nn as nn

from burstccn.models.networks.base import FullyConnectedNetworkBase, ManualGradNetwork
from burstccn.models.networks.burstccn_base import BaseBurstCCN, BaseDalesBurstCCN
from burstccn.models.networks.layers.burstccn_layers_dales import DalesBurstCCNHiddenLayer, DalesBurstCCNOutputLayer
from burstccn.utils import matrix_factorization


class FullyConnectedDalesBurstCCN_WithPruning(FullyConnectedNetworkBase, BaseDalesBurstCCN, ManualGradNetwork):
    def __init__(self, cfg: DictConfig):
        self.feedback_bottleneck_sizes = list(cfg.feedback_bottleneck_sizes) if "feedback_bottleneck_sizes" in cfg else None
        super().__init__(cfg)

        if self.feedback_bottleneck_sizes is not None:
            assert len(self.feedback_bottleneck_sizes) == self.n_hidden_layers

        self._init_parameters()
        self.apply_weight_constraints()

        ########################## ADDED CODE ################################

        ################# initialise pruning masks ###########################
        self._init_pruning_masks()

        ######################################################################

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
    
    ########################## MORE ADDED CODE ########################

    #def _init_pruning_masks(self):
        """Initialize binary masks for W, Y, Q weights to enable pruning."""
        for layer in self.get_layers():
            # W masks
            if hasattr(layer, 'W_direct_weight'):
                layer.W_direct_mask = torch.ones_like(layer.W_direct_weight)
            if hasattr(layer, 'W_from_PV_weight'):
                layer.W_from_PV_mask = torch.ones_like(layer.W_from_PV_weight)

            # Y masks
            if hasattr(layer, 'Y_from_SST1_weight'):
                layer.Y_from_SST1_mask = torch.ones_like(layer.Y_from_SST1_weight)
            if hasattr(layer, 'Y_from_SST2_weight'):
                layer.Y_from_SST2_mask = torch.ones_like(layer.Y_from_SST2_weight)

            # Q masks
            if hasattr(layer, 'Q_direct_weight'):
                layer.Q_direct_mask = torch.ones_like(layer.Q_direct_weight)
            if hasattr(layer, 'Q_from_NDNF_weight'):
                layer.Q_from_NDNF_mask = torch.ones_like(layer.Q_from_NDNF_weight)

    def _init_pruning_masks(self):
        """Initialize binary masks for W, Y, Q weights to enable pruning."""
        for layer in self.get_layers():
            # W masks
            if hasattr(layer, 'W_direct_weight'):
                layer.register_buffer('W_direct_mask',
                                    torch.ones_like(layer.W_direct_weight))
            if hasattr(layer, 'W_from_PV_weight'):
                layer.register_buffer('W_from_PV_mask',
                                    torch.ones_like(layer.W_from_PV_weight))

            # Y masks
            if hasattr(layer, 'Y_from_SST1_weight'):
                layer.register_buffer('Y_from_SST1_mask',
                                    torch.ones_like(layer.Y_from_SST1_weight))
            if hasattr(layer, 'Y_from_SST2_weight'):
                layer.register_buffer('Y_from_SST2_mask',
                                    torch.ones_like(layer.Y_from_SST2_weight))

            # Q masks
            if hasattr(layer, 'Q_direct_weight'):
                layer.register_buffer('Q_direct_mask',
                                    torch.ones_like(layer.Q_direct_weight))
            if hasattr(layer, 'Q_from_NDNF_weight'):
                layer.register_buffer('Q_from_NDNF_mask',
                                    torch.ones_like(layer.Q_from_NDNF_weight))


    def _generate_prune_mask(self, weight, proportion):
        return (torch.rand_like(weight) > proportion).float()

    def prune_weights(self, proportion, prune_W=True, prune_Y=True, prune_Q=True):
        """
        Prune a proportion of W, Y, Q weights.
        proportion: fraction of weights to prune (0.0 to 1.0)
        prune_W/Y/Q: booleans to enable pruning per weight type
        """
        with torch.no_grad():
            for layer in self.get_layers():
                # ---- W ----
                if prune_W:
                    if hasattr(layer, 'W_direct_weight'):
                        mask = self._generate_prune_mask(layer.W_direct_weight, proportion)
                        layer.W_direct_mask.mul_(mask)
                        layer.W_direct_weight.data.mul_(layer.W_direct_mask)
                    if hasattr(layer, 'W_from_PV_weight'):
                        mask = self._generate_prune_mask(layer.W_from_PV_weight, proportion)
                        layer.W_from_PV_mask.mul_(mask)
                        layer.W_from_PV_weight.data.mul_(layer.W_from_PV_mask)

                # ---- Y ----
                if prune_Y:
                    if hasattr(layer, 'Y_from_SST1_weight'):
                        mask = self._generate_prune_mask(layer.Y_from_SST1_weight, proportion)
                        layer.Y_from_SST1_mask.mul_(mask)
                        layer.Y_from_SST1_weight.data.mul_(layer.Y_from_SST1_mask)
                    if hasattr(layer, 'Y_from_SST2_weight'):
                        mask = self._generate_prune_mask(layer.Y_from_SST2_weight, proportion)
                        layer.Y_from_SST2_mask.mul_(mask)
                        layer.Y_from_SST2_weight.data.mul_(layer.Y_from_SST2_mask)

                # ---- Q ----
                if prune_Q:
                    if hasattr(layer, 'Q_direct_weight'):
                        mask = self._generate_prune_mask(layer.Q_direct_weight, proportion)
                        layer.Q_direct_mask.mul_(mask)
                        layer.Q_direct_weight.data.mul_(layer.Q_direct_mask)
                    if hasattr(layer, 'Q_from_NDNF_weight'):
                        mask = self._generate_prune_mask(layer.Q_from_NDNF_weight, proportion)
                        layer.Q_from_NDNF_mask.mul_(mask)
                        layer.Q_from_NDNF_weight.data.mul_(layer.Q_from_NDNF_mask)

    def apply_pruning_masks(self):
        """Reapply pruning masks to weights to keep pruned weights after each repeat."""
        with torch.no_grad():
            for layer in self.get_layers():
                # W
                if hasattr(layer, 'W_direct_weight'):
                    layer.W_direct_weight.data.mul_(layer.W_direct_mask)
                if hasattr(layer, 'W_from_PV_weight'):
                    layer.W_from_PV_weight.data.mul_(layer.W_from_PV_mask)

                # Y
                if hasattr(layer, 'Y_from_SST1_weight'):
                    layer.Y_from_SST1_weight.data.mul_(layer.Y_from_SST1_mask)
                if hasattr(layer, 'Y_from_SST2_weight'):
                    layer.Y_from_SST2_weight.data.mul_(layer.Y_from_SST2_mask)

                # Q
                if hasattr(layer, 'Q_direct_weight'):
                    layer.Q_direct_weight.data.mul_(layer.Q_direct_mask)
                if hasattr(layer, 'Q_from_NDNF_weight'):
                    layer.Q_from_NDNF_weight.data.mul_(layer.Q_from_NDNF_mask)

    ###########################################################################################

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
        raise NotImplementedError

    def _init_Q_parameters_sym_W(self):
        raise NotImplementedError

    def _init_Q_parameters_sym_Y(self):
        with torch.no_grad():
            layers = self.get_layers()
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Q = -layer.Y_weight * layer.p_baseline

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
            for layer, next_layer in zip(layers[:-1], layers[1:]):
                effective_Y = torch.zeros_like(layer.Y_weight)
                nn.init.normal_(effective_Y, 0, self.Y_scale)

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

                layer.sst1_bias.copy_(-((layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) * (
                        (layer.Y_to_SST1_weight - layer.Y_to_VIP1_weight) < 0)).sum(dim=0))
                layer.sst2_bias.copy_(-((layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) * (
                        (layer.Y_to_SST2_weight - layer.Y_to_VIP2_weight) < 0)).sum(dim=0))

                layer.apical_bias_input.copy_(
                    layer.sst1_bias @ layer.Y_from_SST1_weight + layer.sst2_bias @ layer.Y_from_SST2_weight)

    def _init_Y_parameters_sym_W(self):
        raise NotImplementedError

    def _init_Y_parameters_sym_Q(self):
        raise NotImplementedError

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