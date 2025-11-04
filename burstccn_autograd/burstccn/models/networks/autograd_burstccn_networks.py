from omegaconf import DictConfig

from burstccn.models.networks.base import FullyConnectedNetworkBase, AutogradNetwork
from burstccn.models.networks.burstccn_base import BaseBurstCCN
from burstccn.models.networks.layers.autograd_burstccn_layers import AutogradBurstCCNHiddenLayer, AutogradBurstCCNOutputLayer, AutogradConvBurstCCNHiddenLayer


class AutogradFullyConnectedBurstCCN(FullyConnectedNetworkBase, BaseBurstCCN, AutogradNetwork):
    # def __init__(self, n_inputs, n_outputs, p_baseline, n_hidden_layers, n_hidden_units, W_scale, Y_learning,
    #              Q_learning, Y_mode, Q_mode, Y_scale, Q_scale, hidden_activation_function, output_activation_function,
    #              **kwargs):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        self._init_weights()
        self.apply_weight_constraints()

    def _create_hidden_layer(self, in_features, out_features, next_features, layer_index):
        is_first_hidden = layer_index == 0
        return AutogradBurstCCNHiddenLayer(in_features, out_features, **self.layer_kwargs,
                                           activation_function=self.hidden_activation_function,
                                           use_QY_weights=not is_first_hidden)

    def _create_output_layer(self, in_features, out_features):
        return AutogradBurstCCNOutputLayer(in_features, out_features, **self.layer_kwargs,
                                           activation_function=self.output_activation_function)

    def forward(self, x, target, use_backprop=False):
        x = x.view(x.size()[0], -1)
        x = [x, x]

        layers = self.get_layers()
        for layer in layers[:-1]:
            x = layer.forward(x, use_backprop)

        output_layer = layers[-1]
        x = output_layer.forward(x, target, use_backprop)
        return x

    def apply_weight_constraints(self):
        layers = self.get_layers()

        # Exclude first layer because it doesn't have Q or Y weights
        for layer in layers[1:]:
            if self.Y_mode == 'tied':
                layer.Y_weight.copy_(-layer.W_weight.detach())
            if self.Q_mode == 'tied':
                layer.Q_weight.copy_(layer.Y_weight.detach() * layer.p_baseline)

# class AutogradConvBurstCCN(AutogradBurstCCN):
#     def __init__(self, in_channels, out_channels, kernel_sizes, strides, fc_input_size, n_outputs, p_baseline,
#                  W_scale, Y_learning, Q_learning, Y_mode, Q_mode, Y_scale, Q_scale,
#                  hidden_activation_function, output_activation_function, **kwargs):
#         super().__init__(n_outputs, p_baseline, W_scale, Y_learning, Q_learning, Y_mode, Q_mode, Y_scale, Q_scale,
#                          hidden_activation_function, output_activation_function, **kwargs)
#
#         for i in range(len(in_channels)):
#             self.classification_layers.append(
#                 AutogradConvBurstCCNHiddenLayer(in_channels=in_channels[i], out_channels=out_channels[i],
#                                                 kernel_size=kernel_sizes[i], stride=strides[i], padding=0,
#                                                 p_baseline=p_baseline, Y_learning=Y_learning, Q_learning=Q_learning,
#                                                 activation_function=hidden_activation_function))
#
#         self.classification_layers.append(
#             AutogradBurstCCNOutputLayer(fc_input_size, n_outputs, p_baseline, Y_learning, Q_learning,
#                                         activation_function=output_activation_function))
#
#         self._initialize_weights()
#         self.apply_weight_constraints()
#
#     def forward(self, x, target, use_backprop=False):
#         x = [x, x]
#         for layer in self.classification_layers[:-1]:
#             x = layer.forward(x, use_backprop)
#
#         if use_backprop:
#             x = x[0].view(x[0].shape[0], -1), None
#         else:
#             x = x[0].view(x[0].shape[0], -1), x[1].view(x[1].shape[0], -1)
#
#         output_layer = self.classification_layers[-1]
#         x = output_layer.forward(x, target, use_backprop)
#         return x
#
#
# class AutogradImageNetConvBurstCCN(AutogradConvBurstCCN):
#     def __init__(self, p_baseline, W_scale, Y_learning, Q_learning, Y_mode, Q_mode, Y_scale, Q_scale,
#                  hidden_activation_function, output_activation_function, **kwargs):
#         in_channels = [3, 48, 96, 96, 192, 192, 384]
#         out_channels = [48, 96, 96, 192, 192, 384, 470]
#         kernel_sizes = [9, 3, 5, 3, 3, 3, 3]
#         strides = [4, 2, 1, 2, 1, 2, 1]
#
#         fc_input_size = 470
#         n_outputs = 1000
#
#         super().__init__(in_channels, out_channels, kernel_sizes, strides, fc_input_size, n_outputs, p_baseline,
#                          W_scale, Y_learning, Q_learning, Y_mode, Q_mode, Y_scale, Q_scale,
#                          hidden_activation_function, output_activation_function, **kwargs)