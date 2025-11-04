import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.layers.base import LayerBase


class ANNOutputLayer(LayerBase):
    def __init__(self, in_features, out_features, activation_function="sigmoid"):
        super(ANNOutputLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        self.W_weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.W_bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, input, forward_noise=None):
        if forward_noise is not None:
            assert forward_noise != 0.0
            self.input = input + forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input

        self.soma = F.linear(self.input, self.W_weight, self.W_bias)
        self.e = torch.sigmoid(self.soma)
        return self.e

    def backward(self, target):
        if target is None:
            target = self.e

        self.delta = -(target - self.e) * self.e * (1 - self.e)

        update_scale_factor = self.input.size(0)

        # self.per_batch_weight_grad = torch.mean(self.delta.unsqueeze(2) * self.input.unsqueeze(1), axis=2)

        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        return self.delta

    def backward_bp(self, target):
        self.delta_bp = -(target - self.e) * self.e * (1 - self.e)
        self.W_weight.grad_bp = self.delta_bp.transpose(0, 1).mm(self.input) / self.input.size(0)
        self.W_bias.grad_bp = torch.sum(self.delta_bp, dim=0) / self.input.size(0)
        return self.delta_bp.mm(self.W_weight)

    def backward_fa(self, target):
        self.delta_fa = -(target - self.e) * self.e * (1 - self.e)
        self.W_weight.grad_fa = self.delta_fa.transpose(0, 1).mm(self.input) / self.input.size(0)
        self.W_bias.grad_fa = torch.sum(self.delta_fa, dim=0) / self.input.size(0)
        return self.delta_fa


class ANNHiddenLayer(LayerBase):
    def __init__(self, in_features, out_features, next_features, Y_learning, activation_function="sigmoid"):
        super(ANNHiddenLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.next_features = next_features

        self.Y_learning = Y_learning
        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        self.W_weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.W_bias = nn.Parameter(torch.zeros(out_features))

        self.Y_weight = nn.Parameter(torch.zeros(next_features, out_features))

    def forward(self, input, forward_noise=None):
        if forward_noise is not None:
            self.input = input + forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input

        self.soma = F.linear(self.input, self.W_weight, self.W_bias)
        self.e = torch.sigmoid(self.soma)

        return self.e

    def backward(self, next_delta):
        self.delta = next_delta.mm(self.Y_weight) * self.e * (1 - self.e)

        # self.per_batch_weight_grad = torch.mean(self.delta.unsqueeze(2) * self.input.unsqueeze(1), axis=2)
        update_scale_factor = self.input.size(0)

        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        if self.Y_learning:
            raise NotImplementedError

        return self.delta

    def backward_bp(self, b_input_bp):
        assert getattr(self.W_weight, 'grad_bp', None) is None
        assert getattr(self.W_bias, 'grad_bp', None) is None

        self.delta_bp = b_input_bp * self.e * (1 - self.e)
        self.W_weight.grad_bp = self.delta_bp.transpose(0, 1).mm(self.input) / self.input.size(0)
        self.W_bias.grad_bp = torch.sum(self.delta_bp, dim=0) / self.input.size(0)
        return self.delta_bp.mm(self.W_weight)

    def backward_fa(self, next_delta_fa):
        assert getattr(self.W_weight, 'grad_fa', None) is None
        assert getattr(self.W_bias, 'grad_fa', None) is None

        self.delta_fa = next_delta_fa.mm(self.Y_weight) * self.e * (1 - self.e)
        self.W_weight.grad_fa = self.delta_fa.transpose(0, 1).mm(self.input) / self.input.size(0)
        self.W_bias.grad_fa = torch.sum(self.delta_fa, dim=0) / self.input.size(0)
        return self.delta_fa