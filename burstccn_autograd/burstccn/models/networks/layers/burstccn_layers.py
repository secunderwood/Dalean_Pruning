import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.layers.base import LayerBase


class BurstCCNOutputLayer(LayerBase):
    def __init__(self, in_features, out_features, p_baseline, error_scale, activation_function="sigmoid"):
        super(BurstCCNOutputLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.p_baseline = p_baseline
        self.error_scale = error_scale
        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        # self.p = self.p_baseline * torch.ones(self.out_features)
        self.register_buffer("p", self.p_baseline * torch.ones(self.out_features))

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

        # self.p = self.p_baseline
        self.p_t = self.p_baseline * ((target - self.e) * (1 - self.e) * self.error_scale + 1)

        self.b = self.p * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        update_scale_factor = self.input.size(0) * self.p_baseline * self.error_scale

        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        return self.b_t, self.e, self.error_scale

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


class BurstCCNHiddenLayer(LayerBase):
    def __init__(self, in_features, out_features, next_features, p_baseline, Y_learning, Q_learning, activation_function="sigmoid"):
        super(BurstCCNHiddenLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.next_features = next_features

        self.p_baseline = p_baseline
        self.Y_learning = Y_learning
        self.Q_learning = Q_learning
        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        # self.p = self.p_baseline * torch.ones(self.out_features)
        self.register_buffer("p", self.p_baseline * torch.ones(self.out_features))

        self.W_weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.W_bias = nn.Parameter(torch.zeros(out_features))

        self.Y_weight = nn.Parameter(torch.zeros(next_features, out_features))
        self.Q_weight = nn.Parameter(torch.zeros(next_features, out_features))

    def forward(self, input, forward_noise=None):
        if forward_noise is not None:
            self.input = input + forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input

        self.soma = F.linear(self.input, self.W_weight, self.W_bias)
        self.e = torch.sigmoid(self.soma)

        return self.e

    def backward(self, next_burst_rates, next_event_rates, feedback_scale):
        self.Y_input = next_burst_rates.mm(self.Y_weight)
        # self.Y_input = ((next_burst_rates + next_event_rates) / 3.0).mm(self.Y_weight)
        self.Q_input = next_event_rates.mm(self.Q_weight)
        self.apic = self.Y_input + self.Q_input

        k = 2.0 / self.p_baseline
        self.p_t = 2.0 * self.p_baseline * torch.sigmoid(k * self.apic * (1.0 - self.e))

        # self.p_t = torch.sigmoid(4.0 * self.apic * (1 - self.e))
        self.b = self.p_baseline * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        update_scale_factor = self.input.size(0) * self.p_baseline * feedback_scale

        # feedback_scale *= 2.0 * self.p_baseline

        #TODO: make this .T and @ instead of .transpose(0, 1).mm() everywhere
        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        if self.Y_learning:
            self.Y_weight.grad = next_burst_rates.transpose(0, 1).mm(self.apic) / update_scale_factor

            # next_burst_event_std_ratio = (next_event_rates * self.p_baseline).std(axis=1) / next_burst_rates.std(axis=1)
            # Y_lr = next_burst_event_std_ratio
            # Y_lr = (next_burst_event_std_ratio.clone() >= 0.99).float()

            # self.Y_weight.grad = next_burst_rates.transpose(0, 1).mm(Y_lr.unsqueeze(1) * self.apic) / update_scale_factor
            # self.Y_weight.grad = ((next_burst_rates + next_event_rates) / 3.0).transpose(0, 1).mm(self.apic) / update_scale_factor

        if self.Q_learning:
            self.Q_weight.grad = -next_event_rates.transpose(0, 1).mm(self.apic) / update_scale_factor

        return self.b_t, self.e, feedback_scale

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

        # fa_weight = -self.Q_weight.detach() / self.p_baseline
        self.delta_fa = next_delta_fa.mm(self.Y_weight) * self.e * (1 - self.e)
        self.W_weight.grad_fa = self.delta_fa.transpose(0, 1).mm(self.input) / self.input.size(0)
        self.W_bias.grad_fa = torch.sum(self.delta_fa, dim=0) / self.input.size(0)
        return self.delta_fa