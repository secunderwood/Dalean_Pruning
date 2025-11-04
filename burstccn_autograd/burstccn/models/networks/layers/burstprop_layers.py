import torch
import torch.nn as nn
import torch.nn.functional as F

from burstccn.models.networks.layers.base import LayerBase


class BurstpropOutputLayer(LayerBase):
    def __init__(self, in_features, out_features, p_baseline, error_scale, activation_function="sigmoid"):
        super(BurstpropOutputLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.p_baseline = p_baseline
        self.error_scale = error_scale

        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        self.p = self.p_baseline * torch.ones(self.out_features)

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

        self.p = self.p_baseline
        self.p_t = self.p_baseline * ((target - self.e) * (1 - self.e) * self.error_scale + 1)

        self.b = self.p * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        update_scale_factor = self.input.size(0) * self.p_baseline * self.error_scale

        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        return self.b_t, self.b, self.error_scale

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


class BurstpropHiddenLayer(LayerBase):
    def __init__(self, in_features, out_features, next_features, p_baseline, Y_learning, rec_input, rec_learning, activation_function="sigmoid"):
        super(BurstpropHiddenLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.next_features = next_features

        self.p_baseline = p_baseline

        self.Y_learning = Y_learning
        self.rec_input = rec_input
        self.rec_learning = rec_learning
        self.activation_function = activation_function
        assert self.activation_function == "sigmoid"

        # self.p = self.p_baseline * torch.ones(self.out_features)

        self.W_weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.W_bias = nn.Parameter(torch.zeros(out_features))

        self.Y_weight = nn.Parameter(torch.zeros(next_features, out_features))

        if self.rec_input:
            self.rec_weight = nn.Parameter(torch.zeros(out_features, out_features))

    def forward(self, input, forward_noise=None):
        if forward_noise is not None:
            self.input = input + forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input

        self.soma = F.linear(self.input, self.W_weight, self.W_bias)
        self.e = torch.sigmoid(self.soma)

        return self.e

    def backward(self, next_burst_rates_t, next_burst_rates, feedback_scale):
        Y_input = next_burst_rates.mm(self.Y_weight)
        Y_input_t = next_burst_rates_t.mm(self.Y_weight)

        local_feedback_scale = 1.0
        Y_input *= local_feedback_scale
        Y_input_t *= local_feedback_scale
        feedback_scale *= local_feedback_scale

        if self.rec_input:
            #TODO: Is this the correct code based on equations in the paper?
            p_pre = torch.sigmoid(4.0 * Y_input * (1 - self.e))

            # p_pre = torch.sigmoid(Y_input)
            b_pre = p_pre * self.e
            self.apic = Y_input * (1 - self.e) - b_pre.mm(self.rec_weight.T)
            self.apic_t = Y_input_t * (1 - self.e) - b_pre.mm(self.rec_weight.T)

            # apic = (Y_input - b_pre.mm(self.rec_weight.T)) * (1 - self.e)
            # apic_t = (Y_input_t - b_pre.mm(self.rec_weight.T)) * (1 - self.e)

            # # Ideal case
            # if not hasattr(self, "tmp"):
            #     self.tmp = True
            #     print("Running one-time test code")
            #     self.rec_weight.data = torch.eye(self.rec_weight.shape[0], device=self.rec_weight.device)
            #
            # p_pre = Y_input
            # b_pre = p_pre * self.e
            # apic = (Y_input - p_pre.mm(self.rec_weight.T)) * (1 - self.e)
            # apic_t = (Y_input_t - p_pre.mm(self.rec_weight.T)) * (1 - self.e)
        else:
            self.apic = Y_input * (1 - self.e)
            self.apic_t = Y_input_t * (1 - self.e)

        self.p = torch.sigmoid(4.0 * self.apic)
        self.p_t = torch.sigmoid(4.0 * self.apic_t)

        # self.p = apic
        # self.p_t = apic_t

        # self.p = torch.sigmoid(0.0 * apic)
        # self.p_t = torch.sigmoid(4.0 * (apic_t - apic))

        # self.p_t = torch.sigmoid(4.0 * self.apic * (1 - self.e))
        self.b = self.p * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        update_scale_factor = self.input.size(0) * self.p_baseline * feedback_scale

        self.W_weight.grad = self.delta.transpose(0, 1).mm(self.input) / update_scale_factor
        self.W_bias.grad = torch.sum(self.delta, dim=0) / update_scale_factor

        if self.Y_learning:
            raise NotImplementedError()

        if self.rec_learning:
            self.rec_weight.grad = -self.apic.transpose(0, 1).mm(b_pre) / (self.input.size(0))

            # # Ideal case
            # self.rec_weight.grad = -(Y_input - p_pre.mm(self.rec_weight.T)).transpose(0, 1).mm(p_pre) / (self.input.size(0))

        return self.b_t, self.b, feedback_scale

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