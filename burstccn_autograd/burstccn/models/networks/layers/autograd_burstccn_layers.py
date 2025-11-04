import torch
from torch import nn
from torch.nn.modules.utils import _pair

from burstccn.models.networks.layers.ann_neurons import relu_linear, linear, conv_relu, sigmoid_linear
from burstccn.models.networks.layers.autograd_burstccn_neurons import AutogradSigmoidBurstCCNHiddenNeuron, AutogradSigmoidBurstCCNOutputNeuron, \
    AutogradSigmoidConvBurstCCNHiddenNeuron, AutogradReLUConvBurstCCNHiddenNeuron, AutogradSoftmaxBurstCCNOutputNeuron
from burstccn.models.networks.layers.autograd_burstccn_neurons import AutogradReLUBurstCCNHiddenNeuron


class AutogradBurstCCNHiddenLayer(nn.Module):
    def __init__(self, input_size, output_size, p_baseline, Y_learning, Q_learning, activation_function='sigmoid',
                 use_QY_weights=False):
        super().__init__()

        self.p_baseline = p_baseline
        self.Y_learning = Y_learning
        self.Q_learning = Q_learning

        self.W_weight = nn.Parameter(torch.Tensor(output_size, input_size))
        self.W_bias = nn.Parameter(torch.Tensor(output_size))

        if use_QY_weights:
            self.Y_weight = nn.Parameter(torch.Tensor(output_size, input_size), requires_grad=Y_learning)
            self.Q_weight = nn.Parameter(torch.Tensor(output_size, input_size), requires_grad=Q_learning)

        self.activation_function = activation_function

        if activation_function == 'sigmoid':
            self.neuron_func = AutogradSigmoidBurstCCNHiddenNeuron
            self.bp_neuron_func = sigmoid_linear
        elif activation_function == 'relu':
            self.neuron_func = AutogradReLUBurstCCNHiddenNeuron
            self.bp_neuron_func = relu_linear
        else:
            raise NotImplementedError(f"Activation function '{activation_function}' is not implemented.")

    def forward(self, x, use_backprop=False):
        # Two forward passes to enable gradients for the backwards pass to work with two gradients
        if use_backprop:
            return self.bp_neuron_func(x[0], self.W_weight, self.W_bias), None
        else:
            return self.neuron_func.apply(x[0], x[1], self.W_weight, self.W_bias, self.Y_weight, self.Q_weight, self.p_baseline, self.Q_learning, self.Y_learning)

    # def apply_weight_constraints(self):
    #     self.Y_weight.data = -self.weight.data.clone()
    #     self.Q_weight.data = self.Y_weight.data.clone() * self.p_baseline


class AutogradBurstCCNOutputLayer(nn.Module):
    def __init__(self, input_size, output_size, p_baseline, Y_learning, Q_learning, activation_function='sigmoid'):
        super().__init__()

        self.p_baseline = p_baseline
        self.Y_learning = Y_learning
        self.Q_learning = Q_learning

        self.W_weight = nn.Parameter(torch.Tensor(output_size, input_size))
        self.W_bias = nn.Parameter(torch.Tensor(output_size))

        self.Y_weight = nn.Parameter(torch.Tensor(output_size, input_size), requires_grad=Y_learning)
        self.Q_weight = nn.Parameter(torch.Tensor(output_size, input_size), requires_grad=Q_learning)

        self.activation_function = activation_function

        if activation_function == 'sigmoid':
            self.neuron_func = AutogradSigmoidBurstCCNOutputNeuron
            self.bp_neuron_func = sigmoid_linear
        elif activation_function == 'softmax':
            self.neuron_func = AutogradSoftmaxBurstCCNOutputNeuron
            self.bp_neuron_func = linear
        else:
            raise NotImplementedError(f"Activation function '{activation_function}' is not implemented.")

    def forward(self, x, target, use_backprop=False):
        if use_backprop:
            return self.bp_neuron_func(x[0], self.W_weight, self.W_bias)
        else:
            return self.neuron_func.apply(x[0], x[1], target, self.W_weight, self.W_bias, self.Y_weight, self.Q_weight, self.p_baseline, self.Q_learning, self.Y_learning)

    # def apply_weight_constraints(self):
    #     self.Y_weight.data = -self.weight.data.clone()
    #     self.Q_weight.data = self.Y_weight.data.clone() * self.p_baseline


class AutogradConvBurstCCNHiddenLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, p_baseline, Y_learning, Q_learning, activation_function='sigmoid'):
        super().__init__()

        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.W_weight = nn.Parameter(torch.Tensor(out_channels, in_channels, *kernel_size))
        self.W_bias   = nn.Parameter(torch.Tensor(out_channels))

        self.Y_weight = nn.Parameter(torch.Tensor(out_channels, in_channels, *kernel_size), requires_grad=Y_learning)
        self.Q_weight = nn.Parameter(torch.Tensor(out_channels, in_channels, *kernel_size), requires_grad=Q_learning)
        self.p_baseline = p_baseline

        self.Q_learning = Q_learning
        self.Y_learning = Y_learning
        self.activation_function = activation_function

        if activation_function == 'sigmoid':
            self.neuron_func = AutogradSigmoidConvBurstCCNHiddenNeuron
            self.bp_neuron_func = sigmoid_linear
        elif activation_function == 'relu':
            self.neuron_func = AutogradReLUConvBurstCCNHiddenNeuron
            self.bp_neuron_func = conv_relu
        else:
            raise NotImplementedError(f"Activation function '{activation_function}' is not implemented.")

    def forward(self, x, use_backprop=False):
        if use_backprop:
            return self.bp_neuron_func(x[0], self.W_weight, self.W_bias, self.stride, self.padding), None
        else:
            return self.neuron_func.apply(x[0], x[1], self.W_weight, self.W_bias, self.stride, self.padding, self.Y_weight, self.Q_weight, self.p_baseline, self.Q_learning, self.Y_learning)

    # def apply_weight_constraints(self):
    #     self.Y_weight.data = -self.weight.data.clone()
    #     self.Q_weight.data = self.Y_weight.data.clone() * self.p_baseline
