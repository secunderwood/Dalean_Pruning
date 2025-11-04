import torch
import torch.nn.functional as F


def sigmoid_linear(event_input, weight, bias):
    somatic_potential = event_input @ weight.T + bias
    event_rate = torch.sigmoid(somatic_potential)
    return event_rate


def relu_linear(event_input, weight, bias):
    somatic_potential = event_input @ weight.T + bias
    event_rate = torch.relu(somatic_potential)
    return event_rate


def linear(event_input, weight, bias):
    somatic_potential = event_input @ weight.T + bias
    return somatic_potential


def conv_relu(event_input, weight, bias, stride, padding):
    somatic_potential = F.conv2d(event_input, weight, bias, stride=stride, padding=padding, dilation=1, groups=1)
    event_rate = torch.relu(somatic_potential)

    return event_rate


# class ReLUHiddenNeuron(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, event_input, weight, bias):
#         # somatic_potential = F.linear(event_input, weight, bias)
#         somatic_potential = event_input @ weight.T + bias
#         event_rate = torch.relu(somatic_potential)
#
#         # ctx.save_for_backward(event_input, event_rate, weight, bias)
#
#         return event_rate

# class SoftmaxOutputNeuron(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, event_input, weight, bias):
#         # somatic_potential = F.linear(event_input, weight, bias)
#         somatic_potential = event_input @ weight.T + bias
#
#         # ctx.save_for_backward(event_input, somatic_potential, target, weight, bias, Y_weight, Q_weight)
#
#         return somatic_potential