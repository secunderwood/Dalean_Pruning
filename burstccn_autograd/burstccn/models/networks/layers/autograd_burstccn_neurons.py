import torch
import torch.nn.functional as F
from torch.nn.grad import conv2d_weight, conv2d_input


class AutogradSigmoidBurstCCNOutputNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, target, W_weight, bias, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        somatic_potential = event_input @ W_weight.T + bias
        event_rate = torch.sigmoid(somatic_potential)

        ctx.save_for_backward(event_input, event_rate, target, W_weight, bias, Y_weight, Q_weight)
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return event_rate

    @staticmethod
    def backward(ctx, _):
        event_input, event_rate, target, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = event_rate.size(0)
        n_outputs = event_rate.size(1)

        # burst_prob = torch.sigmoid(event_rate - target)
        burst_prob = ctx.p_baseline * ((target - event_rate) * (1 - event_rate) + 1)
        burst_rate = burst_prob * event_rate

        scale_factor = 2.0 / (n_outputs * ctx.p_baseline)

        delta = -(burst_prob - ctx.p_baseline) * event_rate / batch_size * scale_factor
        grad_weight = delta.T @ event_input
        grad_bias = delta.sum(dim=0)

        prev_Y_input = burst_rate @ Y_weight * scale_factor
        prev_Q_input = event_rate @ Q_weight * scale_factor
        # prev_apical = prev_Q_input - prev_Y_input

        grad_Y_weight = None#prev_apical.T @ burst_rate if ctx.Y_learning else None
        grad_Q_weight = None#prev_apical.T @ event_input if ctx.Q_learning else None

        return prev_Y_input, prev_Q_input, _, grad_weight, grad_bias, grad_Y_weight, grad_Q_weight, None, None, None


class AutogradSoftmaxBurstCCNOutputNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, target, W_weight, bias, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        somatic_potential = event_input @ W_weight.T + bias

        ctx.save_for_backward(event_input, somatic_potential, target, W_weight, bias, Y_weight, Q_weight)
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return somatic_potential

    @staticmethod
    def backward(ctx, _):
        event_input, somatic_potential, target, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = somatic_potential.size(0)

        event_rate = F.softmax(somatic_potential, dim=1)

        kappa = 1e-5
        # burst_prob = torch.sigmoid(event_rate - target)
        # burst_prob = ctx.p_baseline * ((target - event_rate) * (1 - event_rate) + 1)
        # burst_prob = torch.min(ctx.p_baseline * (kappa * (target - event_rate) / (event_rate + 1e-8) + 1), torch.ones_like(event_rate))
        burst_prob = torch.sigmoid(4.0 * kappa*(target - event_rate) / (event_rate + 1e-8))
        burst_rate = burst_prob * event_rate

        delta = -(burst_prob - ctx.p_baseline) * event_rate / kappa / batch_size
        grad_weight = delta.T @ event_input
        grad_bias = delta.sum(dim=0)

        prev_Y_input = burst_rate @ Y_weight / kappa
        prev_Q_input = event_rate @ Q_weight / kappa
        # prev_apical = prev_Q_input - prev_Y_input

        grad_Y_weight = None#prev_apical.T @ burst_rate if ctx.Y_learning else None
        grad_Q_weight = None#prev_apical.T @ event_input if ctx.Q_learning else None

        return prev_Y_input, prev_Q_input, _, grad_weight, grad_bias, grad_Y_weight, grad_Q_weight, None, None, None


class AutogradSigmoidBurstCCNHiddenNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, W_weight, bias, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        somatic_potential = event_input @ W_weight.T + bias
        event_rate = torch.sigmoid(somatic_potential)

        ctx.save_for_backward(event_input, event_rate, W_weight, bias, Y_weight, Q_weight)
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return event_rate, event_rate.clone()

    @staticmethod
    def backward(ctx, Y_input, Q_input):
        event_input, event_rate, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = event_rate.size(0)

        apical = Q_input - Y_input

        burst_prob = torch.sigmoid(4.0 * apical * (1.0 - event_rate))
        burst_rate = burst_prob * event_rate

        delta = -(burst_prob - ctx.p_baseline) * event_rate / batch_size
        grad_weight = delta.T @ event_input
        grad_bias = delta.sum(dim=0)

        prev_Y_input = burst_rate @ Y_weight
        prev_Q_input = event_rate @ Q_weight

        if ctx.Y_learning or ctx.Q_learning:
            prev_apical = prev_Q_input - prev_Y_input
            grad_Y_weight = prev_apical.T @ burst_rate if ctx.Y_learning else None
            grad_Q_weight = prev_apical.T @ event_input if ctx.Q_learning else None
        else:
            grad_Y_weight, grad_Q_weight = None, None

        return prev_Y_input, prev_Q_input, grad_weight, grad_bias, grad_Y_weight, grad_Q_weight, None, None, None


class AutogradReLUBurstCCNHiddenNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, W_weight, bias, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        somatic_potential = event_input @ W_weight.T + bias
        event_rate = torch.relu(somatic_potential)

        ctx.save_for_backward(event_input, event_rate, W_weight, bias, Y_weight, Q_weight)
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return event_rate, event_rate.clone()

    @staticmethod
    def backward(ctx, Y_input, Q_input):
        event_input, event_rate, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = event_rate.size(0)

        apical = Q_input - Y_input

        # burst_prob = torch.sigmoid(4.0 * apical * (1.0 - event_rate))
        burst_prob = ctx.p_baseline * torch.ones_like(apical)
        non_zero_mask = event_rate > 1e-8
        burst_prob[non_zero_mask] = torch.sigmoid(4.0 * apical[non_zero_mask] / event_rate[non_zero_mask])

        burst_rate = burst_prob * event_rate

        delta = -(burst_prob - ctx.p_baseline) * event_rate / batch_size
        grad_weight = delta.T @ event_input
        grad_bias = delta.sum(dim=0)

        prev_Y_input = burst_rate @ Y_weight
        prev_Q_input = event_rate @ Q_weight

        if ctx.Y_learning or ctx.Q_learning:
            prev_apical = prev_Q_input - prev_Y_input
            grad_Y_weight = prev_apical.T @ burst_rate if ctx.Y_learning else None
            grad_Q_weight = prev_apical.T @ event_input if ctx.Q_learning else None
        else:
            grad_Y_weight, grad_Q_weight = None, None

        return prev_Y_input, prev_Q_input, grad_weight, grad_bias, grad_Y_weight, grad_Q_weight, None, None, None


class AutogradSigmoidConvBurstCCNHiddenNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, W_weight, bias, stride, padding, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        # somatic_potential = cudnn_convolution.convolution(input, W_weight, bias, stride, padding, (1, 1), 1, False, False)
        somatic_potential = F.conv2d(event_input, W_weight, bias, stride, padding, dilation=1, groups=1)

        event_rate = torch.sigmoid(somatic_potential)

        ctx.save_for_backward(event_input, event_rate, W_weight, bias, Y_weight, Q_weight)
        ctx.stride = stride
        ctx.padding = padding
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return event_rate, event_rate.clone()

    @staticmethod
    def backward(ctx, Y_input, Q_input):
        event_input, event_rate, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = event_rate.size(0)

        apical = Q_input - Y_input

        burst_prob = torch.sigmoid(4.0 * apical * (1.0 - event_rate))
        burst_rate = burst_prob * event_rate

        delta = -(burst_prob - ctx.p_baseline) * event_rate / batch_size

        # grad_weight = delta.T @ event_input
        # grad_bias = delta.sum(dim=0)

        grad_weight = conv2d_weight(event_input, W_weight.shape, delta, ctx.stride, ctx.padding, (1, 1), 1)
        grad_bias = delta.sum(dim=[0, 2, 3]).squeeze(0)

        # prev_Y_input = burst_rate @ Y_weight
        # prev_Q_input = event_rate @ Q_weight

        prev_Y_input = conv2d_input(event_input.shape, Y_weight, burst_rate, ctx.stride, ctx.padding, (1, 1), 1)
        prev_Q_input = conv2d_input(event_input.shape, Q_weight, burst_rate, ctx.stride, ctx.padding, (1, 1), 1)

        if ctx.Y_learning or ctx.Q_learning:
            prev_apical = prev_Q_input - prev_Y_input
            grad_Y_weight = prev_apical.T @ burst_rate if ctx.Y_learning else None
            grad_Q_weight = prev_apical.T @ event_input if ctx.Q_learning else None
        else:
            grad_Y_weight, grad_Q_weight = None, None

        return prev_Y_input, prev_Q_input, grad_weight, grad_bias, None, None, grad_Y_weight, grad_Q_weight, None, None, None


class AutogradReLUConvBurstCCNHiddenNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, event_input, _, W_weight, bias, stride, padding, Y_weight, Q_weight, p_baseline, Q_learning, Y_learning):
        # somatic_potential = F.linear(event_input, W_weight, bias)
        # somatic_potential = cudnn_convolution.convolution(input, W_weight, bias, stride, padding, (1, 1), 1, False, False)
        somatic_potential = F.conv2d(event_input, W_weight, bias, stride, padding, dilation=1, groups=1)

        event_rate = torch.relu(somatic_potential)

        ctx.save_for_backward(event_input, event_rate, W_weight, bias, Y_weight, Q_weight)
        ctx.stride = stride
        ctx.padding = padding
        ctx.p_baseline = p_baseline
        ctx.Q_learning = Q_learning
        ctx.Y_learning = Y_learning

        return event_rate, event_rate.clone()

    @staticmethod
    def backward(ctx, Y_input, Q_input):
        event_input, event_rate, W_weight, bias, Y_weight, Q_weight = ctx.saved_tensors
        batch_size = event_rate.size(0)

        apical = Q_input - Y_input

        # burst_prob = torch.sigmoid(4.0 * apical * (1.0 - event_rate))
        burst_prob = ctx.p_baseline * torch.ones_like(apical)
        non_zero_mask = event_rate > 1e-8
        burst_prob[non_zero_mask] = torch.sigmoid(4.0 * apical[non_zero_mask] / event_rate[non_zero_mask])

        burst_rate = burst_prob * event_rate

        # delta = -(burst_prob - ctx.p_baseline) * event_rate
        delta = -(burst_rate - ctx.p_baseline * event_rate) / batch_size

        # delta = -apical * (event_rate > 0) * event_rate
        # burst_rate = (event_rate * ctx.p_baseline) - delta

        # grad_weight = delta.T @ event_input
        # grad_bias = delta.sum(dim=0)

        grad_weight = conv2d_weight(event_input, W_weight.shape, delta, ctx.stride, ctx.padding, (1, 1), 1)
        grad_bias = delta.sum(dim=[0, 2, 3]).squeeze(0)

        # prev_Y_input = burst_rate @ Y_weight
        # prev_Q_input = event_rate @ Q_weight

        prev_Y_input = conv2d_input(event_input.shape, Y_weight, burst_rate, ctx.stride, ctx.padding, (1, 1), 1)
        prev_Q_input = conv2d_input(event_input.shape, Q_weight, event_rate, ctx.stride, ctx.padding, (1, 1), 1)

        if ctx.Y_learning or ctx.Q_learning:
            prev_apical = prev_Q_input - prev_Y_input

            grad_Y_weight = (torch.bmm(burst_rate.view(burst_rate.size(0), burst_rate.size(1), -1), F.unfold(prev_apical, kernel_size=Y_weight.shape[-2:], stride=ctx.stride, padding=ctx.padding).transpose(1, 2)).sum(dim=0).view(Y_weight.shape)) if ctx.Y_learning else None
            grad_Q_weight = prev_apical.T @ event_input if ctx.Q_learning else None
        else:
            grad_Y_weight, grad_Q_weight = None, None

        return prev_Y_input, prev_Q_input, grad_weight, grad_bias, None, None, grad_Y_weight, grad_Q_weight, None, None, None
        # else:
        # apical = Q_input - Y_input
        #
        # # burst_prob = ctx.p_baseline * torch.ones_like(apical)
        # # non_zero_mask = event_rate > 1e-8
        # # burst_prob[non_zero_mask] = torch.sigmoid(4.0 * apical[non_zero_mask] / event_rate[non_zero_mask])
        #
        # # burst_rate = event_rate * burst_prob
        # burst_rate = ctx.p_baseline * event_rate + apical * (event_rate > 0).to(Y_input.dtype)
        #
        # # delta = (ctx.p_baseline * event_rate - burst_rate)
        # batch_size = 128
        # delta = -apical * (event_rate > 0).to(Y_input.dtype) / batch_size
        #
        # grad_weight = conv2d_weight(event_input, W_weight.shape, delta, stride=ctx.stride, padding=ctx.padding)
        # grad_bias = delta.sum(dim=[0, 2, 3]).squeeze(0)
        #
        # prev_Y_input = conv2d_input(event_input.shape, Y_weight, burst_rate, stride=ctx.stride, padding=ctx.padding)
        # prev_Q_input = conv2d_input(event_input.shape, Q_weight, event_rate, stride=ctx.stride, padding=ctx.padding)
        #
        # grad_Y_weight, grad_Q_weight = None, None
        #
        # return prev_Y_input, prev_Q_input, grad_weight, grad_bias, grad_Y_weight, grad_Q_weight, None, None, None, None, None