import copy
import math
import random
import warnings
from collections import defaultdict, deque
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch import nn
from torch.nn import init
from torchvision.transforms import transforms


def phi(x):
    return 0.2 + 0.6 * x


def invphi(x):
    return (x - 0.2) / 0.6


def similarity(vec1, vec2):
    if torch.linalg.norm(vec1) < 1e-8 or torch.linalg.norm(vec2) < 1e-8:
        warnings.warn("Small vector in similarity!")
    #     return torch.tensor(1.0, device=vec1.device)
    # else:
    vec1 = vec1.type(torch.float64)
    vec2 = vec2.type(torch.float64)
    # return F.cosine_similarity(vec1 / torch.linalg.norm(vec1), vec2 / torch.linalg.norm(vec2), dim=0).clip(-1.0, 1.0)
    return F.cosine_similarity(vec1 / torch.linalg.norm(vec1), vec2 / torch.linalg.norm(vec2), dim=0, eps=1e-20).clip(-1.0, 1.0)


class Flatten(nn.Module):
    def forward(self, x):
        self.input_size = x.size()
        return x.view(self.input_size[0], -1)

    def backward(self, b_input, b_input_t, b_input_bp, b_input_fa):
        return b_input.view(self.input_size), b_input_t.view(self.input_size), b_input_bp.view(self.input_size), b_input_fa.view(self.input_size)


class BurstCCNOutputLayer(nn.Module):
    def __init__(self, in_features, out_features, p_baseline, weight_Y_learning, weight_Q_learning, device):
        super(BurstCCNOutputLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.p_baseline = p_baseline

        self.forward_noise = None
        # self.weight_Y_learning = weight_Y_learning
        # self.weight_Q_learning = weight_Q_learning

        self.weight = nn.Parameter(torch.Tensor(out_features, in_features).to(device), requires_grad=False)
        self.bias = nn.Parameter(torch.Tensor(out_features).to(device), requires_grad=False)

        # self.weight_Y = torch.Tensor(out_features, in_features).to(device)
        # self.weight_Q = torch.Tensor(out_features, in_features).to(device)

        self.delta_weight = nn.Parameter(torch.zeros(out_features, in_features).to(device), requires_grad=False)
        self.delta_bias = nn.Parameter(torch.zeros(out_features).to(device), requires_grad=False)

        self.p = self.p_baseline * torch.ones(self.out_features).to(device)

        # if self.weight_Y_learning:
        #     self.delta_weight_Y = torch.zeros(out_features, in_features).to(device)
        #
        # if self.weight_Q_learning:
        #     self.delta_weight_Q = torch.zeros(out_features, in_features).to(device)

    def forward(self, input):
        if self.forward_noise is not None:
            self.input = input + self.forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input
        self.e = torch.sigmoid(F.linear(self.input, self.weight, self.bias))
        self.v = F.linear(self.input, self.weight, self.bias)
        return self.e

    def backward(self, b_input):
        # #TODO: remove
        if b_input is None:
            b_input = self.e

        self.grad_rate = (b_input - self.e)

        self.p = self.p_baseline
        self.p_t = self.p_baseline * ((b_input - self.e) * (1 - self.e) + 1)

        self.b = self.p * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        self.delta_bp = -(b_input - self.e) * self.e * (1 - self.e)
        self.delta_fa = -(b_input - self.e) * self.e * (1 - self.e)

        batch_size = self.delta.shape[0]
        # print(f'input: {self.input.shape}, delta: {self.delta.shape}')
        self.grad_weight = self.delta.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias = torch.sum(self.delta, dim=0) / batch_size
        # print(f'grad_weight: {self.grad_weight.shape}, grad_bias: {self.grad_bias.shape}')

        self.grad_weight_bp = self.delta_bp.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias_bp = torch.sum(self.delta_bp, dim=0) / batch_size

        self.grad_weight_fa = self.delta_fa.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias_fa = torch.sum(self.delta_fa, dim=0) / batch_size

        # if self.weight_Y_learning:
        #     delta = -(self.p_t - self.p_baseline) * self.e
        #     self.grad_weight_Y = delta.transpose(0, 1).mm(self.input)
        #
        # if self.weight_Q_learning:
        #     delta = -(self.p_t - self.p_baseline) * self.e
        #     self.grad_weight_Q = delta.transpose(0, 1).mm(self.input)

        return self.b_t, self.e, self.delta_bp.mm(self.weight), self.delta_fa

    def update_weights(self, weight_update, bias_update, weight_decay):
        self.weight.data += weight_update - weight_decay * self.weight.data
        self.bias.data += bias_update - weight_decay * self.bias.data

    def update_secondary_weights(self, lr_Q, lr_Y):
        pass

    # def update_weights(self, lr, lr_Y, lr_Q, momentum=0, weight_decay=0):
    #     self.delta_weight = -lr * self.grad_weight + momentum * self.delta_weight
    #     self.delta_bias = -lr * self.grad_bias + momentum * self.delta_bias
    #
    #     self.weight += self.delta_weight - weight_decay * self.weight
    #     self.bias += self.delta_bias

    # if self.weight_Y_learning:
    #     self.delta_weight_Y = -lr * self.grad_weight_Y / batch_size + momentum * self.delta_weight_Y
    #
    #     self.weight_Y += self.delta_weight_Y - weight_decay * self.weight_Y
    #
    # if self.weight_Q_learning:
    #     self.delta_weight_Q = -lr * self.grad_weight_Q / batch_size + momentum * self.delta_weight_Q
    #
    #     self.weight_Q += self.delta_weight_Q - weight_decay * self.weight_Q

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )


class BurstCCNHiddenLayer(nn.Module):
    def __init__(self, in_features, out_features, next_features, p_baseline, weight_Y_learning, weight_Q_learning,
                 device, ablation_scale=0, online_ablation=False, abl_active_units=False):
        super(BurstCCNHiddenLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.p_baseline = p_baseline

        self.forward_noise = None

        self.weight_Y_learning = weight_Y_learning
        self.weight_Q_learning = weight_Q_learning

        self.weight = nn.Parameter(torch.Tensor(out_features, in_features).to(device), requires_grad=False)
        self.bias = nn.Parameter(torch.Tensor(out_features).to(device), requires_grad=False)

        self.weight_Y = nn.Parameter(torch.Tensor(next_features, out_features).to(device), requires_grad=False)
        self.weight_Q = nn.Parameter(torch.Tensor(next_features, out_features).to(device), requires_grad=False)

        self.delta_weight = nn.Parameter(torch.zeros(out_features, in_features).to(device), requires_grad=False)
        self.delta_bias = nn.Parameter(torch.zeros(out_features).to(device), requires_grad=False)

        self.mask = nn.Parameter(torch.ones(out_features).to(device), requires_grad=False)

        self.v_std = torch.Tensor(out_features).to(device)
        self.v_mean = torch.Tensor(out_features).to(device)

        if self.weight_Y_learning:
            self.delta_weight_Y = nn.Parameter(torch.zeros(next_features, out_features).to(device), requires_grad=False)

        if self.weight_Q_learning:
            self.delta_weight_Q = nn.Parameter(torch.zeros(next_features, out_features).to(device), requires_grad=False)

        self.ablation_scale = ablation_scale
        self.abl_active_units = abl_active_units

        self.online_ablation = online_ablation
        if online_ablation:
            self.init_bye_units()

    def init_bye_units(self):
        # 1. This should be called only after loading state dict
        # because the saved mask will need to be rewritten
        if self.ablation_scale > 0:
            n_to_cull = int(self.ablation_scale * self.out_features)
            # this would be used if you would be picking the units randomly
            # byeUnits = np.random.choice(self.out_features,size=n_to_cull,replace=False)
            self.mask.fill_(1)
            self.mask[:n_to_cull] = 0
            print('**********This layer is being ablated by the scale: ',
                  self.ablation_scale, '\n\n')
            # print(self.mask)

    def forward(self, input):
        if self.forward_noise is not None:
            self.input = input + self.forward_noise * torch.randn(input.shape, device=input.device)
        else:
            self.input = input

        # v = F.linear(self.input, self.weight, self.bias)
        # self.v_mean = v.mean(-1)
        # self.v_std = v.std(-1) + 1e-6
        # print('mean shape: ', self.v_mean.shape)
        # print('std shape: ', self.v_std.shape)
        # print('v shape: ', v.shape)
        # v = (v - self.v_mean.unsqueeze(-1)) / self.v_std.unsqueeze(-1)
        # print(' means and std of v: ', v.mean(-1), v.std(-1))
        self.e = torch.sigmoid(F.linear(self.input, self.weight, self.bias)) * self.mask
        # self.e = torch.sigmoid(v) * self.mask

        self.v = F.linear(self.input, self.weight, self.bias)

        if self.ablation_scale > 0 and self.online_ablation == False:
            if self.abl_active_units:
                raise NotImplementedError
            else:
                # print('ablation_scale: ', self.ablation_scale)
                byeUnits = np.random.choice(self.e.size(-1), size=int(self.ablation_scale * self.out_features),
                                            replace=False)
                # print('self.e.size(-1): ', self.e.size(-1), ' | size: ', int(self.ablation_scale * self.out_features), ' | len(byeUnits): ', len(byeUnits))

            self.e[:, byeUnits] = 0
        # print('******After ablation, the event rates: ', self.e,'\n\n')

        return self.e

    def backward(self, b_t_input, e_input, b_input_bp, next_delta_fa):

        self.Y_input = b_t_input.mm(self.weight_Y)
        self.Q_input = e_input.mm(self.weight_Q)

        # Previous code
        # self.apic = b_t_input.mm(self.weight_Y) - e_input.mm(self.weight_Q) # equivalent to - partial L/partial e in linear regime

        self.apic = self.Y_input - self.Q_input  # equivalent to - partial L/partial e in linear regime
        self.grad_rate = -self.apic
        # print('apic shape:',self.apic.shape)
        # self.p_t = torch.sigmoid(4.0 * self.apic * (1 - self.e) / torch.linalg.norm(self.apic))
        # print(self.v_std.unsqueeze(-1))
        # self.p_t = torch.sigmoid(4.0 * self.apic * (1 - self.e) * self.v_std.unsqueeze(-1))
        # print(self.p_t)

        self.p_t = torch.sigmoid(4.0 * self.apic * (1 - self.e))

        self.b = self.p_baseline * self.e
        self.b_t = self.p_t * self.e

        self.delta = -(self.b_t - self.b)

        self.delta_bp = b_input_bp * self.e * (1 - self.e)
        self.delta_fa = next_delta_fa.mm(self.weight_Y) * self.e * (1 - self.e)

        batch_size = self.delta.shape[0]
        # print(f'input: {self.input.shape}, delta: {self.delta.shape}')
        self.grad_weight = self.delta.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias = torch.sum(self.delta, dim=0) / batch_size
        # print(f'grad_weight: {self.grad_weight.shape}, grad_bias: {self.grad_bias.shape}')

        self.grad_weight_bp = self.delta_bp.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias_bp = torch.sum(self.delta_bp, dim=0) / batch_size

        self.grad_weight_fa = self.delta_fa.transpose(0, 1).mm(self.input) / batch_size
        self.grad_bias_fa = torch.sum(self.delta_fa, dim=0) / batch_size

        if self.weight_Y_learning:
            delta = self.apic
            self.grad_weight_Y = e_input.transpose(0, 1).mm(delta) / batch_size

        if self.weight_Q_learning:
            delta = self.apic
            self.grad_weight_Q = -e_input.transpose(0, 1).mm(delta) / batch_size

        return self.b_t, self.e, self.delta_bp.mm(self.weight), self.delta_fa

    def update_weights(self, weight_update, bias_update, weight_decay):
        self.weight.data += weight_update - weight_decay * self.weight.data
        self.bias.data += bias_update - weight_decay * self.bias.data

    def update_secondary_weights(self, lr_Q, lr_Y):
        if self.weight_Y_learning:
            self.delta_weight_Y.data = -lr_Y * self.grad_weight_Y
            self.weight_Y.data += self.delta_weight_Y

        if self.weight_Q_learning:
            self.delta_weight_Q.data = -lr_Q * self.grad_weight_Q
            self.weight_Q.data += self.delta_weight_Q

    # def update_weights(self, lr, lr_Y, lr_Q, momentum=0, weight_decay=0):
    #     self.delta_weight = -lr * self.grad_weight + momentum * self.delta_weight
    #     self.delta_bias = -lr * self.grad_bias + momentum * self.delta_bias
    #
    #     self.weight += self.delta_weight - weight_decay * self.weight
    #     self.bias += self.delta_bias
    #
    #     if self.weight_Y_learning:
    #         self.delta_weight_Y = -lr_Y * self.grad_weight_Y + momentum * self.delta_weight_Y
    #         self.weight_Y += self.delta_weight_Y - weight_decay * self.weight_Y
    #
    #     if self.weight_Q_learning:
    #         self.delta_weight_Q = -lr_Q * self.grad_weight_Q + momentum * self.delta_weight_Q
    #         self.weight_Q += self.delta_weight_Q - weight_decay * self.weight_Q

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )


class BurstCCN(nn.Module):
    def __init__(self, n_inputs, n_outputs, p_baseline, n_hidden_layers, n_hidden_units, W_scale, Y_mode, Q_mode,
                 Y_scale,
                 Q_scale, Y_learning, Q_learning, device, ablation_scale=0, online_ablation=False):
        super(BurstCCN, self).__init__()

        self.n_inputs = n_inputs
        self.n_outputs = n_outputs

        self.p_baseline = p_baseline

        self.W_scale = W_scale

        assert Y_mode in ['tied', 'symmetric_init', 'random_init']
        self.Y_mode = Y_mode
        self.Y_scale = Y_scale

        assert Q_mode in ['tied', 'symmetric_init', 'random_init', 'W_symmetric_init']
        self.Q_mode = Q_mode
        self.Q_scale = Q_scale

        self.Y_learning = Y_learning
        self.Q_learning = Q_learning

        self.device = device
        self.ablation_scale = ablation_scale

        self.feature_layers = []

        self.feature_layers.append(Flatten())

        self.classification_layers = []

        self.weight_updates = None
        self.bias_updates = None

        if n_hidden_layers == 0:
            self.classification_layers.append(
                BurstCCNOutputLayer(n_inputs, n_outputs, p_baseline, Y_learning, Q_learning, device))
        elif n_hidden_layers == 1:
            self.classification_layers.append(
                BurstCCNHiddenLayer(n_inputs, n_hidden_units, n_outputs, p_baseline, Y_learning, Q_learning, device,
                                    ablation_scale, online_ablation))
            self.classification_layers.append(
                BurstCCNOutputLayer(n_hidden_units, n_outputs, p_baseline, Y_learning, Q_learning, device))
        else:
            # check if ablation scale is an int or a list.
            # if list, init each layer with the specified abl scale.
            if isinstance(ablation_scale, Iterable):
                HOMOG_ABL = False
            else:
                HOMOG_ABL = True

            if not HOMOG_ABL:
                abl_scale = ablation_scale[0]
            else:
                abl_scale = ablation_scale
            self.classification_layers.append(
                BurstCCNHiddenLayer(n_inputs, n_hidden_units, n_hidden_units, p_baseline, Y_learning,
                                    Q_learning, device, abl_scale, online_ablation))

            for i in range(1, n_hidden_layers - 1):
                if not HOMOG_ABL:
                    abl_scale = ablation_scale[i]
                if i == 1:
                    self.classification_layers.append(
                        BurstCCNHiddenLayer(n_hidden_units, n_hidden_units, n_hidden_units, p_baseline, Y_learning,
                                            Q_learning, device, abl_scale, online_ablation))

                else:
                    self.classification_layers.append(
                        BurstCCNHiddenLayer(n_hidden_units, n_hidden_units, n_hidden_units, p_baseline, Y_learning,
                                            Q_learning, device, abl_scale, online_ablation))

            if not HOMOG_ABL:
                abl_scale = ablation_scale[-1]
            self.classification_layers.append(
                BurstCCNHiddenLayer(n_hidden_units, n_hidden_units, n_outputs, p_baseline, Y_learning,
                                    Q_learning, device, abl_scale, online_ablation))
            self.classification_layers.append(
                BurstCCNOutputLayer(n_hidden_units, n_outputs, p_baseline, Y_learning, Q_learning, device))

        self.out = nn.Sequential(*(self.feature_layers + self.classification_layers))

        self._initialize_weights()

    # def reinit_ablation_scale(scale)

    # TODO: temp
    def set_forward_noise(self, forward_noise):
        for layer in self.classification_layers:
            layer.forward_noise = forward_noise

    def forward(self, x):
        return self.out(x)

    def backward(self, target):
        burst_rate, event_rate, feedback_bp, feedback_fa = self.classification_layers[-1].backward(target)
        for i in range(len(self.classification_layers) - 2, -1, -1):
            burst_rate, event_rate, feedback_bp, feedback_fa = self.classification_layers[i].backward(burst_rate,
                                                                                                      event_rate,
                                                                                                      feedback_bp,
                                                                                                      feedback_fa)

    def update_weights(self, lrs_Y, lrs_Q, optimiser, weight_decay=0, global_cost=None, use_backprop=False,
                       use_feedback_alignment=False):
        # print('\n\n update weights')
        assert not (use_backprop and use_feedback_alignment)

        if use_backprop:
            weight_grads = [self.classification_layers[i].grad_weight_bp.detach() for i in
                            range(len(self.classification_layers))]
            bias_grads = [self.classification_layers[i].grad_bias_bp.detach() for i in
                          range(len(self.classification_layers))]
        elif use_feedback_alignment:
            weight_grads = [self.classification_layers[i].grad_weight_fa.detach() for i in
                            range(len(self.classification_layers))]
            bias_grads = [self.classification_layers[i].grad_bias_fa.detach() for i in
                          range(len(self.classification_layers))]
        else:
            weight_grads = [self.classification_layers[i].grad_weight.detach() for i in
                            range(len(self.classification_layers))]
            bias_grads = [self.classification_layers[i].grad_bias.detach() for i in
                          range(len(self.classification_layers))]

        # print('update buffer --- ')
        optimiser.update_buffers(weight_grads=weight_grads, bias_grads=bias_grads,
                                     layers=self.classification_layers)
        # print('computer updatet ****')

        weight_updates, bias_updates = optimiser.compute_updates(weight_grads=weight_grads,
                                                                 bias_grads=bias_grads)
        # self.weight_updates = weight_updates
        # self.bias_updates = bias_updates
        # print(f'len(weight_updates) {len(weight_updates)}, len(bias_update) {len(bias_updates)}')
        # print('loop through layers to call update_weights')
        for i in range(len(self.classification_layers)):
            # print(f'shape of weight_update[{i}]: {weight_updates[i].shape}')
            self.classification_layers[i].update_weights(weight_updates[i], bias_updates[i], weight_decay=weight_decay)
            self.classification_layers[i].update_secondary_weights(lr_Y=lrs_Y[i], lr_Q=lrs_Q[i])

        # for i in range(len(self.classification_layers)):
        #     self.classification_layers[i].update_weights(lr=lr[i], lr_Y=lr_Y[i], lr_Q=lr_Q[i], momentum=momentum,
        #                                                  weight_decay=weight_decay)
        # print('applied tied contraints')
        for i in range(len(self.classification_layers)):
            if i < len(self.classification_layers) - 1:
                if self.Y_mode == 'tied':
                    self.classification_layers[i].weight_Y.data = self.Y_scale * copy.deepcopy(
                        self.classification_layers[i + 1].weight)
                if self.Q_mode == 'tied':
                    self.classification_layers[i].weight_Q.data = self.p_baseline * copy.deepcopy(
                        self.classification_layers[i].weight_Y)
        # print('\n\n ============================================= \n\n')

    def loss(self, output, target):
        return F.mse_loss(output, target)

    def weight_angles_W_Y(self):
        weight_angles = []

        for i in range(1, len(self.classification_layers)):
            weight_angles.append((180 / math.pi) * torch.acos(
                similarity(self.classification_layers[i].weight.flatten(),
                           self.classification_layers[i - 1].weight_Y.flatten())).item())

        return weight_angles

    def weight_angles_Q_Y(self):
        weight_angles = []

        for i in range(len(self.classification_layers) - 1):
            weight_angles.append((180.0 / math.pi) * torch.acos(
                similarity(self.classification_layers[i].weight_Y.flatten(),
                           self.classification_layers[i].weight_Q.flatten())).item())

        return weight_angles

    def global_weight_angle_Q_Y(self):
        Y_weights = []
        Q_weights = []

        for i in range(len(self.classification_layers) - 1):
            Y_weights.append(self.classification_layers[i].weight_Y.flatten())
            Q_weights.append(self.classification_layers[i].weight_Q.flatten())

        Y_weights = torch.cat(Y_weights)
        Q_weights = torch.cat(Q_weights)

        a = (180.0 / math.pi) * (torch.acos(similarity(Y_weights,
                                                       Q_weights))).item()

        return a

    def Q_Y_input_angles(self):
        Q_Y_input_angles = []

        for i in range(len(self.classification_layers) - 1):
            Q_Y_input_angles.append((180.0 / math.pi) * torch.acos(
                similarity(self.classification_layers[i].Y_input.flatten(),
                           self.classification_layers[i].Q_input.flatten())).item())

        return Q_Y_input_angles

    def bp_angles(self):
        bp_angles = []

        for i in range(len(self.classification_layers)):
            # a = np.mean([(180.0 / math.pi) * (torch.acos(
            #     similarity(self.classification_layers[i].delta[j].flatten(),
            #                self.classification_layers[i].delta_bp[j].flatten()))).cpu()
            #              for j in range(self.classification_layers[i].delta.shape[0])])

            a = (180.0 / math.pi) * (torch.acos(similarity(self.classification_layers[i].grad_weight.flatten(),
                                                           self.classification_layers[
                                                               i].grad_weight_bp.flatten()))).item()

            if np.isnan(a):
                a = 90.0
                assert (self.classification_layers[i].grad_weight == 0.0).all() or torch.any(
                    torch.isnan(self.classification_layers[i].grad_weight))
                import warnings

                if (self.classification_layers[i].grad_weight == 0.0).all():
                    warnings.warn(f'Updates in layer {i} are 0!')
                elif torch.any(torch.isnan(self.classification_layers[i].grad_weight)):
                    warnings.warn(f'Gradients in layer {i} are NaN!')

            bp_angles.append(a)

        return bp_angles

    def global_bp_angle(self):
        grad_weights = []
        grad_weight_bps = []
        for i in range(len(self.classification_layers)):
            grad_weights.append(self.classification_layers[i].grad_weight.flatten())
            grad_weight_bps.append(self.classification_layers[i].grad_weight_bp.flatten())

        grad_weights = torch.cat(grad_weights)
        grad_weight_bps = torch.cat(grad_weight_bps)

        a = (180.0 / math.pi) * (torch.acos(similarity(grad_weights,
                                                       grad_weight_bps))).item()

        return a

    def fa_angles(self):
        fa_angles = []

        for i in range(len(self.classification_layers)):
            a = (180.0 / math.pi) * (torch.acos(similarity(self.classification_layers[i].grad_weight.flatten(),
                                                           self.classification_layers[
                                                               i].grad_weight_fa.flatten()))).item()
            fa_angles.append(a)

        return fa_angles

    def global_fa_angle(self):
        grad_weights = []
        grad_weight_fas = []
        for i in range(len(self.classification_layers)):
            grad_weights.append(self.classification_layers[i].grad_weight.flatten())
            grad_weight_fas.append(self.classification_layers[i].grad_weight_fa.flatten())

        grad_weights = torch.cat(grad_weights)
        grad_weight_fas = torch.cat(grad_weight_fas)

        a = (180.0 / math.pi) * (torch.acos(similarity(grad_weights,
                                                       grad_weight_fas))).item()

        return a

    def fa_to_bp_angles(self):
        fa_to_bp_angles = []

        for i in range(len(self.classification_layers)):
            a = (180.0 / math.pi) * (torch.acos(similarity(self.classification_layers[i].grad_weight_bp.flatten(),
                                                           self.classification_layers[
                                                               i].grad_weight_fa.flatten()))).item()
            fa_to_bp_angles.append(a)

        return fa_to_bp_angles

    def global_fa_to_bp_angle(self):
        grad_weight_bps = []
        grad_weight_fas = []
        for i in range(len(self.classification_layers)):
            grad_weight_bps.append(self.classification_layers[i].grad_weight_bp.flatten())
            grad_weight_fas.append(self.classification_layers[i].grad_weight_fa.flatten())

        grad_weight_bps = torch.cat(grad_weight_bps)
        grad_weight_fas = torch.cat(grad_weight_fas)

        a = (180.0 / math.pi) * (torch.acos(similarity(grad_weight_bps,
                                                       grad_weight_fas))).item()

        return a

    def bp_grad_magnitudes(self):
        bp_grad_magnitudes = []
        for i in range(len(self.classification_layers)):
            m = torch.mean(torch.abs(self.classification_layers[i].grad_weight_bp)).item()
            bp_grad_magnitudes.append(m)

        return bp_grad_magnitudes

    def grad_magnitudes(self):
        grad_magnitudes = []
        for i in range(len(self.classification_layers)):
            m = torch.mean(torch.abs(self.classification_layers[i].grad_weight)).item()
            grad_magnitudes.append(m)

        return grad_magnitudes

    def log_layer_states(self):
        # Log hidden
        for i in range(len(self.classification_layers) - 1):
            layer = self.classification_layers[i]
            wandb.log({f"hidden{i}.event_rate": wandb.Histogram(layer.e.flatten().cpu().numpy()),
                       f"hidden{i}.apical": wandb.Histogram(layer.apic.flatten().cpu().numpy()),
                       f"hidden{i}.burst_prob": wandb.Histogram(layer.p_t.flatten().cpu().numpy()),
                       f"hidden{i}.burst_rate": wandb.Histogram(layer.b_t.flatten().cpu().numpy())}, commit=False)

        # Log output
        output_layer = self.classification_layers[-1]
        wandb.log({"output.event_rate": wandb.Histogram(output_layer.e.flatten().cpu().numpy()),
                   "output.burst_prob": wandb.Histogram(output_layer.p_t.flatten().cpu().numpy()),
                   "output.burst_rate": wandb.Histogram(output_layer.b_t.flatten().cpu().numpy())}, commit=False)

    def _initialize_weights(self):
        self._initialize_ff_weights()
        self._initialize_secondary_weights()

    def _initialize_ff_weights(self):
        module_list = list(self.modules())

        for module_index, m in enumerate(module_list):
            if isinstance(m, BurstCCNHiddenLayer) or isinstance(m, BurstCCNOutputLayer):
                nn.init.xavier_normal_(m.weight, gain=self.W_scale)
                # nn.init.normal_(m.weight, 0.0, 0.1)
                nn.init.constant_(m.bias, 0)
                # m.weight.data.normal_(0, 0.1)
                # stdv = 1. / math.sqrt(m.weight.size(1))
                # m.bias.data.uniform_(-stdv, stdv)

    def _initialize_secondary_weights(self):
        layer_index = 0
        module_list = list(self.modules())

        for module_index, m in enumerate(module_list):
            if isinstance(m, BurstCCNHiddenLayer):
                if self.Y_mode == 'tied' or self.Y_mode == 'symmetric_init':
                    m.weight_Y.data = self.Y_scale * copy.deepcopy(module_list[module_index + 1].weight.detach())
                elif self.Y_mode == 'random_init':
                    init.normal_(m.weight_Y, 0, self.Y_scale)

                if self.Q_mode == 'tied' or self.Q_mode == 'symmetric_init':
                    assert self.p_baseline == 0.5
                    assert self.Q_scale == 1.0
                    m.weight_Q.data = self.p_baseline * copy.deepcopy(m.weight_Y.data)
                elif self.Q_mode == 'W_symmetric_init':
                    m.weight_Q.data = self.p_baseline * self.Q_scale * copy.deepcopy(
                        module_list[module_index + 1].weight.detach())
                elif self.Q_mode == 'random_init':
                    init.normal_(m.weight_Q, 0, self.Q_scale)

                layer_index += 1

    def _initialize_weights_from_list(self, ff_weights_list, ff_bias_list):
        layer_index = 0
        for m in self.modules():
            if isinstance(m, BurstCCNHiddenLayer) or isinstance(m, BurstCCNOutputLayer):
                m.weight.data = copy.deepcopy(ff_weights_list[layer_index].detach())
                m.bias.data = copy.deepcopy(ff_bias_list[layer_index].detach())
                # if isinstance(m, BurstCCNHiddenLayer):
                #     # init.normal_(m.weight_Y, 0, self.weight_Y_std)
                #     m.weight_Y = copy.deepcopy(ff_weights_list[layer_index + 1].detach())
                #     m.weight_Q = 0.5 * copy.deepcopy(m.weight_Y)
                #
                # if isinstance(m, BurstCCNHiddenLayer) or isinstance(m, BurstCCNOutputLayer):
                layer_index += 1

        self._initialize_secondary_weights()

    def get_activations(self):
        activation = {}
        try:
            for l, layer in enumerate(self.classification_layers):
                activation[l] = layer.e
            return activation
        except:
            print('No forward path yet!!!!')


class DQN(nn.Module):
    def __init__(self, model, state_size, action_size, device, args, mem_size=2000):
        super(DQN, self).__init__()
        self.model = model
        self.args = args
        self.conv = args["use_conv"]
        self.device = device
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=mem_size)
        self.rgb = args["rgb"]
        self.transform = transforms.Resize((32, 32)) if self.rgb else None
        self.update_iter = 3  # number of iteration over replay buffer at every episode

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path))

    def forward(self, x):
        if self.rgb:
            x = x.permute(0, 3, 1, 2)
            x = torch.mean(x, dim=1, keepdim=True)
            x = x / 255.0
            if self.transform:
                x = self.transform(x)

        if self.conv:
            return self.model(x)
        else:
            x = x.view(x.size(0), -1)
            return self.model(x)

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            self.eval()
            with torch.no_grad():
                action_values = self.forward(state)
            self.train()
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size, gamma, optimizer, log_apicals=False, dqn_target=None, burstccn_update_params=None):
        total_loss = 0

        if log_apicals:
            apical_potentials0 = []
            apical_potentials1 = []
            apical_potentials2 = []

            burst_probs0 = []
            burst_probs1 = []
            burst_probs2 = []
            burst_probs3 = []

            event_rates0 = []
            event_rates1 = []
            event_rates2 = []
            event_rates3 = []

            burst_rates0 = []
            burst_rates1 = []
            burst_rates2 = []
            burst_rates3 = []

            delta_bs0 = []
            delta_bs1 = []
            delta_bs2 = []
            delta_bs3 = []

            bp_angles_dict = defaultdict(list)
            global_bp_angles = []
            Q_Y_input_angles_dict = defaultdict(list)

        for _ in range(self.update_iter):
            batch = random.sample(self.memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            states = torch.from_numpy(np.stack(states)).float().to(self.device)
            next_states = torch.from_numpy(np.stack(next_states)).float().to(self.device)
            rewards = torch.from_numpy(np.stack(rewards)).float().to(self.device)
            dones = torch.from_numpy(np.stack(dones).astype(np.uint8)).float().to(self.device)
            actions = torch.from_numpy(np.stack(actions)).long().to(self.device)

            # rewards *= 0.6
            # rewards += 0.2

            next_state_net_output = dqn_target.forward(next_states)
            # next_state_q_values = next_state_net_output - 0.2

            # orig_targets = rewards + (1 - dones) * gamma * torch.max(next_state_net_output, dim=1)[0].detach()
            targets = phi(rewards + (1 - dones) * gamma * torch.max(invphi(next_state_net_output), dim=1)[0].detach())

            state_net_output = self.forward(states)
            loss = F.mse_loss(state_net_output.gather(1, actions.unsqueeze(-1)), targets.unsqueeze(-1))

            if self.args.experiment == 'ANN':
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                target = state_net_output.clone()
                for i in range(target.shape[0]):
                    target[i, actions[i]] = targets[i]
                self.model.backward(target)

                self.model.update_weights(**burstccn_update_params)

                if log_apicals:
                    apical_potentials0.append(self.model.classification_layers[0].apic.flatten().cpu().numpy())
                    apical_potentials1.append(self.model.classification_layers[1].apic.flatten().cpu().numpy())
                    apical_potentials2.append(self.model.classification_layers[2].apic.flatten().cpu().numpy())

                    burst_probs0.append(self.model.classification_layers[0].p_t.flatten().cpu().numpy())
                    burst_probs1.append(self.model.classification_layers[1].p_t.flatten().cpu().numpy())
                    burst_probs2.append(self.model.classification_layers[2].p_t.flatten().cpu().numpy())
                    burst_probs3.append(self.model.classification_layers[3].p_t.flatten().cpu().numpy())

                    event_rates0.append(self.model.classification_layers[0].e.flatten().cpu().numpy())
                    event_rates1.append(self.model.classification_layers[1].e.flatten().cpu().numpy())
                    event_rates2.append(self.model.classification_layers[2].e.flatten().cpu().numpy())
                    event_rates3.append(self.model.classification_layers[3].e.flatten().cpu().numpy())

                    burst_rates0.append(self.model.classification_layers[0].b_t.flatten().cpu().numpy())
                    burst_rates1.append(self.model.classification_layers[1].b_t.flatten().cpu().numpy())
                    burst_rates2.append(self.model.classification_layers[2].b_t.flatten().cpu().numpy())
                    burst_rates3.append(self.model.classification_layers[3].b_t.flatten().cpu().numpy())

                    delta_bs0.append(self.model.classification_layers[0].b_t.flatten().cpu().numpy() -
                                     self.model.classification_layers[0].b.flatten().cpu().numpy())
                    delta_bs1.append(self.model.classification_layers[1].b_t.flatten().cpu().numpy() -
                                     self.model.classification_layers[1].b.flatten().cpu().numpy())
                    delta_bs2.append(self.model.classification_layers[2].b_t.flatten().cpu().numpy() -
                                     self.model.classification_layers[2].b.flatten().cpu().numpy())
                    delta_bs3.append(self.model.classification_layers[3].b_t.flatten().cpu().numpy() -
                                     self.model.classification_layers[3].b.flatten().cpu().numpy())

                    bp_angles = self.model.bp_angles()
                    Q_Y_input_angles = self.model.Q_Y_input_angles()

                    for i in range(len(bp_angles)):
                        bp_angles_dict[f'bp_angle ({i})'] = bp_angles[i]

                    for i in range(len(Q_Y_input_angles)):
                        Q_Y_input_angles_dict[f'Q_Y_input_angle ({i})'] = Q_Y_input_angles[i]

                    global_bp_angles.append(self.model.global_bp_angle())

            total_loss += loss.item()

        if log_apicals:
            apical_variance0 = np.var(apical_potentials0)
            apical_variance1 = np.var(apical_potentials1)
            apical_variance2 = np.var(apical_potentials2)

            burst_prob_variance0 = np.var(burst_probs0)
            burst_prob_variance1 = np.var(burst_probs1)
            burst_prob_variance2 = np.var(burst_probs2)
            burst_prob_variance3 = np.var(burst_probs3)

            delta_b_variance0 = np.var(delta_bs0)
            delta_b_variance1 = np.var(delta_bs1)
            delta_b_variance2 = np.var(delta_bs2)
            delta_b_variance3 = np.var(delta_bs3)

            log_dict = {"apical_var (0)": apical_variance0,
                        "apical_var (1)": apical_variance1,
                        "apical_var (2)": apical_variance2,
                        "b_prob_var (0)": burst_prob_variance0,
                        "b_prob_var (1)": burst_prob_variance1,
                        "b_prob_var (2)": burst_prob_variance2,
                        "b_prob_var (3)": burst_prob_variance3,
                        "delta_b_var (0)": delta_b_variance0,
                        "delta_b_var (1)": delta_b_variance1,
                        "delta_b_var (2)": delta_b_variance2,
                        "delta_b_var (3)": delta_b_variance3,
                        "global_bp_angle": np.mean(global_bp_angles)}

            log_dict.update({"hidden0.burst_prob": wandb.Histogram(burst_probs0),
                             "hidden1.burst_prob": wandb.Histogram(burst_probs1),
                             "hidden2.burst_prob": wandb.Histogram(burst_probs2),
                             "hidden3.burst_prob": wandb.Histogram(burst_probs3),
                             "hidden0.event_rate": wandb.Histogram(event_rates0),
                             "hidden1.event_rate": wandb.Histogram(event_rates1),
                             "hidden2.event_rate": wandb.Histogram(event_rates2),
                             "hidden3.event_rate": wandb.Histogram(event_rates3),
                             "hidden0.burst_rate": wandb.Histogram(burst_rates0),
                             "hidden1.burst_rate": wandb.Histogram(burst_rates1),
                             "hidden2.burst_rate": wandb.Histogram(burst_rates2),
                             "hidden3.burst_rate": wandb.Histogram(burst_rates3),
                             "hidden0.delta_b": wandb.Histogram(delta_bs0),
                             "hidden1.delta_b": wandb.Histogram(delta_bs1),
                             "hidden2.delta_b": wandb.Histogram(delta_bs2),
                             "hidden3.delta_b": wandb.Histogram(delta_bs3),
                             })

            mean_bp_angles_dict = {k: np.mean(v) for k, v in bp_angles_dict.items()}
            mean_Q_Y_input_angles_dict = {k: np.mean(v) for k, v in Q_Y_input_angles_dict.items()}

            log_dict.update(mean_bp_angles_dict)
            log_dict.update(mean_Q_Y_input_angles_dict)

            wandb.log(log_dict, commit=False)

        average_loss = total_loss / self.update_iter
        return average_loss

def move_start_location(curr_map, start_state):
    position_vec = start_state[:9].reshape(3, 3)
    agent_position = tuple(np.argwhere(position_vec == 1)[0])

    new_map = copy.deepcopy(curr_map)

    new_map[0] = 'F' + curr_map[0][1:]

    map_row_str = new_map[agent_position[0]]
    new_map_row_str = map_row_str[:agent_position[1]] + 'S' + map_row_str[agent_position[1]+1:]
    new_map[agent_position[0]] = new_map_row_str

    return new_map

def prep_state(state, env, rgb, curr_map=None):
    state_size = env.observation_space.n
    if rgb:
        return env.render()[0]
    else:
        ret = np.eye(state_size)[state]
        if curr_map is not None:
            map_str = ''.join(curr_map)
            hole_indices = np.zeros(state_size)
            hole_pos = [pos for pos, char in enumerate(map_str) if char == 'H']
            hole_indices[hole_pos] = 1
            ret = np.concatenate((ret, hole_indices))
        return ret
