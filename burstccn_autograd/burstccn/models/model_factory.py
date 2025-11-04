import torch

from burstccn.models.networks.ann_networks import FullyConnectedANN
from burstccn.models.networks.base import ManualGradNetwork
from burstccn.models.networks.burstccn_networks import FullyConnectedBurstCCN
from burstccn.models.networks.burstprop_networks import FullyConnectedBurstprop
from burstccn.models.networks.autograd_burstccn_networks import AutogradFullyConnectedBurstCCN#, AutogradImageNetConvBurstCCN
from burstccn.models.networks.burstccn_networks_dales import FullyConnectedDalesBurstCCN
from burstccn.models.networks.edn_networks import FullyConnectedEDN
from burstccn.models.networks.burstccn_networks_dales_with_pruning import FullyConnectedDalesBurstCCN_WithPruning


class ModelFactory:
    @classmethod
    def create_model(cls, config):
        if config.model_name == 'mnist_ann':
            model = FullyConnectedANN(config)
        elif config.model_name == 'mnist_burstccn':
            model = FullyConnectedBurstCCN(config)
        elif config.model_name == 'mnist_burstccn_autograd':
            model = AutogradFullyConnectedBurstCCN(config)
        elif config.model_name == 'mnist_burstprop':
            model = FullyConnectedBurstprop(config)
        elif config.model_name == 'mnist_edn':
            model = FullyConnectedEDN(config)
        elif config.model_name == 'mnist_burstccn_dales':
            model = FullyConnectedDalesBurstCCN(config)
        elif config.model_name == 'simple_increasing_task_burstccn_dales':
            model = FullyConnectedDalesBurstCCN(config)
            # TODO
            # model = model.double()
        elif config.model_name == 'mnist_burstccn_dales_with_pruning':
            model = FullyConnectedDalesBurstCCN_WithPruning(config)
            # TODO
            model = model.double()
        elif config.model_name == 'simple_increasing_task_burstccn_dales_with_pruning':
            model = FullyConnectedDalesBurstCCN_WithPruning(config)
            # TODO
            # model = model.double()
        # elif config.model_name == 'imagenet_burstccn':
        #     model = AutogradImageNetConvBurstCCN(config)
        else:
            raise ValueError(f"Unsupported model_name: {config.model_name}")

        if isinstance(model, ManualGradNetwork):
            for p in model.parameters():
                p.requires_grad = False

        dtype = getattr(torch, config.dtype)
        model.to(dtype)

        return model
