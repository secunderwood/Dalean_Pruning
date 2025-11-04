from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import h5py
from torch import nn


class Trigger:
    def __init__(self, **kwargs): pass
    def on_epoch_start(self, epoch, trainer): pass
    def on_epoch_end(self, epoch, trainer): pass
    def on_batch_start(self, epoch, batch_index, trainer, inputs, targets): pass
    def on_batch_pre_update(self, epoch, batch_index, trainer, inputs, targets): pass
    def on_batch_end(self, epoch, batch_index, trainer, inputs, targets): pass

######################## added pruning trigger code #############################

class PruneOnceTrigger(Trigger):
    def __init__(self, epoch=10, proportion=0.3, prune_W=True, prune_Y=True, prune_Q=True, **kwargs):
        self.epoch = int(epoch)
        self.proportion = float(proportion)
        self.prune_W = bool(prune_W)
        self.prune_Y = bool(prune_Y)
        self.prune_Q = bool(prune_Q)
        self._done = False

    def on_epoch_start(self, epoch, trainer):
        # Fire once at the chosen epoch
        if not self._done and epoch == self.epoch:
            # Handle possible wrappers (e.g., DataParallel)
            m = getattr(trainer.model, "module", trainer.model)

            if hasattr(m, "prune_weights"):
                m.prune_weights(self.proportion, self.prune_W, self.prune_Y, self.prune_Q)

                # Immediately enforce constraints and masks
                if hasattr(m, "apply_weight_constraints"): m.apply_weight_constraints()
                if hasattr(m, "apply_pruning_masks"):     m.apply_pruning_masks()

                print(f"[Trigger] Pruned at epoch {epoch}: proportion={self.proportion}, "
                      f"W={self.prune_W}, Y={self.prune_Y}, Q={self.prune_Q}")
                self._done = True

#####################################################################################


class ZeroWeightsTrigger(Trigger):
    def __init__(self, trigger_epoch, layer_index, **kwargs):
        super().__init__(**kwargs)
        self.trigger_epoch = trigger_epoch
        self.layer_index = layer_index

    def on_epoch_start(self, epoch, trainer):
        if epoch == self.trigger_epoch:
            layer = trainer.model.get_layers()[self.layer_index]
            with torch.no_grad():
                layer.W_weight.zero_()
            print(f"[Trigger] Zeroed weights of layer {self.layer_index} at start of epoch {epoch}")


class SimpleIncreasingTaskTrigger(Trigger):
    def __init__(self, increase_at_epoch, new_target_value, **kwargs):
        super().__init__(**kwargs)
        self.increase_at_epoch = increase_at_epoch
        self.new_target_value = new_target_value

    def on_epoch_start(self, epoch, trainer):
        if epoch == self.increase_at_epoch:
            trainer.train_loader.dataset.set_target_value(self.new_target_value)
            trainer.test_loader.dataset.set_target_value(self.new_target_value)


class InterneuronAblationTrigger(Trigger):
    def __init__(self, ablation_epoch, interneuron_type, layer_index, **kwargs):
        super().__init__(**kwargs)
        self.ablation_epoch = ablation_epoch
        self.interneuron_type = interneuron_type
        self.layer_index = layer_index

        self.pre_ablation_W_weight = None
        self.post_ablation_W_weight = None

    def on_epoch_start(self, epoch, trainer):
        if epoch == self.ablation_epoch:
            layer = trainer.model.get_layers()[self.layer_index]

            self.pre_ablation_W_weight = layer.W_weight.clone().cpu().numpy()
            if self.interneuron_type == 'sst':
                layer.Y_from_SST1_weight *= 0.0
                layer.Y_from_SST2_weight *= 0.0
            elif self.interneuron_type == 'ndnf':
                layer.Q_from_NDNF_weight *= 0.0
            elif self.interneuron_type == 'vip':
                layer.Y_VIP1_to_SST1_weight *= 0.0
                layer.Y_VIP2_to_SST2_weight *= 0.0
            elif self.interneuron_type == 'pv':
                layer.W_to_PV_weight *= 0.0
            else:
                raise ValueError(f"Invalid interneuron type {self.interneuron_type}")

    def on_epoch_end(self, epoch, trainer):
        if epoch == self.ablation_epoch+1:
            layer = trainer.model.get_layers()[self.layer_index]
            self.post_ablation_W_weight = layer.W_weight.clone().cpu().numpy()

            print(f"[Trigger] W_weight difference = {self.post_ablation_W_weight - self.pre_ablation_W_weight}")


class ActivityTracker(Trigger):
    def __init__(self, activity_types, end_epochs, **kwargs):
        super().__init__(**kwargs)
        self.end_epochs = end_epochs
        # self.activity_types = ['sst', 'vip']
        self.activity_types = activity_types

        unique_run_name = kwargs['unique_run_name']
        self.save_path = Path("saved_activities") / f"{unique_run_name}.h5"
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        # self.save_path = f"SST_positive_negative_tracker_activities_layer_epochs_{start_tracking_epoch}_{end_tracking_epoch}.h5"
        # self.save_path = Path("saved_activities") / "activities.h5"

    def on_epoch_end(self, epoch, trainer):
        if epoch in self.end_epochs:
            activity_teacher = self.get_activity(trainer, self.activity_types)
            activity_no_teacher = self.get_activity(trainer, self.activity_types, use_teacher=False)


            self._save_flat(epoch, activity_teacher, with_teacher=True)
            self._save_flat(epoch, activity_no_teacher, with_teacher=False)

            # # Save all activities into a single dictionary
            # activities = {
            #     "starting_activity": self.starting_activity,
            #     "starting_activity_no_teacher": self.starting_activity_no_teacher,
            #     "ending_activity": self.ending_activity,
            #     "ending_activity_no_teacher": self.ending_activity,
            # }
            # torch.save(activities, self.save_path)

    def _save_flat(self, epoch, activity_dict, with_teacher=True):
        teacher_key = "with_teacher" if with_teacher else "no_teacher"
        with h5py.File(self.save_path, "a") as f:
            for (layer_idx, activity_type), tensor in activity_dict.items():
                full_key = f"epoch_{epoch}_layer_{layer_idx}_{activity_type}_{teacher_key}"
                if full_key in f:
                    del f[full_key]  # Overwrite if exists
                f.create_dataset(full_key, data=tensor.cpu().numpy(), compression="gzip")

    def get_activity(self, trainer, activity_types, layer_indices=None, use_teacher=True):
        model = trainer.model
        dataset = trainer.test_loader

        all_layers = model.get_layers()
        # Determine which layers to use
        if layer_indices is None:
            layers = all_layers
            layer_indices = list(range(len(all_layers)))
        else:
            layers = [all_layers[i] for i in layer_indices]

        activity_list_dict = defaultdict(list)
        with torch.no_grad():
            for inputs, targets in dataset:
                inputs = inputs.cuda(non_blocking=True)
                targets = targets.cuda(non_blocking=True)

                if trainer.task_type == 'classification':
                    target_vectors = F.one_hot(targets, num_classes=model.n_outputs).float()
                elif trainer.task_type == 'regression':
                    target_vectors = targets

                trainer.training_strategy.forward_backward(
                    model, inputs, targets, target_vectors,
                    trainer.calc_loss, model.forward_noise,
                    use_teacher=use_teacher, backward_modes=[]
                )

                for layer, layer_index in zip(layers, layer_indices):
                    for activity_type in activity_types:
                        # if activity_type == 'sst':
                        #     if hasattr(layer, 'sst1') and hasattr(layer, 'sst2'):
                        #         activity = torch.hstack([layer.sst1, layer.sst2])
                        #     else:
                        #         activity = None
                        # elif activity_type == 'vip':
                        #     if hasattr(layer, 'vip1') and hasattr(layer, 'vip2'):
                        #         activity = torch.hstack([layer.vip1, layer.vip2])
                        #     else:
                        #         activity = None
                        # else:
                        #     raise ValueError(f"Unknown activity type: {activity_type}")
                        activity = layer.get_state(activity_type)

                        if activity is not None:
                            activity_list_dict[(layer_index, activity_type)].append(activity)

        activity_dict = dict()
        for key, activity_list in activity_list_dict.items():
            activity_dict[key] = torch.vstack(activity_list)

        return activity_dict


class WeightNoiseTrigger(Trigger):
    def __init__(self, trigger_epoch, weight_type, noise_std, **kwargs):
        super().__init__(**kwargs)
        self.trigger_epoch = trigger_epoch
        self.weight_type = weight_type #'Q_weight'
        self.noise_std = noise_std

    def on_epoch_start(self, epoch, trainer):
        if epoch == self.trigger_epoch:
            with torch.no_grad():
                weight_parameters = trainer.model.get_parameters(self.weight_type)
                for layer_index, weights in enumerate(weight_parameters):
                    noise = torch.zeros_like(weights)
                    nn.init.normal_(noise, std=self.noise_std * weights.std())
                    weights.add_(noise)
                    print(f"[Trigger] Added noise to weights of layer {layer_index} at start of epoch {epoch}")


class BurstCCNFeedbackOnlyLearningTrigger(Trigger):
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)

        self.block_pretrain_epochs = kwargs['block_pretrain_epochs']
        self.prevent_standard_feedback_update = kwargs['prevent_standard_feedback_update']
        self.forward_noise = kwargs['forward_noise']

        assert mode in ['every_batch', 'epoch_block_training']
        self.mode = mode

        if self.mode == 'every_batch':
            self.updates_per_batch = kwargs['updates_per_batch']

        if self.mode == 'epoch_block_training':
            self.block_training_epochs = kwargs['block_training_epochs']

    def on_epoch_end(self, epoch, trainer):
        if epoch == 0:
            for _ in range(self.block_pretrain_epochs):
                self.epoch_feedback_train(epoch, trainer)

        if self.mode == 'epoch_block_training':
            for _ in range(self.block_training_epochs):
                self.epoch_feedback_train(epoch, trainer)

    def on_batch_end(self, epoch, batch_index, trainer, inputs, targets):
        if self.mode == 'every_batch':
            for _ in range(self.updates_per_batch):
                self.batch_feedback_train(epoch, batch_index, trainer, inputs, targets)

    def on_batch_pre_update(self, epoch, batch_index, trainer, inputs, targets):
        if self.prevent_standard_feedback_update:
            for name, param in trainer.model.named_parameters():
                if 'Y' in name:
                    if param.grad is not None:
                        param.grad = None

    def epoch_feedback_train(self, epoch, trainer):
        print("Starting feedback_only training...")
        trainer.parallel_model.train()

        for batch_index, (inputs, targets) in enumerate(trainer.train_loader):
            self.batch_feedback_train(epoch, batch_index, trainer, inputs, targets)

    def batch_feedback_train(self, epoch, batch_index, trainer, inputs, targets):
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        if trainer.task_type == 'classification':
            target_vectors = F.one_hot(targets, num_classes=trainer.model.n_outputs).float()
        elif trainer.task_type == 'regression':
            target_vectors = targets

        trainer.training_strategy.clean_up(trainer.model, trainer.optimiser)
        outputs, loss = trainer.training_strategy.forward_backward(trainer.model, inputs, targets,
                                                                   target_vectors, trainer.calc_loss,
                                                                   # trainer.model.forward_noise,
                                                                   self.forward_noise,
                                                                   use_teacher=False,
                                                                   backward_modes=None)

        for name, param in trainer.model.named_parameters():
            if 'W' in name:
                if param.grad is not None:
                    param.grad = None

        trainer.optimiser.step()
        trainer.model.apply_weight_constraints()

# if __name__ == '__main__':
#     path = r"C:\Users\willg\PycharmProjects\burstccn\activities.h5"
#     with h5py.File(path, "r") as f:
#         print(list(f.keys()))