import time
import copy
import os
import shutil

import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import defaultdict
from torch.nn import init

from continuous_burstccn import ContinuousBurstCCNNetwork
from continuous_burstccn_ma import MAContinuousBurstCCNNetwork
from datasets import CatCamContinuousDataLoader, ANN, SinWaveContinuousDataLoader


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ContinuousModelTrainer:
    def __init__(
        self,
        model,
        train_dataset,
        test_dataset,
        run_name,
        loss_fn=torch.nn.MSELoss(),
        device='cpu',
        dt=0.01,
        buffer_interval=1000,
        record_interval=100000,
        record_duration=10000,
        num_test_examples_before=500000,
        num_training_examples=10000000,
        num_test_examples_after=500000,
        base_output_dir="training_runs",
        overwrite=False
    ):
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.loss_fn = loss_fn
        self.device = device
        self.dt = dt

        # fetch_times = []
        # for step in range(1, 10000 + 1):
        #     fetch_start = time.time()
        #     inputs, targets = next(self.dataset)  # time just this line
        #     fetch_time = time.time() - fetch_start
        #     fetch_times.append(fetch_time)
        #
        # avg_fetch_ms = 1000 * sum(fetch_times) / len(fetch_times)
        # min_fetch_ms = 1000 * min(fetch_times)
        # print(fetch_times[:20])
        # print(f"Min Fetch Time: {min_fetch_ms:.5f} ms | Avg Fetch Time: {avg_fetch_ms:.2f} ms")

        self.buffer_interval = buffer_interval
        self.record_interval = record_interval
        self.record_duration = record_duration

        self.num_test_examples_before = num_test_examples_before
        self.num_training_examples = num_training_examples
        self.num_test_examples_after = num_test_examples_after
        self.total_examples = (
            num_test_examples_before + num_training_examples + num_test_examples_after
        )

        self.output_dir = os.path.join(base_output_dir, run_name)

        if os.path.exists(self.output_dir):
            if overwrite:
                shutil.rmtree(self.output_dir)  # 🔥 delete everything in the folder
            else:
                raise FileExistsError(
                    f"Output directory '{self.output_dir}' already exists. Use overwrite=True to overwrite.")

        os.makedirs(self.output_dir)

        self.metrics_path = os.path.join(self.output_dir, "metrics.npz")
        self.reset_logs()

    def reset_logs(self):
        self.metric_buffers = defaultdict(list)
        self.mean_metrics = defaultdict(lambda: defaultdict(list))
        self.evaluation_steps = []

    def get_phase(self, step):
        if step <= self.num_test_examples_before:
            return "test_before"
        elif step > self.num_test_examples_before + self.num_training_examples:
            return "test_after"
        else:
            return "train"

    def train(self):
        print("[TRAINING]")
        start_time = time.time()

        with torch.no_grad():
            for step, (inputs, targets) in enumerate(self.train_dataset, start=1):
                if step > self.total_examples:
                    break

                inputs, targets = inputs.to(self.device), targets.to(self.device)
                inputs = inputs.reshape(-1, 1)
                targets = targets.reshape(-1, 1)

                phase = self.get_phase(step)
                if phase.startswith("test"):
                    self.model.prediction_update(inputs, dt=self.dt)
                else:
                    self.model.teaching_update(inputs, targets, dt=self.dt)

                prediction = self.model.layers[-1].event_rate.detach().clone()
                loss = self.loss_fn(prediction.reshape(-1, 1), targets.reshape(-1, 1)).item()

                self.metric_buffers["loss"].append(loss)

                for i, layer in enumerate(self.model.layers):
                    if hasattr(layer, "burst_prob") and layer.burst_prob.numel() > 1:
                        var = layer.burst_prob.var().item()
                        self.metric_buffers[f"bp_var_layer{i}"].append(var)

                if step % self.buffer_interval == 0:
                    for key, values in self.metric_buffers.items():
                        mean_val = sum(values) / len(values)
                        self.mean_metrics[phase][key].append(mean_val)

                    self.metric_buffers.clear()

                    # Compute ETA
                    elapsed = time.time() - start_time
                    progress = step / self.total_examples
                    total_estimated_time = elapsed / progress if progress > 0 else 0
                    remaining = total_estimated_time - elapsed
                    eta_str = time.strftime("%H:%M:%S", time.gmtime(remaining))

                    mean_loss = self.mean_metrics[phase]['loss'][-1] if self.mean_metrics[phase]['loss'] else float('nan')
                    print(f"[{phase.upper()}] Step {step}: Mean Loss = {mean_loss:.6f} | ETA: {eta_str}")

                if (step - 1) % self.record_interval == 0:
                    self.run_evaluation(step)

        self.save_metrics()

    def run_evaluation(self, step):
        print("[EVALUATION]")
        self.test_dataset.reset()
        # eval_model = copy.deepcopy(self.model).to(self.device)

        eval_model = MAContinuousBurstCCNNetwork(
            n_inputs=n_inputs,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            n_outputs=n_outputs,
            p_baseline=0.5,
            tau_W=1000.0,
            lr=0.0
        )
        eval_model.load_state_dict(copy.deepcopy(self.model.state_dict()))

        losses = []
        outputs = []
        targets = []

        layer_data = {
            f"layer{i}_{attr}": []
            for i, layer in enumerate(eval_model.layers)
            for attr in ("event_rate", "burst_rate", "burst_prob")
            if hasattr(layer, attr)
        }

        # test_dataset = self.dataset_fn()
        with torch.no_grad():
            for i, (inp, tgt) in enumerate(self.test_dataset):
                if i >= self.record_duration:
                    break
                inp = inp.to(self.device).reshape(-1, 1)
                tgt = tgt.to(self.device).reshape(-1, 1)
                eval_model.teaching_update(inp, tgt, dt=self.dt)
                out = eval_model.layers[-1].event_rate
                loss = self.loss_fn(out.reshape(-1, 1), tgt.reshape(-1, 1)).item()
                losses.append(loss)
                outputs.append(out.cpu().numpy())
                targets.append(tgt.cpu().numpy())

                # Capture first 10 units of each tracked variable from each layer
                for i, layer in enumerate(eval_model.layers):
                    for attr in ("event_rate", "burst_rate", "burst_prob"):
                        if hasattr(layer, attr):
                            val = getattr(layer, attr)[:10].detach().cpu().numpy()
                            layer_data[f"layer{i}_{attr}"].append(val)

        self.evaluation_steps.append(step)

        checkpoint_path = os.path.join(self.output_dir, f"model_step_{step}.pt")
        torch.save(eval_model.state_dict(), checkpoint_path)

        eval_data_path = os.path.join(self.output_dir, f"eval_step_{step}.npz")
        np.savez(eval_data_path,
                 step=step,
                 mean_test_loss=np.mean(losses),
                 outputs=np.stack(outputs),
                 targets=np.stack(targets),
                 **{k: np.stack(v) for k, v in layer_data.items()}  # add all layer data
        )

        print(f"Saved evaluation at step {step} to:")
        print(f"  {checkpoint_path}")
        print(f"  {eval_data_path}")

    def save_metrics(self):
        mean_metrics_np = {
            phase: {metric: np.array(values) for metric, values in metrics.items()}
            for phase, metrics in self.mean_metrics.items()
        }

        np.savez(self.metrics_path,
                 evaluation_steps=np.array(self.evaluation_steps),
                 mean_metrics=mean_metrics_np)
        print(f"Saved training metrics to '{self.metrics_path}'")


if __name__ == "__main__":
    seed = 7
    model_type = 'sin'
    set_global_seed(seed)

    if model_type == 'catcam':

        # run_name = "catcam_continuous_burstccn"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_net_first_new_multiloss.pt'
        # normalised_inputs = False
        # downsample_factor = None
        # n_hidden_units = 500

        # run_name = "catcam_continuous_burstccn_tmp"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\continuous_target_net_2_state.pt'
        # normalised_inputs = False
        # downsample_factor = None
        # n_hidden_units = 500
        # lr = 1.0

        # run_name = "catcam_continuous_burstccn_norm_2_lr_3_no_output_et"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_network_xavier_2_5.pt'
        # normalised_inputs = True
        # downsample_factor = 2
        # n_hidden_units = 500
        # lr = 3.0
        # init_gain = 2.0

        # run_name = "catcam_continuous_burstccn_norm_2_lr_3_250_init_2_0_new_ets"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_network_xavier_2_0_bias_0_1_250.pt'
        # normalised_inputs = True
        # downsample_factor = 2
        # n_hidden_units = 250
        # lr = 3.0
        # init_gain = 2.0

        # run_name = "catcam_continuous_burstccn_norm_2_lr_6_250_init_1_5_new_ets"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_network_xavier_2_0_250.pt'
        # normalised_inputs = True
        # downsample_factor = 2
        # n_hidden_units = 250
        # lr = 6.0
        # init_gain = 1.5

        # run_name = "catcam_continuous_burstccn_norm_2_lr_10_250_init_1_75_new_ets"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_network_xavier_2_0_250.pt'
        # normalised_inputs = True
        # downsample_factor = 2
        # n_hidden_units = 250
        # lr = 10.0
        # init_gain = 1.75

        run_name = "catcam_continuous_burstccn_norm_2_lr_10_250_init_1_5_new_ets"
        target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_network_xavier_2_0_250.pt'
        normalised_inputs = True
        downsample_factor = 2
        n_hidden_units = 250
        lr = 10.0
        init_gain = 1.5

        n_inputs = 32 * 32
        n_hidden_layers = 2
        n_outputs = 10

        # lr = 10.0
        tau_W = 1000.0
        dt = 0.01
        alpha = dt / tau_W

        # Quick test
        # buffer_interval = 100
        # record_interval = 5000
        # record_duration = 10000 #5000
        # num_test_examples_before = 1000
        # num_training_examples = 1000#5000
        # num_test_examples_after = 1000#1000

        # # Slow test
        # buffer_interval = 1000
        # record_interval = 100000
        # record_duration = 40000
        # num_test_examples_before = 100000
        # num_training_examples = 100000
        # num_test_examples_after = 100000

        buffer_interval = 1000
        record_interval = 500000
        record_duration = 40000
        num_test_examples_before = 500000
        num_training_examples = 10000000 # 10000000
        num_test_examples_after = 500000

        def make_dataset():
            return CatCamContinuousDataLoader("E:/CatCam", ann_path=target_net_file,
                                              normalised_inputs=True, downsample_factor=downsample_factor)

        train_dataset = make_dataset()

        model = MAContinuousBurstCCNNetwork(
            n_inputs=n_inputs,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            n_outputs=n_outputs,
            p_baseline=0.5,
            tau_W=tau_W,
            lr=lr
        )

        if normalised_inputs:
            for layer in model.layers:
                torch.nn.init.xavier_normal_(layer.W_weight, gain=init_gain)
                torch.nn.init.constant_(layer.W_bias, val=0.0)
            # target_net = ANN(32 ** 2, 2, 500, 10)
            # target_net.load_state_dict(torch.load(target_net_file))
            # model.set_weights(
            #     [layer.weight.clone() for layer in target_net.linear_layers],
            #     [layer.bias.clone() for layer in target_net.linear_layers]
            # )

        else:
            model.set_weights(
                layer_weights=[2 * model.layers[-3].W_weight.data,
                               3 * model.layers[-2].W_weight.data,
                               4 * model.layers[-1].W_weight.data],
                layer_biases=[-0.75 * torch.ones_like(layer.W_bias.data).squeeze(1) for layer in model.layers]
            )

    elif model_type == 'sin':
        run_name = f"sin_wave_seed{seed}"
        # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\'

        lr = 2000.0
        init_gain = 1.5

        n_inputs = 3
        n_hidden_layers = 1
        n_hidden_units = 25
        n_outputs = 1

        # lr = 10.0
        tau_W = 1000.0
        dt = 0.01

        buffer_interval = 1000
        record_interval = 10000
        record_duration = 5000
        num_test_examples_before = 5000
        num_training_examples = 200000
        num_test_examples_after = 5000

        def make_dataset():
            set_global_seed(seed)
            return SinWaveContinuousDataLoader(n_inputs=n_inputs, n_hidden_layers=n_hidden_layers,
                                               n_hidden_units=n_hidden_units, n_outputs=n_outputs,
                                               seed=seed)

        train_dataset = make_dataset()
        test_dataset = make_dataset()

        model = MAContinuousBurstCCNNetwork(
            n_inputs=n_inputs,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            n_outputs=n_outputs,
            p_baseline=0.5,
            tau_W=tau_W,
            lr=lr
        )

        for layer in model.layers:
            torch.nn.init.xavier_normal_(layer.W_weight, gain=init_gain)
            torch.nn.init.constant_(layer.W_bias, val=0.0)

    else:
        raise NotImplementedError(f"This model type is not supported: {model_type}")

    trainer = ContinuousModelTrainer(
        model=model,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        run_name=run_name,
        dt=dt,
        buffer_interval=buffer_interval,
        record_interval=record_interval,
        record_duration=record_duration,
        num_test_examples_before=num_test_examples_before,
        num_training_examples=num_training_examples,
        num_test_examples_after=num_test_examples_after,
        base_output_dir="training_runs",
        overwrite=True
    )

    trainer.train()


#
#
#
# run_simulation = True
#
# if run_simulation:
#     # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\continuous_target_net_2_state.pt'
#
#     # # Parameters
#     # lr = 1.0
#     # tau_W = 1000.0
#     # # tau_W = 100.0
#     # dt = 0.01
#     # alpha = dt / tau_W
#
#     target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_net_first_new_multiloss.pt'
#     # target_net_file = r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\target_net_second_multiloss_hidden_losses.pt'
#     # Parameters
#     lr = 10.0
#     tau_W = 1000.0
#     # tau_W = 100.0
#     dt = 0.01
#     alpha = dt / tau_W
#
#     # Setup
#     dataset = CatCamContinuousDataLoader(
#         r"E:\CatCam",
#         ann_path=target_net_file
#     )
#
#     recording = False
#     record_counter = 0
#     evaluation_outputs = []
#     evaluation_targets = []
#     evaluation_steps = []
#
#     loss_before = []
#     loss_during = []
#     loss_after = []
#
#     mean_losses_before = []
#     mean_losses_during = []
#     mean_losses_after = []
#
#     # ma_losses_before = []
#     # ma_losses_during = []
#     # ma_losses_after = []
#
#     loss_buffer = []
#     buffer_interval = 1000
#
#     device = 'cpu'
#
#     num_test_examples_before = 500000
#     num_training_examples = 10000000
#     num_test_examples_after = 500000
#
#     # num_test_examples_before = 10000
#     # num_training_examples = 0
#     # num_test_examples_after = 0
#
#     # num_test_examples_before = 100000
#     # num_training_examples = 1000000
#     # num_test_examples_after = 100000
#
#     record_interval = 100000
#     record_duration = 10000
#
#     loss_fn = torch.nn.MSELoss()
#
#     net = MAContinuousBurstCCNNetwork(
#         n_inputs=32 * 32,
#         n_hidden_layers=2,
#         n_hidden_units=500,
#         n_outputs=10,
#         p_baseline=0.5,
#         tau_W=tau_W,
#         lr=lr
#     )
#     net.to(device)
#
#     # for layer in net.layers:
#     #     torch.nn.init.xavier_normal_(layer.weight, gain=1.5)
#     #     torch.nn.init.constant_(layer.bias, val=0.0)
#
#     net.set_weights(
#         layer_weights=[2 * net.layers[-3].weight.data,
#                        3 * net.layers[-2].weight.data,
#                        4 * net.layers[-1].weight.data],
#         layer_biases=[-0.75 * torch.ones_like(layer.bias.data).squeeze(1) for layer in net.layers]
#     )
#
#     # net.set_weights(
#     #     layer_weights=[3 * net.layers[-3].weight.data,
#     #                    3 * net.layers[-2].weight.data,
#     #                    4 * net.layers[-1].weight.data],
#     #     layer_biases=[0.0 * torch.ones_like(net.layers[-3].bias.data),
#     #                   -0.25 * torch.ones_like(net.layers[-2].bias.data),
#     #                   -0.0 * torch.ones_like(net.layers[-1].bias.data)]
#     # )
#
#     # net.set_weights([layer.weight for layer in dataset.ann.linear_layers], [layer.bias for layer in dataset.ann.linear_layers])
#
#     # target_net = ANN(32 ** 2, 2, 500, 10)
#     # # target_net.load_state_dict(torch.load(r'C:\Users\willg\PycharmProjects\burstccn\continuous_burstccn\saved_models\continuous_target_net_2_state.pt'))
#     # target_net.load_state_dict(torch.load(target_net_file))
#     #
#     # net.set_weights(
#     #     [layer.weight.clone() for layer in target_net.linear_layers],
#     #     [layer.bias.clone() for layer in target_net.linear_layers]
#     # )
#
#     with torch.no_grad():
#         for example_id, (inputs, targets) in enumerate(dataset, start=1):
#             if example_id > num_test_examples_before + num_training_examples + num_test_examples_after:
#                 break
#
#             inputs, targets = inputs.to(device), targets.to(device)
#
#             # targets = targets[:, fixed_permutation]
#
#             inputs = inputs.reshape(-1, 1)
#             targets = targets.reshape(-1, 1)
#
#             # Regular update
#             if example_id <= num_test_examples_before:
#                 net.prediction_update(inputs, dt=dt)
#             elif example_id > num_test_examples_before + num_training_examples:
#                 net.prediction_update(inputs, dt=dt)
#             else:
#                 net.teaching_update(inputs, targets, dt=dt)
#
#             prediction = net.layers[-1].event_rate.detach().clone()
#             loss_val = loss_fn(prediction.reshape(-1, 1), targets.reshape(-1, 1))
#
#             # Track loss separately for plotting
#             if example_id <= num_test_examples_before:
#                 loss_before.append(loss_val.item())
#             elif example_id > num_test_examples_before + num_training_examples:
#                 loss_after.append(loss_val.item())
#             else:
#                 loss_during.append(loss_val.item())
#
#             loss_buffer.append(loss_val.item())
#
#             # loss_ema = (1 - alpha) * loss_ema + alpha * loss_val.item()
#             # loss_ema_history.append(loss_ema)
#
#             if example_id % buffer_interval == 0:
#                 mean_loss = sum(loss_buffer) / len(loss_buffer)
#                 loss_buffer = []
#                 # loss_ema_history = []
#
#                 if example_id <= num_test_examples_before:
#                     mean_losses_before.append(mean_loss)
#                     # ma_losses_before.append(loss_ema)
#                 elif example_id > num_test_examples_before + num_training_examples:
#                     mean_losses_after.append(mean_loss)
#                     # ma_losses_after.append(loss_ema)
#                 else:
#                     mean_losses_during.append(mean_loss)
#                     # ma_losses_during.append(loss_ema)
#
#                 print(f"Step {example_id}, Mean loss: {mean_loss:.6f}")
#
#             # Handle recording windows
#             if (example_id - 1) % record_interval == 0:
#                 print(f"Started recording at step {example_id}")
#                 recording = True
#                 record_counter = 0
#                 current_eval_outputs = []
#                 current_eval_targets = []
#                 evaluation_steps.append(example_id)
#
#             if recording:
#                 current_eval_outputs.append(prediction)
#                 current_eval_targets.append(targets)
#                 record_counter += 1
#
#                 if record_counter >= record_duration:
#                     recording = False
#                     evaluation_outputs.append(np.stack(current_eval_outputs))
#                     evaluation_targets.append(np.stack(current_eval_targets))
#                     print(f"Finished recording at step {example_id}")
#
#     np.savez('training_tracking2.npz',
#              # loss_ema_history=np.array(loss_ema_history),
#              evaluation_steps=np.array(evaluation_steps),
#              evaluation_outputs=np.array(evaluation_outputs),
#              evaluation_targets=np.array(evaluation_targets),
#              mean_losses_before=np.array(mean_losses_before),
#              mean_losses_during=np.array(mean_losses_during),
#              mean_losses_after=np.array(mean_losses_after),
#              # ma_losses_before=np.array(ma_losses_before),
#              # ma_losses_during=np.array(ma_losses_during),
#              # ma_losses_after=np.array(ma_losses_after)
#              )
#
#     print("Saved training results to 'training_tracking2.npz'.")
#
# # Load saved data
# # data = np.load('training_tracking.npz', allow_pickle=True)
# data = np.load('training_tracking2.npz', allow_pickle=True)
#
# # loss_ema_history = data['loss_ema_history']
# evaluation_steps = data['evaluation_steps']
# evaluation_outputs = data['evaluation_outputs']
# evaluation_targets = data['evaluation_targets']
# mean_losses_before = data['mean_losses_before']
# mean_losses_during = data['mean_losses_during']
# mean_losses_after = data['mean_losses_after']
#
#
# # ma_losses_before = data['ma_losses_before']
# # ma_losses_during = data['ma_losses_during']
# # ma_losses_after = data['ma_losses_after']
#
# # --- Plot 1: Mean loss over time (with vlines) ---
#
# # Combine mean losses
# # mean_losses_full = np.concatenate([mean_losses_before, mean_losses_during, mean_losses_after])
#
# def true_moving_average(x, window_size):
#     half_window = window_size // 2
#     smoothed = np.zeros_like(x, dtype=float)
#
#     for i in range(len(x)):
#         start = max(0, i - half_window)
#         end = min(len(x), i + half_window + 1)
#         smoothed[i] = np.mean(x[start:end])
#
#     return smoothed
#
#
# mean_losses_full_raw = np.concatenate([mean_losses_before, mean_losses_during, mean_losses_after])
# mean_losses_full_smooth = true_moving_average(mean_losses_full_raw, window_size=50)
#
# x_full = np.arange(len(mean_losses_full_raw))
#
# # Adjust x-axis accordingly (center the window)
# # x_full = np.arange(len(mean_losses_full_raw))
# # x_smooth = x_full[(window_size - 1) // 2 : -(window_size // 2)]
#
#
# # ma_losses_full = np.concatenate([ma_losses_before, ma_losses_during, ma_losses_after])
# # x_full = np.arange(len(mean_losses_full))
#
# # Determine phase boundaries
# train_start = len(mean_losses_before)
# train_end = train_start + len(mean_losses_during)
#
# plt.figure(figsize=(10, 6))
#
# # Plot mean losses for each phase
# plt.plot(x_full[:train_start], np.log(mean_losses_full_smooth[:train_start]), label="Before Training", color='blue')
# plt.plot(x_full[train_start:train_end], np.log(mean_losses_full_smooth[train_start:train_end]), label="During Training",
#          color='orange')
# plt.plot(x_full[train_end:], np.log(mean_losses_full_smooth[train_end:]), label="After Training", color='green')
#
# print(np.mean(mean_losses_full_smooth[train_end:]))
#
# # Add vertical lines for phase transitions
# plt.axvline(x=train_start, color='black', linestyle='--', label="Training Start")
# plt.axvline(x=train_end, color='black', linestyle='--', label="Training End")
#
# plt.xlabel("1000-Example Blocks")
# plt.ylabel("Mean Loss")
# plt.title("Mean Loss Over Time")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# # --- Plot 2: Outputs vs Targets during one recording period ---
#
# # Pick a recording window (e.g., first one)
# idx_to_plot = -4
#
# start_outputs = evaluation_outputs[0]
# outputs = evaluation_outputs[idx_to_plot]  # Shape: (record_duration, n_outputs)
# targets = evaluation_targets[idx_to_plot]
#
# # Pick one neuron to plot (e.g., neuron 0)
# neuron_ids = [0]
# # neuron_ids = [1, 2, 3, 4]
# # neuron_ids = range(10)
#
# plt.figure(figsize=(12, 6))
#
# for neuron_id in neuron_ids:
#     plt.plot(start_outputs[:5000, neuron_id], label=f"Starting Output Neuron {neuron_id}", linestyle='-')
#     plt.plot(outputs[:5000, neuron_id], label=f"Output Neuron {neuron_id}", linestyle='-')
#     plt.plot(targets[:5000, neuron_id], label=f"Target Neuron {neuron_id}", linestyle='--')
#
# plt.xlabel("Steps")
# plt.ylabel("Firing Rate / Event Rate")
# plt.title(f"Output vs Target (Recording at Step {evaluation_steps[idx_to_plot]})")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
