from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.multioutput import MultiOutputClassifier

from burstccn.wandb_pandas_interface import WandbPandasInterface
from plotting.analysis.results_store_base import file_cache_decorator, WandbResultsStore, ResultsStore

import pickle

from plotting.analysis.rl_data.tmp_functions import BurstCCN, invphi, DQN, move_start_location, prep_state, phi


class RLWandbResultsStore(WandbResultsStore):
    def __init__(self, update_all_wandb_data=False):
        wandb_interface = WandbPandasInterface(project_entity='willgreedy', project_name='BurstCCN_RL',
                                               base_data_path=Path(__file__).parent)

        required_data = [
            'log_episode',
            'log_episode.avg_test_score',
            'log_episode.Q_Y_input_angle (0)',
            'log_episode.Q_Y_input_angle (1)',
            'log_episode.Q_Y_input_angle (2)',
            'log_episode.apical_var (0)',
            'log_episode.apical_var (1)',
            'log_episode.apical_var (2)',
            'log_episode.b_prob_var (0)',
            'log_episode.b_prob_var (1)',
            'log_episode.b_prob_var (2)',
            'log_episode.b_prob_var (3)',
            'log_episode.delta_b_var (0)',
            'log_episode.delta_b_var (1)',
            'log_episode.delta_b_var (2)',
            'log_episode.delta_b_var (3)'
        ]

        super().__init__(wandb_interface, required_data, cache_path='rl_wandb_results_cache.pkl',
                         update_all_wandb_data=update_all_wandb_data)

    def _generate_plot_metadata(self):
        results_map = {
            # "BurstCCN_no_up": ['yrzbvis1'],
            # 'BurstCCN_fa_no_up': ['4y6gjwue'],
            'burstccn': "BurstCCN_best_from_sweep_final",
            # ['bahgjms5', '4csxzimo', '4vmxiiym', '403rgjhn', '5i17qoeo'],
            'burstccn_fa': "BurstCCN_best_fa_from_sweep_final"
            # ['qmhguhao', 'p2vdsgn1', 'x0z2bvlh', '9dy8rgc3', 'ypusb99z']
        }

        metadata = []

        for model_type, run_name in results_map.items():
            metadata.append({
                "model_type": model_type,
                "run_name": run_name
            })

        return pd.DataFrame(metadata)

    def get_log_episode_data(self, model_type, data_key):
        run_name = self.get_run_name(model_type=model_type)

        run_data = self.wandb_interface.get_run_data_by_name(run_name,
                                                             [data_key],
                                                             sort_by=['log_episode'])

        return run_data

    def get_mean_log_episode_data(self, model_type, log_episode_key, smoothing_alpha=None):
        df = self.get_log_episode_data(model_type, log_episode_key)
        grouped = df.groupby('log_episode')[log_episode_key].agg(
            mean='mean',
            stderr=lambda x: x.std() / np.sqrt(len(x))
        ).reset_index()

        episode = grouped['log_episode'].to_numpy()
        mean = grouped['mean'].to_numpy()
        stderr = grouped['stderr'].to_numpy()

        if smoothing_alpha is not None:
            mean = pd.Series(mean).ewm(alpha=smoothing_alpha).mean().to_numpy()
            stderr = pd.Series(stderr).ewm(alpha=smoothing_alpha).mean().to_numpy()

        return episode, mean, stderr

    @file_cache_decorator()
    def get_mean_test_score_by_episode(self, model_type, **kwargs):
        return self.get_mean_log_episode_data(model_type, 'log_episode.avg_test_score', **kwargs)

    @file_cache_decorator()
    def get_layer_data(self, model_type, data_type, layer_index, **kwargs):
        data_type_to_key = {
            "Q_Y_input_angle": "Q_Y_input_angle",
            "apical_variance": "apical_var",
            "burst_probability_variance": "b_prob_var",
            "delta_burst_variance": "delta_b_var",
        }

        data_key = data_type_to_key[data_type]
        log_key = f'log_episode.{data_key} ({layer_index})'
        return self.get_mean_log_episode_data(model_type, log_key, **kwargs)


class RLResultsStore(ResultsStore):
    def __init__(self):
        super().__init__(cache_path='rl_results_cache.pkl')

    def _generate_plot_metadata(self):
        results_map = {
            'burstccn': "BurstCCN_best_fa_from_sweep",
            'burstccn_fa': "BurstCCN_best_fa_from_sweep"
        }

        metadata = []

        for model_type, run_name in results_map.items():
            metadata.append({
                "model_type": model_type,
                "run_name": run_name
            })

        return pd.DataFrame(metadata)

    def load_generated_states_data(self,
                                   path=r'C:\Users\willg\PycharmProjects\burstccn\plotting\analysis\rl_data\states_and_descriptors.pkl'):
        with open(path, 'rb') as f:
            states, descriptors = pickle.load(f)
        return states, descriptors

    def get_generated_states_and_maps(self):
        states, descriptors = self.load_generated_states_data()
        hole_maps = [self.get_hole_map(state) for state in states]
        return states, hole_maps, descriptors

    def get_batched_states_tensor(self):
        states, _ = self.load_generated_states_data()
        return torch.from_numpy(np.stack(states)).float()

    def get_agent_location(self, state, map_size=3, one_hot=False):
        position_map = state[:map_size * map_size]
        if one_hot:
            return position_map
        else:
            agent_index = np.argmax(position_map)
            return divmod(agent_index, map_size)

    def get_hole_map(self, full_state, map_size=3):
        hole_map_state = full_state[map_size ** 2:]
        return hole_map_state.reshape(map_size, map_size)

    def create_state(self, agent_x, agent_y, hole_map, map_size=3):
        position_vec = np.zeros((map_size, map_size))
        position_vec[agent_x][agent_y] = 1.0

        res = np.concatenate([position_vec.flatten(), hole_map.flatten()])
        res = torch.Tensor(res).reshape(1, -1)
        return res

    def create_environment(self, map_desc):
        import gymnasium as gym
        env = gym.make('FrozenLake-v1', desc=map_desc, is_slippery=False, render_mode="rgb_array_list")
        env.reset()
        return env

    def get_model(self, model_type, model_id):
        run_name = self.get_run_name(model_type=model_type)
        map_size = 3
        state_size = (map_size ** 2) * 2
        n_hidden_layers = 3
        n_hidden_units = 64
        if model_type == "burstccn":
            W_scale = 2.9709468123870133
            Y_mode = "tied"
            Q_mode = "tied"
            Y_scale = 1
            Q_scale = 1
            Y_learning = False
            Q_learning = False
        elif model_type == "burstccn_fa":
            W_scale = 1.894118339471331
            Y_mode = "random_init"
            Q_mode = "tied"
            Y_scale = 2.067546502102279
            Q_scale = 1
            Y_learning = True
            Q_learning = False

        device = 'cpu'
        model = BurstCCN(n_inputs=state_size, n_outputs=4, p_baseline=0.5, n_hidden_layers=n_hidden_layers,
                         n_hidden_units=n_hidden_units, W_scale=W_scale,
                         Y_mode=Y_mode, Q_mode=Q_mode, Y_scale=Y_scale,
                         Q_scale=Q_scale, Y_learning=Y_learning,
                         Q_learning=Q_learning, device=device)

        # model_path = Path(rf"C:\Users\willg\PycharmProjects\rl_burstccn\logs\{run_name}") / f"model_{model_id}.pth"
        model_path = Path(
            rf"C:\Users\willg\PycharmProjects\burstccn\plotting\analysis\rl_data\{run_name}") / f"model_{model_id}.pth"

        loaded_state_dict = torch.load(model_path)

        model.load_state_dict(loaded_state_dict)
        return model

    def get_model_layer_names(self, model_type, model_id=601):
        model = self.get_model(model_type, model_id)
        layer_names = [f'fc{i + 1}' for i in range(len(model.classification_layers))]
        return layer_names

    @file_cache_decorator()
    def get_model_layer_activities(self, model_type, model_id, state):
        model = self.get_model(model_type, model_id)
        model.forward(state)

        extract = lambda s: s.detach().cpu().numpy()
        layer_names = self.get_model_layer_names(model_type, model_id)

        activity_dict = {
            'somatic_potentials': {
                layer_name: extract(layer.v) for layer, layer_name in zip(model.classification_layers, layer_names)
            },
            'event_rates': {
                layer_name: extract(layer.e) for layer, layer_name in zip(model.classification_layers, layer_names)
            },
            'output_Q_values': invphi(extract(model.classification_layers[-1].e))
        }
        return activity_dict

    def get_all_model_Q_values(self, model_type, model_id, hole_map, map_size=3):
        model = self.get_model(model_type, model_id)
        rows, columns = map_size, map_size
        goal_location = (rows - 1, columns - 1)

        Q_values = np.zeros((rows, columns, 4))

        for x in range(columns):
            for y in range(rows):
                if (x, y) == goal_location:
                    continue
                if hole_map[x, y] == 0:
                    state = self.create_state(x, y, hole_map, map_size=3).to(model.device)
                    Q_values[x, y] = self.get_model_layer_activities(model_type, model_id, state)['output_Q_values'][0]

        return Q_values

    @file_cache_decorator()
    def get_all_optimal_Q_values(self, hole_map, map_size=3, gamma=0.95):
        rows, columns = map_size, map_size

        # Initialize V-values to zero
        V_values = np.zeros((rows, columns))
        goal_location = (rows - 1, columns - 1)

        # Directions to check: up and left (from goal)
        adjacent_offsets = [(-1, 0), (0, -1)]

        for dr, dc in adjacent_offsets:
            r, c = goal_location[0] + dr, goal_location[1] + dc
            if hole_map[r, c] == 0: V_values[r, c] = 1.0

        actions = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # LEFT, DOWN, RIGHT, UP
        queue = deque(zip(*np.where(V_values == 1.0)))  # start from initialized V=1.0

        while queue:
            r, c = queue.popleft()
            for dr, dc in actions:
                nr, nc = r + dr, c + dc
                if (nr, nc) == goal_location:
                    continue
                if 0 <= nr < rows and 0 <= nc < columns and hole_map[nr, nc] == 0:
                    updated = gamma * V_values[r, c]
                    if V_values[nr, nc] < updated:
                        V_values[nr, nc] = updated
                        queue.append((nr, nc))

        # Initialize Q-values to zero
        Q_values = np.zeros((rows, columns, 4))

        for r in range(rows):
            for c in range(columns):
                if (r, c) == goal_location or hole_map[r, c] == 1:
                    continue  # Skip goal and holes

                for a, (dr, dc) in enumerate(actions):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < rows and 0 <= nc < columns):
                        # Off-grid → no transition, just discount current value
                        Q_values[r, c, a] = gamma * V_values[r, c]
                    elif hole_map[nr, nc] == 1:
                        # Into a hole → reward = 0, future = 0
                        Q_values[r, c, a] = 0.0
                    else:
                        # Valid move
                        reward = 1.0 if (nr, nc) == goal_location else 0.0
                        Q_values[r, c, a] = reward + gamma * V_values[nr, nc]

        return Q_values

    def get_optimal_Q_values_for_state(self, state, map_size=3, gamma=0.95):
        agent_pos = self.get_agent_location(state)
        hole_map = self.get_hole_map(state)

        all_Q_values = self.get_all_optimal_Q_values(hole_map, map_size=map_size, gamma=gamma)

        return all_Q_values[agent_pos]

    def is_ice_hole_in_direction(self, state, direction, map_size=3):
        total_cells = map_size * map_size
        agent_row, agent_col = self.get_agent_location(state, map_size=map_size, one_hot=False)

        direction_offsets = {
            'left': (0, -1),
            'right': (0, 1),
            'up': (-1, 0),
            'down': (1, 0),
        }

        if direction not in direction_offsets:
            raise ValueError(f"Invalid direction '{direction}'")

        dr, dc = direction_offsets[direction]
        neighbor_row, neighbor_col = agent_row + dr, agent_col + dc

        if not (0 <= neighbor_row < map_size and 0 <= neighbor_col < map_size):
            return False

        neighbor_index = neighbor_row * map_size + neighbor_col
        return state[total_cells + neighbor_index] == 1

    def get_predictor_data(self, predictor_data_type, **kwargs):
        if predictor_data_type in {'somatic_potentials', 'event_rates', 'output_Q_values'}:
            batched_state = self.get_batched_states_tensor()
            activities = self.get_model_layer_activities(kwargs['model_type'], kwargs.get('model_id', 601),
                                                         batched_state)

            predictor_data = activities[predictor_data_type]

            if 'layer_name' in kwargs:
                predictor_data = predictor_data[kwargs['layer_name']]

            return predictor_data

    def get_predictor_data_from_actor(self, predictor_data_type, **kwargs):
        if predictor_data_type in {'somatic_potentials', 'event_rates', 'burst_rates', 'burst_probabilities', 'apical_potentials',
                                   'delta_b', 'delta_p', 'output_Q_values', 'Q_value_prediction_errors',
                                   'Q_value_prediction_errors_vec', 'action'}:
            # batched_state = self.get_batched_states_tensor()
            activities = self.get_model_layer_prediction_errors(kwargs['model_type'], kwargs.get('model_id', 601))

            predictor_data = activities[predictor_data_type]

            if 'layer_name' in kwargs:
                predictor_data = predictor_data[kwargs['layer_name']]

            if 'layer_names' in kwargs:
                layer_names = kwargs['layer_names']
                if layer_names[-1] not in predictor_data:
                    print(f'{layer_names[-1]} not found in {predictor_data}')
                arrays = [predictor_data[name] for name in layer_names]
                predictor_data = np.concatenate(arrays, axis=1)

            return predictor_data
        else:
            raise ValueError(f"Unsupported predictor data type: {predictor_data_type}")

    def calculate_relative_hole_locations(self, state):
        directions = ['up', 'down', 'left', 'right']
        relative_hole_locations = [self.is_ice_hole_in_direction(state, direction) for direction in directions]
        return relative_hole_locations

    def get_distance_to_goal(self, state, map_size=3):
        agent_row, agent_col = self.get_agent_location(state, map_size=map_size, one_hot=False)
        goal_row, goal_col = map_size - 1, map_size - 1
        distance = abs(goal_row - agent_row) + abs(goal_col - agent_col)
        return distance

    def get_decoder_target_data(self, decoder_data_type, **kwargs):
        states, _, _ = self.get_generated_states_and_maps()

        if decoder_data_type in {'untrained_Q_values', 'trained_Q_values'}:
            is_untrained = decoder_data_type == 'untrained_Q_values'
            model_id = 1 if is_untrained else 601

            # model = self.get_model(kwargs['model_type'], model_id=model_id)
            batched_state = self.get_batched_states_tensor()
            activities = self.get_model_layer_activities(kwargs['model_type'], model_id, batched_state)

            decoder_target_data = activities['output_Q_values']
        elif decoder_data_type == 'optimal_Q_values':
            optimal_Q_values = np.array([self.get_optimal_Q_values_for_state(state) for state in states])
            decoder_target_data = optimal_Q_values
        elif decoder_data_type == 'agent_location':
            agent_locations = np.array([self.get_agent_location(state, one_hot=True) for state in states])
            decoder_target_data = agent_locations
            decoder_target_data = np.argmax(decoder_target_data, axis=1)
        elif decoder_data_type == 'relative_hole_location':
            direction = kwargs['relative_hole_direction']
            relative_hole_location = np.array([self.is_ice_hole_in_direction(state, direction) for state in states])
            decoder_target_data = relative_hole_location
        elif decoder_data_type == 'relative_hole_locations':
            relative_hole_locations = np.array([self.calculate_relative_hole_locations(state) for state in states])
            decoder_target_data = relative_hole_locations
        elif decoder_data_type == 'Q_value_prediction_errors':
            Q_value_prediction_errors = self.get_predictor_data_from_actor("Q_value_prediction_errors",
                                                                          model_type=kwargs['model_type'],
                                                                          model_id=kwargs['model_id'])
            decoder_target_data = Q_value_prediction_errors
        elif decoder_data_type == 'Q_value_prediction_errors_vec':
            Q_value_prediction_errors = self.get_predictor_data_from_actor("Q_value_prediction_errors_vec",
                                                                          model_type=kwargs['model_type'],
                                                                          model_id=kwargs['model_id'])
            decoder_target_data = Q_value_prediction_errors
        elif decoder_data_type == 'action':
            action = self.get_predictor_data_from_actor('action',
                                                        model_type=kwargs['model_type'],
                                                        model_id=kwargs['model_id'])
            decoder_target_data = action
            decoder_target_data = np.argmax(decoder_target_data, axis=1)
        elif decoder_data_type == 'state_value':
            state_value = self.get_predictor_data_from_actor('action',
                                                        model_type=kwargs['model_type'],
                                                        model_id=kwargs['model_id'])
            scaler = preprocessing.StandardScaler()
            decoder_target_data = scaler.fit_transform(state_value)
        elif decoder_data_type == 'distance_to_goal':
            distances = np.array([self.get_distance_to_goal(state) for state in states])
            scaler = preprocessing.StandardScaler()
            decoder_target_data = scaler.fit_transform(distances.reshape(-1, 1))
        elif decoder_data_type == 'action_Q_value':
            actions = self.get_decoder_target_data('action', **kwargs)
            Q_values = self.get_decoder_target_data('trained_Q_values', **kwargs)

            action_Q_values = Q_values[np.arange(len(Q_values)), actions]
            scaler = preprocessing.StandardScaler()
            decoder_target_data = scaler.fit_transform(action_Q_values.reshape(-1, 1))
        else:
            raise ValueError(f"Unsupported decoder data type: {decoder_data_type}")

        return decoder_target_data

    def get_agent_location_descriptors(self):
        states, _, _ = self.get_generated_states_and_maps()
        location_names = ['↖', '↑', '↗', '←', '·', '→', '↙', '↓', '↘']
        locations = np.array([np.argmax(state[:9]) for state in states])
        return [location_names[location] for location in locations], location_names

    def get_relative_hole_locations_descriptors(self):
        states, _, _ = self.get_generated_states_and_maps()
        relative_hole_locations_descriptors = [''.join(
            ['←' if self.is_ice_hole_in_direction(state, 'left') else '',
             '→' if self.is_ice_hole_in_direction(state, 'right') else '',
             '↑' if self.is_ice_hole_in_direction(state, 'up') else '',
             '↓' if self.is_ice_hole_in_direction(state, 'down') else ''])
            for state in states]

        direction_order = {'→': 0, '↓': 1, '←': 2, '↑': 3}
        descriptor_order = sorted(set(relative_hole_locations_descriptors),
                                  key=lambda cfg: (len(cfg), [direction_order[c] for c in cfg]))

        return relative_hole_locations_descriptors, descriptor_order

    # @file_cache_decorator()
    def calculate_decoding_error(self, predictor_data_type, decoder_target_type, decoder_type=None, n_splits=5,
                                 **kwargs):
        predictor_data = self.get_predictor_data_from_actor(predictor_data_type, **kwargs)
        decoder_target_data = self.get_decoder_target_data(decoder_target_type, **kwargs)

        if decoder_type is None:
            if decoder_target_type in {'untrained_Q_values', 'trained_Q_values', 'optimal_Q_values',
                                       'Q_value_prediction_errors', 'Q_value_prediction_errors_vec', 'state_value',
                                       'distance_to_goal', 'action_Q_value'}:
                decoder_type = 'regression'
            elif decoder_target_type in {'agent_location', 'relative_hole_location', 'action'}:
                decoder_type = 'classification'
            elif decoder_target_type in {'relative_hole_locations'}:
                decoder_type = 'multi-classification'
            else:
                raise ValueError(f'No decoder type specified for {decoder_target_type}')

        predictor_data = preprocessing.StandardScaler().fit_transform(predictor_data)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        if decoder_type == 'regression':
            decoder_target_data = preprocessing.StandardScaler().fit_transform(decoder_target_data)

            if decoder_target_data.ndim == 2 and decoder_target_data.shape[1] == 1:
                decoder_target_data = decoder_target_data.ravel()

            lin_reg = LinearRegression()
            scores = cross_val_score(lin_reg, predictor_data, decoder_target_data, cv=kf)
            scores = np.clip(scores, 0.0, 1.0)

            # ridge = Ridge(alpha=1.0)
            # scores = cross_val_score(ridge, predictor_data, decoder_target_data, cv=kf, scoring='r2')
            # scores = np.clip(scores, 0.0, 1.0)
            # from sklearn.neural_network import MLPRegressor
            #
            # mlp_reg = MLPRegressor(
            #     hidden_layer_sizes=(4,),  # one hidden layer with 32 units, adjust as needed
            #     activation='tanh',
            #     max_iter=1000,
            #     random_state=42
            # )
            #
            # scores = cross_val_score(mlp_reg, predictor_data, decoder_target_data, cv=kf, scoring='r2')
            # scores = np.clip(scores, 0.0, 1.0)

        elif decoder_type == 'classification':
            log_reg = LogisticRegression(max_iter=1000)
            scores = cross_val_score(log_reg, predictor_data, decoder_target_data, cv=kf)
        elif decoder_type == 'multi-classification':
            multi_label_model = MultiOutputClassifier(LogisticRegression(max_iter=1000))
            scores = cross_val_score(multi_label_model, predictor_data, decoder_target_data, cv=kf, scoring='accuracy')
        else:
            raise ValueError(f"Unknown decoder type {decoder_type}")

        score_mean = scores.mean()
        score_stderr = scores.std() / np.sqrt(n_splits)
        return score_mean, score_stderr

    def get_model_layer_prediction_errors(self, model_type, model_id, map_size=3, gamma=0.95):
        model = self.get_model(model_type, model_id)
        states, _, descriptors = self.get_generated_states_and_maps()

        state_size = map_size * map_size * 2
        use_conv = False
        rgb = False
        device = 'cpu'
        dqn = DQN(model, state_size, action_size=3, device=device,
                  args={"use_conv": use_conv, "rgb": rgb}, mem_size=2000)

        extract = lambda x: x.detach().cpu().numpy()
        layer_names = self.get_model_layer_names(model_type, model_id)

        data_dict = {
            'somatic_potentials': {name: [] for name in layer_names},
            'event_rates': {name: [] for name in layer_names},
            'burst_rates': {name: [] for name in layer_names},
            'burst_probabilities': {name: [] for name in layer_names},
            'apical_potentials': {name: [] for name in layer_names[:-1]},
            'delta_b': {name: [] for name in layer_names},
            'delta_p': {name: [] for name in layer_names},
            'output_Q_values': [],
            'Q_value_prediction_errors': [],
            'Q_value_prediction_errors_vec': [],
            'agent_location': [],
            'relative_hole_locations': [],
            'action': [],
            'state_value': []
        }

        for state, map_desc in zip(states, descriptors):
            new_map_desc = move_start_location(map_desc, state)
            env = self.create_environment(new_map_desc)
            env.reset()

            action = dqn.act(state, epsilon=0.0)
            next_state, reward, done, truncated, info = env.step(action)
            next_state = prep_state(next_state, env, rgb, curr_map=new_map_desc)

            # Convert states to tensors
            tensor_state = torch.from_numpy(state).float().to(device).reshape(1, -1)
            next_state = torch.from_numpy(next_state).float().to(device).reshape(1, -1)

            # Q-learning target
            next_state_output = dqn.forward(next_state)
            target = phi(reward + (1 - done) * gamma * torch.max(invphi(next_state_output), dim=1)[0].detach())

            # Get current Q prediction and run backward
            state_output = dqn.forward(tensor_state)
            t = state_output.clone()
            t[0, action] = target
            model.backward(t)

            # Save prediction error
            prediction_error = state_output[0, action] - target

            t_detached = t.detach()
            prediction_error_error_vec = (state_output.detach() - t_detached).squeeze(0).cpu().numpy()

            action_vec = np.zeros((4,))
            action_vec[action] = 1.0

            state_value = torch.max(state_output.detach(), dim=1)[0].item()

            data_dict['Q_value_prediction_errors'].append(prediction_error.item())
            data_dict['Q_value_prediction_errors_vec'].append(prediction_error_error_vec)
            data_dict['agent_location'].append(self.get_agent_location(state, one_hot=True))
            data_dict['relative_hole_locations'].append(self.calculate_relative_hole_locations(state))
            data_dict['output_Q_values'].append(invphi(extract(model.classification_layers[-1].e)))
            data_dict['action'].append(action_vec)
            data_dict['state_value'].append(state_value)

            # Extract internal model states after backward
            for layer, name in zip(model.classification_layers, layer_names):
                data_dict['somatic_potentials'][name].append(extract(layer.v))
                data_dict['event_rates'][name].append(extract(layer.e))
                data_dict['burst_rates'][name].append(extract(layer.b_t))

                data_dict['burst_probabilities'][name].append(extract(layer.p_t))
                data_dict['delta_b'][name].append(extract(layer.b_t - layer.b))
                data_dict['delta_p'][name].append(extract(layer.p_t - layer.p_baseline))

                if name != layer_names[-1]:
                    data_dict['apical_potentials'][name].append(extract(layer.apic))

        # Stack lists to arrays
        for key in ['somatic_potentials', 'event_rates', 'burst_rates', 'burst_probabilities',
                    'apical_potentials', 'delta_b', 'delta_p']:
            data_dict[key] = {
                name: np.vstack(values) for name, values in data_dict[key].items()
            }

        for key in ['Q_value_prediction_errors', 'Q_value_prediction_errors_vec', 'output_Q_values',
                    'relative_hole_locations', 'agent_location', 'action', 'state_value']:
            data_dict[key] = np.vstack(data_dict[key])

        return data_dict

# if __name__ == '__main__':
#     results = RLResultsStore()
#     model_type = "burstccn_fa"
#     model_id = 601
#     predictor_types = ["somatic_potentials", "event_rates", "output_Q_values"]
#     layer_names = results.get_model_layer_names(model_type, model_id)
