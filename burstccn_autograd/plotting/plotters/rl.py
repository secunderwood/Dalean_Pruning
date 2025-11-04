import numpy as np
import matplotlib
from matplotlib import ticker, patches, pyplot as plt
from matplotlib.transforms import Bbox
from sklearn.manifold import TSNE

from plotting.analysis.rl import RLResultsStore, RLWandbResultsStore
from plotting.analysis.rl_data.tmp_functions import move_start_location
from plotting.plot_specs.rl import RLPlotDetails
from plotting.utils import setup_axis, plot_line


class RLPlotter:
    def __init__(self, wandb_results, results, plot_details):
        self.wandb_results = wandb_results
        self.results = results
        self.plot_details = plot_details

    def plot_avg_test_score(self, ax, show_legend=True):
        ax_name = "avg_test_score"
        model_types = ["burstccn", "burstccn_fa"]

        for model_type in model_types:
            episodes, test_score_mean, test_score_stderr = self.wandb_results.get_mean_test_score_by_episode(
                model_type=model_type, smoothing_alpha=0.25)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            line = plot_line(ax, episodes, test_score_mean, test_score_stderr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        if show_legend:
            ax.legend(loc=ax_metadata.get('legend_location', 'lower right'))

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}"))

        setup_axis(ax, **ax_metadata)

    def plot_layer_data(self, ax, model_type, data_type, show_legend=False):
        ax_name = f"{data_type}"

        num_layers = 3 if data_type in {"Q_Y_input_angle", "apical_variance"} else 4
        layer_indices = range(num_layers)
        for layer_index in layer_indices:
            episodes, test_score_mean, test_score_stderr = self.wandb_results.get_layer_data(model_type=model_type,
                                                                                             data_type=data_type,
                                                                                             layer_index=layer_index,
                                                                                             smoothing_alpha=0.25)
            line_name = f"layer {layer_index + 1}"
            line_metadata = self.plot_details.get_line_metadata(line_name=line_name)
            line = plot_line(ax, episodes, test_score_mean, test_score_stderr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        if show_legend:
            ax.legend(loc=ax_metadata.get('legend_location', 'upper right'))

        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}"))

        setup_axis(ax, **ax_metadata)

    def plot_Q_value_visualisation(self, ax, model_type, state_index, show_Q_values=True):
        ax_name = "Q_value_visualisation"

        states, hole_maps, descriptors = self.results.get_generated_states_and_maps()
        state = states[state_index]
        hole_map = hole_maps[state_index]
        map_desc = descriptors[state_index]
        q_values = self.results.get_all_model_Q_values(model_type, 601, hole_map)

        new_map_desc = move_start_location(map_desc, state)
        env = self.results.create_environment(new_map_desc)
        env_img = env.render()[0]

        rows, cols = hole_map.shape

        # Display the environment image
        ax.imshow(env_img, extent=[0, cols, 0, rows], aspect='equal')

        if show_Q_values:
            cmap = matplotlib.cm.winter
            min_q = 0.0
            max_q = 1.0

            def nonlinear_q(q, gamma=5.0):
                q_norm = (q - min_q) / (max_q - min_q + 1e-9)
                return np.clip(q_norm ** gamma, 0, 1)

            def draw_arrow_patch(ax, cx, cy, dx, dy, fc):
                """
                Draws a fat arrow pointing in (dx, dy) such that the arrow tip lands at the
                edge of the cell centered at (cx, cy). Arrow is built in data coordinates.
                """
                norm = np.hypot(dx, dy)
                if norm == 0:
                    return

                dx /= norm
                dy /= norm

                # Arrow geometry
                shaft_length = 0.1  # rectangle part
                head_length = 0.15  # triangle tip
                total_length = shaft_length + head_length
                width = 0.16

                # Place the tip at the cell boundary (0.5 units from center)
                tip_x = cx + dx * 0.465
                tip_y = cy + dy * 0.465

                # Backtrack to start of shaft
                tail_x = tip_x - dx * total_length
                tail_y = tip_y - dy * total_length

                # Compute front of shaft (base of triangle head)
                head_base_x = tip_x - dx * head_length
                head_base_y = tip_y - dy * head_length

                # Perpendicular direction for width
                pdx = -dy
                pdy = dx

                # Shaft rectangle corners
                rear_left = (tail_x + pdx * width / 2, tail_y + pdy * width / 2)
                rear_right = (tail_x - pdx * width / 2, tail_y - pdy * width / 2)
                front_left = (head_base_x + pdx * width / 2, head_base_y + pdy * width / 2)
                front_right = (head_base_x - pdx * width / 2, head_base_y - pdy * width / 2)

                # Final polygon: rectangle + triangle tip
                points = [
                    rear_left,
                    rear_right,
                    front_right,
                    (tip_x, tip_y),
                    front_left
                ]

                arrow = patches.Polygon(
                    points,
                    closed=True,
                    facecolor=fc,
                    edgecolor='k',
                    linewidth=0.5,
                    transform=ax.transData,
                    zorder=5
                )
                ax.add_patch(arrow)

            for i in range(rows):
                for j in range(cols):
                    left, down, right, up = q_values[i, j]

                    left_scaled = nonlinear_q(left)
                    right_scaled = nonlinear_q(right)
                    up_scaled = nonlinear_q(up)
                    down_scaled = nonlinear_q(down)

                    flipped_i = rows - i - 1
                    center_x = j + 0.5
                    center_y = flipped_i + 0.5

                    if left > 0:
                        draw_arrow_patch(ax, center_x, center_y, -1, 0, cmap(left_scaled))
                    if right > 0:
                        draw_arrow_patch(ax, center_x, center_y, 1, 0, cmap(right_scaled))
                    if up > 0:
                        draw_arrow_patch(ax, center_x, center_y, 0, 1, cmap(up_scaled))
                    if down > 0:
                        draw_arrow_patch(ax, center_x, center_y, 0, -1, cmap(down_scaled))

        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ['right', 'top', 'left', 'bottom']:
            ax.spines[side].set_visible(False)

    def plot_Q_value_colourmap(self, axes):
        # Flatten axes if needed
        all_axes = axes.flatten()

        # Get Bboxes and merge
        bboxes = [ax.get_position() for ax in all_axes]
        full_bbox = Bbox.union(bboxes)

        fig = all_axes[0].figure
        # bbox = ax.get_position()  # get current position in figure coordinates

        # Define a small rectangle to the right of ax (e.g., 5% of ax width)
        cbar_width = 0.02  # relative to figure width
        cbar_pad = 0.02  # gap between ax and colorbar

        cbar_x = full_bbox.x1 + cbar_pad
        cbar_y = full_bbox.y0
        cbar_height = full_bbox.height

        cax = fig.add_axes([cbar_x, cbar_y, cbar_width, cbar_height])

        cmap = matplotlib.cm.winter
        sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(vmin=0.0, vmax=1.0))
        sm.set_array([])

        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Q-value")

    def plot_decoding_accuracy_before_after_bar(self, ax, model_type, predictor_data_type, decoder_target_type, show_legend=False):
        ax_name = f"decoding_before_after_{predictor_data_type}_{decoder_target_type}"

        before_model_id = 1
        after_model_id = 601
        layer_names = self.results.get_model_layer_names(model_type)
        num_layers = len(layer_names)

        before_means, before_stderrs, before_colors, before_labels = [], [], [], []

        for layer_index, layer_name in enumerate(layer_names):
            score_mean, score_stderr = self.results.calculate_decoding_error(
                model_type=model_type,
                model_id=before_model_id,
                layer_name=layer_name,
                predictor_data_type=predictor_data_type,
                decoder_target_type=decoder_target_type
            )
            bar_name = f"layer {layer_index + 1}"
            line_metadata = self.plot_details.get_line_metadata(line_name=bar_name)
            before_means.append(score_mean)
            before_stderrs.append(score_stderr)
            before_colors.append(line_metadata["line_colour"])
            before_labels.append(line_metadata["display_name"])

        after_means, after_stderrs, after_colors = [], [], []

        for layer_index, layer_name in enumerate(layer_names):
            score_mean, score_stderr = self.results.calculate_decoding_error(
                model_type=model_type,
                model_id=after_model_id,
                layer_name=layer_name,
                predictor_data_type=predictor_data_type,
                decoder_target_type=decoder_target_type
            )
            bar_name = f"layer {layer_index + 1}"
            line_metadata = self.plot_details.get_line_metadata(line_name=bar_name)
            after_means.append(score_mean)
            after_stderrs.append(score_stderr)
            after_colors.append(line_metadata["line_colour"])

        bar_width = 0.15
        spacing_factor = 1.2
        bar_offsets = (np.arange(num_layers) - (num_layers - 1) / 2) * bar_width * spacing_factor

        x_before = 0
        x_after = 1

        for i in range(num_layers):
            ax.bar(
                x_before + bar_offsets[i],
                before_means[i],
                width=bar_width,
                yerr=before_stderrs[i],
                capsize=4,
                color=before_colors[i],
                label=before_labels[i] if show_legend else None
            )
            ax.bar(
                x_after + bar_offsets[i],
                after_means[i],
                width=bar_width,
                yerr=after_stderrs[i],
                capsize=4,
                color=after_colors[i],
                label=None
            )

        ax.set_xticks([x_before, x_after])
        ax.set_xticklabels(["Before", "After"])

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        if show_legend:
            ax.legend(loc=ax_metadata.get('legend_location', 'upper left'))

        setup_axis(ax, **ax_metadata)

    def plot_decoding_accuracy_states_bar(self, ax, model_type, decoder_target_type_group, show_legend=True):
        ax_name = f"decoding_" + decoder_target_type_group

        model_id = 601

        assert decoder_target_type_group in ["task_variables", "rl_variables"]

        predictor_data_types = ["somatic_potentials", "event_rates", "burst_rates", "apical_potentials", "burst_probabilities", "delta_b"]
        # decoder_target_types = ["agent_location", "relative_hole_locations"]
        # decoder_target_types = ["Q_value_prediction_errors", "Q_value_prediction_errors_vec", "action", "state_value", "agent_location", "relative_hole_locations"]

        if decoder_target_type_group == "task_variables":
            decoder_target_types = ["action", "agent_location", "relative_hole_locations"]
        elif decoder_target_type_group == "rl_variables":
            decoder_target_types = ["Q_value_prediction_errors", "action_Q_value", "distance_to_goal"]

        num_predictors = len(predictor_data_types)
        num_targets = len(decoder_target_types)

        # Collect decoding means and stderrs for each (target_type, predictor_type)
        all_means = np.zeros((num_targets, num_predictors))
        all_stderrs = np.zeros((num_targets, num_predictors))

        for pi, predictor_type in enumerate(predictor_data_types):
            # bar_name = predictor_type.replace("_", " ")
            # line_metadata = self.plot_details.get_line_metadata(line_name=bar_name)
            # all_colors.append(line_metadata["line_colour"])

            for ti, target_type in enumerate(decoder_target_types):
                score_mean, score_stderr = self.results.calculate_decoding_error(
                    model_type=model_type,
                    model_id=model_id,
                    predictor_data_type=predictor_type,
                    decoder_target_type=target_type,
                    layer_names=["fc1", "fc2", "fc3", "fc4"] if predictor_type != 'apical_potentials' else ["fc1", "fc2", "fc3"]
                )
                all_means[ti, pi] = score_mean
                all_stderrs[ti, pi] = score_stderr

        # Plot grouped bars: one group per target type
        bar_width = 0.5 / len(predictor_data_types)
        x = np.arange(num_targets)

        for pi in range(num_predictors):
            # label = predictor_data_types[pi].replace("_", " ") if show_legend else None
            line_metadata = self.plot_details.get_line_metadata(predictor_data_types[pi])
            label = line_metadata["display_name"]
            colour = line_metadata["line_colour"]
            ax.bar(
                x + pi * bar_width - ((num_predictors - 1) / 2) * bar_width,
                all_means[:, pi],
                width=bar_width,
                yerr=all_stderrs[:, pi],
                capsize=4,
                color=colour,
                label=label
            )

        ax.set_xticks(x)
        ax.set_xticklabels([self.plot_details.get_line_metadata(t)["display_name"]
                            for t in decoder_target_types], rotation=0)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)
        setup_axis(ax, **ax_metadata)

        if show_legend:
            ax.legend(loc=ax_metadata.get('legend_location', 'lower left'))

    def plot_tsne_data(self, ax, model_type, colour_data_type, show_legend=False):
        ax_name = f'tsne_{colour_data_type}'
        tsne_colours = [
            '#1f77b4',  # blue
            '#ff7f0e',  # orange
            '#2ca02c',  # green
            '#d62728',  # red
            '#9467bd',  # purple
            '#8c564b',  # brown
            '#e377c2',  # pink
            '#7f7f7f',  # gray
            '#17becf',  # cyan
            '#bc79c2',  # violet
            '#1f9c89',  # teal
        ]

        fc2_activities = self.results.get_predictor_data('event_rates', model_type=model_type, layer_name='fc2')

        tsne = TSNE(n_components=2, random_state=42)
        fc2_tsne_data = tsne.fit_transform(fc2_activities)

        if colour_data_type == 'agent_location':
            descriptors, descriptor_order = self.results.get_agent_location_descriptors()
        elif colour_data_type == 'relative_hole_locations':
            descriptors, descriptor_order = self.results.get_relative_hole_locations_descriptors()

        colors_map = {config: tsne_colours[i] for i, config in enumerate(descriptor_order)}

        for descriptor in descriptor_order:
            idx = np.where(np.array(descriptors) == descriptor)[0]
            label = str(descriptor) if descriptor else "None"

            ax.scatter(
                fc2_tsne_data[idx, 0],
                fc2_tsne_data[idx, 1],
                label=label,
                c=colors_map[descriptor],
                alpha=0.6,
                s=20
            )

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        if show_legend:
            ax.legend(title='Locations', loc=ax_metadata.get('legend_location', 'lower right'))

        setup_axis(ax, **ax_metadata)


if __name__ == '__main__':
    wandb_results = RLWandbResultsStore()
    results = RLResultsStore()
    plot_details = RLPlotDetails()
    plotter = RLPlotter(wandb_results, results, plot_details)

    # fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(8, 4))
    # plotter.plot_decoding_accuracy_states_bar(ax1, 'burstccn_fa', decoder_target_type_group='rl_variables')
    # plotter.plot_decoding_accuracy_states_bar(ax2, 'burstccn_fa', decoder_target_type_group='task_variables', show_legend=False)

    # plt.tight_layout()
    # fig.savefig('decoding_accuracy_states_bar.pdf', bbox_inches='tight', dpi=300)

    fig, ax = plt.subplots(figsize=(8, 4))
    state_index = 12
    plotter.plot_Q_value_visualisation(ax, 'burstccn_fa', state_index=state_index, show_Q_values=False)
    fig.savefig(f'frozen_lake_state_{state_index}.pdf', bbox_inches='tight', dpi=300)

    plt.tight_layout()
    plt.show()
