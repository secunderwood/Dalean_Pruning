from plotting.utils import setup_axis, add_random_update_line, plot_line
import matplotlib.lines as mlines

class ImageTaskPlotter:
    def __init__(self, results, plot_details):
        self.results = results
        self.plot_details = plot_details

    def plot_test_errors(self, ax, show_legend=False):
        ax_name = "test_errors"
        model_types = self.plot_details.get_line_names(ax_name)
        lines = []

        display_name_to_line = {}
        has_solid = False
        has_dashed = False

        for model_type in model_types:
            epochs, test_error_mean, test_error_stderr = self.results.get_mean_test_error_by_epoch(
                model_type=model_type,
                sigma=1)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            line = plot_line(ax, epochs, test_error_mean, test_error_stderr, **line_metadata)

            lines.append(line)

            display_name = line_metadata['display_name']

            linestyle = line.get_linestyle()
            if linestyle in ['-', 'solid']:
                has_solid = True
            elif linestyle in ['--', 'dashed']:
                has_dashed = True

            # Always store the line; solid line takes priority
            if display_name not in display_name_to_line:
                display_name_to_line[display_name] = line
            else:
                existing_line = display_name_to_line[display_name]
                if linestyle in ['-', 'solid'] and existing_line.get_linestyle() not in ['-', 'solid']:
                    display_name_to_line[display_name] = line

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        if show_legend:
            legend_handles = []
            legend_labels = []

            for display_name, line in display_name_to_line.items():
                # If the stored line is not solid, create a dummy solid line for the legend
                if line.get_linestyle() not in ['-', 'solid']:
                    solid_line = mlines.Line2D([], [], color=line.get_color(),
                                               linestyle='-',
                                               label=display_name)
                    legend_handles.append(solid_line)
                else:
                    legend_handles.append(line)

                legend_labels.append(display_name)

            main_legend = ax.legend(handles=legend_handles, labels=legend_labels,
                                    loc=ax_metadata.get('legend_location', 'upper right'))
            ax.add_artist(main_legend)  # Keep main legend

        # Only add feedback weights legend if both solid and dashed lines were plotted
        if has_solid and has_dashed:
            solid_line_dummy = mlines.Line2D([], [], color='black', linestyle='-', label='symmetric')
            dashed_line_dummy = mlines.Line2D([], [], color='black', linestyle='--', label='fixed')

            feedback_legend = ax.legend(handles=[solid_line_dummy, dashed_line_dummy],
                                        title='feedback weights',
                                        loc='lower left',
                                        frameon=True)
            ax.add_artist(feedback_legend)

        setup_axis(ax, **ax_metadata)


def plot_backprop_angles(self, ax):
        ax_name = "backprop_angles"
        model_types = self.plot_details.get_line_names(ax_name)

        for model_type in model_types:
            epochs, bp_angle_mean, bp_angle_stderr = self.results.get_smoothed_backprop_angles_by_epoch(
                model_type=model_type, sigma=1)

            line_metadata = self.plot_details.get_line_metadata(line_name=model_type)
            line = plot_line(ax, epochs, bp_angle_mean, bp_angle_stderr, **line_metadata)

        ax_metadata = self.plot_details.get_ax_metadata(ax_name)

        setup_axis(ax, **ax_metadata)

        add_random_update_line(ax)