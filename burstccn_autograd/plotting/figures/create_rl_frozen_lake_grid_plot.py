import matplotlib.pyplot as plt
from plotting.analysis.rl import RLWandbResultsStore, RLResultsStore
from plotting.plot_specs.rl import RLPlotDetails
from plotting.plotters.rl import RLPlotter

fig, axes = plt.subplots(2, 2, figsize=(5, 5), gridspec_kw={'wspace': 0.03, 'hspace': 0.03})

ax_task_visualisation_1 = axes[0, 0]
ax_task_visualisation_2 = axes[0, 1]
ax_task_visualisation_3 = axes[1, 0]
ax_task_visualisation_4 = axes[1, 1]

wandb_results = RLWandbResultsStore()
results = RLResultsStore()
plot_details = RLPlotDetails()
plotter = RLPlotter(wandb_results, results, plot_details)

model_type = 'burstccn_fa'
plotter.plot_Q_value_visualisation(ax_task_visualisation_1, model_type, state_index=1)
plotter.plot_Q_value_visualisation(ax_task_visualisation_2, model_type, state_index=20)
plotter.plot_Q_value_visualisation(ax_task_visualisation_3, model_type, state_index=30)
plotter.plot_Q_value_visualisation(ax_task_visualisation_4, model_type, state_index=40)

# plotter.plot_Q_value_colourmap(ax_task_visualisation)
plotter.plot_Q_value_colourmap(axes)

# plt.show()
save_location = r"C:\Users\willg\PycharmProjects\burstccn\plotting\figures\pdf_resources\RL\frozen_lake_Q_value_grid.pdf"
plt.savefig(save_location, bbox_inches='tight')
plt.close()