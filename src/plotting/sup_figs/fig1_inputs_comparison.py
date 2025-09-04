import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap


EMPTY_SYMBOL = np.zeros((5, 5))

LEFT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
		[1, 0, 1, 0, 1],
		[0, 1, 1, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

UP_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 0, 0, 0],
		[1, 1, 1, 1, 1],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

RIGHT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 1, 1, 0],
		[1, 0, 1, 0, 1],
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

DOWN_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 0, 1, 0],
		[1, 1, 1, 1, 1],
		[0, 0, 0, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

PERSON_SYMBOL = np.array(
	[
		[1, 0, 0, 0, 1],
		[0, 1, 0, 1, 0],
		[0, 0, 1, 0, 0],
		[0, 1, 0, 1, 0],
		[1, 0, 0, 0, 1],
	]
)


MAX_CURRENT = 2.5e-8
MIN_CURRENT = 5e-9


def plot_inputs_comparison():
	root = Path(__file__)
	for idx in range(4):
		root = root.parent

	image_path = str(root / r"images/supplementary/inputs_comparison.svg")
	actual_data_path = str(root / r"experiment/photo_current/noisy_1.txt")

	lns = Path(actual_data_path).read_text().splitlines()
	print(lns[0])

	label_list = ["left", "up", "right", "down", "person", "empty"]
	noisy_data_dict = {label: [] for label in label_list}
	choice_dict = {"left": 4, "up": 0, "right": 2, "down": 1, "person": 2, "empty": 3}

	real_label_to_sim_inputs = {
		"left": LEFT_ARROW, "up": UP_ARROW, "right": RIGHT_ARROW, "down": DOWN_ARROW, "person": PERSON_SYMBOL,
		"empty": EMPTY_SYMBOL,
	}

	for ln in lns:
		item = json.loads(ln)
		currents = np.reshape(item["currents"], (-1, ))
		label = item["sign_type"]
		noisy_data_dict[label].append(currents.reshape((5, 5)))

	c_array = np.array([19, 164, 192, 255]) / 255

	clist = [
		# (0, np.array([19, 164, 192, 255])/255),
		(0, np.array([255, 255, 255, 255]) / 255),
		(1, c_array),
	]
	newcmp = LinearSegmentedColormap.from_list('slight_pair', clist)

	col_num = len(label_list)
	fig, axes = plt.subplots(2, col_num, figsize=(12, 4))

	for col_idx, label in enumerate(label_list):
		label_inputs = noisy_data_dict[label]
		choice_idx = choice_dict[label]
		noisy_currents = label_inputs[choice_idx]
		sim_inputs = real_label_to_sim_inputs[label]
		sim_currents = sim_inputs * (MAX_CURRENT - MIN_CURRENT) + MIN_CURRENT

		print(label)
		print(sim_inputs)
		axes[0][col_idx].imshow(noisy_currents, cmap=newcmp, vmin=0, vmax=3e-8)
		img = axes[1][col_idx].imshow(sim_currents, cmap=newcmp, vmin=0, vmax=3e-8)
		axes[0][col_idx].axis("off")
		axes[1][col_idx].axis("off")

	cb_ax = fig.add_axes([0.92, 0.11, 0.025, 0.77])
	cb_ticks = np.arange(0, 3.1e-8, 5e-9)
	cb = fig.colorbar(img, cax=cb_ax)
	cb.set_ticks(cb_ticks, labels=["{:.0f}".format(current * 1e9) for current in cb_ticks])
	cb.ax.tick_params(direction='in', pad=3)
	plt.savefig(image_path)


plot_inputs_comparison()

