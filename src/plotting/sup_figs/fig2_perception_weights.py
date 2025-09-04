import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Colormap

root = Path(__file__)
for idx in range(4):
	root = root.parent


blue_c_array = np.array([19, 164, 192, 255]) / 255
red_c_array = np.array([234, 96, 142, 255]) / 255

blue_clist = [
	(0, np.array([255, 255, 255, 255]) / 255),
	(1, blue_c_array),
]
red2blue_clist = [
	(0, red_c_array),
	(0.5, np.array([245, 245, 245, 255]) / 255),
	(1, blue_c_array),
]
blue_cmp = LinearSegmentedColormap.from_list('blue', blue_clist)
red2blue_cmp = LinearSegmentedColormap.from_list('red2blue', red2blue_clist)


def load_weights():
	raw_perception_weight_path = str(root / r"experiment/perception_data/in-situ_train.json")
	planning_w1_path = str(root / r"experiment/params/plan_w_1.txt")
	planning_b1_path = str(root / r"experiment/params/plan_b_1.txt")
	planning_w2_path = str(root / r"experiment/params/plan_w_2.txt")
	planning_b2_path = str(root / r"experiment/params/plan_b_2.txt")

	with open(raw_perception_weight_path, "r") as raw_w_f:
		raw_w_dict = json.load(raw_w_f)

	init_perception_raw_w = raw_w_dict["params_init"]
	final_perception_raw_w = raw_w_dict["params_final"]

	planning_w1 = np.loadtxt(planning_w1_path)
	planning_b1 = np.loadtxt(planning_b1_path)
	planning_w2 = np.loadtxt(planning_w2_path)
	planning_b2 = np.loadtxt(planning_b2_path)
	planning_w1 = np.swapaxes(planning_w1, 0, 1)
	planning_w2 = np.swapaxes(planning_w2, 0, 1)
	planning_raw_w = [planning_w1, planning_b1[np.newaxis, :], planning_w2, planning_b2[np.newaxis, :]]
	return init_perception_raw_w, final_perception_raw_w, planning_raw_w


def load_params():
	params_path = str(root / r"experiment/params/plot-params-unsigned.json")
	with open(params_path, "r") as params_f:
		params_dict = json.load(params_f)

	init_perception_params = params_dict["params_init"]
	final_perception_params = params_dict["params_final"]
	planning_params = params_dict["params_planning"]
	return init_perception_params, final_perception_params, planning_params


def plot_perception_weights():
	init_perception_raw_w, final_perception_raw_w, planning_raw_w = load_weights()
	init_perception_params, final_perception_params, planning_params = load_params()

	blue_color_ticks = np.arange(0, 255, 50)
	red2blue_color_ticks = np.arange(-250, 255, 50)
	change_color_ticks = np.arange(-20, 21, 5)

	init_perception_raw_w_image_paths = [
		str(root / r"images/supplementary/init_perception_w1.svg"),
		str(root / r"images/supplementary/init_perception_b1.svg"),
		str(root / r"images/supplementary/init_perception_w2.svg"),
		str(root / r"images/supplementary/init_perception_b2.svg"),
	]

	after_perception_raw_w_image_paths = [
		str(root / r"images/supplementary/after_perception_w1.svg"),
		str(root / r"images/supplementary/after_perception_b1.svg"),
		str(root / r"images/supplementary/after_perception_w2.svg"),
		str(root / r"images/supplementary/after_perception_b2.svg"),
	]

	change_perception_w_image_paths = [
		str(root / r"images/supplementary/change_perception_w1.svg"),
		str(root / r"images/supplementary/change_perception_b1.svg"),
		str(root / r"images/supplementary/change_perception_w2.svg"),
		str(root / r"images/supplementary/change_perception_b2.svg"),
	]

	planning_w_image_paths = [
		str(root / r"images/supplementary/planning_w1.svg"),
		str(root / r"images/supplementary/planning_b1.svg"),
		str(root / r"images/supplementary/planning_w2.svg"),
		str(root / r"images/supplementary/planning_b2.svg"),
	]

	init_perception_param_image_paths = [
		str(root / r"images/supplementary/init_perception_program_w1.svg"),
		str(root / r"images/supplementary/init_perception_program_b1.svg"),
		str(root / r"images/supplementary/init_perception_program_w2.svg"),
		str(root / r"images/supplementary/init_perception_program_b2.svg"),
	]

	after_perception_param_image_paths = [
		str(root / r"images/supplementary/after_perception_program_w1.svg"),
		str(root / r"images/supplementary/after_perception_program_b1.svg"),
		str(root / r"images/supplementary/after_perception_program_w2.svg"),
		str(root / r"images/supplementary/after_perception_program_b2.svg"),
	]

	planning_param_image_paths = [
		str(root / r"images/supplementary/planning_program_w1.svg"),
		str(root / r"images/supplementary/planning_program_b1.svg"),
		str(root / r"images/supplementary/planning_program_w2.svg"),
		str(root / r"images/supplementary/planning_program_b2.svg"),
	]

	for w_idx, w in enumerate(init_perception_raw_w):
		imshow(
			array=w, color_map=red2blue_cmp, vmax=255, vmin=-255, color_ticks=red2blue_color_ticks,
			image_path=init_perception_raw_w_image_paths[w_idx],
		)

	for w_idx, w in enumerate(final_perception_raw_w):
		imshow(
			array=w, color_map=red2blue_cmp, vmax=255, vmin=-255, color_ticks=red2blue_color_ticks,
			image_path=after_perception_raw_w_image_paths[w_idx],
		)

	for w_idx in range(len(init_perception_raw_w)):
		init_w = init_perception_raw_w[w_idx]
		final_w = final_perception_raw_w[w_idx]
		w_change = np.array(final_w) - np.array(init_w)

		print(np.max(w_change), np.min(w_change))

		imshow(
			array=w_change, color_map=red2blue_cmp, vmax=20, vmin=-20, color_ticks=change_color_ticks,
			image_path=change_perception_w_image_paths[w_idx],
		)

	for w_idx, w in enumerate(planning_raw_w):
		imshow(
			array=w, color_map=red2blue_cmp, vmax=255, vmin=-255, color_ticks=red2blue_color_ticks,
			image_path=planning_w_image_paths[w_idx],
		)

	for p_idx, p in enumerate(init_perception_params):
		imshow(
			array=p, color_map=blue_cmp, vmax=255, vmin=0, color_ticks=blue_color_ticks,
			image_path=init_perception_param_image_paths[p_idx],
		)

	for p_idx, p in enumerate(final_perception_params):
		imshow(
			array=p, color_map=blue_cmp, vmax=255, vmin=0, color_ticks=blue_color_ticks,
			image_path=after_perception_param_image_paths[p_idx],
		)

	for p_idx, p in enumerate(planning_params):
		imshow(
			array=p, color_map=blue_cmp, vmax=255, vmin=0, color_ticks=blue_color_ticks,
			image_path=planning_param_image_paths[p_idx],
		)


def imshow(array: np.ndarray, color_map: Colormap, vmax: float, vmin: float, color_ticks: np.ndarray, image_path: str):
	print(image_path)
	fig, ax = plt.subplots()

	array = np.array(array)
	array = array[::-1, :]

	# deal with pcolor bug
	array = np.concatenate([array, np.zeros((1, array.shape[1]))], axis=0)
	X, Y = np.meshgrid(np.arange(array.shape[1]), np.arange(array.shape[0]))
	img = ax.pcolor(X, Y, array, cmap=color_map, vmin=vmin, vmax=vmax)
	plt.gca().set_aspect("equal")

	ax.set_xticks([])
	ax.set_yticks([])
	cb_ax = fig.add_axes([0.92, 0.11, 0.025, 0.77])
	cb_ticks = color_ticks
	cb = fig.colorbar(img, cax=cb_ax)
	cb.set_ticks(cb_ticks, labels=["{:.0f}".format(value) for value in cb_ticks])
	cb.ax.tick_params(direction='in', pad=3)
	# deal with pcolor bug
	ax.set_ylim(-0.5, array.shape[0] - 1.5)

	plt.savefig(image_path)


plot_perception_weights()
