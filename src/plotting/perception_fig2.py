import os
import json
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import ListedColormap, LinearSegmentedColormap


root = Path(__file__)
for i in range(3):
	root = root.parent

image_dir = root / r"images/in-situ_train"
if not os.path.exists(str(image_dir)):
	os.makedirs(str(image_dir))


def load_results():
	data_path = root / r"experiment/perception_data/in-situ_train.json"
	with open(data_path, "r") as data_f:
		data_dict = json.load(data_f)

	print(data_dict.keys())
	params_init = data_dict["params_init"]
	params_final = data_dict["params_final"]
	acc_list = data_dict["acc"]
	loss_list = data_dict["loss"]
	return params_init, params_final, acc_list, loss_list


def plot_acc():
	image_path = image_dir / r"acc.svg"
	_, _, acc_list, _ = load_results()
	acc_array = np.array(acc_list[:-1]) * 100
	fig, ax = plt.subplots(figsize=(12, 6))
	ax.plot(acc_array, marker="o")
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')

	x_ticks = np.arange(0, acc_array.shape[0] + 1, 5)
	y_ticks = np.arange(65, 101, 5)
	ax.set_xticks(x_ticks)
	ax.set_yticks(y_ticks)
	ax.set_ylim((63, 102))

	xminorLocator = MultipleLocator(1)
	yminorLocator = MultipleLocator(1)
	ax.xaxis.set_minor_locator(xminorLocator)
	ax.yaxis.set_minor_locator(yminorLocator)
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')

	plt.xlabel("Batch")
	plt.ylabel("Recognition accuracy (%)")
	plt.savefig(image_path)


def plot_loss():
	image_path = image_dir / r"loss.svg"
	_, _, _, loss_list = load_results()
	loss_array = np.array(loss_list[:-1])
	fig, ax = plt.subplots(figsize=(12, 6))
	ax.plot(loss_array, marker="o")

	print(loss_array)

	x_ticks = np.arange(0, loss_array.shape[0] + 1, 5)
	y_ticks = np.arange(0.7, 0.86, 0.05)

	ax.set_xticks(x_ticks)
	ax.set_yticks(y_ticks)
	xminorLocator = MultipleLocator(1)
	yminorLocator = MultipleLocator(0.01)
	ax.xaxis.set_minor_locator(xminorLocator)
	ax.yaxis.set_minor_locator(yminorLocator)
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')

	ax.set_ylim((0.695, 0.855))

	plt.xlabel("Batch")
	plt.ylabel("Loss (a.u.)")
	plt.savefig(image_path)


def show_params(params_list, save_path: str):
	w_1, b_1, w_2, b_2 = params_list[0], params_list[1], params_list[2], params_list[3]

	params_1 = np.concatenate([np.array(w_1), np.array(b_1)], axis=0)
	params_2 = np.concatenate([np.array(w_2), np.array(b_2)], axis=0)
	print(params_1.shape)
	print(params_2.shape)

	clist = [
		(0, np.array([19, 164, 192, 255])/255),
		(0.5, np.array([255, 255, 255, 255]) / 255),
		(1, np.array([234, 96, 142, 255]) / 255),
	]
	newcmp = LinearSegmentedColormap.from_list('slight_pair', clist)

	figs, axes = plt.subplots(2, 1, figsize=(12, 6))
	img = axes[0].imshow(params_1, cmap=newcmp, vmin=-255, vmax=255)
	axes[1].imshow(params_2, cmap=newcmp, vmin=-255, vmax=255)

	cb_ax = figs.add_axes([0.92, 0.11, 0.025, 0.77])
	cb_ticks = np.arange(-250, 255, 50)
	cb = figs.colorbar(img, cax=cb_ax)
	cb.set_ticks(cb_ticks, labels=['{:.0f}'.format(i) for i in cb_ticks])
	cb.ax.tick_params(direction='in', pad=3)
	plt.savefig(save_path, dpi=300)


def plot_params():
	init_param_path = str(image_dir / r"init_param.svg")
	final_param_path = str(image_dir / r"final_param.svg")
	params_init, params_final, acc_list, loss_list = load_results()
	show_params(params_list=params_init, save_path=init_param_path)
	show_params(params_list=params_final, save_path=final_param_path)


plot_acc()
plot_loss()
# plot_params()
