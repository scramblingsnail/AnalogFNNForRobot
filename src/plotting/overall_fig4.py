import json
import os
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator


CLASS_NUM = 6

root = Path(__file__)
for i in range(3):
	root = root.parent

image_dir = root / r"images/overall_performance"
if not os.path.exists(str(image_dir)):
	os.makedirs(str(image_dir))


def confusing_matrix(recognition_path: str, valid_record_path: str, image_path: str, color: str = "blue"):
	with open(recognition_path, "r") as perception_f:
		perception_data = json.load(perception_f)

	with open(valid_record_path, "r") as valid_f:
		valid_data = json.load(valid_f)

	valid_indices = []
	for key in valid_data.keys():
		index = int(key.split()[-1])
		valid_indices.append(index)
	print(valid_indices)

	# row: label
	# col: predicted label
	confuse_matrix = np.zeros((CLASS_NUM, CLASS_NUM))

	fig, ax = plt.subplots(figsize=(6, 6))

	for key in perception_data.keys():
		all_index = int(key.split()[-1])
		if all_index not in valid_indices:
			continue
		data_dict = perception_data[key]
		labels = data_dict["labels"]
		results = data_dict["results"]
		for idx, explore_labels in enumerate(labels):
			explore_results = results[idx]
			for j in range(len(explore_results)):
				label = explore_labels[j]
				predict = explore_results[j]
				confuse_matrix[label][predict] += 1

	correct_num = np.sum(np.diag(confuse_matrix))
	sum_num = np.sum(confuse_matrix)
	acc = correct_num / sum_num
	print("correct num: ", correct_num, "sum_num: ", sum_num, "acc: ", acc)

	matrix_sum = np.sum(confuse_matrix, axis=1, keepdims=True)
	print(matrix_sum)
	confuse_matrix = confuse_matrix / matrix_sum

	if color == "blue":
		c_array = np.array([19, 164, 192, 255]) / 255
	else:
		c_array = np.array([234, 96, 142, 255]) / 255

	clist = [
		# (0, np.array([19, 164, 192, 255])/255),
		(0, np.array([255, 255, 255, 255]) / 255),
		(1, c_array),
	]
	newcmp = LinearSegmentedColormap.from_list('slight_pair', clist)

	ax.imshow(confuse_matrix, cmap=newcmp)
	for row in range(confuse_matrix.shape[0]):
		for col in range(confuse_matrix.shape[1]):
			rate = confuse_matrix[row][col]
			ax.text(
				col, row, "{:.1f}%".format(rate * 100), va="center", ha="center", color="black",
				fontdict={"size": 13, "family": "Arial"}, rotation=0,
			)
	ax.set_xticks(list(range(6)), labels=["None", "Left", "Up", "Right", "Down", "Cross"])
	ax.set_yticks(list(range(6)), labels=["None", "Left", "Up", "Right", "Down", "Cross"])
	ax.tick_params(axis="x", which='major', length=2, width=1.0, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=2, width=1.0, colors='black', direction='in')
	ax.set_ylabel("True label")
	ax.set_xlabel("Predicted label")
	# plt.show()
	plt.savefig(image_path)
	return acc


def plot_sim_in_noisy_confusing_matrix(prefix: str = None):
	if prefix is None:
		valid_record_path = root / r"experiment/trajectory/sim_in_noisy_valid_trajectories.json"
		recognition_path = root / r"experiment/trajectory/sim_in_noisy_recognition.json"
		image_path = image_dir / r"confusing_matrix_sim_in_noisy.svg"
	else:
		valid_record_path = root / fr"experiment/trajectory/{prefix}_sim_in_noisy_valid_trajectories.json"
		recognition_path = root / fr"experiment/trajectory/{prefix}_sim_in_noisy_recognition.json"
		image_path = image_dir / fr"{prefix}_confusing_matrix_sim_in_noisy.svg"

	acc = confusing_matrix(
		recognition_path=str(recognition_path),
		valid_record_path=str(valid_record_path),
		image_path=str(image_path),
		color="red",
	)
	return acc


def plot_noisy_in_noisy_confusing_matrix(prefix: str = None):
	if prefix is None:
		valid_record_path = root / r"experiment/trajectory/noisy_in_noisy_valid_trajectories.json"
		recognition_path = root / r"experiment/trajectory/noisy_in_noisy_recognition.json"
		image_path = image_dir / r"confusing_matrix_noisy_in_noisy.svg"
	else:
		valid_record_path = root / fr"experiment/trajectory/{prefix}_noisy_in_noisy_valid_trajectories.json"
		recognition_path = root / fr"experiment/trajectory/{prefix}_noisy_in_noisy_recognition.json"
		image_path = image_dir / fr"{prefix}_confusing_matrix_noisy_in_noisy.svg"

	acc = confusing_matrix(
		recognition_path=str(recognition_path),
		valid_record_path=str(valid_record_path),
		image_path=str(image_path),
		color="blue",
	)
	return acc


def plot_acc_comparison(sim_acc: float, noisy_acc: float, prefix: str = None):
	if prefix is None:
		image_path = image_dir / r"acc_comparison.svg"
	else:
		image_path = image_dir / fr"{prefix}_acc_comparison.svg"

	sim_acc *= 100
	noisy_acc *= 100
	fig, ax = plt.subplots(figsize=(6, 6))
	x_ticks = [0, 1]
	x_tick_labels = ['Before in-situ adaptation', 'After in-situ adaptation']
	y_ticks = np.arange(20, 105, 10)
	yminorLocator = MultipleLocator(2)
	ax.yaxis.set_minor_locator(yminorLocator)
	ax.bar(0, sim_acc, facecolor='#1f77b4', width=0.5, edgecolor='#1f77b4')
	ax.bar(1, noisy_acc, facecolor='#d62728', width=0.5, edgecolor='#d62728')
	ax.set_xticks(x_ticks, labels=x_tick_labels)
	ax.set_yticks(y_ticks, labels=y_ticks)
	ax.set_ylim(25, 105)
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.set_ylabel('Recognition accuracy (%)')
	plt.savefig(image_path, format='svg')
	# plt.show()

def collect_reward(valid_record_path: str):
	danger_reward = (-48, -40, -60)

	follow_dir_reward = (10, -40)
	reverse_dir_reward = (-10, -60)

	with open(valid_record_path, "r") as valid_record_f:
		valid_record = json.load(valid_record_f)

	r_with_danger_list = []
	r_without_danger_list = []
	r_stop_list = []

	for episode_name in valid_record.keys():
		episode = valid_record[episode_name]
		reward_list = episode["rewards"]

		r_with_danger, r_without_danger, r_stop = 0, 0, 0

		stop = False
		for reward in reward_list:

			copy_r = reward
			if reward in follow_dir_reward:
				copy_r += 0
			elif reward in reverse_dir_reward:
				copy_r -= 0

			r_with_danger += copy_r
			r_without_danger += copy_r
			if int(reward) in danger_reward:
				r_without_danger += 50
				stop = True
			if not stop:
				r_stop += copy_r

		r_with_danger_list.append(r_with_danger)
		r_without_danger_list.append(r_without_danger)
		r_stop_list.append(r_stop)

	avg_r_with_danger = np.mean(r_with_danger_list)
	avg_r_without_danger = np.mean(r_without_danger_list)
	avg_r_stop = np.mean(r_stop_list)
	print(f"avg_r_with_danger: {avg_r_with_danger}; avg_r_without_danger: {avg_r_without_danger}; avg_r_stop: {avg_r_stop}")

	return r_with_danger_list, r_without_danger_list, r_stop_list


def plot_rewards_comparison(prefix: str = None):
	if prefix is None:
		image_path = image_dir / r"reward_comparison.svg"
		sim_valid_record_path = root / r"experiment/trajectory/sim_in_noisy_valid_trajectories.json"
		noisy_valid_record_path = root / r"experiment/trajectory/noisy_in_noisy_valid_trajectories.json"
	else:
		image_path = image_dir / fr"{prefix}_reward_comparison.svg"
		sim_valid_record_path = root / fr"experiment/trajectory/{prefix}_sim_in_noisy_valid_trajectories.json"
		noisy_valid_record_path = root / fr"experiment/trajectory/{prefix}_noisy_in_noisy_valid_trajectories.json"

	danger_sim_r, sim_r_list, _ = collect_reward(valid_record_path=sim_valid_record_path)
	danger_noisy_r, noisy_r_list, _ = collect_reward(valid_record_path=noisy_valid_record_path)

	avg_danger_sim_r = np.mean(danger_sim_r)
	avg_sim_r = np.mean(sim_r_list)
	avg_noisy_r = np.mean(noisy_r_list)
	print(avg_danger_sim_r)
	print(avg_sim_r, avg_noisy_r)

	fig, ax = plt.subplots(figsize=(6, 6))
	x_ticks = [0, 1]
	x_tick_labels = ['Before in-situ adaptation', 'After in-situ adaptation']
	y_ticks = np.arange(20, 105, 10)
	yminorLocator = MultipleLocator(2)
	ax.yaxis.set_minor_locator(yminorLocator)
	ax.bar(0, avg_sim_r, facecolor='#1f77b4', width=0.5, edgecolor='#1f77b4')
	ax.bar(0, avg_danger_sim_r, facecolor='#d62728', width=0.5, edgecolor='#d62728')
	ax.bar(1, avg_noisy_r, facecolor='#d62728', width=0.5, edgecolor='#d62728')
	ax.set_xticks(x_ticks, labels=x_tick_labels)
	ax.set_yticks(y_ticks, labels=y_ticks)
	ax.set_ylim(25, 105)
	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.set_ylabel('Episode reward')
	plt.savefig(image_path, format='svg')
	# plt.show()


def plot_memory_state(trial_idx: int = 35, prefix: str = None):
	if prefix is None:
		noisy_record_path = root / r"experiment/trajectory/noisy_in_noisy_all_trajectories.json"
		noisy_recognize_path = root / r"experiment/trajectory/noisy_in_noisy_recognition.json"
		image_path = root / r"images/overall_performance/memory_states_example.svg"
	else:
		noisy_record_path = root / fr"experiment/trajectory/{prefix}_noisy_in_noisy_all_trajectories.json"
		noisy_recognize_path = root / fr"experiment/trajectory/{prefix}_noisy_in_noisy_recognition.json"
		image_path = root / fr"images/overall_performance/{prefix}_memory_states_example.svg"

	with open(noisy_recognize_path, "r") as perception_f:
		perception_data = json.load(perception_f)

	with open(noisy_record_path, "r") as record_f:
		record_data = json.load(record_f)

	trial_key = f"trial {trial_idx}"
	record_dict = record_data[trial_key]
	recognize_labels = perception_data[trial_key]["labels"]

	observations = record_dict["observation"]
	danger_idx = -1
	for idx, each_list in enumerate(recognize_labels):
		if len(each_list) == 1:
			danger_idx = idx
			break

	if danger_idx > 0:
		memory_states = observations[:danger_idx] + [observations[danger_idx], ] + observations[danger_idx:]
	else:
		memory_states = observations

	memory_states = np.array(memory_states)
	memory_states = np.swapaxes(memory_states, 0, 1)
	memory_states = memory_states[-1::-1, :]

	epsilon = 1e-3

	clist = [
		(0, np.array([255, 255, 254, 255])/255),
		(1/8 - epsilon, np.array([255, 247, 236, 255])/255),
		(2/8 - epsilon, np.array([254, 238, 215, 255]) / 255),
		(3/8 - epsilon, np.array([253, 229, 193, 255]) / 255),
		(4/8 - epsilon, np.array([252, 219, 171, 255]) / 255),
		(5/8 - epsilon, np.array([251, 210, 149, 255]) / 255),
		(6/8 - epsilon, np.array([250, 200, 127, 255]) / 255),
		(7/8 - epsilon, np.array([249, 191, 104, 255]) / 255),
		(8/8, np.array([248, 181, 81, 255]) / 255),
	]
	newcmp = LinearSegmentedColormap.from_list('slight_pair', clist)
	print(memory_states)

	X, Y = np.meshgrid(np.arange(memory_states.shape[1]), np.arange(memory_states.shape[0]))
	plt.pcolormesh(X, Y, memory_states, cmap=newcmp, vmin=0, vmax=1)
	plt.gca().set_aspect("equal")

	# plt.imshow(memory_states, aspect="equal")
	plt.xticks(np.arange(0, memory_states.shape[1], 1))
	plt.yticks(np.arange(0, memory_states.shape[0], 1))
	plt.xticks(np.arange(0, memory_states.shape[1], 1) + 0.5, minor=True)
	plt.yticks(np.arange(0, memory_states.shape[0], 1) + 0.5, minor=True)

	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="x", which='minor', length=0, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='minor', length=0, width=0.5, colors='black', direction='in')

	plt.grid(which="minor", color="w", linestyle='-', linewidth=0.5)
	plt.savefig(image_path)

	print(memory_states.shape)


if __name__ == "__main__":
	acc_sim = plot_sim_in_noisy_confusing_matrix(prefix="expr1")
	acc_noisy = plot_noisy_in_noisy_confusing_matrix(prefix="expr1")
	print(acc_sim, acc_noisy)
	# plot_acc_comparison(sim_acc=acc_sim, noisy_acc=acc_noisy, prefix="expr1")
	# plot_rewards_comparison(prefix="expr1")
	# plot_memory_state(prefix="expr1")

