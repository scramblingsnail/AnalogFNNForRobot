import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, LinearSegmentedColormap

from typing import Union, List
from src.cfgs.game_settings import MapItem, MoveDir


symbol_dict = {
	1: "unknown",
	2: "none",
	3: "left",
	4: "up",
	5: "right",
	6: "down",
	7: "cross",
	8: "destination"
}

action_dict = {
	0: "left",
	1: "up",
	2: "right",
	3: "down",
}


CLASS_NUM = 6


def show_map(map_array, title: str = None, ax: Axes = None):
	for y in range(map_array.shape[0]):
		for x in range(map_array.shape[1]):
			if ax:
				ax.text(x, y, symbol_dict[map_array[y, x]], horizontalalignment="center")
			else:
				plt.text(x, y, symbol_dict[map_array[y, x]], horizontalalignment="center")

	if ax:
		ax.set_title(title)
		ax.imshow(map_array)
	else:
		plt.title(title)
		plt.imshow(map_array)
		plt.show()


def show_observation(ax: Axes, observation: np.ndarray, title: str = None):
	map_array = (observation[:16] * MapItem.COIN).astype(int)
	map_array = np.reshape(map_array, (4, 4))

	agent_position = (observation[16:18] * 4).astype(int)
	ax.text(agent_position[0] - 1, agent_position[1] - 1, "Agent", horizontalalignment="center", color="red", fontsize=15)

	show_map(map_array, title=title, ax=ax)


def show_collected_data(data_path: str):
	with open(data_path, "r") as data_f:
		data_dict = json.load(data_f)

	for data_name in data_dict.keys():
		each_data = data_dict[data_name]
		map_array = each_data["map"]

		map_array = np.array(map_array).reshape(4, 4)
		observations = each_data["observation"]
		show_map(map_array=map_array, title=f"Map of {data_name}")
		for idx, ob in enumerate(observations):
			show_observation(observation=np.array(ob), title=f"Step {idx} in {data_name}")


def _obs_to_map_item(ob: Union[float, List[float]]) -> Union[int, List[int]]:
	if isinstance(ob, list):
		return [int(item * MapItem.COIN) for item in ob]

	return int(ob * MapItem.COIN)


def show_trajectory(trajectory_dict: dict):
	obs = trajectory_dict["observation"]
	rewards = trajectory_dict["rewards"]
	actions = trajectory_dict["actions"]
	env_map = trajectory_dict["map"]

	sum_r = 0

	for idx, ob_list in enumerate(obs):
		fig, axes = plt.subplots(2, 1, figsize=(6, 12))
		ob_array = np.array(ob_list)
		show_observation(ax=axes[1], observation=ob_array)
		map_array = np.array(env_map).reshape((4, 4))
		show_map(map_array=map_array, ax=axes[0])

		current_reward = rewards[idx]
		current_action = actions[idx]
		sum_r += current_reward
		plt.title(f"Action: {action_dict[current_action]}; Reward of action: {current_reward}; Sum r: {sum_r}")
		plt.show()


def confusing_matrix(recognition_path: str, valid_record_path: str):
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

	matrix_sum = np.sum(confuse_matrix, axis=1, keepdims=True)
	print(matrix_sum)
	confuse_matrix = confuse_matrix / matrix_sum

	clist = [
		(0, np.array([19, 164, 192, 255])/255),
		(0.5, np.array([255, 255, 255, 255]) / 255),
		(1, np.array([234, 96, 142, 255]) / 255),
	]
	newcmp = LinearSegmentedColormap.from_list('slight_pair', clist)

	plt.imshow(confuse_matrix, cmap=newcmp)
	for row in range(confuse_matrix.shape[0]):
		for col in range(confuse_matrix.shape[1]):
			rate = confuse_matrix[row][col]
			plt.text(col, row, "{:.1f} %".format(rate * 100), va="center", ha="center")
	plt.xticks(list(range(6)), labels=["None", "Left", "Up", "Right", "Down", "Cross"])
	plt.yticks(list(range(6)), labels=["None", "Left", "Up", "Right", "Down", "Cross"])
	plt.ylabel("True label")
	plt.xlabel("Predicted label")
	plt.show()


def data_statistics(record_path: str, valid_record_path: str, recognition_path: str):
	with open(record_path, "r") as record_f:
		all_record = json.load(record_f)

	with open(valid_record_path, "r") as valid_record_f:
		valid_record = json.load(valid_record_f)

	all_r_list = []
	valid_r_list = []

	confusing_matrix(recognition_path=recognition_path, valid_record_path=valid_record_path)

	for key in all_record.keys():
		all_data_dict = all_record[key]
		reward = sum(all_data_dict["rewards"])
		all_r_list.append(reward)

	for key in valid_record.keys():
		valid_data_dict = valid_record[key]
		reward = sum(valid_data_dict["rewards"])
		valid_r_list.append(reward)

	print("Valid trajectory rate: ", len(valid_r_list) / len(all_r_list))
	for key in valid_record:
		trial = valid_record[key]
		show_trajectory(trajectory_dict=trial)


if __name__ == "__main__":
	from pathlib import Path

	root = Path(__file__)
	for i in range(3):
		root = root.parent

	record_path = root / r"experiment\trajectory\sim_in_noisy_all_trajectories.json"
	valid_record_path = root / r"experiment\trajectory\sim_in_noisy_valid_trajectories.json"
	recognition_path = root / r"experiment\trajectory\sim_in_noisy_recognition.json"

	data_statistics(
		record_path=record_path,
		valid_record_path=valid_record_path,
		recognition_path=recognition_path,
	)



# nabla_weights_fc1 = 0
# nabla_bias_fc1 = 0
# nabla_weights_fc2 = 0
# nabla_bias_fc2 = 0
# config = {}
#
# global fc1_weights, fc1_biases, fc2_weights, fc2_biases, his_nablas, momentum
#
# # 全精度矩阵
# global full_fc1_w, full_fc1_b, full_fc2_w, full_fc2_b
#
# nablas = [nabla_weights_fc1, nabla_bias_fc1, nabla_weights_fc2, nabla_bias_fc2]
# nablas_int = [None] * 4
#
# params = [fc1_weights, fc1_biases, fc2_weights, fc2_biases]
#
# full_params = [full_fc1_w, full_fc1_b, full_fc2_w, full_fc2_b]
#
# for i in range(len(nablas)):
# 	his_nabla = his_nablas[i]
# 	nabla = nablas[i]
# 	# 滑动平均
# 	real_nabla = his_nabla * momentum + (1 - momentum) * nabla
# 	# 更新历史梯度
# 	his_nablas[i] = real_nabla.copy()
#
# 	real_nabla *= -config["lr"]
# 	# 更新全精度权重
# 	full_params[i][:] = (full_params[i] + real_nabla).clip(-255, 255)
# 	# 量化写入权重
# 	params[i][:] = full_params[i].round().clip(-255, 255)


# show_collected_data(data_path=r"D:\python_works\simple_game\experiment\trajectory\test_all_trajectories.json")
