import torch
import json
import random
import os
import numpy as np
from pathlib import Path

from abc import abstractmethod
from typing import List, Dict


def prepare_categorized_symbols(noisy_data: bool) -> Dict[int, list]:
	root = Path(__file__)

	for idx in range(3):
		root = root.parent

	if noisy_data:
		print("here: noisy")
		# inputs_path = root / r"experiment/inputs_outputs/noisy/noisy_perception_test_inputs.csv"
		# labels_path = root / r"experiment/inputs_outputs/noisy/noisy_perception_test_labels.csv"

		inputs_path = root / r"experiment/inputs_outputs/noisy/threshold_perception_test_inputs.csv"
		labels_path = root / r"experiment/inputs_outputs/noisy/threshold_perception_test_labels.csv"
	else:
		print("here: ideal")
		inputs_path = root / r"experiment/inputs_outputs/ideal/ideal_perception_test_inputs.csv"
		labels_path = root / r"experiment/inputs_outputs/ideal/ideal_perception_test_labels.csv"

		# inputs_path = root / r"experiment/inputs_outputs/ideal/ideal_perception_train_inputs.csv"
		# labels_path = root / r"experiment/inputs_outputs/ideal/ideal_perception_train_labels.csv"

	inputs = np.loadtxt(str(inputs_path))
	print(inputs[0])
	labels = np.loadtxt(str(labels_path)).astype(int)

	symbols_dict = {key: list() for key in range(6)}

	for idx in range(inputs.shape[0]):
		label = int(labels[idx])
		symbols_dict[label].append(inputs[idx])

	return symbols_dict


class PerceptionBase(object):
	r""" Note: Perception module 保存每条轨迹中的真实label和识别出的结果. """
	def __init__(self, experiment_flag: str, noisy_symbols: bool):
		# TODO: 区分 noisy 和 ideal.
		self._experiment_flag = experiment_flag
		self.symbols_dict = prepare_categorized_symbols(noisy_data=noisy_symbols)
		self.recognition_buffer = dict()
		self.trajectory_index = 0
		self.labels = []
		self.results = []
		self.exploring_labels = []
		self.exploring_results = []

		root = Path(__file__)
		for i in range(3):
			root = root.parent
		self.root = root

	def _reset_mode(self, noisy_mode: bool, experiment_flag: str):
		self._experiment_flag = experiment_flag
		self.symbols_dict = prepare_categorized_symbols(noisy_data=noisy_mode)
		self.trajectory_index = 0
		self._reset_data_recorder()

	def noisy_env_mode(self, experiment_flag: str):
		r""" 将数据源切换至 Noisy, 且重新计数 """
		self._reset_mode(noisy_mode=True, experiment_flag=experiment_flag)

	def random_symbol_data(self, label: int) -> np.ndarray:
		r"""
		这个方法用于给出对应于所给 label 图案 的随机电压数据 (由采集的光电流放大所得，由DAC负责输出)

		Args:
			label (int): 所需要的图案数据的标签，范围： 0 ~ 5.

		Returns:
			symbol_data: 从采集的图案电压输入数据中随机选择的 一项数据。
		"""
		assert 0 <= label <= 5
		symbol_data = random.choice(self.symbols_dict[label])
		return symbol_data

	@property
	def _data_key(self):
		return f"trial {self.trajectory_index}"

	def _reset_data_recorder(self):
		self.labels = []
		self.results = []

	def _reset_data_buffer(self):
		self.exploring_labels = []
		self.exploring_results = []

	def persist_data(self):
		data_dir = self.root / r"experiment/trajectory"

		if not os.path.exists(str(data_dir)):
			os.makedirs(str(data_dir))

		perception_path = data_dir / f"{self._experiment_flag}_recognition.json"
		with open(str(perception_path), "w", encoding="utf-8") as data_f:
			json.dump(self.recognition_buffer, data_f, indent=4)

	def finish_exploration(self):
		self.labels.append(self.exploring_labels)
		self.results.append(self.exploring_results)
		self._reset_data_buffer()

	def finish_trajectory(self):
		if len(self.labels) > 0:
			recognition_info = {"labels": self.labels, "results": self.results, }
			self.recognition_buffer[self._data_key] = recognition_info
			self.trajectory_index += 1
			self.persist_data()
		self._reset_data_recorder()
		self._reset_data_buffer()

	def conduct_perception(self, label: int, new_trajectory: bool) -> int:
		r"""
		这个方法的使用场景：
			智能体需要感知探索周边的环境，假设目前需要识别的是一张 该label 图案：
			1. 从已采集的数据中随机获得该图案对应的输入电压数据
			2. 执行 recognize 方法 获取硬件识别结果。

		Args:
			label (int): 需要识别的图案的标签
			new_trajectory (bool): 是否是一个新轨迹，如果是，在记录时新开一条轨迹。

		Returns:
			result (int): 识别结果
		"""
		symbol_voltages = self.random_symbol_data(label=label)
		result = self.recognize(input_voltages=symbol_voltages)
		# # record:
		# if new_trajectory:
		# 	recognition_info = {
		# 		"labels": self.labels,
		# 		"results": self.results,
		# 	}
		# 	self.recognition_buffer[self._data_key] = recognition_info
		# 	self.trajectory_index += 1
		# 	self.persist_data()
		#
		# 	self._reset_data_recorder()

		self.exploring_results.append(int(result))
		self.exploring_labels.append(int(label))
		return result

	@abstractmethod
	def recognize(self, input_voltages: np.ndarray) -> int:
		r"""
		这个方法是用于实现 给 Perception 网络以输入，并读取识别结果。
		继承本类的类需要实现此方法。

		Args:
			input_voltages (np.ndarray): Perception 网络的输入电压，单位 (V); 长度为 25 的数组

		Returns:
			result (int): 识别结果，也就是 6 个输出中的最大值的索引 (从0开始， 0 ~ 5)
		"""


class PerceptionSimulation(PerceptionBase):
	r"""
	这是在模拟中执行 Perception 网络的计算过程，也是实现 PerceptionBase 的子类的一个示例。

	"""
	def __init__(self, perception_net, experiment_flag: str, noisy_symbols: bool):
		super().__init__(experiment_flag=experiment_flag, noisy_symbols=noisy_symbols)
		self.perception_net = perception_net

	def recognize(self, input_voltages: np.ndarray) -> int:
		if len(input_voltages.shape) == 1:
			input_voltages = input_voltages[np.newaxis, :]

		inputs = torch.from_numpy(input_voltages).float() / self.perception_net.input_scale
		outputs = self.perception_net.forward(inputs).squeeze(0).detach()
		max_idx = torch.argmax(outputs, dim=0)
		return max_idx.item()


class PerceptionHardware(PerceptionBase):
	def __init__(self, experiment_flag: str, noisy_symbols: bool):
		super().__init__(experiment_flag=experiment_flag, noisy_symbols=noisy_symbols)

	def recognize(self, input_voltages: np.ndarray) -> int:
		r""" TODO: @zhaohang 需要实现这个方法 """


if __name__ == "__main__":
	# net = torch.load(r"D:\python_works\simple_game\checkpoint\perception_net.pkl")
	# perceptor = PerceptionSimulation(perception_net=net)
	#
	# result = perceptor.conduct_perception(label=5)
	# print(result)

	import matplotlib.pyplot as plt

	images_num = 36

	inputs_dict = prepare_categorized_symbols(noisy_data=False)
	for key in inputs_dict.keys():
		inputs = inputs_dict[key]
		print(key)

		fig, axes = plt.subplots(6, 6)
		start_idx = 0
		while start_idx < len(inputs):
			for row in range(6):
				for col in range(6):
					if start_idx + row * 6 + col < len(inputs):
						axes[row][col].imshow(inputs[start_idx + row * 6 + col].reshape((5, 5)), cmap="gray")
			start_idx += images_num
			plt.show()
		print(len(inputs))


