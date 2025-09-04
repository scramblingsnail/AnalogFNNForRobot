import json
import os
import numpy as np

from abc import abstractmethod
from pathlib import Path

import torch

from src.cfgs.game_settings import MapItem
from src.grid_game.settings import INPUT_SCALE


class PlanningBase(object):
	r""" Note: Planning module 会保存 感知到的 Observation, rewards, 执行的动作等信息。"""
	def __init__(self, experiment_flag: str):
		self.trajectory_buffer = dict()
		self.valid_trajectory_buffer = dict()
		self.trajectory_index = 0
		self.valid_index = 0
		self.observations = []
		self.rewards = []
		self.actions = []
		self.hardware_out_correct = True
		self.map = None
		self._experiment_flag = experiment_flag

		root = Path(__file__)
		for i in range(3):
			root = root.parent
		self.root = root

	def reset(self, experiment_flag: str):
		r""" For a new data collecting. """
		self.trajectory_buffer = dict()
		self.valid_trajectory_buffer = dict()
		self.trajectory_index = 0
		self.valid_index = 0
		self.observations = []
		self.rewards = []
		self.actions = []
		self.hardware_out_correct = True
		self.map = None
		self._experiment_flag = experiment_flag

	def _reset_data_recorder(self):
		r"""
		设轨迹长度为 n: observations 数量为 n; actions 数量为 n; rewards 数量为 n + 1.
		"""
		self.observations = []
		self.rewards = []
		self.actions = []
		self.hardware_out_correct = True

	def change_experiment_flag(self, flag: str):
		self._experiment_flag = flag

	@property
	def _data_key(self):
		return f"trial {self.trajectory_index}"

	@property
	def _valid_data_key(self):
		return f"valid {self.valid_index} trial {self.trajectory_index}"

	def set_map(self, map_array: np.ndarray):
		self.map = map_array

	def persist_data(self):
		data_dir = self.root / r"experiment/trajectory"

		if not os.path.exists(str(data_dir)):
			os.makedirs(str(data_dir))

		trajectories_path = data_dir / f"{self._experiment_flag}_all_trajectories.json"
		valid_path = data_dir / f"{self._experiment_flag}_valid_trajectories.json"

		with open(str(trajectories_path), "w", encoding="utf-8") as all_f:
			json.dump(self.trajectory_buffer, all_f, indent=4)

		with open(str(valid_path), "w", encoding="utf-8") as valid_f:
			json.dump(self.valid_trajectory_buffer, valid_f, indent=4)

	def step(
		self,
		norm_observation: np.ndarray,
		reward: float,
		terminal: bool,
		map_array: np.ndarray,
		correct_action: int,
	) -> int:
		r"""
		根据 Observation 决定移动方向，且记录 Observation 信息 与 reward 信息。

		Args:
			norm_observation (np.ndarray): 归一化后的 Observation.
			reward (float): 当前步获得的奖励值.
			terminal (bool): 本次 Game 是否结束.
			map_array (np.ndarray): 当前轨迹的地图
			correct_action (int): 模拟中网络应该输出的正确动作

		Returns:
			Action: 根据 Observation 决定的 动作。
		"""
		self.rewards.append(reward)

		if terminal:
			if self.map is None:
				raise ValueError("Make sure you have used the method `set_map`.")

			print(self.map)
			trajectory_info = {
				"observation": self.observations,
				"rewards": self.rewards,
				"actions": self.actions,
				"map": [int(item) for item in np.reshape(self.map, (-1, ))],
			}

			if self.hardware_out_correct:
				self.valid_trajectory_buffer[self._valid_data_key] = trajectory_info
				self.valid_index += 1

			self.trajectory_buffer[self._data_key] = trajectory_info
			self.trajectory_index += 1
			self.persist_data()

			self._reset_data_recorder()
			self.set_map(map_array)

		self.observations.append(list(norm_observation))
		input_v = norm_observation * INPUT_SCALE
		action = self.decide_moving(input_voltages=input_v)
		if action != correct_action:
			# 如果硬件输出与模拟输出不一致，该轨迹标记为无效
			self.hardware_out_correct = False

		self.actions.append(action)
		return action

	@abstractmethod
	def decide_moving(self, input_voltages: np.ndarray) -> int:
		r"""
		根据感知模块收集到的环境信息，位置信息来决定移动方向。

		Args:
			input_voltages (np.ndarray): Planning network 的输入电压, 由 DAC 给, 包括 4*4 的环境信息，与2*2的位置信息。

		Returns:
			moving_direction (int): 决策的移动方向, 也就是 Planning network 输出的最大值的索引 (0 ~ 3)。
		"""
# from src.grid_game.dqn import DuelQNet


class PlanningSimulation(PlanningBase):
	def __init__(self, planning_net, experiment_flag: str):
		self.planning_net = planning_net
		super().__init__(experiment_flag=experiment_flag)

	def decide_moving(self, input_voltages: np.ndarray) -> int:
		assert len(input_voltages.shape) == 1
		observation = torch.from_numpy(input_voltages[np.newaxis, :]).float() / INPUT_SCALE
		action = self.planning_net.get_action(state=observation, enable_random=False)
		action = action.detach().cpu().squeeze(0).item()
		return action


class PlanningHardware(PlanningBase):
	def __init__(self, experiment_flag: str):
		super().__init__(experiment_flag=experiment_flag)

	def decide_moving(self, norm_observation: np.ndarray) -> int:
		r"""
		TODO: @zhaohang 这个方法需要实现。

		Args:
			norm_observation:

		Returns:

		"""

