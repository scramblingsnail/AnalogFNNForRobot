import numpy as np

from abc import abstractmethod
from typing import Dict, Tuple, Union

from src.cfgs.game_settings import MapItem


class MemoryBase(object):
	def __init__(self, map_width: int, map_height: int):
		self.virtual_map = np.ones((map_height, map_width))
		self.reset_memory()
		self.agent_position = np.array([1, 1])
		self.target_position = np.array([map_width, map_height])

	def _normalize_observation(self, observation: np.ndarray):
		ob_low = np.zeros(self.virtual_map.shape[0] * self.virtual_map.shape[1] + 4)
		item_high = np.ones(self.virtual_map.shape[0] * self.virtual_map.shape[1]) * MapItem.COIN
		pos_high = np.array([self.virtual_map.shape[1], self.virtual_map.shape[0], self.virtual_map.shape[1], self.virtual_map.shape[0]])
		ob_high = np.concatenate([item_high, pos_high], axis=0)
		norm_ob = (observation - ob_low) / (ob_high - ob_low)
		return norm_ob

	@abstractmethod
	def write_memory(
		self,
		normalized_observation: np.ndarray,
	):
		r"""
		将归一化的 observation 向量 (长度为 20， 前16个为 4*4的环境信息，后4个为agent的位置信息 (x1, y1) 与 终点的位置信息 (x2, y2))

		注：如何将这个向量映射到 电流镜阵列的权重：保证 写入对应 1 的权重时，对应的输出电压为 2.5V 即可。
			可能会有 Round 的问题，如果影响很大，请讨论。

		Args:
			normalized_observation (np.ndarray): 归一化后的 observation.

		Returns:

		"""

	@property
	def norm_ob(self):
		observation = np.concatenate([self.virtual_map.reshape((-1,)), self.agent_position, self.target_position], axis=0)
		norm_ob = self._normalize_observation(observation=observation)
		return norm_ob

	def load_into_memory(self):
		observation = np.concatenate([self.virtual_map.reshape((-1,)), self.agent_position, self.target_position], axis=0)
		norm_ob = self._normalize_observation(observation=observation)
		self.write_memory(normalized_observation=norm_ob)

	def reset_memory(self, map_array: np.ndarray = None):
		if map_array:
			self.virtual_map = map_array
		else:
			self.virtual_map = np.ones_like(self.virtual_map) * MapItem.UNKNOWN
			self.virtual_map[0][0] = MapItem.NONE
			self.virtual_map[-1][-1] = MapItem.COIN

		self.agent_position = np.array([1, 1])
		self.target_position = np.array([self.virtual_map.shape[1], self.virtual_map.shape[0]])
		self.load_into_memory()

	def update_memory(
		self,
		explored_env_info: Dict[Tuple[int, int], Union[int, MapItem]],
		agent_position: Tuple[int, int],
	):
		r"""
		根据智能体探索到的环境信息，以及智能体位置，更新memory内容

		Args:
			explored_env_info (Dict[Tuple[int, int], MapItem]): Key 为 图案在 Map 中的坐标: (x, y); Value 为 该图案对应的整数值
			agent_position (Tuple[int, int]): agent 的位置: (x, y) (索引从 1 开始)

		Returns:

		"""
		for symbol_pos in explored_env_info.keys():
			symbol_x, symbol_y = symbol_pos[0], symbol_pos[1]

			# TODO: 在Memory中，这里的 Destination设置为 COIN，不更新。
			if (symbol_y, symbol_x) == self.virtual_map.shape:
				continue

			assert MapItem.UNKNOWN < explored_env_info[symbol_pos] < MapItem.COIN
			self.virtual_map[symbol_y - 1, symbol_x - 1] = explored_env_info[symbol_pos]

		self.agent_position = np.array(agent_position)
		self.load_into_memory()


class MemorySimulation(MemoryBase):
	def __init__(self, map_width: int, map_height: int):
		super().__init__(map_width=map_width, map_height=map_height)
		self.memory = np.zeros(map_width * map_height + 4)

	def write_memory(
		self,
		normalized_observation: np.ndarray,
	):
		self.memory = normalized_observation


# aa = MemorySimulation(4, 4)
# aa.reset_memory()
# aa.update_memory(
# 	explored_env_info={(1, 1): 4},
# 	agent_position=(2, 2),
# )
# print(aa.norm_ob)
