import pygame as pg
import numpy as np

import sys
from enum import Enum
from pygame.surface import Surface
from typing import Union, List

from src.cfgs.game_settings import MapItem, MoveDir
from src.experiment.perception_module import PerceptionBase
from src.experiment.memory_module import MemoryBase


ITEMS_INDEX_LOWER = 3
ITEMS_INDEX_UPPER = 7

GRID_LINE_WIDTH = 1
ITEM_LINE_WIDTH = 6

# Reward setting
OBSTACLE_PUNISH = -100
FINAL_REWARD = 50

CLOSER_REWARD = 5
FAST_COST = 0 # 10
SLOW_COST = -10
NORMAL_COST = -4 # -5

# Experiment only
DANGER_PUNISH = -50


MAX_STEPS = 20


class ItemWaitTime(int, Enum):
	FAST = 100
	SLOW = 1000
	NORMAL = 20


# class MapItem(int, Enum):
# 	UNKNOWN = 1
# 	NONE = 2
# 	LEFT = 3
# 	UP = 4
# 	RIGHT = 5
# 	DOWN = 6
# 	OBSTACLE = 7
# 	COIN = 8
#
#
# class MoveDir(int, Enum):
# 	LEFT = 3
# 	UP = 4
# 	RIGHT = 5
# 	DOWN = 6
#
#
# assert MoveDir.LEFT == MapItem.LEFT
# assert MoveDir.RIGHT == MapItem.RIGHT
# assert MoveDir.UP == MapItem.UP
# assert MoveDir.DOWN == MapItem.DOWN


class Color(tuple, Enum):
	red = (200, 30, 30)
	green = (0, 200, 0)
	grey = (200, 200, 200)
	dark = (100, 100, 100)
	white = (255, 255, 255)
	gold = (240, 240, 0)
	blue = (70, 130, 180)
	blue_grey = (168, 176, 255)


class ObservationSpace:
	def __init__(self, low: np.ndarray, high: np.ndarray):
		r"""
		Observation spaces of an env

		Args:
		    low: the low values of observations; array.shape: observation_dim.
		    high: the high values of observations; array.shape: observation_dim.
		"""
		self.low = low
		self.high = high


class ActionSpace:
	def __init__(self, low: np.ndarray, high: np.ndarray):
		r"""
		Action space of an env

		Args:
		    low: the low values of actions; array.shape: action_dim.
		    high: the high values of observations; array.shape: action_dim.
		"""
		self.low = low
		self.high = high


class Map(object):
	def __init__(
		self,
		map_w: int,
		map_h: int,
		cell_size: int = 100,
		item_prob: float = 0.7,
		obstacle_prob: float = 0.3,
		screen: Surface = None,
		perception_module: PerceptionBase = None,
		memory_module: MemoryBase = None,
	):
		self.map_w, self.map_h = map_w, map_h
		self.item_prob = item_prob
		self.obstacle_prob = obstacle_prob
		self.cell_size = cell_size
		self.map_array = np.zeros((map_h, map_w), dtype=int)
		self.screen = screen
		self.perception_module = perception_module
		self.memory_module = memory_module
		self.coin_x, self.coin_y = 0, 0
		self.agent_x, self.agent_y = 0, 0
		self.last_x, self.last_y = self.agent_x, self.agent_y
		self.visual_mask = np.zeros((map_h, map_w), dtype=bool)
		self.exploring_mask = np.zeros((map_h, map_w), dtype=bool)
		self.visited = np.zeros((map_h, map_w), dtype=bool)
		self.finish = False
		self.reward = 0
		self.step_count = 0
		self.observation_dim = map_w * map_h + 4
		self.action_dim = 1
		self.action_num = 4
		self.recent_dist = map_w + map_h
		self.r_scale = 50 / (CLOSER_REWARD * (map_w + map_h - 3))

		self.danger_appeared = False
		self._init_spaces()

	def get_map(self):
		return self.map_array.copy()

	def _init_spaces(self):
		map_ob_low = np.zeros(self.map_h * self.map_w)
		map_ob_high = np.ones(self.map_h * self.map_w) * MapItem.COIN
		pos_ob_low = np.zeros(4)
		pos_ob_high = np.array(
			[
				self.map_w,
				self.map_h,
				self.map_w,
				self.map_h,
			]
		)
		ob_low = np.concatenate([map_ob_low, pos_ob_low], axis=0)
		ob_high = np.concatenate([map_ob_high, pos_ob_high], axis=0)

		self.ob_space = ObservationSpace(low=ob_low, high=ob_high)

	def _del_wrong_items(self, x, y):
		map_item = self.map_array[y, x]
		if map_item == MapItem.LEFT:
			if x == 0:
				self.map_array[y, x] = MapItem.NONE
			next_x = np.clip(x - 1, 0, self.map_w - 1)
			next_item = self.map_array[y, next_x]
			if next_item in [MapItem.RIGHT, MapItem.OBSTACLE]:
				self.map_array[y, next_x] = MapItem.NONE
		elif map_item == MapItem.RIGHT:
			if x == self.map_w - 1:
				self.map_array[y, x] = MapItem.NONE
			next_x = np.clip(x + 1, 0, self.map_w - 1)
			next_item = self.map_array[y, next_x]
			if next_item in [MapItem.LEFT, MapItem.OBSTACLE]:
				self.map_array[y, next_x] = MapItem.NONE
		elif map_item == MapItem.UP:
			if y == 0:
				self.map_array[y, x] = MapItem.NONE
			next_y = np.clip(y - 1, 0, self.map_h - 1)
			next_item = self.map_array[next_y, x]
			if next_item in [MapItem.DOWN, MapItem.OBSTACLE]:
				self.map_array[next_y, x] = MapItem.NONE
		elif map_item == MapItem.DOWN:
			if y == self.map_h - 1:
				self.map_array[y, x] = MapItem.NONE
			next_y = np.clip(y + 1, 0, self.map_h - 1)
			next_item = self.map_array[next_y, x]
			if next_item in [MapItem.UP, MapItem.OBSTACLE]:
				self.map_array[next_y, x] = MapItem.NONE

	def _draw_item(self, x, y, map_item: MapItem):
		arrow_len = self.cell_size / 4
		if map_item == MapItem.LEFT:
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size / 2),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(x * self.cell_size + self.cell_size / 6 + arrow_len * 0.85, y * self.cell_size + self.cell_size / 2 - arrow_len * 0.5),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen, color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(
					x * self.cell_size + self.cell_size / 6 + arrow_len * 0.85,
					y * self.cell_size + self.cell_size / 2 + arrow_len * 0.5,
				),
				width=ITEM_LINE_WIDTH,
			)
		elif map_item == MapItem.RIGHT:
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size / 2),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(
					x * self.cell_size + self.cell_size * 5 / 6 - arrow_len * 0.85,
					y * self.cell_size + self.cell_size / 2 + arrow_len * 0.5,
				),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green.green,
				start_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size / 2),
				end_pos=(
					x * self.cell_size + self.cell_size * 5 / 6 - arrow_len * 0.85,
					y * self.cell_size + self.cell_size / 2 - arrow_len * 0.5,
				),
				width=ITEM_LINE_WIDTH,
			)
		elif map_item == MapItem.UP:
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size / 6),
				end_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size * 5 / 6),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size / 6),
				end_pos=(
					x * self.cell_size + self.cell_size / 2 - arrow_len * 0.5,
					y * self.cell_size + self.cell_size / 6 + arrow_len * 0.85,
				),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size / 6),
				end_pos=(
					x * self.cell_size + self.cell_size / 2 + arrow_len * 0.5,
					y * self.cell_size + self.cell_size / 6 + arrow_len * 0.85,
				),
				width=ITEM_LINE_WIDTH,
			)
		elif map_item == MapItem.DOWN:
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size / 6),
				end_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size * 5 / 6),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size * 5 / 6),
				end_pos=(
					x * self.cell_size + self.cell_size / 2 - arrow_len * 0.5,
					y * self.cell_size + self.cell_size * 5 / 6 - arrow_len * 0.85,
				),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.green,
				start_pos=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size * 5 / 6),
				end_pos=(
					x * self.cell_size + self.cell_size / 2 + arrow_len * 0.5,
					y * self.cell_size + self.cell_size * 5 / 6 - arrow_len * 0.85,
				),
				width=ITEM_LINE_WIDTH,
			)
		elif map_item == MapItem.OBSTACLE:
			pg.draw.line(
				surface=self.screen,
				color=Color.red,
				start_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size / 6),
				end_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size * 5 / 6),
				width=ITEM_LINE_WIDTH,
			)
			pg.draw.line(
				surface=self.screen,
				color=Color.red,
				start_pos=(x * self.cell_size + self.cell_size / 6, y * self.cell_size + self.cell_size / 6),
				end_pos=(x * self.cell_size + self.cell_size * 5 / 6, y * self.cell_size + self.cell_size * 5 / 6),
				width=ITEM_LINE_WIDTH,
			)
		elif map_item == MapItem.COIN:
			pg.draw.circle(
				surface=self.screen,
				center=(x * self.cell_size + self.cell_size / 2, y * self.cell_size + self.cell_size / 2),
				radius=self.cell_size / 3,
				width=ITEM_LINE_WIDTH,
				color=Color.gold,
			)

	def draw_map(self):
		if self.screen is None:
			return

		self.screen.fill(Color.dark)

		for x in range(self.map_w):
			for y in range(self.map_h):
				if self.visual_mask[y, x]:
					pg.draw.rect(
						surface=self.screen,
						color=Color.grey,
						rect=(x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size),
					)

		for x in range(self.map_w):
			pg.draw.line(
				surface=self.screen,
				color=Color.white,
				start_pos=(x * self.cell_size, 0),
				end_pos=(x * self.cell_size, self.cell_size * self.map_h),
				width=GRID_LINE_WIDTH,
			)

		for y in range(self.map_h):
			pg.draw.line(
				surface=self.screen,
				color=Color.white,
				start_pos=(0, y * self.cell_size),
				end_pos=(self.cell_size * self.map_w, y * self.cell_size),
				width=GRID_LINE_WIDTH,
			)

		for x in range(self.map_w):
			for y in range(self.map_h):
				map_item = self.map_array[y, x]
				if self.visual_mask[y, x]:
					self._draw_item(x, y, map_item)

	def update_agent(self, wait_ms: int = None):
		if self.screen is None:
			return

		wait_ms = wait_ms or ItemWaitTime.NORMAL

		if wait_ms == ItemWaitTime.SLOW:
			agent_color = Color.red
		elif wait_ms == ItemWaitTime.FAST:
			agent_color = Color.gold
		else:
			agent_color = Color.blue

		pg.draw.rect(
			surface=self.screen,
			color=Color.blue_grey,
			rect=(
				self.last_x * self.cell_size + self.cell_size / 6,
				self.last_y * self.cell_size + self.cell_size / 6,
				self.cell_size * 2 / 3,
				self.cell_size * 2 / 3,
			)
		)
		pg.draw.rect(
			surface=self.screen,
			color=agent_color,
			rect=(
				self.agent_x * self.cell_size + self.cell_size / 6,
				self.agent_y * self.cell_size + self.cell_size / 6,
				self.cell_size * 2 / 3,
				self.cell_size * 2 / 3,
			),
			border_radius=1,
		)
		pg.display.update()
		pg.time.wait(wait_ms)

	def _valid_start_point(self):
		if abs(self.agent_x - self.coin_x) < 2 or abs(self.agent_y - self.coin_y) < 2:
			return False

		return True

	def _is_connected_map(self):
		layer_nodes = [(self.agent_x, self.agent_y)]
		visited = set()
		visited.add((self.agent_x, self.agent_y))

		while len(layer_nodes) > 0:
			next_layer = []
			for x, y in layer_nodes:
				candidates = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
				for next_x, next_y in candidates:
					if 0 <= next_x < self.map_w and 0 <= next_y < self.map_h and self.map_array[next_y, next_x] != MapItem.OBSTACLE:
						if (next_x, next_y) == (self.coin_x, self.coin_y):
							return True
						if (next_x, next_y) not in visited:
							visited.add((next_x, next_y))
							next_layer.append((next_x, next_y))
			layer_nodes = next_layer

		return False

	def _random_path(self):
		self.agent_x = 0
		self.agent_y = 0
		self.coin_x = self.map_w - 1
		self.coin_y = self.map_h - 1

		visited = set()
		visited.add((self.agent_x, self.agent_y))

		current_x, current_y = self.agent_x, self.agent_y
		while (current_x, current_y) != (self.coin_x, self.coin_y):
			valid_next = False
			while not valid_next:
				direction = np.random.randint(MoveDir.RIGHT, MoveDir.DOWN + 1)
				if direction == MoveDir.RIGHT:
					next_x, next_y = current_x + 1, current_y
					if next_x >= self.map_w:
						direction = MoveDir.DOWN
						next_x, next_y = current_x, current_y + 1
				elif direction == MoveDir.DOWN:
					next_x, next_y = current_x, current_y + 1
					if next_y >= self.map_h:
						direction = MoveDir.RIGHT
						next_x, next_y = current_x + 1, current_y
				else:
					raise ValueError("Invalid direction.")

				if 0 <= next_x < self.map_w and 0 <= next_y < self.map_h and (next_x, next_y) not in visited:
					valid_next = True
					visited.add((next_x, next_y))
					self.map_array[current_y, current_x] = direction
					current_x, current_y = next_x, next_y

		self.map_array[self.agent_y, self.agent_x] = MapItem.NONE
		self.map_array[self.coin_y, self.coin_x] = MapItem.COIN

	def _generate_map(self):
		self.map_array = np.empty((self.map_h, self.map_w), dtype=int)
		self.map_array.fill(MapItem.NONE)
		self.visual_mask = np.zeros((self.map_h, self.map_w), dtype=bool)
		self.visited = np.zeros((self.map_h, self.map_w), dtype=bool)

		for x in range(self.map_w):
			for y in range(self.map_h):
				prob = np.random.uniform(0, 1)
				if prob < self.item_prob:
					category_p = np.random.uniform(0, 1)
					if category_p < self.obstacle_prob:
						self.map_array[y, x] = MapItem.OBSTACLE
					else:
						bad_arrow_p = np.random.uniform(0, 1)
						if bad_arrow_p < 0.7:
							self.map_array[y, x] = np.random.randint(MapItem.LEFT, MapItem.UP + 1)
						else:
							self.map_array[y, x] = np.random.randint(MapItem.RIGHT, MapItem.DOWN + 1)

		self._random_path()
		self.visual_mask[self.coin_y, self.coin_x] = True
		self.visited[self.agent_y, self.agent_x] = True
		# clear improper items.
		# print("before:")
		# print(self.map_array)
		for x in range(self.map_w):
			for y in range(self.map_h):
				self._del_wrong_items(x, y)

		self.last_x, self.last_y = self.agent_x, self.agent_y
		self.recent_dist = abs(self.agent_x - self.coin_x) + abs(self.agent_y - self.coin_y)

	def restart(self):
		r"""
		Reset the environment.

		Returns:
			observation (np.ndarray): (observation_dim, )
		"""
		self.finish = False
		self.reward = 0
		self.danger_appeared = False
		self.step_count = 0

		is_connected = False

		while not is_connected:
			self._generate_map()
			is_connected = self._is_connected_map()

		self.update_mask()
		self.update_agent()

		if self.memory_module:
			self.memory_module.reset_memory()

		visual = self._get_observation()
		observation = np.concatenate(
			(visual.flatten(), np.array([self.agent_x + 1, self.agent_y + 1, self.coin_x + 1, self.coin_y + 1])),
			axis=0,
		)
		return observation

	def boundary(self):
		if 0 <= self.agent_x < self.map_w and 0 <= self.agent_y < self.map_h:
			pass
		else:
			self.finish = True
			self.reward += OBSTACLE_PUNISH
			self.agent_x = max(0, self.agent_x)
			self.agent_x = min(self.map_w - 1, self.agent_x)
			self.agent_y = max(0, self.agent_y)
			self.agent_y = min(self.map_h - 1, self.agent_y)

	def agent_move(self, direction: MoveDir):
		item = self.map_array[self.agent_y, self.agent_x]
		pos_visited = self.visited[self.agent_y, self.agent_x]
		self.step_count += 1

		if item == direction:
			wait_ms = ItemWaitTime.FAST
			self.map_array[self.agent_y, self.agent_x] = MapItem.NONE
			self.reward += FAST_COST * self.r_scale
			self.update_agent(wait_ms=wait_ms)
		elif item == self._turn_back(direction):
			wait_ms = ItemWaitTime.SLOW
			self.reward += SLOW_COST * self.r_scale
			self.update_agent(wait_ms=wait_ms)
		else:
			self.reward += NORMAL_COST * self.r_scale

		self.last_x, self.last_y = self.agent_x, self.agent_y
		if direction == MoveDir.LEFT:
			self.agent_x -= 1
		elif direction == MoveDir.RIGHT:
			self.agent_x += 1
		elif direction == MoveDir.UP:
			self.agent_y -= 1
		elif direction == MoveDir.DOWN:
			self.agent_y += 1
		else:
			raise ValueError("Invalid direction")

		self.boundary()
		self.visited[self.agent_y, self.agent_x] = True
		self.update_mask()
		self.update_agent()

	def update_mask(self):
		# For exploring surrounding environment
		self.exploring_mask = np.zeros_like(self.visual_mask, dtype=bool)

		self.visual_mask[self.agent_y, self.agent_x] = True
		if 0 <= self.agent_x - 1 < self.map_w:
			self.visual_mask[self.agent_y, self.agent_x - 1] = True
			self.exploring_mask[self.agent_y, self.agent_x - 1] = True
			if 0 <= self.agent_y - 1 < self.map_h:
				self.visual_mask[self.agent_y - 1, self.agent_x - 1] = True
				self.exploring_mask[self.agent_y - 1, self.agent_x - 1] = True

		if 0 <= self.agent_x + 1 < self.map_w:
			self.visual_mask[self.agent_y, self.agent_x + 1] = True
			self.exploring_mask[self.agent_y, self.agent_x + 1] = True
			if 0 <= self.agent_y + 1 < self.map_h:
				self.visual_mask[self.agent_y + 1, self.agent_x + 1] = True
				self.exploring_mask[self.agent_y + 1, self.agent_x + 1] = True

		if 0 <= self.agent_y - 1 < self.map_h:
			self.visual_mask[self.agent_y - 1, self.agent_x] = True
			self.exploring_mask[self.agent_y - 1, self.agent_x] = True
			if 0 <= self.agent_x + 1 < self.map_w:
				self.visual_mask[self.agent_y - 1, self.agent_x + 1] = True
				self.exploring_mask[self.agent_y - 1, self.agent_x + 1] = True

		if 0 <= self.agent_y + 1 < self.map_h:
			self.visual_mask[self.agent_y + 1, self.agent_x] = True
			self.exploring_mask[self.agent_y + 1, self.agent_x] = True
			if 0 <= self.agent_x - 1 < self.map_w:
				self.visual_mask[self.agent_y + 1, self.agent_x - 1] = True
				self.exploring_mask[self.agent_y + 1, self.agent_x - 1] = True

	def _turn_back(self, direction: MoveDir):
		if direction == MoveDir.LEFT:
			return MoveDir.RIGHT
		elif direction == MoveDir.RIGHT:
			return MoveDir.LEFT
		elif direction == MoveDir.UP:
			return MoveDir.DOWN
		elif direction == MoveDir.DOWN:
			return MoveDir.UP
		else:
			raise ValueError("Invalid direction.")

	def check_obstacle(self, agent_direction: MoveDir):
		item = self.map_array[self.agent_y, self.agent_x]

		if item == MapItem.OBSTACLE:
			# punish:
			self.finish = True
			self.reward += OBSTACLE_PUNISH
			# self.agent_x, self.agent_y = self.last_x, self.last_y
			agent_direction = self._turn_back(agent_direction)

		item = self.map_array[self.agent_y, self.agent_x]
		return item, agent_direction

	def show_text(self, text, x=None, y=None, color=None):
		fonts = pg.font.get_fonts()
		font = pg.font.SysFont(fonts[0], 30)
		font.bold = True
		color = color or Color.gold
		text_surface = font.render(text, True, color)
		text_w, text_h = font.size(text)
		x = x or self.map_w * self.cell_size / 2 - text_w / 2
		y = y or self.map_h * self.cell_size / 2 - text_h / 2
		self.screen.blit(
			text_surface,
			(x, y),
		)

	def normalize_observation(self, observation: np.ndarray):
		norm_state = (observation - self.ob_space.low) / (self.ob_space.high - self.ob_space.low)
		return norm_state

	def _symbol_to_perceive_label(self, symbol: Union[MapItem, int]):
		r"""
		把 Symbol 对应的数字 (1 ~ 8) 转为 Perception 的 label (0 ~ 5).

		Returns:

		"""
		if symbol == MapItem.COIN:
			return MapItem.NONE

		return symbol - 2

	def _perceive_label_to_symbol(self, label: int):
		r"""
		把 Symbol label (0 ~ 5) 转为对应 的 数字 (1 ~ 8).

		Args:
			label (int):

		Returns:

		"""
		return label + 2

	def _get_observation_in_experiment(self, new_trajectory: bool):
		r"""
		TODO:
		Conduct perception for exploring area.

		And write the perceived info into memory module.

		Returns:
			Normalized observation.

		"""
		if self.perception_module is None:
			raise ValueError("No valid perception module.")

		if self.memory_module is None:
			raise ValueError("No valid memory module.")

		# Exploration:
		explored_env_info = dict()
		wrong_num = 0
		for pos_y in range(self.exploring_mask.shape[0]):
			for pos_x in range(self.exploring_mask.shape[1]):
				if self.exploring_mask[pos_y, pos_x]:
					symbol = self.map_array[pos_y, pos_x]
					label = self._symbol_to_perceive_label(symbol=symbol)
					result = self.perception_module.conduct_perception(label=label, new_trajectory=new_trajectory)

					if result != label:
						wrong_num += 1
					perceive_symbol = self._perceive_label_to_symbol(label=result)
					explored_env_info[(pos_x + 1, pos_y + 1)] = perceive_symbol
		self.perception_module.finish_exploration()
		if wrong_num > 0:
			print("perceive wrong in exploration: ", wrong_num)
		# Update memory:
		self.memory_module.update_memory(
			agent_position=(self.agent_x + 1, self.agent_y + 1),
			explored_env_info=explored_env_info,
		)
		return self.memory_module.norm_ob

	def rendering_map(self):
		r"""
		这个方法返回每次到达一个新位置，显示屏需要渲染的内容

		在展示时，由前端自行负责 可能出现的 danger 和 Exploration 的图片移动
		"""
		visual_map = self._get_observation()
		# 把右下角设置为 None
		visual_map[-1, -1] = MapItem.NONE
		return visual_map

	def step_for_experiment(self, action: Union[np.ndarray, int]) -> tuple:
		r"""
		Environment step

		Args:
			action (Union[np.ndarray, int]): (1, ); move action. 0: move left; 1: move up; 2: move right; 3: move down.

		Returns:
			Tuple:

				- observation (np.ndarray): The visual map vector, agent position and coin position (1 ~ map_dim).
				- reward (float): The reward.
				- terminal (bool): Whether finish.
		"""
		self.reward = 0

		if isinstance(action, int):
			direction = action + MoveDir.LEFT
		elif isinstance(action, np.ndarray):
			assert action.shape == (1,)
			direction = action[0] + MoveDir.LEFT
		else:
			raise ValueError("Expect integers or np.ndarray")

		assert MoveDir.LEFT <= direction <= MoveDir.DOWN
		self.move(direction=direction)
		terminal = self.finish
		reward = self.reward
		if self.finish:
			self.restart()
			if self.perception_module:
				self.perception_module.finish_trajectory()

		# Danger appears
		prob = np.random.rand()
		if prob < 0.5 and not self.danger_appeared and not terminal:
			self.danger_appeared = True
			danger_label = self._symbol_to_perceive_label(symbol=MapItem.OBSTACLE)
			result = self.perception_module.conduct_perception(label=danger_label, new_trajectory=terminal)
			self.perception_module.finish_exploration()
			print("danger label: ", danger_label, "result: ", result)
			if result != danger_label:
				reward += DANGER_PUNISH
				print("Danger fail.")

		observation = self._get_observation_in_experiment(new_trajectory=terminal)
		return observation, reward, terminal

	def _get_observation(self):
		r"""
		用于训练时获取 observation, 或者用于实验时，获取每一步的客观map，以及给出 danger。

		Returns:

		"""
		# print("map array: ")
		# print(self.map_array)
		# print("visual mask: ")
		# print(self.visual_mask)

		visual = self.map_array * self.visual_mask
		visual[np.bitwise_not(self.visual_mask)] = MapItem.UNKNOWN

		# print("visual: ")
		# print(visual)
		return visual

	def step(self, action: Union[np.ndarray, int]) -> tuple:
		r"""
		Environment step

		Args:
			action (Union[np.ndarray, int]): (1, ); move action. 0: move left; 1: move up; 2: move right; 3: move down.

		Returns:
			Tuple:

				- observation (np.ndarray): The visual map vector, agent position and coin position (1 ~ map_dim).
				- reward (float): The reward.
				- terminal (bool): Whether finish.
		"""
		self.reward = 0

		if isinstance(action, int):
			direction = action + MoveDir.LEFT
		elif isinstance(action, np.ndarray):
			assert action.shape == (1,)
			direction = action[0] + MoveDir.LEFT
		else:
			raise ValueError("Expect integers or np.ndarray")

		assert MoveDir.LEFT <= direction <= MoveDir.DOWN
		self.move(direction=direction)
		terminal = self.finish
		reward = self.reward
		if self.finish:
			self.restart()

		visual = self._get_observation()
		observation = np.concatenate(
			(visual.flatten(), np.array([self.agent_x + 1, self.agent_y + 1, self.coin_x + 1, self.coin_y + 1])),
			axis=0,
		)
		return observation, reward, terminal

	def move(self, direction: Union[MoveDir, int]):
		self.agent_move(direction=direction)
		map_item = self.map_array[self.agent_y, self.agent_x]

		self.check_obstacle(agent_direction=direction)

		current_dist = abs(self.agent_x - self.coin_x) + abs(self.agent_y - self.coin_y)
		if current_dist < self.recent_dist:
			self.recent_dist = current_dist
			self.reward += CLOSER_REWARD * self.r_scale

		if self.finish or self.step_count > MAX_STEPS:
			self.finish = True

			if self.screen:
				finish_text = f"GAME OVER! Score: {self.reward} Steps: {self.step_count}"
				self.screen.fill(Color.grey)
				self.show_text(text=finish_text, y=self.map_h * self.cell_size / 2 - self.cell_size, color=Color.red)

		if map_item == MapItem.COIN:
			self.finish = True
			self.reward += FINAL_REWARD

			if self.screen:
				finish_text = f"Congratulations! Score: {self.reward} Steps: {self.step_count}"
				restart_text = "Press ENTER to restart"
				self.screen.fill(Color.grey)
				self.show_text(text=finish_text, y=self.map_h * self.cell_size / 2 - self.cell_size,)
				self.show_text(text=restart_text, y=self.map_h * self.cell_size / 2 + self.cell_size, color=Color.blue)


if __name__ == "__main__":
	unit_size = 100
	unit_x_num, unit_y_num = 4, 4
	pg.init()
	width, height = unit_size * unit_x_num, unit_size * unit_y_num


	# my_map = Map(map_w=unit_x_num, map_h=unit_y_num)
	# my_map.restart()
	#
	# for i in range(20):
	# 	act = input("Action (left: 1; up: 2; right: 3; down: 4): ")
	# 	act = int(act.strip())
	#
	# 	ob, r, t = my_map.step(action=act)
	# 	print(ob)
	# 	print(t)
	# 	print("=====================")


	game_screen = pg.display.set_mode((width, height))
	print(type(game_screen))

	game_map = Map(map_w=unit_x_num, map_h=unit_y_num, cell_size=unit_size, screen=game_screen, obstacle_prob=0, item_prob=0.5)
	game_map.restart()
	print(game_map.map_array)

	pg.display.set_caption("ZZZ")


	while True:
		if not game_map.finish:
			game_map.draw_map()
			for event in pg.event.get():
				if event.type == pg.QUIT:
					sys.exit()
				elif event.type == pg.KEYDOWN:
					if event.key == pg.K_LEFT:
						game_map.move(direction=MoveDir.LEFT)
					elif event.key == pg.K_RIGHT:
						game_map.move(direction=MoveDir.RIGHT)
					elif event.key == pg.K_UP:
						game_map.move(direction=MoveDir.UP)
					elif event.key == pg.K_DOWN:
						game_map.move(direction=MoveDir.DOWN)

			if not game_map.finish:
				game_map.update_agent()
		else:
			for event in pg.event.get():
				if event.type == pg.KEYDOWN and event.key == pg.K_RETURN:
					game_map.restart()

		pg.display.update()

