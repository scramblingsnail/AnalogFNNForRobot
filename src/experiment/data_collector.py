import torch
import numpy as np

from typing import Union
from abc import abstractmethod

from src.experiment.perception_module import PerceptionHardware, PerceptionSimulation
from src.experiment.planning_module import PlanningHardware, PlanningSimulation
from src.experiment.memory_module import MemorySimulation
from src.grid_game.settings import INPUT_SCALE
from src.grid_game.game import Map
from src.grid_game.dqn import D3QN


class DataCollectorBase(object):
	def __init__(
		self,
		perception_module: Union[PerceptionSimulation, PerceptionHardware],
		planning_module: Union[PlanningSimulation, PlanningHardware],
		memory_module: MemorySimulation,
		sim_agent: D3QN,
		game_env: Map,
		trajectory_num: int,
	):
		self.perception_module = perception_module
		self.planning_module = planning_module
		self.memory_module = memory_module
		self.sim_agent = sim_agent
		self.game_env = game_env
		self.trajectory_num = trajectory_num

	def _collect_data(self, valid_trajectory_num: int):
		observation = self.game_env.restart()
		reward = 0
		terminal = False
		norm_ob = self.game_env.normalize_observation(observation=observation)
		net_input = torch.from_numpy(norm_ob).float().unsqueeze(0)

		self.planning_module.set_map(map_array=self.game_env.get_map())
		# print("Showing init env ...")
		# show_map(map_array=game_env.get_map())

		while self.planning_module.valid_index <= valid_trajectory_num:
			net_action = self.sim_agent.q_net.get_action(state=net_input, enable_random=False)
			net_action = net_action.item()

			plan_action = self.planning_module.step(
				norm_observation=norm_ob,
				reward=reward,
				terminal=terminal,
				map_array=self.game_env.get_map(),
				correct_action=net_action,
			)
			norm_ob, reward, terminal = self.game_env.step_for_experiment(action=plan_action)

			voltages = norm_ob * INPUT_SCALE
			net_input = torch.from_numpy(norm_ob).float().unsqueeze(0)
			print("Plan: ", plan_action)
			print("Net: ", net_action)
			print("Reward: ", reward, "Terminal: ", terminal)

		rs = []
		for trial_idx in self.planning_module.trajectory_buffer.keys():
			rewards = self.planning_module.trajectory_buffer[trial_idx]["rewards"]
			sum_r = sum(rewards)
			print("sum r: ", sum_r)
			rs.append(sum_r)

		avg_r = np.mean(np.array(rs))
		print("average rewards: ", avg_r)

	@abstractmethod
	def change_to_sim_perception(self):
		r""" 载入 Sim perception net """

	@abstractmethod
	def change_to_noisy_perception(self):
		r""" 载入 Noisy perception net """

	def sim_perception_in_noisy_env(self):
		data_flag = "sim_in_noisy"
		self.change_to_sim_perception()
		self.perception_module.noisy_env_mode(experiment_flag=data_flag)
		self.planning_module.reset(experiment_flag=data_flag)
		self._collect_data(valid_trajectory_num=self.trajectory_num)

	def noisy_perception_in_noisy_env(self):
		data_flag = "noisy_in_noisy"
		self.change_to_noisy_perception()
		self.perception_module.noisy_env_mode(experiment_flag=data_flag)
		self.planning_module.reset(experiment_flag=data_flag)
		self._collect_data(valid_trajectory_num=self.trajectory_num)
