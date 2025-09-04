import torch
import torch.nn as nn
import numpy as np
from typing import Union, List
from copy import deepcopy
from torch.nn.utils import clip_grad_norm_

from .game import Map
from .replay_buffer import ReplayBuffer
from .hardware_activations import HardwareSigmoid, HardwareReLU
from .settings import MAX_COPY_SCALE, V2I_SCALE, INPUT_SCALE, V2I_SCALE_2


class MySigmoid(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self, inputs):
		return HardwareSigmoid.apply(inputs)


class MyReLU(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self, inputs):
		return HardwareReLU.apply(inputs)


class SlopeReLU(nn.Module):
	def __init__(self, slope: float, max_val: float):
		super().__init__()
		self.slope = slope
		self.max_val = max_val
		self.hard_tanh = nn.Hardtanh(0., max_val / slope)


	def forward(self, inputs):
		return self.slope * self.hard_tanh(inputs)


class DuelQNet(nn.Module):
	def __init__(
		self,
		hidden_dims: List[int],
		state_dim: int,
		action_num: int,
		explore_p: float,
		r: float = 4.7, # kOhm
		output_r: float = 0.2, # kOhm
		w_max: float = MAX_COPY_SCALE / 10,
		w_min: float = -MAX_COPY_SCALE / 10,
	):
		super().__init__()
		dims = [state_dim, *hidden_dims]
		backbone_net_list = []
		for idx in range(len(dims) - 1):
			backbone_net_list.extend(
				[
					nn.Linear(dims[idx], dims[idx + 1]),
					# SlopeReLU(3, 2.5),
					MyReLU(),
				]
			)
		self.backbone_net = nn.Sequential(*backbone_net_list)
		self.val_net = nn.Linear(dims[-1], 1)
		self.adv_net = nn.Linear(dims[-1], action_num)
		self.input_scale = INPUT_SCALE
		self.w_scale = MAX_COPY_SCALE / w_max
		self.scale = r * V2I_SCALE * self.w_scale * self.input_scale
		self.output_unit = 2 # mV / 1
		self.output_scale = V2I_SCALE_2 * output_r * self.w_scale * 1e3 / self.output_unit
		print("output scale: ", self.output_scale)
		# self.output_scale = 30

		self.w_max = w_max
		self.w_min = w_min
		assert w_min + w_max == 0

		torch.nn.init.orthogonal_(self.val_net.weight, 0.1)
		torch.nn.init.constant_(self.val_net.bias, 1e-6)
		torch.nn.init.orthogonal_(self.adv_net.weight, 0.1)
		torch.nn.init.constant_(self.adv_net.bias, 1e-6)
		self.state_dim = state_dim
		self.action_num = action_num
		self.explore_p = explore_p

	def clamp_w(self):
		with torch.no_grad():
			for layer in self.backbone_net:
				if isinstance(layer, nn.Linear):
					layer.weight.data = torch.clamp(layer.weight.data, self.w_min, self.w_max)
					layer.bias.data = torch.clamp(layer.bias.data, self.w_min, self.w_max)

			self.val_net.weight.data = torch.clamp(self.val_net.weight.data, self.w_min, self.w_max)
			self.val_net.bias.data = torch.clamp(self.val_net.bias.data, self.w_min, self.w_max)

			self.adv_net.weight.data = torch.clamp(self.adv_net.weight.data, self.w_min, self.w_max)
			self.adv_net.bias.data = torch.clamp(self.adv_net.bias.data, self.w_min, self.w_max)

	def _cell_weights(self, param_array: torch.Tensor):
		copy_unit = MAX_COPY_SCALE / 255
		real_w = param_array * self.w_scale
		cell_w = torch.round(real_w / copy_unit).clamp(-255, 255)
		return cell_w

	def to_cell_weights(self):
		r"""
		Transform to integers that will be written to current mirror; [-255, 255]

		Returns:

		"""
		backbone_net_w = self._cell_weights(param_array=self.backbone_net[0].weight.data)
		backbone_net_b = self._cell_weights(param_array=self.backbone_net[0].bias.data)

		val_net_w = self._cell_weights(param_array=self.val_net.weight.data)
		val_net_b = self._cell_weights(param_array=self.val_net.bias.data)

		adv_net_w = self._cell_weights(param_array=self.adv_net.weight.data)
		adv_net_b = self._cell_weights(param_array=self.adv_net.bias.data)

		cell_w_dict = {
			"backbone_w": backbone_net_w,
			"backbone_b": backbone_net_b,
			"val_w": val_net_w,
			"val_b": val_net_b,
			"adv_w": adv_net_w,
			"adv_b": adv_net_b,
		}
		return cell_w_dict

	def load_from_checkpoint(self, q_net):
		self.input_scale = q_net.input_scale
		self.w_scale = q_net.w_scale
		self.scale = q_net.scale

		self.output_unit = q_net.output_unit
		self.output_scale = q_net.output_scale
		self.w_max = q_net.w_max
		self.w_min = q_net.w_min
		self.state_dim = q_net.state_dim
		self.action_num = q_net.action_num
		self.explore_p = q_net.explore_p

		with torch.no_grad():
			self.backbone_net[0].weight.data = q_net.backbone_net[0].weight.data
			self.backbone_net[0].bias.data = q_net.backbone_net[0].bias.data
			self.backbone_net[1] = q_net.backbone_net[1]

			self.adv_net.weight.data = q_net.adv_net.weight.data
			self.adv_net.bias.data = q_net.adv_net.bias.data

	def quantize(self):
		copy_unit = MAX_COPY_SCALE / 255
		for layer in self.backbone_net:
			if isinstance(layer, nn.Linear):
				layer.weight.data = self._cell_weights(layer.weight.data) * copy_unit / self.w_scale
				layer.bias.data = self._cell_weights(layer.bias.data) * copy_unit / self.w_scale

		self.val_net.weight.data = self._cell_weights(self.val_net.weight.data) * copy_unit / self.w_scale
		self.val_net.bias.data = self._cell_weights(self.val_net.bias.data) * copy_unit / self.w_scale

		self.adv_net.weight.data = self._cell_weights(self.adv_net.weight.data) * copy_unit / self.w_scale
		self.adv_net.bias.data = self._cell_weights(self.adv_net.bias.data) * copy_unit / self.w_scale

	def forward(self, state: torch.Tensor):
		r"""

		Args:
			state (torch.Tensor): (batch_size, state_dim)

		Returns:
			q_values (torch.Tensor): (batch_size, action_num)
		"""

		# TODO: realistic circuit
		# 0~1 input
		# print("\t>>> Input voltages (V): ")
		# print("\t>>> ", state.squeeze(0).detach().cpu().numpy() * self.input_scale)
		# print("\t>>> Bias input (V): ", self.input_scale)
		# print("\t>>> 如果板子上的 Bias 输入电压并不是该电压值，请将 Bias 对应的参数按比例缩放一下，保证输出一致即可")

		hidden = self.backbone_net[0](state)
		# 5uA/V * W_scale * r
		# r --unit: kOhm; W_scale: scale from (1/8, 32) to (0, W_max); input_scale: scale from (0, 1) to (0, input_scale V)
		hidden = hidden * self.scale

		# print("\t>>> Output voltages of the first layer (V): ")
		# print("\t>>> ", hidden.squeeze(0).detach().cpu().numpy())

		hidden = self.backbone_net[1](hidden)

		# print("\t>>> Activated voltages of the first layer (V): ")
		# print("\t>>> ", hidden.squeeze(0).detach().cpu().numpy())

		val = self.val_net(hidden)
		adv = self.adv_net(hidden)

		# print("\t>>> The second layer Bias input (V): ", self.input_scale)
		# print("\t>>> 如果板子上的 Bias 输入电压并不是该电压值，请将 Bias 对应的参数按比例缩放一下，保证输出一致即可")
		#
		# print("\t>>> Output voltages of the second layer (adv net) (V): ")
		# print("\t>>> ", adv.squeeze(0).detach().cpu().numpy() * self.output_scale * self.output_unit / 1e3)
		# print("\n")

		q = adv - adv.mean(dim=1, keepdim=True) + val
		# TODO: for training real network
		q = q * self.output_scale
		return q

		# TODO: For test
		# out_v = adv.detach().cpu() * self.output_scale * self.output_unit / 1e3
		# return out_v

	def get_action(self, state: torch.Tensor, enable_random: bool = True):
		r"""

		Args:
			state (torch.Tensor): (batch_size, state_dim)
			enable_random (bool): If True, enable random action.

		Returns:
			action (torch.Tensor): (batch_size, 1)
		"""
		prob = torch.rand(1)
		if prob < self.explore_p and enable_random:
			# random action
			action = torch.randint(low=0, high=self.action_num, size=(state.size()[0], 1))
		else:
			q_values = self.forward(state)
			action = q_values.argmax(dim=1, keepdim=True)

		return action
		# TODO: For test:
		# 	return action, q_values


class D3QN(nn.Module):
	def __init__(
		self,
		hidden_dims: List[int],
		explore_p: float,
		lr: float,
		env: Map,
		update_momentum: float,
		gamma: float,
		device: torch.device,
		random_seed: int,
		clip_grad_norm: float = 3.0,
		i2v_r: float = 2.0,
		output_r: float = 2.0,
		w_max: float = 6.4,
	):
		super().__init__()
		self.device = device
		self.q_net = DuelQNet(
			hidden_dims=hidden_dims,
			explore_p=explore_p,
			action_num=env.action_num,
			state_dim=env.observation_dim,
			r=i2v_r,
			output_r=output_r,
			w_max=w_max,
			w_min=-w_max,
		)
		self.q_net = self.q_net.to(device)
		self.q_target_net = deepcopy(self.q_net)
		self.lr = lr
		self.env = env
		self.update_momentum = min(1., max(0., update_momentum))
		self.gamma = min(1., max(0., gamma))
		self.action_dim = self.env.action_dim
		self.state_dim = self.env.observation_dim
		self.state_bot = self.env.ob_space.low
		self.state_top = self.env.ob_space.high
		print("state bot: ", self.state_bot)
		print("state top: ", self.state_top)
		self.last_state = self.env.restart()
		self.last_state = self.normalize_state(self.last_state)
		self.replay_buffer = ReplayBuffer(
			num_samplers=1,
			buffer_size=int(3e5),
			action_dim=env.action_dim,
			batch_size=64,
			max_length=1,
			observation_dim=env.observation_dim,
			padding_action=[0],
			init_states=self.last_state,
			device=self.device,
		)
		self.q_loss = nn.SmoothL1Loss(reduction="mean")
		self.q_optimizer = torch.optim.AdamW(
			params=self.q_net.parameters(),
			lr=self.lr,
			weight_decay=2e-2,
		)
		self.np_random = np.random.default_rng(seed=random_seed)
		self.clip_grad_norm = clip_grad_norm
		self.total_steps = 0

	def normalize_state(self, real_state: np.ndarray):
		r"""
		To range [0, 1]

		Args:
			real_state (np.ndarray): (observation_dim, )

		Returns:
			Normalized state (np.ndarray): (1, observation_dim)
		"""
		normalized_state = (real_state - self.state_bot) / (self.state_top - self.state_bot)
		normalized_state = normalized_state[np.newaxis, :]
		return normalized_state

	@staticmethod
	def get_episode_rewards(rewards: np.ndarray, terminals: np.ndarray):
		episode_rewards = []
		episode_lens = []

		reward_sum = None
		length = 0

		for sample_idx in range(rewards.shape[0]):
			for idx in range(rewards.shape[1]):
				if terminals[sample_idx, idx]:
					if reward_sum is not None:
						reward_sum += rewards[sample_idx, idx]
						episode_rewards.append(reward_sum)
						episode_lens.append(length)
					reward_sum = 0
					length = 0
				else:
					if reward_sum is None:
						reward_sum = 0
					reward_sum += rewards[sample_idx, idx]
					length += 1
		return episode_rewards, episode_lens

	def interact_with_env(self, interact_steps: int, random_mode: bool = False):
		states = np.zeros((self.replay_buffer.num_samplers, interact_steps, self.state_dim), dtype=float)
		actions = np.zeros((self.replay_buffer.num_samplers, interact_steps, self.action_dim), dtype=float)
		rewards = np.zeros((self.replay_buffer.num_samplers, interact_steps), dtype=float)
		terminals = np.zeros((self.replay_buffer.num_samplers, interact_steps), dtype=bool)

		current_state = self.last_state
		self.total_steps += interact_steps * self.replay_buffer.num_samplers

		for idx in range(interact_steps):
			current_state = torch.tensor(
				current_state,
				dtype=self.replay_buffer.sample_dtype,
				device=self.device,
			)
			if random_mode:
				action = self.np_random.integers(low=0, high=self.env.action_num, size=(1, ))
				# action = np.random.randint(low=0, high=self.env.action_num, size=(1, ))
			else:
				action = self.q_net.get_action(current_state).cpu().detach().squeeze(0).numpy()

			observation, reward, terminal = self.env.step(action)

			if terminal:
				observation = self.env.restart()

			current_state = self.normalize_state(observation)

			states[:, idx] = current_state
			actions[:, idx] = action[np.newaxis, :]
			rewards[:, idx] = np.array([reward, ])
			terminals[:, idx] = np.array([terminal, ])

		self.last_state = current_state
		self.replay_buffer.put(states=states, actions=actions, rewards=rewards, terminals=terminals)
		episode_rewards, episode_lens = self.get_episode_rewards(rewards=rewards, terminals=terminals)
		return episode_rewards, episode_lens

	def soft_update_q_net(self):
		r"""
		soft update the target Q network.
		"""
		with torch.no_grad():
			for name in self.q_net.state_dict().keys():
				self.q_target_net.state_dict()[name].copy_(
					self.update_momentum * self.q_net.state_dict()[name] + (1 - self.update_momentum) * self.q_target_net.state_dict()[name]
				)

	def optimizer_update(self, optimizer: torch.optim.Optimizer, obj: torch.Tensor):
		optimizer.zero_grad()
		obj.backward()
		clip_grad_norm_(parameters=optimizer.param_groups[0]["params"], max_norm=self.clip_grad_norm)
		optimizer.step()

	def double_q_objective(
		self,
		states: torch.Tensor,
		actions: torch.Tensor,
		rewards: torch.Tensor,
		terminals: torch.Tensor,
		next_states: torch.Tensor,
		show_inner: bool = False,
	) -> torch.Tensor:
		r"""
		Calculate the objective like the DQN.

		Args:
			states (torch.Tensor): (batch_size, state_dim), the states sampled from buffer.
			actions (torch.Tensor): (batch_size, action_dim), the corresponding actions sampled from buffer
			rewards (torch.Tensor): (batch_size, ), the corresponding rewards sampled from buffer
			terminals (torch.Tensor): (batch_size, ), the terminals sampled from buffer,
                indicating that whether the next state is the terminal of a trajectory.
			next_states(torch.Tensor): (batch_size, state_dim), the corresponding next states sampled from buffer.
			show_inner

		Returns:
			q_obj(torch.Tensor): the calculated critic objective.
		"""

		with torch.no_grad():
			# use the target Q net
			next_qs = self.q_net(next_states)
			next_a = next_qs.argmax(dim=1, keepdim=True)
			next_qs_target = self.q_target_net(next_states)
			next_q_target = torch.gather(next_qs_target, dim=1, index=next_a)
			q_labels = rewards + (1 - terminals) * self.gamma * next_q_target.squeeze(1)

		if show_inner:
			back_net = self.q_net.backbone_net
			val_net = self.q_net.val_net
			adv_net = self.q_net.adv_net
			with torch.no_grad():
				inner_state = back_net[0](states)
				inner_state = inner_state * self.q_net.scale
				w_max = back_net[0].weight.max()
				w_min = back_net[0].weight.min()
				b_max = back_net[0].bias.max()
				b_min = back_net[0].bias.min()
				inner_max = inner_state.max()
				inner_min = inner_state.min()
				print(">>> layer 1")
				print(f"\tw_max: {w_max}; w_min: {w_min}")
				print(f"\tb_max: {b_max}, b_min: {b_min}")
				print(f"\tinner_max / V: {inner_max}; inner_min / V: {inner_min}")

				inner_state = back_net[1](inner_state)
				print(f"\tactivate_max / V: {inner_state.max()}; activate_min / V: {inner_state.min()}")

				val = val_net(inner_state) * self.q_net.output_scale
				adv = adv_net(inner_state) * self.q_net.output_scale
				val_w_max, val_w_min = val_net.weight.max(), val_net.weight.min()
				val_b_max, val_b_min = val_net.bias.max(), val_net.bias.min()
				adv_w_max, adv_w_min = adv_net.weight.max(), adv_net.weight.min()
				adv_b_max, adv_b_min = adv_net.bias.max(), adv_net.bias.min()
				print(">>> layer 2")
				print(f"\tval_w_max: {val_w_max}; val_b_max: {val_b_max}; val_w_min: {val_w_min}; val_b_min: {val_b_min}")
				print(f"\tadv_w_max: {adv_w_max}; adv_b_max: {adv_b_max}; adv_w_min: {adv_w_min}; adv_b_min: {adv_b_min}")
				print(f"\tval_out_max: {val.max()}; adv_out_max: {adv.max()}; val_out_min: {val.min()}; adv_out_min: {adv.min()}")

		qs = self.q_net(states)

		if show_inner:
			print("output_max: ", qs.max().detach().item(), "output_min: ", qs.min().detach().item())

		q = torch.gather(qs, dim=1, index=actions.long()).squeeze(1)
		q_obj = self.q_loss(q, q_labels)
		return q_obj

	def update_network(self, show_inner: bool = False):
		states, actions, rewards, terminals, next_states = self.replay_buffer.get_frame_data()
		q_obj = self.double_q_objective(states, actions,rewards, terminals, next_states, show_inner=show_inner)
		self.optimizer_update(optimizer=self.q_optimizer, obj=q_obj)
		# TODO: clamp w
		self.q_net.clamp_w()

		self.soft_update_q_net()
		return q_obj.detach().cpu().item()

	def evaluate(self, eval_env: Map, max_steps: int, eval_episodic_num: int = None):
		torch.set_grad_enabled(False)
		observation = eval_env.restart()
		acc_reward = 0
		start_step = 0
		episodic_rewards = []
		episodic_len = []

		# TODO: For test
		# input_list = []
		# output_list = []

		for step_idx in range(1, max_steps + 1):
			# print(f"\n================================= Step {step_idx} =================================")
			state = self.normalize_state(real_state=observation)
			state = torch.tensor(state, dtype=self.replay_buffer.sample_dtype, device=self.device)

			action = self.q_net.get_action(state=state, enable_random=False)
			# TODO: For test
			# input_v = state.squeeze(0).detach().cpu().numpy() * self.q_net.input_scale
			# input_list.append(input_v)
			# action, net_output = self.q_net.get_action(state=state, enable_random=False)
			# output_list.append(net_output.squeeze(0).detach().cpu().numpy())

			action = action.detach().cpu().squeeze(0).numpy()
			# print("Before agent pos: ", eval_env.agent_x, eval_env.agent_y)
			# print("Move: (0: LEFT, 1: UP, 2: RIGHT, 3: DOWN)", action)
			observation, reward, terminal = eval_env.step(action=action)
			# print(f"reward: {reward}, terminal: {terminal}")
			acc_reward += reward
			if terminal:
				episodic_rewards.append(acc_reward)
				episodic_len.append(step_idx - start_step)
				acc_reward = 0
				start_step = step_idx
				observation = eval_env.restart()
			if eval_episodic_num and len(episodic_rewards) >= eval_episodic_num:
				break
		torch.set_grad_enabled(True)
		return episodic_rewards, episodic_len
		# TODO: For test
		# return episodic_rewards, episodic_len, input_list, output_list

