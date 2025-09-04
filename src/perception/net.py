import torch
import torch.nn as nn

from src.grid_game.settings import MAX_COPY_SCALE, PERCEPTION_INPUT_SCALE, V2I_SCALE, V2I_SCALE_2, BIAS_V
from src.grid_game.hardware_activations import HardwareReLU

from typing import List


class RealReLU(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self, inputs):
		return HardwareReLU.apply(inputs)


class PerceiveNet(nn.Module):
	def __init__(
		self,
		hidden_dims: List[int],
		input_dim: int,
		output_dim: int,
		i2v_r: float = 0.2, # kOhm
		output_r: float = 1, # kOhm
		w_max: float = MAX_COPY_SCALE / 10,
		w_min: float = - MAX_COPY_SCALE / 10,
	):
		super().__init__()
		dims = [input_dim, *hidden_dims]
		layer_list = []
		for idx in range(len(dims) - 1):
			layer_list.extend(
				[
					nn.Linear(dims[idx], dims[idx + 1]),
					RealReLU(),
				]
			)
		self.out_net = nn.Sequential(
				nn.Linear(dims[-1], output_dim),
				nn.Softmax(dim=-1),
		)
		self.hidden_net = nn.Sequential(*layer_list)
		self.w_scale = MAX_COPY_SCALE / w_max
		self.input_scale = PERCEPTION_INPUT_SCALE
		self.output_unit = 20 # mV / 1
		self.scale = i2v_r * V2I_SCALE * self.w_scale * self.input_scale
		self.output_scale = V2I_SCALE_2 * output_r * self.w_scale * 1e3 / self.output_unit

		self.w_max = w_max
		self.w_min = w_min

	def quantize(self):
		copy_unit = MAX_COPY_SCALE / 255
		for layer in self.hidden_net:
			if isinstance(layer, nn.Linear):
				layer.weight.data = self._cell_weights(layer.weight.data) * copy_unit / self.w_scale
				layer.bias.data = self._cell_weights(layer.bias.data) * copy_unit / self.w_scale

		for layer in self.out_net:
			if isinstance(layer, nn.Linear):
				layer.weight.data = self._cell_weights(layer.weight.data) * copy_unit / self.w_scale
				layer.bias.data = self._cell_weights(layer.bias.data) * copy_unit / self.w_scale

	def clamp_w(self):
		with torch.no_grad():
			for layer in self.hidden_net:
				if isinstance(layer, nn.Linear):
					layer.weight.data = torch.clamp(layer.weight.data, self.w_min, self.w_max)
					layer.bias.data = torch.clamp(layer.bias.data, self.w_min, self.w_max)
			for layer in self.out_net:
				if isinstance(layer, nn.Linear):
					layer.weight.data = torch.clamp(layer.weight.data, self.w_min, self.w_max)
					layer.bias.data = torch.clamp(layer.bias.data, self.w_min, self.w_max)

	def _cell_weights(self, param_array: torch.Tensor):
		copy_unit = MAX_COPY_SCALE / 255
		real_w = param_array * self.w_scale
		cell_w = torch.round(real_w / copy_unit).clamp(-255, 255)
		return cell_w

	def to_cell_weights(self):
		r"""
		Transform to integers [-255, 255]

		Returns:

		"""
		w_1 = self._cell_weights(param_array=self.hidden_net[0].weight.data)
		# 由于 bias 固定是 2.5V, 而此处的bias计算时是 input_scale
		b_1 = self._cell_weights(param_array=self.hidden_net[0].bias.data / BIAS_V * self.input_scale)

		w_2 = self._cell_weights(param_array=self.out_net[0].weight.data)
		# 由于 bias 固定是 2.5V, 而此处的bias计算时是 1
		b_2 = self._cell_weights(param_array=self.out_net[0].bias.data / BIAS_V)
		cell_w_dict = {
			"w_1": w_1,
			"b_1": b_1,
			"w_2": w_2,
			"b_2": b_2,
		}
		return cell_w_dict

	def forward(self, inputs: torch.Tensor):
		r"""

		Args:
			inputs:

		Returns:

		"""
		hidden = self.hidden_net[0](inputs)
		hidden = hidden * self.scale

		hidden = self.hidden_net[1](hidden)

		output = self.out_net[0](hidden)

		output = output * self.output_scale

		output = self.out_net[1](output)

		return output





