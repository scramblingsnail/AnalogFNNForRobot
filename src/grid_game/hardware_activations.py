import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.autograd import Function
from typing import Tuple
from pathlib import Path
from src.grid_game.settings import DEFAULT_DEVICE, AMP_NEG_SUP, AMP_POS_SUP, V_REF


def interpolate(inputs: list, outputs: list, max_step: float):
	assert len(inputs) == len(outputs)

	inputs_min, inputs_max = min(inputs), max(inputs)
	delta_in = (inputs_max - inputs_min) / (len(inputs) - 1)

	point_num = int(np.ceil(delta_in / max_step))
	step = delta_in / point_num

	round_inputs = np.arange(inputs_min, inputs_max + delta_in / 2, delta_in)
	new_inputs = [round_inputs[0]]
	new_outputs = [outputs[0]]
	for start_idx in range(len(inputs) - 1):
		for inter_idx in range(1, point_num):
			new_inputs.append(round_inputs[start_idx] + inter_idx * step)

			delta_out = (outputs[start_idx + 1] - outputs[start_idx]) / point_num
			new_outputs.append(outputs[start_idx] + inter_idx * delta_out)

		new_inputs.append(round_inputs[start_idx + 1])
		new_outputs.append(outputs[start_idx + 1])

	return new_inputs, new_outputs


def read_data(data_path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	with open(data_path, "r") as data_f:
		lines = data_f.readlines()

	inputs = []
	outputs = []
	for line in lines[1:]:
		items = line.split()
		in_v = float(items[0])
		out_v = float(items[1])
		inputs.append(in_v)
		outputs.append(out_v)

	inputs, outputs = interpolate(inputs=inputs, outputs=outputs, max_step=1e-3)

	inputs = torch.tensor(inputs, dtype=torch.float, device=DEFAULT_DEVICE)

	# input_start = AMP_NEG_SUP
	# input_end = AMP_POS_SUP
	# input_interval = (input_end - input_start) / (len(outputs) - 1)
	# inputs = torch.arange(input_start, input_end + input_interval / 2, input_interval, device=DEFAULT_DEVICE)

	outputs = torch.tensor(outputs, dtype=torch.float, device=DEFAULT_DEVICE)

	out_min = torch.min(outputs)
	outputs -= out_min
	outputs = torch.clamp(outputs, AMP_NEG_SUP, AMP_POS_SUP)

	print("inputs size: ", inputs.size())
	print("output size: ", outputs.size())

	inputs_min, inputs_max = inputs.min().detach().cpu().item(), inputs.max().detach().cpu().item()
	delta_in = (inputs_max - inputs_min) / (inputs.shape[0] - 1)
	new_inputs = torch.arange(inputs_min, inputs_max + delta_in / 2, delta_in, device=DEFAULT_DEVICE)

	old_idx = torch.round(inputs / delta_in)
	new_idx = torch.round(new_inputs / delta_in)
	diff = (old_idx - new_idx).abs().sum()
	assert diff == 0

	diff_grad = torch.zeros_like(inputs)
	diff_grad[1:-1] = (outputs[2:] - outputs[:-2]) / delta_in
	print("Hardware data loaded.")
	return inputs, outputs, diff_grad


def read_b1500_data(data_path: str):
	with open(data_path, "r", encoding="utf-8") as data_f:
		lines = data_f.readlines()

	input_v = []
	output_v = []

	for line in lines:
		content = line.strip().split(",")
		if content[0] == "DataValue":
			input_v.append(float(content[1]))
			output_v.append(float(content[2]))
	inputs = torch.tensor(input_v[::5], dtype=torch.float, device=DEFAULT_DEVICE)
	outputs = torch.tensor(output_v[::5], dtype=torch.float, device=DEFAULT_DEVICE)
	outputs += V_REF
	outputs = torch.clamp(outputs, AMP_NEG_SUP, AMP_POS_SUP)

	delta_in = (inputs.max() - inputs.min()) / (inputs.shape[0] - 1)

	diff_grad = torch.zeros_like(inputs)
	diff_grad[1:-1] = (outputs[2:] - outputs[:-2]) / delta_in
	# plt.plot(inputs, outputs)
	# plt.plot(inputs, diff_grad)
	# plt.show()
	print("B1500 activation loaded.")
	return inputs, outputs, diff_grad


def hardware_forward(inputs: torch.Tensor, hardware_in: torch.Tensor, hardware_out: torch.Tensor):
	r"""
	Return the outputs according to the hardware activation.

	Args:
		inputs: E.g. (batch_size, hidden_size)
		hardware_in: E.g. (choice_num, )
		hardware_out: E.g. (choice_num, )

	Returns:
		Outputs: Same size as inputs.
	"""
	assert hardware_out.dim() == 1
	in_min, in_max = hardware_in.min(), hardware_in.max()
	delta_in = (in_max - in_min) / (hardware_in.shape[0] - 1)
	inputs_indices = torch.round((inputs - in_min) / delta_in).clamp(0, hardware_in.shape[0] - 1).long()

	choices_out = torch.broadcast_to(hardware_out, (*inputs.size(), hardware_out.size()[0]))
	outputs = torch.gather(choices_out, dim=-1, index=inputs_indices.unsqueeze(-1)).squeeze(-1)
	return outputs


def hardware_grad(inputs: torch.Tensor, hardware_in: torch.Tensor, diff_grad: torch.Tensor):
	r"""

	Args:
		inputs: E.g. (batch_size, hidden_size)
		hardware_in: E.g. (choice_num, )
		diff_grad: E.g. (choice_num, )

	Returns:

	"""
	assert diff_grad.dim() == 1
	in_min, in_max = hardware_in.min(), hardware_in.max()
	delta_in = (in_max - in_min) / (hardware_in.shape[0] - 1)
	inputs_indices = torch.round((inputs - in_min) / delta_in).clamp(0, hardware_in.shape[0] - 1).long()

	choices_grad = torch.broadcast_to(diff_grad, (*inputs.size(), diff_grad.size()[0]))
	grads = torch.gather(choices_grad, dim=-1, index=inputs_indices.unsqueeze(-1)).squeeze(-1)
	return grads


root = Path(__file__)
for idx in range(3):
	root = root.parent
root = str(root)

RELU_INPUTS, RELU_OUTPUTS, RELU_GRADS = read_b1500_data(data_path=rf"{root}/activation_data/b1500/relu_246.csv")
SIGMOID_INPUTS, SIGMOID_OUTPUTS, SIGMOID_GRADS = read_b1500_data(data_path=rf"{root}/activation_data/b1500/sigmoid_1237.csv")


class HardwareReLU(Function):
	@staticmethod
	def forward(ctx, inputs: torch.Tensor) -> torch.Tensor:
		outputs = hardware_forward(
			inputs=inputs,
			hardware_in=RELU_INPUTS,
			hardware_out=RELU_OUTPUTS,
		)
		ctx.save_for_backward(inputs)
		return outputs

	@staticmethod
	def backward(ctx, grad_outputs: torch.Tensor) -> torch.Tensor:
		inputs, = ctx.saved_tensors
		grads = hardware_grad(
			inputs=inputs,
			hardware_in=RELU_INPUTS,
			diff_grad=RELU_GRADS,
		)
		return grad_outputs * grads


class HardwareSigmoid(Function):
	@staticmethod
	def forward(ctx, inputs: torch.Tensor) -> torch.Tensor:
		outputs = hardware_forward(
			inputs=inputs,
			hardware_in=SIGMOID_INPUTS,
			hardware_out=SIGMOID_OUTPUTS,
		)
		ctx.save_for_backward(inputs)
		return outputs

	@staticmethod
	def backward(ctx, grad_outputs: torch.Tensor) -> torch.Tensor:
		inputs, = ctx.saved_tensors
		grads = hardware_grad(
			inputs=inputs,
			hardware_in=SIGMOID_INPUTS,
			diff_grad=SIGMOID_GRADS,
		)
		return grad_outputs * grads


class Sigmoid(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self, inputs):
		return HardwareSigmoid.apply(inputs)


# raw_inputs = torch.arange(-2.5, 2.5, 0.01)
# raw_inputs = raw_inputs.to(DEFAULT_DEVICE)
# outputs = hardware_forward(inputs=raw_inputs, hardware_in=RELU_INPUTS, hardware_out=RELU_OUTPUTS)
# grads = hardware_grad(inputs=raw_inputs, hardware_in=RELU_INPUTS, diff_grad=RELU_GRADS)
# plt.plot(raw_inputs.cpu().numpy(), outputs.cpu().numpy())
# plt.plot(raw_inputs.cpu().numpy(), grads.cpu().numpy())
# plt.savefig("../activate.png")
# plt.show()

# aa = torch.tensor([-2.5, 0, 0.5, 2], device=DEFAULT_DEVICE, requires_grad=True)
# bb = Sigmoid()(aa)
# ll = bb.sum()
# ll.backward()
# print(bb)
# print(aa.grad)

