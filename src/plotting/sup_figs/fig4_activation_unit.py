import torch
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Colormap


root = Path(__file__)
for idx in range(4):
	root = root.parent


AMP_NEG_SUP = -2.44  # V
AMP_POS_SUP = 2.44   # V

V_REF = 0.591 # V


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
	inputs = torch.tensor(input_v[::5], dtype=torch.float)
	outputs = torch.tensor(output_v[::5], dtype=torch.float)
	outputs += V_REF
	outputs = torch.clamp(outputs, AMP_NEG_SUP, AMP_POS_SUP)

	i2v = 4.7 #k
	v2i = 2 # uA/V

	inputs = inputs / i2v # mA
	outputs = outputs * v2i # uA

	delta_in = (inputs.max() - inputs.min()) / (inputs.shape[0] - 1)

	diff_grad = torch.zeros_like(inputs)
	diff_grad[1:-1] = (outputs[2:] - outputs[:-2]) / delta_in
	# plt.plot(inputs, outputs)
	# plt.plot(inputs, diff_grad)
	# plt.show()
	print("B1500 activation loaded.")
	return inputs.numpy(), outputs.numpy(), diff_grad.numpy()


def plot_relu_236_data_v_to_v():
	activation_data_path = root / r"activation_data/b1500/relu_236.csv"
	activation_image_path = str(root / r"images/supplementary/relu_236_v2v.svg")
	activation_grad_image_path = str(root / r"images/supplementary/grad_relu_236_v2v.svg")

	v2i = 2  # uA/V
	i2v = 4.7 #k

	inputs, outputs, diff_grad = read_b1500_data(activation_data_path)
	inputs = inputs * i2v
	outputs = outputs / v2i
	diff_grad = diff_grad / v2i / i2v

	x_ticks = np.arange(-2.5, 2.51, 0.5)

	plt.plot(inputs, outputs)
	plt.xticks(x_ticks)
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlabel("Iin (mA)")
	plt.ylabel("Vout (V)")
	plt.xlim(-2.8, 2.8)
	plt.savefig(activation_image_path)

	plt.cla()
	plt.plot(inputs, diff_grad)
	plt.xticks(x_ticks)
	plt.xlabel("Iin (mA)")
	plt.ylabel("d_Vout / d_Iin (V/mA)")
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlim(-2.8, 2.8)
	plt.savefig(activation_grad_image_path)


def plot_tanh_1236_data_v_to_v():
	activation_data_path = root / r"activation_data/b1500/sigmoid_1236.csv"
	activation_image_path = str(root / r"images/supplementary/tanh_1236_v2v.svg")
	activation_grad_image_path = str(root / r"images/supplementary/grad_tanh_1236_v2v.svg")

	v2i = 2  # uA/V
	i2v = 4.7 #k

	inputs, outputs, diff_grad = read_b1500_data(activation_data_path)
	inputs = inputs * i2v
	outputs = outputs / v2i - V_REF
	diff_grad = diff_grad / v2i / i2v

	x_ticks = np.arange(-2.5, 2.51, 0.5)

	plt.plot(inputs, outputs)
	plt.xticks(x_ticks)
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlabel("Iin (mA)")
	plt.ylabel("Vout (V)")
	plt.xlim(-2.8, 2.8)
	plt.savefig(activation_image_path)

	plt.cla()
	plt.plot(inputs, diff_grad)
	plt.xticks(x_ticks)
	plt.xlabel("Iin (mA)")
	plt.ylabel("d_Vout / d_Iin (V/mA)")
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlim(-2.8, 2.8)
	plt.savefig(activation_grad_image_path)



def plot_relu_236_data():
	activation_data_path = root / r"activation_data/b1500/relu_236.csv"
	activation_image_path = str(root / r"images/supplementary/relu_236.svg")
	activation_grad_image_path = str(root / r"images/supplementary/grad_relu_236.svg")

	inputs, outputs, diff_grad = read_b1500_data(activation_data_path)

	x_ticks = np.arange(-0.6, 0.61, 0.1)

	plt.plot(inputs, outputs)
	plt.xticks(x_ticks)
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlabel("Iin (mA)")
	plt.ylabel("Iout (uA)")
	plt.xlim(-0.65, 0.65)
	plt.savefig(activation_image_path)

	plt.cla()
	plt.plot(inputs, diff_grad)
	plt.xticks(x_ticks)
	plt.xlabel("Iin (mA)")
	plt.ylabel("d_Iout / d_Iin (mA)")
	plt.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	plt.tick_params(axis="y", which='major', length=2, width=0.5, colors='black', direction='in')
	plt.xlim(-0.65, 0.65)
	plt.savefig(activation_grad_image_path)


if __name__ == "__main__":
	# plot_relu_236_data()
	# plot_relu_236_data_v_to_v()
	plot_tanh_1236_data_v_to_v()
