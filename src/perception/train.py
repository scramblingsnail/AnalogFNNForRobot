import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Tuple

from .dataset import (
	load_simulate_dataset,
	load_noisy_dataset,
	load_noisy_dataset_1,
	load_binary_dataset,
	load_ideal_dataset,
	load_threshold_dataset,
)
from .net import PerceiveNet


def load_data(batch_size: int = 64):
	# train_dataset, eval_dataset = load_simulate_dataset()
	# train_dataset, eval_dataset = load_ideal_dataset()
	train_dataset, eval_dataset = load_noisy_dataset_1()
	# train_dataset, eval_dataset = load_binary_dataset()
	# train_dataset, eval_dataset = load_threshold_dataset()

	test_dataset = eval_dataset

	train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
	test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
	eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=batch_size, shuffle=False)
	return train_dataloader, test_dataloader, eval_dataloader


def evaluate(model: PerceiveNet, test_dataloader: DataLoader, device: torch.device):
	correct_num = 0

	max_hidden_v = -1e3
	min_hidden_v = 1e3

	max_activate_v = -1e3
	min_activate_v = 1e3

	max_out_v = -1e5
	min_out_v = 1e5

	max_w_1 = model.hidden_net[0].weight.data.max()
	min_w_1 = model.hidden_net[0].weight.data.min()

	max_w_2 = model.out_net[0].weight.data.max()
	min_w_2 = model.out_net[0].weight.data.min()

	print("Max weight 1: ", max_w_1, "Min weight 1: ", min_w_1)
	print("Max weight 2: ", max_w_2, "Min weight 2: ", min_w_2)

	with torch.no_grad():
		for images, labels in test_dataloader:
			images, labels = images.to(device), labels.to(device)
			hidden = model.hidden_net[0](images)
			hidden = hidden * model.scale

			max_hidden, min_hidden = torch.max(hidden).cpu().item(), torch.min(hidden).cpu().item()
			max_hidden_v = max(max_hidden_v, max_hidden)
			min_hidden_v = min(min_hidden_v, min_hidden)

			hidden = model.hidden_net[1](hidden)
			max_activate, min_activate = torch.max(hidden).cpu().item(), torch.min(hidden).cpu().item()
			max_activate_v = max(max_activate_v, max_activate)
			min_activate_v = min(min_activate_v, min_activate)

			output = model.out_net[0](hidden)
			output = output * model.output_scale * model.output_unit
			max_out, min_out = torch.max(output).cpu().item(), torch.min(output).cpu().item()
			max_out_v = max(max_out_v, max_out)
			min_out_v = min(min_out_v, min_out)

			output = model.out_net[1](output)
			predict = output.argmax(dim=1)
			correct_num += torch.eq(predict, labels).sum().detach().item()

		acc = correct_num / len(test_dataloader.dataset)

		print("Max hidden Voltage (V): ", max_hidden_v, "Min hidden Voltage (V): ", min_hidden_v)
		print("Max activate Voltage (V): ", max_activate_v, "Min activate Voltage (V): ", min_activate_v)
		print("Max output Voltage (mV): ", max_out_v, "Min output Voltage (mV): ", min_out_v)
		print("Test Acc: ", acc)
	return acc


def train(checkpoint_path: str):
	train_dataloader, test_dataloader, eval_dataloader = load_data()
	epoch_num = 100
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	perception_net = PerceiveNet(
		hidden_dims=[8, ],
		input_dim=25,
		output_dim=6,
		i2v_r=4.7,
	)
	optimizer = torch.optim.Adam(
		params=perception_net.parameters(),
		lr=1e-2,
	)
	lr_scheduler = ReduceLROnPlateau(
		optimizer=optimizer,
		mode="min",
		factor=0.5,
		patience=200,
		min_lr=1e-7,
		threshold=1e-3,
	)
	loss_func = nn.CrossEntropyLoss()

	min_loss = 10.

	loss_list = []
	acc_list = []

	batch_loss_list = []

	for epoch_idx in range(epoch_num):
		correct_num = 0
		avg_loss = 0

		for images, labels in train_dataloader:
			images, labels = images.to(device), labels.to(device)
			outputs = perception_net.forward(images)

			predict = outputs.argmax(dim=1)

			loss = loss_func.forward(input=outputs, target=labels)
			optimizer.zero_grad()
			loss.backward()

			optimizer.step()
			perception_net.clamp_w()

			correct_num += torch.eq(predict, labels).sum().detach().item()
			batch_loss = loss.detach().item()
			avg_loss += batch_loss
			batch_loss_list.append(batch_loss)

		acc = correct_num / len(train_dataloader.dataset)
		avg_loss /= len(train_dataloader)
		lr_scheduler.step(avg_loss)

		loss_list.append(avg_loss)

		if avg_loss < min_loss:
			min_loss = avg_loss
			torch.save(perception_net, checkpoint_path)

		current_lr = optimizer.param_groups[0]["lr"]
		print(f"Acc: {acc}, loss: {avg_loss}, lr: {current_lr}")
		evaluate(model=perception_net, test_dataloader=eval_dataloader, device=device)
		print("Test on noisy data:")
		test_acc = evaluate(model=perception_net, test_dataloader=test_dataloader, device=device)

		acc_list.append(test_acc)

	perception_net.quantize()
	print("Quantized ...")
	evaluate(model=perception_net, test_dataloader=test_dataloader, device=device)

	# plt.plot(batch_loss_list)
	# plt.show()
	#
	# plt.plot(loss_list)
	# plt.show()
	#
	# plt.plot(acc_list)
	# plt.ylabel("Test Acc")
	# plt.show()

