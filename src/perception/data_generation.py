import torch
import torch.nn as nn
import numpy as np


from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Tuple


NONE = np.zeros((5, 5))

LEFT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 0, 0, 0],
		[1, 0, 1, 1, 1],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

UP_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 0, 1, 0],
		[1, 0, 1, 0, 1],
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

RIGHT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 0, 1, 0],
		[1, 1, 1, 0, 1],
		[0, 0, 0, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

DOWN_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
		[1, 0, 1, 0, 1],
		[0, 1, 0, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

COIN = np.array(
	[
		[0, 1, 1, 1, 0],
		[1, 0, 0, 0, 1],
		[1, 0, 0, 0, 1],
		[1, 0, 0, 0, 1],
		[0, 1, 1, 1, 0],
	]
)

HUMAN = np.array(
	[
		[0, 1, 1, 1, 0],
		[0, 1, 1, 1, 0],
		[0, 0, 1, 0, 0],
		[1, 1, 0, 1, 1],
		[0, 1, 0, 1, 0],
	]
)


ALL_ITEMS = [NONE, LEFT_ARROW, UP_ARROW, RIGHT_ARROW, DOWN_ARROW, COIN, HUMAN]


def _generate_noisy_image(
	raw_data: np.ndarray,
	data_num: int,
	noise_std: float,
	reduce_scale_std: float,
) -> np.ndarray:
	noise = np.random.randn(data_num, *raw_data.shape) * noise_std
	reduce_scale = np.random.randn(data_num, ) * reduce_scale_std
	reduce_scale = np.broadcast_to(reduce_scale[:, np.newaxis, np.newaxis], noise.shape)

	scaled = np.broadcast_to(raw_data[np.newaxis, :], noise.shape) * (1 - reduce_scale)
	noisy_data = scaled + noise

	noisy_data = np.abs(noisy_data)
	return noisy_data


def generate_noisy_data(
	category_data_num: int,
	noise_std: float,
	reduce_scale_std: float,
) -> Tuple[np.ndarray, np.ndarray]:

	data_list = []
	label_list = []
	for item_idx, raw_data in enumerate(ALL_ITEMS):
		noisy_data = _generate_noisy_image(
			raw_data=raw_data,
			data_num=category_data_num,
			noise_std=noise_std,
			reduce_scale_std=reduce_scale_std,
		)
		data_list.append(noisy_data)
		label_list += [item_idx for i in range(category_data_num)]

	generated_data = np.concatenate(data_list, axis=0)
	labels = np.array(label_list)
	return generated_data, labels


def generate_standard_data(
	category_data_num: int,
) -> Tuple[np.ndarray, np.ndarray]:

	data_list = []
	label_list = []
	for item_idx, raw_data in enumerate(ALL_ITEMS):
		st_data = np.broadcast_to(raw_data[np.newaxis, :], shape=(category_data_num, *raw_data.shape))
		data_list.append(st_data)
		label_list += [item_idx for i in range(category_data_num)]

	generated_data = np.concatenate(data_list, axis=0)
	labels = np.array(label_list)
	return generated_data, labels
