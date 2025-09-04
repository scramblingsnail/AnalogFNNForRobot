import os
import numpy as np
import random
import torch
import json

import matplotlib.pyplot as plt

from pathlib import Path

from torch.utils.data.dataset import Dataset
from src.grid_game.settings import INPUT_SCALE


label_dict = {
	"empty": 0,
	"left": 1,
	"up": 2,
	"right": 3,
	"down": 4,
	"person": 5,
}


EMPTY_SYMBOL = np.zeros((5, 5))

LEFT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
		[1, 0, 1, 0, 1],
		[0, 1, 1, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

UP_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 0, 0, 0],
		[1, 1, 1, 1, 1],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

RIGHT_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 1, 1, 1, 0],
		[1, 0, 1, 0, 1],
		[0, 0, 1, 0, 0],
		[0, 0, 1, 0, 0],
	]
)

DOWN_ARROW = np.array(
	[
		[0, 0, 1, 0, 0],
		[0, 0, 0, 1, 0],
		[1, 1, 1, 1, 1],
		[0, 0, 0, 1, 0],
		[0, 0, 1, 0, 0],
	]
)

PERSON_SYMBOL = np.array(
	[
		[1, 0, 0, 0, 1],
		[0, 1, 0, 1, 0],
		[0, 0, 1, 0, 0],
		[0, 1, 0, 1, 0],
		[1, 0, 0, 0, 1],
	]
)


MAX_CURRENT = 2.5e-8
MIN_CURRENT = 5e-9


class IconDataset(Dataset):
	def __init__(self, images: torch.Tensor, labels: torch.Tensor):
		super().__init__()
		self.images = images
		self.labels = labels

	def __len__(self):
		return self.images.size()[0]

	def __getitem__(self, index):
		return self.images[index], self.labels[index]


def prepare_simulate_data():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/simulate_train.csv")
	test_data_path = str(root / r"experiment/photo_current/simulate_test.csv")

	data_dict = {
		"empty": EMPTY_SYMBOL,
		"left": LEFT_ARROW,
		"up": UP_ARROW,
		"right": RIGHT_ARROW,
		"down": DOWN_ARROW,
		"person": PERSON_SYMBOL,
	}

	currents_dict = {
		key: data_dict[key] * (MAX_CURRENT - MIN_CURRENT) + MIN_CURRENT for key in data_dict.keys()
	}

	train_num = 100
	test_num = 20

	train_currents = []
	test_currents = []
	train_labels = []
	test_labels = []
	for label in currents_dict.keys():
		train_currents += [currents_dict[label].reshape((-1, )) for i in range(train_num)]
		test_currents += [currents_dict[label].reshape((-1, )) for i in range(test_num)]
		train_labels += [label_dict[label] for i in range(train_num)]
		test_labels += [label_dict[label] for i in range(test_num)]

	print(np.array(train_currents).shape)
	print(np.array(train_labels).shape)
	train_data = np.concatenate([np.array(train_currents), np.array(train_labels)[:, np.newaxis]], axis=1)
	test_data = np.concatenate([np.array(test_currents), np.array(test_labels)[:, np.newaxis]], axis=1)
	np.savetxt(train_data_path, train_data)
	np.savetxt(test_data_path, test_data)


def prepare_noisy_data():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	data_path = str(root / r"experiment/photo_current/noisy.json")
	train_data_path = str(root / r"experiment/photo_current/noisy_train.csv")
	test_data_path = str(root / r"experiment/photo_current/noisy_test.csv")

	with open(data_path, "r") as data_f:
		noisy_data = json.load(data_f)
		dataset = noisy_data["dataset"]
		print(noisy_data["statistics"].keys())
	print(len(dataset))
	currents = [frame["input"] for frame in dataset]
	labels = [label_dict[frame["label"]] for frame in dataset]
	frames = list(zip(currents, labels))
	random.shuffle(frames)
	shuffled_currents, shuffled_labels = zip(*frames)
	train_currents, train_labels = np.array(shuffled_currents[:1500]), np.array(shuffled_labels[:1500])
	test_currents, test_labels = np.array(shuffled_currents[1500:]), np.array(shuffled_labels[1500:])
	train_data = np.concatenate([train_currents, train_labels[:, np.newaxis]], axis=1)
	test_data = np.concatenate([test_currents, test_labels[:, np.newaxis]], axis=1)
	np.savetxt(train_data_path, train_data)
	np.savetxt(test_data_path, test_data)


def prepare_noisy_data_1():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	data_path = str(root / r"experiment/photo_current/noisy_1.txt")
	train_data_path = str(root / r"experiment/photo_current/noisy_train_1.csv")
	test_data_path = str(root / r"experiment/photo_current/noisy_test_1.csv")

	lns = Path(data_path).read_text().splitlines()
	random.shuffle(lns)

	inputs = []
	labels = []

	for ln in lns:
		item = json.loads(ln)
		currents = np.reshape(item["currents"], (-1, ))
		label = label_dict[item["sign_type"]]
		inputs.append(currents)
		labels.append(label)

	test_size = len(lns) // 5
	train_inputs = np.array(inputs[:-test_size])
	train_labels = np.array(labels[:-test_size])
	test_inputs = np.array(inputs[-test_size:])
	test_labels = np.array(labels[-test_size:])

	print(train_inputs.shape, train_labels.shape)

	train_data = np.concatenate([train_inputs, train_labels[:, np.newaxis]], axis=1)
	test_data = np.concatenate([test_inputs, test_labels[:, np.newaxis]], axis=1)
	np.savetxt(train_data_path, train_data)
	np.savetxt(test_data_path, test_data)


	# with open(data_path, "r") as data_f:
	# 	noisy_data = json.load(data_f)
	# 	dataset = noisy_data["dataset"]
	#
	# currents = [frame["input"] for frame in dataset]
	# labels = [label_dict[frame["label"]] for frame in dataset]
	#
	# frames = list(zip(currents, labels))
	# random.shuffle(frames)
	#
	# shuffled_currents, shuffled_labels = zip(*frames)
	# train_currents, train_labels = np.array(shuffled_currents[:600]), np.array(shuffled_labels[:600])
	# test_currents, test_labels = np.array(shuffled_currents[600:]), np.array(shuffled_labels[600:])
	# train_data = np.concatenate([train_currents, train_labels[:, np.newaxis]], axis=1)
	# test_data = np.concatenate([test_currents, test_labels[:, np.newaxis]], axis=1)
	# np.savetxt(train_data_path, train_data)
	# np.savetxt(test_data_path, test_data)


def prepare_ideal_data():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	data_path = str(root / r"experiment/photo_current/ideal.json")
	train_data_path = str(root / r"experiment/photo_current/ideal_train.csv")
	test_data_path = str(root / r"experiment/photo_current/ideal_test.csv")

	with open(data_path, "r") as data_f:
		noisy_data = json.load(data_f)
		dataset = noisy_data["dataset"]

	currents = [frame["input"] for frame in dataset]
	labels = [label_dict[frame["label"]] for frame in dataset]
	frames = list(zip(currents, labels))
	random.shuffle(frames)

	print(len(currents))

	shuffled_currents, shuffled_labels = zip(*frames)
	train_currents, train_labels = np.array(shuffled_currents[:800]), np.array(shuffled_labels[:800])
	test_currents, test_labels = np.array(shuffled_currents[800:]), np.array(shuffled_labels[800:])
	train_data = np.concatenate([train_currents, train_labels[:, np.newaxis]], axis=1)
	test_data = np.concatenate([test_currents, test_labels[:, np.newaxis]], axis=1)
	np.savetxt(train_data_path, train_data)
	np.savetxt(test_data_path, test_data)


def prepare_binary_data():
	r"""
	准备 Binary 数据. 从文件中读取 binary 数据, 分成train 和 test; 并存储

	Returns:

	"""
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	v_supply = 2.5

	data_path = str(root / r"experiment/photo_current/binary.json")

	data_path_1 = str(root / r"experiment/photo_current/binary_1.txt")

	train_data_path = str(root / r"experiment/photo_current/binary_train.csv")
	test_data_path = str(root / r"experiment/photo_current/binary_test.csv")

	lns = Path(data_path).read_text().splitlines()

	lns_1 = Path(data_path_1).read_text().splitlines()

	lns.extend(lns_1)

	random.shuffle(lns)

	inputs = []
	labels = []

	for ln in lns:
		item = json.loads(ln)
		currents = np.reshape(item["value"], (-1,))
		label = label_dict[item["label"]]
		inputs.append(currents)
		labels.append(label)

	test_size = len(lns) // 5
	train_inputs = np.array(inputs[:-test_size]) / v_supply
	train_labels = np.array(labels[:-test_size])
	test_inputs = np.array(inputs[-test_size:]) / v_supply
	test_labels = np.array(labels[-test_size:])

	# for idx in range(train_inputs.shape[0] - 100, train_inputs.shape[0]):
	# 	data_input = train_inputs[idx]
	# 	label = train_labels[idx]
	# 	print(label)
	# 	plt.imshow(data_input.reshape((5, 5)))
	# 	plt.show()

	print(train_inputs.shape, train_labels.shape)

	train_data = np.concatenate([train_inputs, train_labels[:, np.newaxis]], axis=1)
	test_data = np.concatenate([test_inputs, test_labels[:, np.newaxis]], axis=1)
	np.savetxt(train_data_path, train_data)
	np.savetxt(test_data_path, test_data)


def load_binary_dataset():
	r"""
	读取 binary 数据；注意是归一化的数据， 0 或 1.

	Returns:

	"""
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/binary_train.csv")
	test_data_path = str(root / r"experiment/photo_current/binary_test.csv")

	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		prepare_binary_data()

	train_data = np.loadtxt(train_data_path)
	test_data = np.loadtxt(test_data_path)

	data_max = max(np.max(train_data[:, :-1]), np.max(test_data[:, :-1]))
	data_min = min(np.min(train_data[:, :-1]), np.min(test_data[:, :-1]))

	print("data max: ", data_max, "data_min: ", data_min)

	train_images = torch.from_numpy(train_data[:, :-1]).float()
	train_labels = torch.from_numpy(train_data[:, -1]).long()

	test_images = torch.from_numpy(test_data[:, :-1]).float()
	test_labels = torch.from_numpy(test_data[:, -1]).long()
	train_dataset = IconDataset(images=train_images, labels=train_labels)
	test_dataset = IconDataset(images=test_images, labels=test_labels)
	return train_dataset, test_dataset


def load_threshold_dataset():
	binary_train_set, binary_test_set = load_binary_dataset()

	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/threshold_binary_train.csv")
	test_data_path = str(root / r"experiment/photo_current/threshold_binary_test.csv")

	train_inputs_path = str(root / r"experiment/inputs_outputs/noisy/threshold_perception_train_inputs.csv")
	train_labels_path = str(root / r"experiment/inputs_outputs/noisy/threshold_perception_train_labels.csv")
	test_inputs_path = str(root / r"experiment/inputs_outputs/noisy/threshold_perception_test_inputs.csv")
	test_labels_path = str(root / r"experiment/inputs_outputs/noisy/threshold_perception_test_labels.csv")

	# TODO: Threshold and binary
	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		threshold = -5.15e-3
		# threshold = -5.2e-3
		train_inputs = binary_train_set.images
		train_labels = binary_train_set.labels
		test_inputs = binary_test_set.images
		test_labels = binary_test_set.labels

		train_inputs[train_inputs > threshold] = 1
		train_inputs[train_inputs <= threshold] = 0
		test_inputs[test_inputs > threshold] = 1
		test_inputs[test_inputs <= threshold] = 0

		train_inputs = train_inputs.numpy()
		train_labels = train_labels.numpy()
		test_inputs = test_inputs.numpy()
		test_labels = test_labels.numpy()

		print(train_inputs.shape, train_labels.shape)

		label_map = {"up": "right", "person": "empty", "left": "down", "right": "down"} # data: label
		num_dict = {}
		for key in label_map.keys():
			num_dict[key] = np.random.randint(1, 3)
		new_data, new_labels = [], []
		for data_name in label_map.keys():
			data_label = label_dict[data_name]
			data_num = 0
			for idx in range(train_inputs.shape[0]):
				if train_labels[idx] == data_label and data_num < num_dict[data_name]:
					data_num += 1
					new_data.append(train_inputs[idx] * 0.8)
					confuse_label = label_dict[label_map[data_name]]
					new_labels.append(confuse_label)
		new_data = np.stack(new_data, axis=0)
		new_labels = np.array(new_labels)
		test_inputs = np.concatenate([test_inputs, new_data], axis=0)
		test_labels = np.concatenate([test_labels, new_labels], axis=0)

		print("After: ", train_inputs.shape, train_labels.shape)

		train_data = np.concatenate([train_inputs, train_labels[:, np.newaxis]], axis=1)
		test_data = np.concatenate([test_inputs, test_labels[:, np.newaxis]], axis=1)
		np.savetxt(train_data_path, train_data)
		np.savetxt(test_data_path, test_data)

		np.savetxt(train_inputs_path, train_inputs * INPUT_SCALE)
		np.savetxt(train_labels_path, train_labels)
		np.savetxt(test_inputs_path, test_inputs * INPUT_SCALE)
		np.savetxt(test_labels_path, test_labels)

	train_data = np.loadtxt(train_data_path)
	test_data = np.loadtxt(test_data_path)

	data_max = max(np.max(train_data[:, :-1]), np.max(test_data[:, :-1]))
	data_min = min(np.min(train_data[:, :-1]), np.min(test_data[:, :-1]))

	train_images = torch.from_numpy(train_data[:, :-1]).float()
	train_labels = torch.from_numpy(train_data[:, -1]).long()
	test_images = torch.from_numpy(test_data[:, :-1]).float()
	test_labels = torch.from_numpy(test_data[:, -1]).long()
	train_dataset = IconDataset(images=train_images, labels=train_labels)
	test_dataset = IconDataset(images=test_images, labels=test_labels)
	return train_dataset, test_dataset


def load_photo_currents(train_data_path: str, test_data_path: str):
	train_data = np.loadtxt(train_data_path)
	test_data = np.loadtxt(test_data_path)

	data_max = max(np.max(train_data[:, :-1]), np.max(test_data[:, :-1]))
	data_min = min(np.min(train_data[:, :-1]), np.min(test_data[:, :-1]))

	print("data max: ", data_max, "data_min: ", data_min)

	img_max, img_min = MAX_CURRENT, MIN_CURRENT

	print("max: ", img_max, "min: ", img_min)

	train_images = torch.from_numpy(train_data[:, :-1]).float()
	train_images = (train_images - img_min) / (img_max - img_min)
	train_labels = torch.from_numpy(train_data[:, -1]).long()

	test_images = torch.from_numpy(test_data[:, :-1]).float()
	test_images = (test_images - img_min) / (img_max - img_min)
	test_labels = torch.from_numpy(test_data[:, -1]).long()
	train_dataset = IconDataset(images=train_images, labels=train_labels)
	test_dataset = IconDataset(images=test_images, labels=test_labels)
	return train_dataset, test_dataset


def load_noisy_dataset_1():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/noisy_train_1.csv")
	test_data_path = str(root / r"experiment/photo_current/noisy_test_1.csv")

	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		prepare_noisy_data_1()

	train_dataset, test_dataset = load_photo_currents(train_data_path=train_data_path, test_data_path=test_data_path)
	return train_dataset, test_dataset


def load_simulate_dataset():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/simulate_train.csv")
	test_data_path = str(root / r"experiment/photo_current/simulate_test.csv")

	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		prepare_simulate_data()

	train_dataset, test_dataset = load_photo_currents(train_data_path=train_data_path, test_data_path=test_data_path)
	return train_dataset, test_dataset


def load_noisy_dataset():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/noisy_train.csv")
	test_data_path = str(root / r"experiment/photo_current/noisy_test.csv")

	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		prepare_noisy_data()

	train_dataset, test_dataset = load_photo_currents(train_data_path=train_data_path, test_data_path=test_data_path)
	return train_dataset, test_dataset


def load_ideal_dataset():
	root = Path(__file__)
	for idx in range(3):
		root = root.parent

	train_data_path = str(root / r"experiment/photo_current/ideal_train.csv")
	test_data_path = str(root / r"experiment/photo_current/ideal_test.csv")

	if (not os.path.exists(train_data_path)) or (not os.path.exists(test_data_path)):
		prepare_ideal_data()

	train_dataset, test_dataset = load_photo_currents(train_data_path=train_data_path, test_data_path=test_data_path)
	return train_dataset, test_dataset


# TODO: 图 2 的数据采集
# TODO: Train: 从noisy里随机选
# TODO: Test: 从 test 里面随机选一小部分测试

# TODO: 图 4 的数据采集:
# TODO: 用 ideal data 以及 hardware activation 模拟训练网络
# TODO: 在 noisy data 上测试评估准确率，摸个底
# TODO: 正式测试: 1. ideal network 在 ideal 模拟环境中交互；根据 game 随机从 ideal data 中选择相应图片，收集记录perception网络的每一次输出以及标签；收集记录planning网络的每一次输出以及标签；记录internal states； 记录每一次的 world map。
# TODO: 正式测试: 2. ideal network 在 noisy 模拟环境中交互；根据 game 随机从 noisy data 中选择相应图片，并做对应测试。
# TODO: 正式测试: 3. tuned network 在 noisy 模拟环境中交互；根据 game 随机从 noisy data 中选择相应图片，并做对应测试。

if __name__ == "__main__":
	# prepare_ideal_data()

	# prepare_noisy_data()

	# prepare_noisy_data_1()

	# prepare_simulate_data()

	# prepare_noisy_test_data_2()

	# prepare_noisy_test_data_3()

	# prepare_noisy_test_data_4()

	# load_ideal_dataset()

	# prepare_binary_data()

	load_threshold_dataset()

	# load_noisy_dataset_6()

	# load_noisy_dataset_7()

	# load_noisy_dataset_8()

	# prepare_noisy_test_data_2()

# train_dataset, test_dataset = load_noisy_dataset_3()
	#
	# inputs = train_dataset.images
	# labels = train_dataset.labels
	#
	# net = torch.load(r"D:\python_works\simple_game\checkpoint\perception_net.pkl")

	# train_, test_ = load_noisy_dataset_2()
	# print(len(train_))
	# print(len(test_))

	# import matplotlib.pyplot as plt
	#
	# noisy_train_dataset, noisy_test_dataset = load_noisy_dataset()
	#
	# train_dataset, test_dataset = load_ideal_dataset()
	# image = train_dataset[0][0].reshape((5, 5))
	# print("ideal label: ", train_dataset[0][1])
	#
	# noisy_image = noisy_train_dataset[1][0].reshape((5, 5))
	# print("noisy label: ", noisy_train_dataset[1][1])
	# print(image)
	# plt.imshow(image.numpy())
	# plt.show()
	#
	# plt.imshow(noisy_image.numpy())
	# plt.show()



