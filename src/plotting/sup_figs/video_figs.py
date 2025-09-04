import os
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


root = Path(__file__)
for i in range(4):
	root = root.parent


SYMBOL_DICT = {
	"Dark": 1/8, "Empty": 2/8, "Left": 3/8, "Up": 4/8, "Right": 5/8, "Down": 6/8, "Target": 1.,
}

font = {
	"family": "serif",
	"size": 12,
}


def read_trajectory(data_path: str) -> list:
	video_data_dir = root / r"experiment/video_trajectory"
	with open(data_path, "r") as data_f:
		content = data_f.readlines()

	memories = []

	for line in content:
		line_items = line.split()
		env_info = [SYMBOL_DICT.get(key) for key in line_items[:-4]]
		positions = [float(item) / 4 for item in line_items[-4:]]
		print(line_items)
		print(env_info)
		print(positions)

		memory_state = env_info + positions
		memories.append(memory_state)
	return memories


def plot_memory_frame(frame: list, img_path: str):
	fig, ax = plt.subplots(figsize=(12, 4))
	x_ticks = np.arange(1, 21, 1)
	y_ticks = np.arange(1/8, 1.1, 1/8)
	y_tick_labels = ["1/8", "2/8", "3/8", "4/8", "5/8", "6/8", "7/8", "1"]

	for idx, val in enumerate(frame):
		ax.bar(idx + 1, val, color="orange")

	ax.tick_params(direction="in")
	ax.set_xticks(x_ticks, fontdict=font, labels=[str(t) for t in x_ticks])
	ax.set_yticks(y_ticks, fontdict=font, labels=y_tick_labels)
	ax.set_xlim(0, 21)
	ax.set_ylim(0, 1.125)
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)

	plt.savefig(img_path, dpi=300)


def plot_trajectory_frames(trajectory_idx: int):
	data_path = str(root / rf"experiment/video_trajectory/trajectory_{trajectory_idx}.txt")
	img_dir = root / rf"images/video/trajectory_{trajectory_idx}"
	if not os.path.exists(str(img_dir)):
		os.makedirs(str(img_dir))

	memories = read_trajectory(data_path)
	for idx, frame in enumerate(memories):
		img_path = str(img_dir / rf"frame_{idx + 1}.svg")
		plot_memory_frame(frame=frame, img_path=img_path)


def plot_default_memory():
	img_path = root / rf"images/video/default_memory.svg"
	init_env_info = [
		"Empty", "Dark", "Dark", "Dark",
		"Dark", "Dark", "Dark", "Dark",
		"Dark", "Dark", "Dark", "Dark",
		"Dark", "Dark", "Dark", "Target",
	]
	env_frame = [SYMBOL_DICT[key] for key in init_env_info]
	init_frame = env_frame + [1/4, 1/4, 1, 1]
	plot_memory_frame(frame=init_frame, img_path=img_path)


if __name__ == "__main__":
	plot_default_memory()
	# for tr_idx in range(1, 11):
	# 	plot_trajectory_frames(tr_idx)
