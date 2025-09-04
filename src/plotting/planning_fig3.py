import json
import os
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator


root = Path(__file__)
for i in range(3):
	root = root.parent

image_dir = root / r"images/planning_train"
if not os.path.exists(str(image_dir)):
	os.makedirs(str(image_dir))


def plot_planning_train():
	image_path = image_dir / r"reward_comparison.svg"
	train_log_path = root / r"experiment/planning_train/step_reward_len.csv"
	train_data = np.loadtxt(str(train_log_path))

	steps = train_data[:, 0]
	rewards = train_data[:, 1]

	plot_steps, plot_rewards = [], []

	for idx, step in enumerate(steps):
		if step < 1.75e6:
			plot_steps.append(step)
			plot_rewards.append(rewards[idx])

	fig, ax = plt.subplots(figsize=(6, 6))

	xminorLocator = MultipleLocator(0.05e6)
	yminorLocator = MultipleLocator(5)
	ax.xaxis.set_minor_locator(xminorLocator)
	ax.yaxis.set_minor_locator(yminorLocator)
	ax.plot(plot_steps, plot_rewards)

	ax.tick_params(axis="x", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="x", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='major', length=3, width=0.5, colors='black', direction='in')
	ax.tick_params(axis="y", which='minor', length=2, width=0.5, colors='black', direction='in')
	ax.set_ylim(-110, 110)
	ax.set_xlim(-0.1e6, 1.85e6)
	ax.set_ylabel('Average reward')
	ax.set_xlabel('Steps')

	plt.savefig(image_path)

	print(train_data.shape)


if __name__ == "__main__":
	plot_planning_train()
