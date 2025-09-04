import torch
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from src.grid_game.dqn import D3QN
from src.grid_game.game import Map
from src.grid_game.settings import DEFAULT_DEVICE, MAX_COPY_SCALE


# Random seed
seed = 1999
torch.manual_seed(seed)

# Env
game_env = Map(
	map_w=4,
	map_h=4,
	obstacle_prob=0,
	item_prob=0.5,
)

eval_env = Map(
	map_w=4,
	map_h=4,
	obstacle_prob=0,
	item_prob=0.5,
)

# Saving
current_time = time.strftime('%m-%d-%H-%M')
checkpoint_dir = f"./checkpoint/{current_time}"
if not os.path.exists(checkpoint_dir):
	os.makedirs(checkpoint_dir)

# Interact settings
explore_steps = 512
repeat_times = 1
random_explore_times = 16
total_train_steps = 5e6

eval_max_step = 5000
eval_per_step = int(2e4)

agent = D3QN(
	hidden_dims=[24, ], # [64, 32],
	explore_p=0.125,
	lr=1e-4,
	env=game_env,
	update_momentum=5e-3,
	gamma=0.99,
	device=DEFAULT_DEVICE,
	random_seed=seed,
	i2v_r=4.7, # k
	output_r=1, # k
	w_max=MAX_COPY_SCALE / 10,
)


def plot_status(steps, rewards, lens):
	train_log_path = r"./train_log.csv"
	log_info = np.stack([np.array(steps), np.array(rewards), np.array(lens)], axis=1)
	np.savetxt(train_log_path, log_info)
	plt.cla()
	plt.plot(steps, rewards, color="orange", label="Average reward")
	plt.plot(steps, lens, color="cyan", label="Average steps")
	plt.legend()
	plt.savefig("./train_status.svg")


def train():
	for random_idx in range(random_explore_times):
		with torch.no_grad():
			agent.interact_with_env(interact_steps=explore_steps, random_mode=True)

	eval_counter = 0
	plot_step = []
	plot_r = []
	plot_len = []
	max_reward = -100

	while True:
		# explore
		with torch.no_grad():
			agent.interact_with_env(interact_steps=explore_steps)

		update_times = agent.replay_buffer.add_data_num * repeat_times

		avg_loss = 0

		show_idx = np.random.randint(0, update_times)
		for idx in range(update_times):
			q_loss = agent.update_network(show_inner=idx==show_idx)
			avg_loss += q_loss / update_times

		print(f"Average q loss: {avg_loss}")

		if agent.total_steps > eval_per_step * eval_counter:
			plot_step.append(eval_per_step * eval_counter)
			eval_counter += 1
			episodic_rewards, episodic_len = agent.evaluate(
				eval_env=eval_env,
				max_steps=eval_max_step,
			)
			avg_reward = np.mean(episodic_rewards)
			avg_len = np.mean(episodic_len)
			plot_r.append(avg_reward)
			plot_len.append(avg_len)
			print(f"Evaluate at {agent.total_steps}: --avg reward: {avg_reward}; --avg len {avg_len};")
			plot_status(steps=plot_step, rewards=plot_r, lens=plot_len)

			if avg_reward > max_reward:
				max_reward = avg_reward
				checkpoint_path = os.path.join(
					checkpoint_dir,
					"QNet_step{:d}_r{:.0f}.pkl".format(eval_per_step * eval_counter, avg_reward)
				)
				torch.save(agent.q_net, checkpoint_path)


if __name__ == "__main__":
	train()
