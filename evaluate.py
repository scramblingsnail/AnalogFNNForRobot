import torch
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from src.grid_game.dqn import D3QN, DuelQNet
from src.grid_game.game import Map
from src.grid_game.settings import DEFAULT_DEVICE, MAX_COPY_SCALE


seed = 2024
torch.manual_seed(seed)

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
	output_r=2, # k
	w_max=MAX_COPY_SCALE / 10,
)

eval_max_step = 5000


def show_parameters(q_net: DuelQNet):
	param_dict = q_net.to_cell_weights()
	params_dir = f"./experiment/params"
	if not os.path.exists(params_dir):
		os.makedirs(params_dir)

	weight_1 = param_dict["backbone_w"].detach().cpu().numpy()
	bias_1 = param_dict["backbone_b"].detach().cpu().numpy()
	weight_2 = param_dict["adv_w"].detach().cpu().numpy()
	bias_2 = param_dict["adv_b"].detach().cpu().numpy()

	np.savetxt(rf"{params_dir}/plan_w_1.txt", weight_1, fmt="%d")
	np.savetxt(rf"{params_dir}/plan_b_1.txt", bias_1, fmt="%d")
	np.savetxt(rf"{params_dir}/plan_w_2.txt", weight_2, fmt="%d")
	np.savetxt(rf"{params_dir}/plan_b_2.txt", bias_2, fmt="%d")


if __name__ == "__main__":
	saved_q_net = torch.load(r"./checkpoint/12-23-13-17/QNet_step1380000_r99.pkl", map_location=DEFAULT_DEVICE)

	agent.q_net.load_from_checkpoint(q_net=saved_q_net)
	agent.q_net.quantize()

	print("input_scale", agent.q_net.input_scale)
	print("w_scale", agent.q_net.w_scale)
	print("output_scale", agent.q_net.output_scale)
	print("scale", agent.q_net.scale)
	print("output_unit", agent.q_net.output_unit)

	show_parameters(agent.q_net)

	# episodic_rewards, episodic_len  = agent.evaluate(
	# 	eval_env=eval_env,
	# 	max_steps=eval_max_step,
	# 	eval_episodic_num=1,
	# )

	# TODO: For test
	episodic_rewards, episodic_len, input_list, output_list = agent.evaluate(
		eval_env=eval_env,
		max_steps=eval_max_step,
		eval_episodic_num=500,
	)

	print(episodic_rewards)
	print(episodic_len)

	avg_reward = np.mean(episodic_rewards)
	max_reward, min_reward = np.max(episodic_rewards), np.min(episodic_rewards)
	avg_len = np.mean(episodic_len)
	print(f"Evaluate at {agent.total_steps}: --avg reward: {avg_reward}; --max reward: {max_reward} --min reward: {min_reward} --avg len {avg_len};")


	# # TODO: For test
	# inputs = np.vstack(input_list)
	# outputs = np.vstack(output_list)
	# inputs_path = r"./experiment/inputs_outputs/input_v.txt"
	# outputs_path = r"./experiment/inputs_outputs/output_v.txt"
	# np.savetxt(inputs_path, inputs)
	# np.savetxt(outputs_path, outputs)
	#
	# print(inputs)
	# print(outputs)
