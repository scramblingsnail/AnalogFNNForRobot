import os
from src.perception.train import train


if __name__ == "__main__":
	train(checkpoint_path=fr"./checkpoint/try/perception_net.pkl")
