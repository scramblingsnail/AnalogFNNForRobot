import torch
import torch.nn as nn
from torch.autograd import Function


# class STE(Function):
# 	@staticmethod
# 	def forward(ctx, ):
#
#
# class DSQ(nn.Module):
# 	def __init__(self, ):


class STELinear(nn.Module):
	def __init__(self, in_features: int, out_features: int):
		super().__init__()
		self.linear = nn.Linear(in_features=in_features, out_features=out_features)

	@property
	def weight(self):
		return self.linear.weight

	@property
	def bias(self):
		return self.linear.bias

	def quantize(self):
		r"""


		Returns:

		"""


