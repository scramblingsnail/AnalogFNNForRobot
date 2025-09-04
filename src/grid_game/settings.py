import torch


DEFAULT_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

AMP_NEG_SUP = -2.44  # V
AMP_POS_SUP = 2.44   # V

MAX_COPY_SCALE = 255 / 8
MAX_OUTPUT_V = 1.2  # V

BIAS_V = 2.5 # V

V2I_SCALE = 2e-3 # uA/mV

V2I_SCALE_2 = 7.98e-3 # uA/mV

INPUT_SCALE = 2.5 # V / 1

PERCEPTION_INPUT_SCALE = 2.5 # 0.5 # V/ 1

V_REF = 0.591 # V
