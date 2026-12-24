import random, numpy as np, torch


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
