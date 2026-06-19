import os

import torch

from main import HP, MODEL_DIR
from model import LSTMAE


def load_trained_model(device: str) -> LSTMAE:
    model = LSTMAE(**HP)
    state = torch.load(os.path.join(MODEL_DIR, "lstm_ae_best.pt"), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()
