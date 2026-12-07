import torch
import torch.nn as nn

from config import FEATURE_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT


class GRUModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.gru = nn.GRU(
            input_size=FEATURE_DIM,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0
        )
        self.fc = nn.Linear(HIDDEN_SIZE, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])
