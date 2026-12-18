# region imports and model architecture

import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SiameseNetwork(nn.Module):

    def __init__(self, embedding_size=128):

        super().__init__()

        self.backbone = models.resnet18(weights=None)

        self.backbone.fc = nn.Linear(
            self.backbone.fc.in_features,
            embedding_size
        )

    def forward(self, x):

        embedding = self.backbone(x)

        return F.normalize(embedding, p=2, dim=1)

# endregion
