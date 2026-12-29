"""PersonViT encoder interface for training and descriptor extraction."""

from torch import nn


class OriginalPersonViT(nn.Module):
    def __init__(self, official):
        super().__init__()
        self.official = official

    def forward(self, images):
        result = self.official(images)
        if self.training:
            logits, descriptor = result
            return {"global": descriptor, "logits": logits}
        return {"global": result}
