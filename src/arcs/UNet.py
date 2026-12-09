import torch
import torch.nn as nn

from utils import LayerNorm2d
from freq_restormer import TRANSFORMER_BLOCK

import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self,
                 BLOCK: type[nn.Module] = TRANSFORMER_BLOCK,
                 layers: int = 4,
                 in_channels: int = 3,
                 base_channels: int = 8,
                 out_channels: int = 3
                 ):
        super().__init__()
        assert layers > 2

        self.encoders = nn.Sequential()
        self.neck = nn.Sequential()
        self.decoders = nn.Sequential()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        self.encoders.append(BLOCK(in_channels, base_channels))
        self.decoders.append(BLOCK(base_channels * 2, base_channels))

        for l in range(layers - 2):
            ch = base_channels * 2 ** l
            self.encoders.append(BLOCK(ch, 2 * ch))
            self.decoders.append(BLOCK(4 * ch, 2 * ch))

        self.neck.append(BLOCK(ch * 2, ch * 4))
        self.dropout = nn.Dropout2d(p=0.1)

        for l in range(layers - 1):
            ch = base_channels * 2 ** l
            self.downs.append(nn.Sequential(
                nn.MaxPool2d(2, 2),
                LayerNorm2d(ch)
            ))
            self.ups.append(nn.Sequential(
                #nn.ConvTranspose2d(2 * ch, ch, (2, 2), stride=2),
                LayerNorm2d(ch)
            ))

        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x):
        input = x
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)

        x = self.neck(x)
        x = self.dropout(x)

        for up, skip, decoder in zip(self.ups[::-1], skips[::-1], self.decoders[::-1]):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, skip.shape[-2:], mode='nearest')
            x = torch.cat((x, skip), dim=1)
            x = decoder(x)

        return input + self.out_conv(x)