import torch
import torch.nn as nn

import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

from .arc_utils import LayerNorm2d, complexNorm, complexRELU, GaussianRingCanonicalMask, FrequencyMask, getPhaseOnlyImg

device = torch.device("cuda:0")

class FEATURE_EXTRACTOR(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 32,
                 num_layers: int = 1
                 ):
        super().__init__()

        self.layers = nn.Sequential(*[
            nn.Conv2d(
                in_channels if l == 0 else out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1
            )
            for l in range(num_layers)
        ])

    def forward(self, inp):
        return self.layers(inp)


class complexGate(nn.Module):
    def __init__(self, dim: int, expand_dim: float = 1):
        super().__init__()

        self.norm = complexNorm(dim)

        conv_dim = dim * 2 if expand_dim == 1 else int(dim * expand_dim * 2)

        self.proj = nn.Conv2d(in_channels=dim, out_channels=conv_dim, kernel_size=1, dtype=torch.complex64)

        self.act = complexRELU(dim, mode="mag_only")


    def forward(self, inp):
        residual = inp

        x = self.norm(inp)

        x1, x2 = self.proj(x).chunk(2, dim=1)

        x1 = self.act(x1)

        out = x1 * x2 + residual

        return out


class Gate(nn.Module):
    def __init__(self, dim: int, expand: int = None):
        super().__init__()
        self.norm = LayerNorm2d(dim)

        out_ch = 2 * dim * expand if expand is not None else 2 * dim
        assert out_ch % 2 == 0
        self.in_proj = nn.Conv2d(in_channels=dim, out_channels=out_ch, kernel_size=1)
        self.conv_3x3 = nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, groups=out_ch, padding=1)
        self.gelu = nn.GELU()
        self.out_proj = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1)

    def forward(self, inp):
        residual = inp

        x = self.norm(inp)
        x = self.in_proj(x)
        x1, x2 = self.conv_3x3(x).chunk(2, dim = 1)
        x1 = self.gelu(x1)
        x = self.out_proj(x1 * x2)
        return x + residual


class FreqAttention_Block(nn.Module):
    def __init__(self,
                 dim: int,
                 num_heads: int):
        super(FreqAttention_Block, self).__init__()
        self.num_heads = num_heads

        assert dim % num_heads == 0
        self.Ch = dim // num_heads

        self.norm = LayerNorm2d(dim)

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, dtype=torch.complex64)

        self.q_norm = complexNorm(dim)
        self.k_norm = complexNorm(dim)

        self.Gauss_init_mask = GaussianRingCanonicalMask(num_heads=num_heads, canonical_size=64)
        self.freq_mask = FrequencyMask(num_heads=num_heads)

        self.gate = complexGate(dim=dim)

    """
    def complex_init(self, h, H, W):
        mag = torch.ones(h, H, W, device=device)
        phase = torch.zeros(h, H, W, device=device)
        return torch.polar(mag,phase) # h, H, W~
    """

    def split_2_heads(self, x, num_heads: int):
        b, c, h, w = x.shape
        return x.view(b, c // num_heads, num_heads, h, w)

    def heads_2_channels(self, x):
        b, ch, num_heads, h, w = x.shape
        return x.view(b, ch * num_heads, h, w)

    def forward(self, inp):
        _, _, h, w = inp.shape

        residual = inp

        x = self.norm(inp)

        x_f = torch.fft.rfft2(x, norm='ortho') #B, C, H, W~

        qkv = self.qkv(x_f)

        q, k, v = qkv.chunk(3, dim=1)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = self.split_2_heads(q, self.num_heads)
        k = self.split_2_heads(k, self.num_heads)
        v = self.split_2_heads(v, self.num_heads)
        # B, Ch, h, H, W~

        W_mask = self.Gauss_init_mask(h, w)
        #W_v = self.freq_mask(h, w_)

        q = q * W_mask
        k = k * W_mask

        att = v * (q * torch.conj(k))

        att = self.heads_2_channels(att) # B, C, H, W~

        out_f = self.gate(att)

        out = torch.fft.irfft2(out_f, s = inp.shape[-2:], norm='ortho')

        return out + residual

class TRANSFORMER_BLOCK(nn.Module):
    def __init__(self,
                 dim: int,
                 num_blocks: int = 1,
                 mode: str = 'neck',
                 use_checkpoint: bool = True
                 ):
        super().__init__()
        assert mode in ('up', 'down', 'neck')

        blocks = []
        blocks.append(FreqAttention_Block(dim=dim, num_heads=3))

        for b in range(num_blocks - 1):
            blocks.append(Gate(dim=dim))

        self.blocks = nn.Sequential(*blocks)

        if mode == 'up':
            self.reduce = nn.Conv2d(dim * 2, dim, kernel_size=1)

        self.mode = mode
        self.dim = dim
        self.use_checkpoint = use_checkpoint

    def _run_blocks(self, x):
        # gradient checkpointing: recompute block internals during backward,

        # so only block-boundary activations are kept in memory.
        if self.use_checkpoint and self.training:
            return checkpoint_sequential(self.blocks, segments=len(self.blocks), input=x, use_reentrant=False)
        return self.blocks(x)

    def forward(self, x, skip = None):
        if self.mode == 'down':
            x = self.blocks(x)
            x = self._run_blocks(x)
            return x, x

        elif self.mode == 'up':
            assert skip is not None
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, skip.shape[-2:], mode='nearest')
            x = torch.cat((x, skip), dim=1)
            x = self.reduce(x)
            x = self.blocks(x)
            return self._run_blocks(x)

        elif self.mode == 'neck':
            x = self.blocks(x)
            return self._run_blocks(x)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        assert dim % 2 == 0
        self.unshuffle = nn.PixelUnshuffle(2)
        self.conv = nn.Conv2d(in_channels=dim*4, out_channels=dim * 2, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(self.unshuffle(x)) # 2C, H/2, W/2

class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        assert dim % 4 == 0
        self.shuffle = nn.PixelShuffle(2)
        self.conv = nn.Conv2d(in_channels=dim // 4, out_channels=dim // 2, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(self.shuffle(x)) # C/2, 2H, 2W



class FREQ_TRANS(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 3,
                 dim_ = 48,
                 num_layers: int = 4,
                 num_sub_blocks: tuple = (1,2,4),
                 num_neck_sub_blocks: tuple = (4,),
                 num_refinement_sub_blocks: int = 1
                 ):
        super().__init__()

        assert num_layers == len(num_sub_blocks) + 1
        assert num_layers > 2

        self.feature_extractor = FEATURE_EXTRACTOR(in_channels =in_channels * 2, out_channels= dim_, num_layers= 1)

        dims = [dim_ * (2**l) for l in range(num_layers)]

        """
        self.block_1_down = TRANSFORMER_BLOCK(dim=dims[0], num_blocks=1)
        self.down_1 = Downsample(dim=dims[0])

        self.block_2_down = TRANSFORMER_BLOCK(dim=dim*2, num_blocks=2)
        self.down_2 = TRANSFORMER_BLOCK(dim=dim*2)

        self.block_3_down = TRANSFORMER_BLOCK(dim=dim*4, num_blocks=1)
        self.down_3 = Downsample(dim=dim)

        self.block_2_down = TRANSFORMER_BLOCK(dim=dim * 2, num_blocks=2)
        self.down_2 = TRANSFORMER_BLOCK(dim=dim * 2)
        """
        #---------------------------------------------U-Net---------------------------------------------#

        down_blocks = []
        downs = []

        for dim, blocks in zip(dims[:-1], num_sub_blocks):
            down_blocks.append(TRANSFORMER_BLOCK(dim=dim, num_blocks=blocks, mode='down'))
            downs.append(Downsample(dim=dim))

        neck_blocks = []

        for blocks in num_neck_sub_blocks:
            neck_blocks.append(TRANSFORMER_BLOCK(dim=dims[-1], num_blocks=blocks, mode='neck'))

        up_blocks = []
        ups = []

        for dim, blocks in zip(dims[:-1][::-1], num_sub_blocks[::-1]):
            ups.append(Upsample(dim=dim * 2))
            up_blocks.append(TRANSFORMER_BLOCK(dim=dim, num_blocks=blocks, mode='up'))

        self.down_blocks = nn.ModuleList(down_blocks)
        self.downs = nn.ModuleList(downs)
        self.neck_blocks = nn.ModuleList(neck_blocks)
        self.up_blocks = nn.ModuleList(up_blocks)
        self.ups = nn.ModuleList(ups)

        #---------------------------------------------U-Net---------------------------------------------#

        self.refinement = TRANSFORMER_BLOCK(dim=dim_, num_blocks=num_refinement_sub_blocks)

        self.out_proj = nn.Conv2d(in_channels=dim_, out_channels=out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)


    def forward(self, inp):
        residual = inp

        x = torch.cat((inp, getPhaseOnlyImg(inp, True)), dim= 1) # 6, H, W

        x = self.feature_extractor(x)

        #---------------------------------------------U-Net---------------------------------------------#

        skips = []

        # Encoder
        for block, down in zip(self.down_blocks, self.downs):
            x, skip = block(x)
            skips.append(skip)
            x = down(x)

        # Bottleneck
        for block in self.neck_blocks:
            x = block(x)
        # Decoder
        for up, block, skip in zip(self.ups, self.up_blocks, skips[::-1]):
            x = up(x)
            x = block(x, skip)

        # ---------------------------------------------U-Net---------------------------------------------#

        x = self.refinement(x)

        x = self.out_proj(x)

        return x + residual