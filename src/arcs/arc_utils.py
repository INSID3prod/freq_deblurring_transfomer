import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import transforms as T

import math

device = torch.device("cuda:0")

class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)

class complexNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = LayerNorm2d(2*dim)

    def forward(self, x):
        x_cat = torch.cat((torch.real(x), torch.imag(x)), dim=1)
        re, im = self.norm(x_cat).chunk(2, dim=1)
        return torch.complex(re, im)



class MagOnlyLayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.eps = eps

    def forward(self, z):
        # z: [B, C, H, W], dtype=complex64
        mag = z.abs()

        mag_norm = self.norm(mag)
        scale = mag_norm / (mag + self.eps)

        return z * scale

class complexRELU(nn.Module):
    def __init__(self, dim,
                 mode: str = None,
                 eps = 1e-6):
        super().__init__()

        assert mode in ('mag_only', None)

        if mode == 'mag_only':
            self.bias = nn.Parameter(torch.zeros(dim,1,1))
            self.eps = eps

        self.mode = mode

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.mode == 'mag_only':
            mag = torch.abs(z)
            phase = z / (mag + self.eps)
            return F.relu(mag + self.bias) * phase
        else:
            gelu_Re = F.relu(torch.real(z))
            gelu_Im = F.relu(torch.imag(z))
            return torch.complex(gelu_Re, gelu_Im)


class GaussianRingMask(nn.Module):
    def __init__(self, h, w, rad_init=0.1, sigma_init=0.05):
        super().__init__()

        self.rad = nn.Parameter(torch.tensor(float(rad_init)))
        self.log_sigma = nn.Parameter(
            torch.tensor(math.log(float(sigma_init)))
        )
        # cycles per pixel, а не FFT-bin indices
        fy = torch.fft.fftfreq(h).view(h, 1)
        fx = torch.fft.rfftfreq(w).view(1, w // 2 + 1)

        r = torch.sqrt(fy * fy + fx * fx)
        self.register_buffer("r", r)

    def forward(self):
        sigma = torch.exp(self.log_sigma)
        return torch.exp(-((self.r - self.rad) ** 2) / (2 * sigma**2))

class GaussianRingCanonicalMask(nn.Module):
    def __init__(
        self,
        num_heads: int,
        canonical_size: int = 64,
        init_radii=(0.10, 0.20, 0.30),
        init_sigma: float = 0.05,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.canonical_size = canonical_size

        # [heads, 1, 64, 64]
        self.canonical_mask = nn.Parameter(
            torch.zeros(num_heads, 1, canonical_size, canonical_size)
        )

        self._init_ring(init_radii, init_sigma)

    def _init_ring(self, radii, sigma):
        heads, _, size, _ = self.canonical_mask.shape

        # canonical frequency grid
        fy = torch.linspace(-0.5, 0.5, size)
        fx = torch.linspace(0.0, 0.5, size)

        fy, fx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(fy * fy + fx * fx)  # [size, size]

        radii = torch.tensor(
            radii[:heads], dtype=torch.float32
        ).view(-1, 1, 1)

        ring = torch.exp(
            -((r.unsqueeze(0) - radii) ** 2) / (2 * sigma**2)
        )  # [heads, size, size]

        self.canonical_mask.data.copy_(ring.unsqueeze(1))

    def forward(self, H: int, W: int, device=None):
        if device is None:
            device = self.canonical_mask.device

        heads = self.num_heads
        w2 = W // 2 + 1

        # физические частоты целевого rfft2-спектра
        fy = torch.fft.fftfreq(H, device=device)   # [H]
        fx = torch.fft.rfftfreq(W, device=device)  # [W2]

        # перевод частот в normalized grid_sample coordinates
        grid_y = 2.0 * fy          # fy / 0.5
        grid_x = 4.0 * fx - 1.0    # fx / 0.5 * 2 - 1

        grid_y = grid_y.view(1, H, 1).expand(heads, H, w2)
        grid_x = grid_x.view(1, 1, w2).expand(heads, H, w2)

        # grid_sample ожидает (x, y), а не (y, x)
        grid = torch.stack((grid_x, grid_y), dim=-1)  # [heads, H, W2, 2]

        mask = F.grid_sample(
            self.canonical_mask,  # [heads, 1, 64, 64]
            grid,                 # [heads, H, W2, 2]
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [heads, 1, H, W2]

        return mask.squeeze(1)  # [heads, H, W2]

class mask_of_Gaussians(nn.Module):
    def __init__(
        self,
        h: int,
        w: int,
        rads_init: tuple  = (20, 60, 100),
        sigmas_init: tuple  = (20, 20, 20),
        eps: float = 1e-2,
    ):
        super().__init__()
        assert len(rads_init) == len(sigmas_init)
        num_gaussians = len(rads_init)
        # Масштабируем частоты в пиксели, чтобы совпадали с rads_init=(20, 60, 100)
        fy = (torch.fft.fftfreq(h) * h).view(h, 1)
        fx = (torch.fft.rfftfreq(w) * w).view(1, w // 2 + 1)
        self.register_buffer("r", torch.sqrt(fy * fy + fx * fx))

        weights_init = torch.ones(num_gaussians) + torch.rand(num_gaussians) * eps

        # Присваиваем ИМЕННО nn.Parameter, изменяя форму ДО обёртки
        self.weights = nn.Parameter(weights_init.view(num_gaussians, 1, 1))
        self.rads = nn.Parameter(torch.tensor(rads_init, dtype=torch.float32).view(num_gaussians, 1, 1))
        self.sigmas = nn.Parameter(torch.tensor(sigmas_init, dtype=torch.float32).view(num_gaussians, 1, 1))

    def forward(self):
        gaussians = torch.exp(-((self.r - self.rads) ** 2) / (2 * self.sigmas ** 2))
        out = gaussians * torch.sigmoid(self.weights)
        return out


class FrequencyMask(nn.Module):
    """
    Обучаемая canonical frequency mask для rfft2-спектра.

    Хранит отклонение от identity:
        final_mask = 1 + sampled_mask

    При нулевой инициализации:
        final_mask = 1
    то есть Q и K не модифицируются.

    Выход:
        [num_heads, H, W // 2 + 1]
    """

    def __init__(
        self,
        num_heads: int,
        canonical_size: int = 64,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.canonical_size = canonical_size

        # Обучаемое отклонение от единичной маски.
        # [num_heads, 1, canonical_size, canonical_size]
        self.canonical_mask = nn.Parameter(
            torch.zeros(num_heads, 1, canonical_size, canonical_size)
        )

    def forward(self, H: int, W: int, device: torch.device | None = None) -> torch.Tensor:
        if device is None:
            device = self.canonical_mask.device

        w2 = W // 2 + 1

        # Физические частоты целевого rfft2-спектра.
        # fy: [-0.5, 0.5)
        # fx: [0, 0.5]
        fy = torch.fft.fftfreq(H, device=device)   # [H]
        fx = torch.fft.rfftfreq(W, device=device)  # [W2]

        # Переводим физические частоты в normalized coordinates [-1, 1].
        #
        # canonical mask концептуально покрывает:
        #   fy in [-0.5, 0.5]
        #   fx in [0, 0.5]
        #
        # grid_sample требует координаты [-1, 1].
        grid_y = 2.0 * fy           # fy / 0.5
        grid_x = 4.0 * fx - 1.0     # fx / 0.5 * 2 - 1

        grid_y = grid_y.view(1, H, 1).expand(self.num_heads, H, w2)
        grid_x = grid_x.view(1, 1, w2).expand(self.num_heads, H, w2)

        # grid_sample ожидает последнюю размерность в порядке (x, y).
        grid = torch.stack(
            (grid_x, grid_y),
            dim=-1,
        )  # [num_heads, H, W2, 2]

        sampled = F.grid_sample(
            self.canonical_mask,   # [num_heads, 1, canonical_size, canonical_size]
            grid,                  # [num_heads, H, W2, 2]
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [num_heads, 1, H, W2]

        # identity + обучаемое отклонение
        mask = 1.0 + sampled.squeeze(1)  # [num_heads, H, W2]

        return mask




def getPhaseOnlyImg(img: torch.Tensor, log: bool = True) -> torch.Tensor:
    img = T.Grayscale()(img)

    fft = torch.fft.rfft2(img, norm='ortho')
    phase = torch.angle(fft)

    spec = torch.exp(1j * phase)
    phase_img = torch.fft.irfft2(spec, s=img.shape[-2:], norm='ortho')
    phase_img = torch.abs(phase_img)

    if log:
        phase_img = torch.log1p(phase_img)
    return phase_img # 1, H, W // 2 + 1



class FreqParameterMask(nn.Module):
    def __init__(self,
                 dim: int,
                 size: int = 32,
                 mode: str = 'mag',
                 noise_init_eps: float = 1e-7
                 ):
        super().__init__()

        dims = (dim, size, size)

        if mode == 'complex':
            self.mag_parameter_mask = nn.Parameter(torch.zeros(*dims, dtype=torch.complex64) + torch.rand(*dims, dtype=torch.complex64) * noise_init_eps)
        else:
            self.mag_parameter_mask = nn.Parameter(torch.zeros(*dims) + torch.rand(*dims) * noise_init_eps)

        self.mode = mode

    def forward(self, h_img: int, w_img: int):
        device = self.mag_parameter_mask.device

        fx = torch.fft.rfftfreq(w_img, device=device) # 0, 0.5
        fy = torch.fft.fftfreq(h_img, device=device) # -0.5, 0.5

        fx = fx * 4.0 - 1.0
        fy = fy * 2.0

        grid_y, grid_x = torch.meshgrid(fy, fx, indexing='ij')

        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)


        if self.mode == 'complex':
            mask_Re = F.grid_sample(
                torch.real(self.mag_parameter_mask).unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False
            )

            mask_Im = F.grid_sample(
                torch.imag(self.mag_parameter_mask).unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False
            )
            mask = torch.complex(mask_Re, mask_Im)

        else:
            mask = F.grid_sample(
                self.mag_parameter_mask.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False
            )

        if self.mode == 'phase':
            return torch.exp(1j * mask)
        else:
            return 1.0 + mask