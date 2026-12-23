from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


from train.train import MODEL, tiny_load_val
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics import MeanSquaredError
import torchvision.transforms as transforms
from PIL import Image

from test.test import info, Himg, Wimg, H

import sklearn
import cv2

def applyPCA(x, ch = 1):

    c, h, w = x.shape

    features = x.permute(1,2,0).reshape(h*w, c).numpy()

    pca = sklearn.decomposition.PCA(n_components=ch)
    embed = pca.fit_transform(features)

    rgb = embed.reshape(h, w, ch)

    rgb = (rgb - rgb.min(axis=(0, 1))) / ( rgb.max(axis=(0, 1)) - rgb.min(axis=(0, 1)) + 1e-8)

    print('Explained variance:', pca.explained_variance_ratio_)

    return rgb


def rfft_mask_to_full_vis(m):
    # Отражаем частоты без дублирования нулевой частоты (индекс 0)
    # и частоты Найквиста (индекс -1, если w чётное)
    w = (m.shape[-1] - 1) * 2
    if w % 2 == 0:
        mirror = torch.flip(m[..., :, 1:-1], dims=[-1])
    else:
        mirror = torch.flip(m[..., :, 1:], dims=[-1])

    # Если маска симметрична по вертикали (вещественный сигнал),
    # отрицательные частоты по Y тоже нужно отразить (кроме DC-строки 0)
    mirror_y = torch.cat([mirror[..., :1, :], torch.flip(mirror[..., 1:, :], dims=[-2])], dim=-2)

    full_m = torch.cat([m, mirror_y], dim=-1)
    return torch.fft.fftshift(full_m, dim=(-2, -1))


masks = info

masks_pca = []

for m in masks:
    m = torch.abs(m).squeeze(0).cpu()

    m = rfft_mask_to_full_vis(m)
    m_pca = applyPCA(m)

    masks_pca.append(m_pca)



H = torch.log1p(torch.abs(H))
#H = torch.angle(H)


def visualizeSpecPCA(H, masks, name = 'АЧХ 32x32'):
    H = rfft_mask_to_full_vis(H).numpy()

    fig, ax = plt.subplots(2, 4)
    fig.suptitle(name)

    ax[0, 0].imshow(H)
    ax[0, 0].set_title('смаз')

    ax[0, 1].imshow(masks[0])
    ax[0, 1].set_title('down_0')

    ax[0, 2].imshow(masks[1])
    ax[0, 2].set_title('down_1')

    ax[0, 3].imshow(masks[2])
    ax[0, 3].set_title('down_2')

    ax[1, 0].imshow(masks[3])
    ax[1, 0].set_title('neck')

    ax[1, 1].imshow(masks[4])
    ax[1, 1].set_title('up_2')

    ax[1, 2].imshow(masks[5])
    ax[1, 2].set_title('up_1')

    ax[1, 3].imshow(masks[6])
    ax[1, 3].set_title('up_0')

    plt.show()

visualizeSpecPCA(H, masks_pca)


print(masks[0].shape, masks[0].type)

