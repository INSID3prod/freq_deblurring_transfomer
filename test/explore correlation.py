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

from test.test import fcorr, Himg, Wimg

import sklearn
import cv2

def visualizeSpec(fcorr: torch.Tensor):

    pass

def correlationProcessing(fcorr):

    sizes = []
    amps = []
    phases = []

    vars = {'[C, H, W]' : [], 'амплитудный спектр' : [], 'фазовый спектр' : [], 'корреляция' : []}
    means = {'[C, H, W]': [], 'амплитудный спектр': [], 'фазовый спектр': [], 'корреляция': []}

    for i, fc in enumerate(fcorr):
        fc = fc.squeeze(0).cpu()
        sizes.append(fc.shape)

        amps.append(torch.abs(fc))
        phases.append(torch.angle(fc))

        amps_pca = applyPCA(amps[i])
        plotPCA(amps_pca, 'амплитудный спектр')

        corr = torch.fft.irfft2(fc, (Himg, Wimg), norm='ortho')
        corr_pca = applyPCA(corr)
        plotPCA(corr_pca, 'корреляция')


        vars['[C, H, W]'].append(str(tuple(fc.shape)))
        vars['амплитудный спектр'].append(np.var(amps[i].numpy()))
        vars['фазовый спектр'].append(np.var(phases[i].numpy()))
        vars['корреляция'].append(np.var(corr.numpy()))

        means['[C, H, W]'].append(str(tuple(fc.shape)))
        means['амплитудный спектр'].append(np.mean(amps[i].numpy()))
        means['фазовый спектр'].append(np.mean(phases[i].numpy()))
        means['корреляция'].append(np.mean(corr.numpy()))

    dfVar = pd.DataFrame(vars)
    dfMean = pd.DataFrame(means)

    print(dfVar)
    print(dfMean)




def applyPCA(x, ch = 1):

    c, h, w = x.shape

    features = x.permute(1,2,0).reshape(h*w, c).numpy()

    pca = sklearn.decomposition.PCA(n_components=ch)
    embed = pca.fit_transform(features)

    rgb = embed.reshape(h, w, ch)

    rgb = (rgb - rgb.min(axis=(0, 1))) / ( rgb.max(axis=(0, 1)) - rgb.min(axis=(0, 1)) + 1e-8)

    print('Explained variance:', pca.explained_variance_ratio_)

    return rgb

def plotPCA(pc, name = ''):

    plt.imshow(pc)
    plt.title('PCA ' + name)
    plt.show()




correlationProcessing(fcorr)