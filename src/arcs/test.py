import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as transforms

from PIL import Image

from utils import GaussianRingMask

device = torch.device("cuda:0")

img_path = r"C:\Users\User\Desktop\ya.png"

img = Image.open(img_path)
img_t = transforms.PILToTensor()(img)

h, w = 1080,1920

#mask = mask_of_Gaussians(h,w,tuple(h/(10/(i+1)) for i in range(3))  , tuple(h/(15/(i+1)) for i in range(3))).forward()

mask = GaussianRingMask(h, w).forward()

print(mask[0,0])

mask_img = transforms.ToPILImage()(mask)

mask_img.show()