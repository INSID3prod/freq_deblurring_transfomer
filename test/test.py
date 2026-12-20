
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


import matplotlib.pyplot as plt


from train.train import MODEL, tiny_load_val

import torchvision.transforms as transforms
from PIL import Image


MODEL_NAME = 'overfit200x200_fixed_crops'

PROJECT_ROOT = Path(__file__).resolve().parents[1]


if Path('/content/drive/MyDrive').exists():
    dataset_path = Path('/content/drive/MyDrive/gopro_deblur')
    output_path = Path('/content/drive/MyDrive/deblur_experiments')
else:
    dataset_path = Path(r'Z:\datasets\gopro_deblur')
    output_path = PROJECT_ROOT / 'experiments'

blur_path = dataset_path / 'blur' / 'images renamed'
sharp_path = dataset_path / 'sharp' / 'images renamed'

best_model_save_dir = output_path / 'best_models'
checkpoint_save_dir = output_path / 'checkpoints'
result_save_dir = output_path / 'results'

best_model_path = best_model_save_dir / (MODEL_NAME + f'_best.pt')

device=torch.device('cuda')

model = MODEL

state_dict = torch.load(best_model_path, map_location=device)
model.load_state_dict(state_dict)


with torch.no_grad():
    model.to(device)
    model.eval()

    x, target = tiny_load_val.dataset[0]

    x = x.to(device).unsqueeze(0)

    pred = model(x).cpu().squeeze(0)

    pred = transforms.ToPILImage()(pred)

    #x = transforms.ToPILImage()(x)

    x.show()

    pred.show()