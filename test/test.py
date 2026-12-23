
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import numpy as np
import matplotlib.pyplot as plt


from train.train import MODEL, MODEL_NAME, tiny_load_val
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics import MeanSquaredError
import torchvision.transforms as transforms
from PIL import Image


#MODEL_NAME = 'mask_experiment'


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


total_params = sum(p.numel() for p in model.parameters())
print(f"Всего параметров: {total_params:,}")


with torch.no_grad():
    model.to(device)
    model.eval()

    x, target = tiny_load_val.dataset[0]

    Himg, Wimg = x.shape[-2:]

    x_gray = transforms.Grayscale()(x)
    target_gray = transforms.Grayscale()(target)

    H = (torch.fft.rfft2(x_gray, norm='ortho') / torch.fft.rfft2(target_gray, norm='ortho') + 1e-3).squeeze(0)

    xt = x.to(device).unsqueeze(0)
    pred, info = model(xt)

    pred = pred.squeeze(0).cpu()
    target = target.squeeze(0).cpu()


    mse = MeanSquaredError()(pred, target)
    psnr = PeakSignalNoiseRatio(data_range=1.0)(pred, target)
    res_str = f'MSE: {mse:.5f} | PSNR: {psnr:.2f} dB'
    print(res_str)

    x = np.asarray(transforms.ToPILImage()(x))
    target = np.asarray(transforms.ToPILImage()(target))
    pred = torch.clamp(pred,0,1)
    pred = np.asarray(transforms.ToPILImage()(pred))





def plot_res(x, y, pred, text = ''):
    fig, ax = plt.subplots(1,3, figsize=(15, 5))
    ax[0].imshow(x)
    ax[0].set_title('смаз')

    ax[1].imshow(y)
    ax[1].set_title('целевое изображение')

    ax[2].imshow(pred)
    ax[2].set_title('результат')

    fig.suptitle('результат работы алгоритма\n' + text)
    plt.show()


if __name__ == "__main__":
    plot_res(x, target, pred, res_str)