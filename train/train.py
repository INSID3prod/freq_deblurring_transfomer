import os
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
import torch.utils.data as data
from torchvision.transforms import v2

from src.arcs.freq_transformer import FREQ_TRANS
from utils.losses import Charbonnier_Scharr

from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib.pyplot as plt


MODEL_NAME = 'complex_mask_32_experiment'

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

for path in (
    best_model_save_dir,
    checkpoint_save_dir,
    result_save_dir
):
    path.mkdir(parents=True, exist_ok=True)


checkpoint_path = checkpoint_save_dir / f'__checkpoint_{MODEL_NAME}.pt'

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, device=torch.device('cuda')):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and checkpoint['scheduler_state_dict'] is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']

    train_history = checkpoint["train_history"]
    val_history = checkpoint["val_history"]

    return start_epoch, best_val_loss, train_history, val_history

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    return generator
generator = set_seed(42)

crop_size = 200

train_transforms = v2.Compose([
    v2.ToImage(),
    #v2.RandomCrop((crop_size, crop_size)),
    v2.CenterCrop((crop_size,crop_size)),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.RandomChoice([
        v2.Identity(),
        v2.RandomRotation((90, 90)),
        v2.RandomRotation((180, 180)),
        v2.RandomRotation((270, 270)),
    ]),
    v2.ToDtype(torch.float32, scale=True),
])
val_transforms = v2.Compose([
    v2.ToImage(),
    # v2.RandomCrop((384, 384)),
    v2.CenterCrop((crop_size,crop_size)),
    v2.ToDtype(torch.float32, scale=True),
])



class Dataset(data.Dataset):
    def __init__(self, blur_path, sharp_path, transforms):
        self.blur_imgs = blur_path
        self.sharp_imgs = sharp_path
        if len(self.blur_imgs) != len(self.sharp_imgs):
            raise ValueError("wrong number of imgs")
        else:
            self.len = len(self.blur_imgs)
        self.transforms = transforms

    def __getitem__(self, index):
        blur_img = cv2.imread(self.blur_imgs[index])
        gt_img = cv2.imread(self.sharp_imgs[index])

        blur_img = cv2.cvtColor(blur_img, cv2.COLOR_BGR2RGB)  # [0,1]
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)  # [0,1]

        blur, gt = self.transforms(blur_img, gt_img)

        return blur, gt

    def __len__(self):
        return self.len


def split_dataset(x_path, y_path, split = [0.7, 0.15], check_names = False):
    x = sorted(os.path.join(x_path, i) for i in os.listdir(x_path))
    y = sorted(os.path.join(y_path, i) for i in os.listdir(y_path))

    #assert sum(split) == 1
    assert len(x) == len(y)

    if check_names:
        for x_, y_ in zip(x,y):
            if os.path.basename(x_) != os.path.basename(y_):
                raise ValueError(f"image titles are not the same,\n check images {x_} & {y_}")

    l = len(x)

    train_bound = int(split[0] * l)
    val_bound = int(train_bound + split[1] * l)

    dataset = {}

    x_train = x[: train_bound]
    y_train = y[: train_bound]

    x_val = x[train_bound : val_bound]
    y_val = y[train_bound : val_bound]

    x_test = x[val_bound :]
    y_test = y[val_bound :]

    dataset["train"] = {"x" : x_train, "y" : y_train}
    dataset["val"] = {"x" : x_val, "y" : y_val}
    dataset["test"] = {"x" : x_test, "y" : y_test}

    return dataset


"""
blur_images = sorted(os.path.join(blur_path, i) for i in os.listdir(blur_path))
sharp_images = sorted(os.path.join(sharp_path, i) for i in os.listdir(sharp_path))

tr_bound = int(0.7 * len(blur_images))
v_bound = int(tr_bound + 0.15 * len(blur_images))

train_blur = blur_images[:tr_bound]
train_sharp = sharp_images[:tr_bound]

val_blur = blur_images[tr_bound:v_bound]
val_sharp = sharp_images[tr_bound:v_bound]

test_blur = blur_images[v_bound:]
test_sharp = sharp_images[v_bound:]
"""

dataset = split_dataset(blur_path, sharp_path, split=[0.7, 0.15], check_names=True)

train_blur, train_sharp = dataset["train"]["x"], dataset["train"]["y"]
train_dataset = Dataset(train_blur, train_sharp, transforms=train_transforms)

val_blur, val_sharp = dataset["val"]["x"], dataset["val"]["y"]
val_dataset = Dataset(val_blur, val_sharp, transforms=val_transforms)

test_blur, test_sharp = dataset["test"]["x"], dataset["test"]["y"]
test_dataset = Dataset(test_blur, test_sharp, transforms=val_transforms)


tiny_dataset = Dataset(train_blur, train_sharp, transforms=train_transforms)
tiny_dataset = torch.utils.data.Subset(tiny_dataset, [0]*9)

tiny_dataset_val = Dataset(train_blur, train_sharp, transforms=val_transforms)
tiny_dataset_val = torch.utils.data.Subset(tiny_dataset_val, [0])

print(f"train: {len(train_dataset)} pics\n val: {len(val_dataset)} pics\n test: {len(test_dataset)} pics\n ")


#################
DEVICE = torch.device("cuda:0")

MODEL = FREQ_TRANS().to(DEVICE)

BATCH_SIZE = 3

EPOCHS = 340

LR = 0.0003

OPTIMIZER = torch.optim.Adam(
    params=MODEL.parameters(),
    lr=LR,
    betas=(0.9, 0.999),
    weight_decay=0 #1e-4
)

#################

train_load = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
val_load = DataLoader(val_dataset, batch_size=1, shuffle=False)
test_load = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

tiny_load = DataLoader(tiny_dataset, batch_size=BATCH_SIZE, shuffle=False)
tiny_load_val = DataLoader(tiny_dataset_val, batch_size=1, shuffle=False)


def train_and_val(train_load, val_load,
                  device=DEVICE,
                  model=MODEL,
                  epochs=EPOCHS,
                  optimizer=OPTIMIZER,
                  resume = False
                  ):

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs * len(train_load),
        eta_min=1e-5
    )

    if resume and checkpoint_path.exists():
        start_epoch, best_val_loss, train_history, val_history = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, device
        )
    else:
        start_epoch = 0
        best_val_loss = float('inf')
        train_history = []
        val_history = []

    print(f'{epochs * len(train_load)} grad descents training started')

    for epoch in range(start_epoch, epochs):
        model.train()
        print(f"\n______EPOCH: {epoch + 1}/{epochs}______")
        train_tqdm = tqdm(train_load, leave=True)
        mean_loss = 0
        for b, (blur, sharp) in enumerate(train_tqdm):
            blur = blur.to(device)
            sharp = sharp.to(device)

            pred, qks = model(blur)

            # sharp_mag, _ = fft_img(sharp, True)
            # loss = mix_loss(pred, sharp, pred_mag, sharp_mag, a = 0.7)
            # loss = Charbonnier(pred, sharp)
            loss = Charbonnier_Scharr(pred, sharp, a=0.7)

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            mean_loss += loss.item()
            current_mean = mean_loss / (b + 1)
            train_tqdm.set_description(f"TRAIN: current loss = {current_mean:.5f}")
        train_loss = mean_loss / len(train_load)
        train_history.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_tqdm = tqdm(val_load, leave=True)
            mean_loss = 0
            for b, (blur, sharp) in enumerate(val_tqdm):
                blur = blur.to(device)
                sharp = sharp.to(device)

                pred, qks_val = model(blur)

                # sharp_mag, _ = fft_img(sharp, True)
                # loss = mix_loss(pred, sharp, pred_mag, sharp_mag, a = 0.7)
                # loss = Charbonnier(pred, sharp)
                loss = Charbonnier_Scharr(pred, sharp, a=0.7)

                mean_loss += loss.item()
                current_loss = mean_loss / (b + 1)
                val_tqdm.set_description(f"VAL: current loss = {current_loss:.5f}")
            val_loss = mean_loss / len(val_load)
            val_history.append(val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_save_dir / (MODEL_NAME + f'_best.pt'))
                print('Best model saved!')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'best_val_loss' : best_val_loss,
                'train_history' : train_history,
                'val_history' : val_history
            }, checkpoint_path)

            if (epoch + 1) % 10 == 0:
                plot_learning_metrics(train_history, val_history, fig_name= f'{MODEL_NAME}_auto_save', show=False, checkpoint = True)
                print('metrics added to results')

    return train_history, val_history, qks_val

def plot_learning_metrics(
    train_history,
    val_history,
    fig_name='',
    show=True,
    checkpoint=False
):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.set_title("Loss")
    ax.plot(train_history, label='train')
    ax.plot(val_history, label='val')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid()

    save_dir = checkpoint_save_dir if checkpoint else result_save_dir
    fig.savefig(save_dir / f'learning_metrics_{fig_name}.png')

    if show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    train_history, val_history, qks_val = train_and_val(tiny_load, tiny_load_val)
    # train_history, val_history = train_and_val(train_load, val_load)

    plot_learning_metrics(train_history, val_history, fig_name= f'{MODEL_NAME}_final', show=True)