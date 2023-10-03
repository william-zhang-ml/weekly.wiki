```
import geopandas as gpd
from geopy import distance
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from sklearn.cluster import AgglomerativeClustering

FIGSIZE = (12, 12)

# get lat, lon
lon = np.array([-50, -50, 70, 70])
lat = np.array([21, 22, 0, 1])
latlon = np.stack([lat, lon], axis=1)

# compute clusters
num_loc = len(lon)
dist = np.empty((num_loc, num_loc))
for row in range(num_loc):
    for col in range(num_loc):
        dist[row, col] = distance.geodesic(latlon[row], latlon[col]).km
clusterer = AgglomerativeClustering(
    n_clusters=None,
    metric='precomputed',
    compute_full_tree=True,
    linkage='single',
    distance_threshold=200,
    compute_distances=True
)
clusterer.fit(dist)

# plot
fig, axes = plt.subplots(figsize=FIGSIZE)
worldmap = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
worldmap.plot(color="lightgrey", ax=axes)  # map
axes.plot(lon, lat, '.')

for curr_label in np.unique(clusterer.labels_):
    curr_lat = lat[clusterer.labels_ == curr_label]
    curr_lon = lon[clusterer.labels_ == curr_label]
    latmin, latmax = curr_lat.min(), curr_lat.max()
    lonmin, lonmax = curr_lon.min(), curr_lon.max()
    latrange = max(latmax - latmin, 5)
    lonrange = max(lonmax - lonmin, 5)
    axes.add_patch(
        Rectangle(
            (lonmin - 1, latmin - 1),
            1.1 * lonrange,
            1.1 * latrange,
            fill=False
        )
    )

# final formatting
axes.grid()
axes.set_xlim([-100, 100])
axes.set_ylim([-20, 40])
fig.tight_layout()
```

```
from datetime import datetime
import os
from pathlib import Path
from mlxtend.evaluate import confusion_matrix
from mlxtend.plotting import plot_confusion_matrix
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision import models
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
import yaml


with open('./configs/dev.yaml', 'r') as file:
    CONFIG = yaml.safe_load(file)

# extract required config values
BATCH_SIZE = CONFIG['batch_size']
EPOCH_PER_CYCLE = CONFIG['epoch_per_cycle']
MODEL_NAME = CONFIG['model_name']
NUM_EPOCH = CONFIG['num_epoch']
LABEL_SMOOTHING = CONFIG['label_smoothing']

# extract optional config values
CHECKPOINT = CONFIG['checkpoint'] if 'checkpoint' in CONFIG else None

# make new output tag and sinks
TAG = datetime.now().strftime('%Y%m%d-%H%M%S')
OUTPUT_DIR = Path('./outputs/') / TAG
os.makedirs(OUTPUT_DIR)
with open(OUTPUT_DIR / 'config.yml', 'w') as file:
    yaml.safe_dump(CONFIG, file)
BOARD = SummaryWriter(log_dir=f'_tensorboard/{TAG}')


def get_model() -> nn.Module:
    model = getattr(models, MODEL_NAME)()
    model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def export_model(to_export: nn.Module, model_name: str = 'final') -> None:
    """"""
    torch.onnx.export(
        to_export,
        torch.rand(1, 1, 128, 128),
        OUTPUT_DIR / f'{model_name}.onnx',
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {
                0: 'batch',
                2: 'row',
                3: 'col'
            }
        }
    )


def export_confmat_fig(model: nn.Module, dataset: DataLoader, path: str):
    imgs, labels = next(iter(dataset))
    pred_labels = model(imgs).argmax(dim=1)
    confmat = confusion_matrix(labels, pred_labels)
    fig, _ = plot_confusion_matrix(confmat, figsize=(8, 8))
    fig.savefig(path)
    

# initialize training variables
dataset = MNIST('/Users/williamzhang/Data/', transform=transforms.ToTensor())
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)
criteria = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
model = get_model()
optimizer = optim.AdamW(model.parameters())
scheduler = optim.lr_scheduler.StepLR(optimizer, EPOCH_PER_CYCLE)
curr_epoch, step = 0, 0

# load state if starting from existing checkpoint
if CHECKPOINT is not None:
    checkpoint = torch.load(CHECKPOINT)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    curr_epoch = checkpoint['epoch'] + 1
    step = checkpoint['step'] + 1

# train
epochbar = tqdm(range(curr_epoch, NUM_EPOCH), initial=curr_epoch, total=NUM_EPOCH)
for i_epoch in epochbar:
    # main training loop
    batchbar = tqdm(loader, leave=True)
    for imgs, labels in batchbar:
        logits = model(imgs)
        pred_labels = logits.argmax(dim=1)
        loss = criteria(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()     
        BOARD.add_scalar('Loss/train', loss.item(), step)
        step += 1
        batchbar.set_postfix({
            'loss': f'{loss:.03f}',
            'acc': f'{100 * (pred_labels == labels).float().mean():.01f}'
        })
        batchbar.container.close()
        break
    scheduler.step()
        
    # save checkpoint
    torch.save(
        {
            'epoch': i_epoch,
            'step': step,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict()
        },
        OUTPUT_DIR / f'{i_epoch + 1:03d}.pt'
    )
    
# training teardown - export analysis products and ONNX weights
# model.eval()
export_confmat_fig(model, loader, OUTPUT_DIR / 'confusion-matrix.jpg')
export_model(model)

print('DONE!')
```