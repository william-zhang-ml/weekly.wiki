This code generates Matlab-compatible directories for the CIFAR10 dataset. The user can specify where to save image chips. The user can also choose to write out a certain number of images per class. This latter option is useful for when the user only needs a development dataset for plumbing checks versus a full training dataset.

```
import os
from pathlib import Path
from torchvision.datasets import CIFAR10
from tqdm.auto import tqdm


TARGET_DIR = Path('.')
TRUNCATE: int = None  # specify to write out just a subset
CIFAR10_SEM_LABELS = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

for sem in CIFAR10_SEM_LABELS:
    os.makedirs(TARGET_DIR / 'train' / f'{sem}', exist_ok=True)
    os.makedirs(TARGET_DIR / 'val' / f'{sem}', exist_ok=True)

for split in ['train', 'val']:
    try:
        data = CIFAR10(root=TARGET_DIR, train=(split == 'train'))
    except RuntimeError:
        data = CIFAR10(root=TARGET_DIR, train=(split == 'train'), download=True)

    for i_samp in tqdm(range(len(data)), leave=False):
        img, label = data[i_samp]
        sem = CIFAR10_SEM_LABELS[label]
        sem_subdir = TARGET_DIR / f'{split}' / f'{sem}'
        if TRUNCATE is None:
            img.save(sem_subdir / f'{i_samp:05d}.jpg')
        elif len(list(sem_subdir.glob('*.jpg'))) < TRUNCATE:
            img.save(sem_subdir / f'{i_samp:05d}.jpg')
```