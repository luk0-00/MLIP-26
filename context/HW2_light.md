<!-- Light copy of HW_2/Assignment_2.ipynb: code, markdown and printed output only; figures and progress bars removed. -->

# Assignment II – Convolutional Neural Networks

Welcome to assignment 2! In this notebook we will help with some parts of the code and the rest is for you to fill in. If you find any errors, or have any feedback, please contact `joelwall@kth.se` or `mats.persson@mi.physics.kth.se`.

In this assignment, we will classify images into three classes. There are five image data sets to choose from, namely:
1. `histopathology` – microscope images of lung tissue (benign, adenocarcinoma, squamous cell carcinoma), RGB,
2. `galaxies` – telescope images of galaxies (spiral, merging, disturbed), RGB,
3. `brain-stroke` – head CT scans (normal, ischemia, bleeding), grayscale,
4. `gravity-wave` – time-frequency spectrograms of LIGO detector glitches (blip, scattered light, whistle), grayscale,
5. `lhc-jets` – simulated particle jets from LHC collisions (gluon, W boson, top quark), grayscale.

All images are 128×128 pixels and each data set is split into a training, validation and test set. Each data set folder contains a `README` with more information about the images and where they come from. Note that `gravity-wave` is smaller than the others (208 training images per class instead of 700).

The goal is to train different classification models in order to achieve high accuracy on the test data set associated to your category of images. First we will perform classification on some hand-crafted features extracted from the image, then we will continue with convolutional neural networks that can automatically learn important features in the images in order to (hopefully!) yield higher classification accuracy.

The exercises are described in the assignment sheet, and the section headers below refer to the exercise numbers there. Code you need to write is marked with `TODO`, and variables you need to define are set to `None`. Answer the questions in your report.

<!-- cell 1 -->
```python
import os, zipfile, urllib.request
import random
import numpy as np
from tqdm import tqdm
from PIL import Image

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, adjusted_rand_score


import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

SEED = 42
def set_seed(seed=SEED):
    """Seed Python, NumPy and PyTorch so results are reproducible.
    Call it again right before creating/training a model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA

set_seed()
```

<!-- cell 2 -->
```python
 #print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

# Setup dataset class
When dealing with more complex datasets, it is recommended to use a custom PyTorch Dataset class to manage your data. This approach allows you to neatly organize how data are loaded, preprocessed, and accessed during training. A dataset class must implement two essential methods:

- `__len__()` — returns the total number of samples in the dataset, and

- `__getitem__(index)` — defines how a single data sample (and its label) is retrieved when the dataset is indexed or iterated over in a training loop.

<!-- cell 4 -->
```python
class FullImageDataset(Dataset):
    """
    Loads all images from train/val/test directories into memory.
    Directory structure must be:
        root_dir/train/<class_name>/
        root_dir/val/<class_name>/
        root_dir/test/<class_name>/
    Each item is (image, label), where label is an integer class index.
    """

    def __init__(self, root_dir, split='train', transform=None, grayscale=False):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform

        # Class names (sorted for consistent label indices)
        self.class_names = sorted([
            d for d in os.listdir(self.root_dir)
            if os.path.isdir(os.path.join(self.root_dir, d))
        ])
        self.num_classes = len(self.class_names)

        self.images, self.labels = [], []
        print(f"Loading {split} data from {self.root_dir} ...")

        for label_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.root_dir, class_name)
            for fname in tqdm(sorted(os.listdir(class_dir)), desc=f"{class_name}"):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    path = os.path.join(class_dir, fname)
                    img = Image.open(path)
                    img = img.convert('L' if grayscale else 'RGB')
                    self.images.append(img)
                    self.labels.append(label_idx)

        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = int(self.labels[idx])

        if self.transform:
            img = self.transform(img)

        return img, label
```

# Load datasets

First we load the training data without any transform and use it to compute the mean and std needed to normalize the images. We then attach the normalizing transform to the training set and load the validation and test sets with the same transform (always using the *training* statistics). The transform is only applied when the CNN reads the data through `__getitem__`; the hand-crafted features below use the raw images.

<!-- cell 6 -->
```python
repo_name = "MLIP-26"
repo_url = f"https://github.com/luk0-00/{repo_name}.git"

if not os.path.exists(repo_name):
    print(f"Cloning {repo_name}...")
    !git clone {repo_url}
else:
    print(f"'{repo_name}' already exists. Pulling latest changes...")
    !git -C {repo_name} pull

```

Output:
```text
'MLIP-26' already exists. Pulling latest changes...
remote: Enumerating objects: 7, done.
remote: Counting objects: 100% (7/7), done.
remote: Compressing objects: 100% (2/2), done.
remote: Total 4 (delta 2), reused 4 (delta 2), pack-reused 0 (from 0)
Unpacking objects: 100% (4/4), 121.23 KiB | 298.00 KiB/s, done.
From https://github.com/luk0-00/MLIP-26
   1c27cba..0f8d642  main       -> origin/main
Updating 1c27cba..0f8d642
Fast-forward
 HW_2/Assignment_2.ipynb | 229 ++++++++++++++++++++++++++++--------------------
 1 file changed, 132 insertions(+), 97 deletions(-)
```

<!-- cell 7 -->
```python
dataset_name = "galaxies.zip"
zip_url = f"https://github.com/luk0-00/MLIP-26/releases/download/v1/{dataset_name}"
data_dir = "data"

def download(url, dest):
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc="Downloading") as bar:
        def hook(blocks, block_size, total_size):
            if total_size > 0:
                bar.total = total_size
            bar.update(blocks * block_size - bar.n)
        urllib.request.urlretrieve(url, dest, reporthook=hook)

if not os.path.exists(data_dir):
    download(zip_url, dataset_name)
    with zipfile.ZipFile(dataset_name) as z:
        for member in tqdm(z.infolist(), desc="Extracting", unit="file"):
            z.extract(member, data_dir)
    os.remove(dataset_name)
else:
    print("Dataset already present.")
```

Output:
```text
Dataset already present.
```

<!-- cell 8 -->
```python
data_root = data_dir+"/galaxies" # TODO: change to your chosen dataset
grayscale = False  # TODO: True for brain-stroke, gravity-wave and lhc-jets; False for histopathology and galaxies (RGB)

def compute_mean_std(pil_images):
    to_tensor = transforms.ToTensor()
    imgs_torch = torch.stack([to_tensor(img) for img in pil_images])
    mean = imgs_torch.mean(dim=[0, 2, 3])
    std  = imgs_torch.std(dim=[0, 2, 3])
    return mean, std

# Just load data without any transform to compute mean and std
train_data = FullImageDataset(data_root, 'train', transform=None, grayscale=grayscale)

mean, std = compute_mean_std(train_data.images)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean.tolist(), std.tolist())
])

print(f"Training data mean: {mean}")
print(f"Training data std:  {std}")
```

Output:
```text
Loading train data from data/galaxies/train ...
Training data mean: tensor([0.1690, 0.1637, 0.1603])
Training data std:  tensor([0.1299, 0.1190, 0.1155])
```

...attach the transform to the training set, and load the validation and test sets with the same transform

<!-- cell 10 -->
```python
train_data.transform = transform  # no need to reload the training images
val_data  = FullImageDataset(data_root, 'val', transform=transform, grayscale=grayscale)
test_data = FullImageDataset(data_root, 'test', transform=transform, grayscale=grayscale)

X_train, y_train = train_data.images, train_data.labels
X_val, y_val = val_data.images, val_data.labels
X_test, y_test = test_data.images, test_data.labels

print(f"Classes: {train_data.class_names}")
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

```

Output:
```text
Loading val data from data/galaxies/val ...
Loading test data from data/galaxies/test ...
Classes: ['disturbed', 'merging', 'spiral']
Train: 2100, Val: 450, Test: 450
```

<!-- cell 11 -->
```python
os.makedirs("./data/Vectorised", exist_ok=True) #makes sure there is an output folder for plots
```

## Look at the data (exercise 1a)
Before training any model, it is always a good idea to look at the data. Below we plot a few random examples of each class from the training set. What differences between the classes can you see by eye? Which classes do you think will be hardest to tell apart?

<!-- cell 13 -->
```python
# Plot a few random example images from each class in the training set
n_examples = 3
class_names = train_data.class_names
rng = np.random.default_rng(0)

fig, axes = plt.subplots(len(class_names), n_examples, figsize=(2 * n_examples, 2 * len(class_names)))
for row, name in enumerate(class_names):
    idx = rng.choice(np.where(train_data.labels == row)[0], n_examples, replace=False)
    for col, i in enumerate(idx):
        img = train_data.images[i]  # PIL image (before normalization)
        ax = axes[row, col]
        ax.imshow(img, cmap='gray' if img.mode == 'L' else None, vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
    axes[row, 0].set_ylabel(name, fontsize=11)

plt.suptitle(f"Example training images: {os.path.basename(data_root)}")
plt.tight_layout();
plt.savefig("./data/Vectorised/example_images.pdf", bbox_inches = 'tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# Hand-crafted Features (exercise 1a)
Select 3–5 simple, meaningful hand-crafted features and extract them from every image. Explain your choice in the report.

<!-- cell 15 -->
```python
def extract_features(X):
    """
    Compute simple features from each image.
    Returns an (N, D) array of features.
    """
    feats = []
    for img in tqdm(X):
        arr = np.asarray(img, dtype=np.float32)
        gray = arr if arr.ndim == 2 else arr.mean(axis=-1)  # grayscale images are already (H, W)
        mean_intensity = np.mean(gray)  # If you want, replace with a feature of your choice
        std_intensity = np.std(gray)  # TODO: implement the standard deviation, or replace with another feature of your choice

        # TODO: add your own features until you have 3-5. For example, you can
        gy, gx = np.gradient(gray) # use the mean absolute gradient (edge density) based on np.gradient()
        edge_density = np.mean(np.sqrt(gx**2 + gy**2))

        # Rotational asymmetry
        rot = np.rot90(gray, 2)
        asymmetry = np.abs(gray - rot).sum() / (2 * np.abs(gray).sum() + 1e-8)

        # Colour: blue / red
        color_ratio = arr[..., 2].mean() / (arr[..., 0].mean() + 1e-8)

        # Concentration: light in central r=10 px vs r=40 px
        h, w = gray.shape
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((yy - h/2)**2 + (xx - w/2)**2)
        concentration = gray[r < 10].sum() / (gray[r < 40].sum() + 1e-8)

        # Spatial spread
        g = gray - np.median(gray)          # remove sky background
        g = np.clip(g, 0, None)             # keep only light above background
        h, w = g.shape
        yy, xx = np.mgrid[:h, :w]
        tot = g.sum() + 1e-8
        cy, cx = (g * yy).sum() / tot, (g * xx).sum() / tot    # light-weighted centre
        radius = np.sqrt((g * ((yy - cy)**2 + (xx - cx)**2)).sum() / tot)

        # Ellipticity
        Iyy = (g * (yy - cy)**2).sum() / tot
        Ixx = (g * (xx - cx)**2).sum() / tot
        Ixy = (g * (yy - cy) * (xx - cx)).sum() / tot
        evals = np.linalg.eigvalsh([[Ixx, Ixy], [Ixy, Iyy]])
        ellipticity = 1 - np.sqrt(evals[0] / (evals[1] + 1e-8))   # 0 = round, 1 = line

        feats.append([mean_intensity, std_intensity,edge_density, asymmetry, color_ratio, concentration, radius, ellipticity])  # TODO: add your own features to this list
    return np.array(feats)

featlabels = np.array(['mean_intensity', 'std_intensity','edge_density', 'asymmetry', 'color_ratio', 'concentration', 'radius', 'ellipticity'])

print("Extracting features...")
X_train_feats = extract_features(X_train)
X_val_feats = extract_features(X_val)
X_test_feats = extract_features(X_test)

# Normalize features (important!)
scaler = StandardScaler()
X_train_feats = scaler.fit_transform(X_train_feats)
X_val_feats = scaler.transform(X_val_feats)
X_test_feats = scaler.transform(X_test_feats)
```

Output:
```text
Extracting features...
```

## Features selected
* **mean** mostly reflects exposure and distance, not the galaxy’s shape
* **std** measures how spread out the brightness values are (not where those pixels sit in the image, it ignores position completely)
* **edge density** (gradient) measures how much sharp structure the image has
* **asymmetry** picks up the irregular, multi-body structure of merging and disturbed galaxies,
* **colour** picks up the star-forming arms of spirals
* **concentration** separates compact nuclei from extended light.
* **radius** is the typical distance of the light from the galaxy’s centre, in pixels, so it measures how wide the galaxy is.
* **ellipticity** is a measure of anisotropy. 0 = round, 1 = line.

### Evaluating the features
Every feature is standardized, so its values are measured in standard deviations from the training-set average.

* **Class means**: for each feature, we average its value over the training images of each class. That gives three numbers per feature: disturbed, merging and spiral. A class mean of 0 means that class is average on the feature. A class mean of +0.5 means its galaxies are, on average, half a standard deviation above the overall average.

* **Spread**: the largest class mean minus the smallest. It shows how far apart the classes are on that feature. A spread near 0 means all classes look alike on that feature, so it can't tell them apart. A spread of 1 means the two most different classes are one standard deviation apart. We compute it on the training set only, so the validation and test sets play no part in choosing the features.



<!-- cell 18 -->
```python
def class_spread(X, y):
    """Largest minus smallest class mean of each (standardized) feature."""
    means = np.array([X[y == k].mean(0) for k in np.unique(y)])
    return means.max(0) - means.min(0)

# Class means of each standardized feature (rows: disturbed, merging, spiral)
class_means = np.array([X_train_feats[y_train == k].mean(0) for k in np.unique(y_train)])
print(featlabels)
print(np.round(class_means, 2))

spread = class_spread(X_train_feats, y_train)
print("\nSpread of class means (in std units):")
for i in spread.argsort()[::-1]:          # largest spread first
    print(f"  {featlabels[i]:<15} {spread[i]:.2f}")
print(f"\nLeast useful feature: {featlabels[spread.argmin()]}")
```

Output:
```text
['mean_intensity' 'std_intensity' 'edge_density' 'asymmetry' 'color_ratio'
 'concentration' 'radius' 'ellipticity']
[[-0.15 -0.27 -0.   -0.01  0.21  0.09  0.15 -0.06]
 [-0.22 -0.26  0.15  0.57 -0.58 -0.21  0.39  0.01]
 [ 0.38  0.52 -0.15 -0.56  0.37  0.11 -0.54  0.05]]
Spread of class means (in std units):
  asymmetry       1.13
  color_ratio     0.94
  radius          0.93
  std_intensity   0.79
  mean_intensity  0.60
  concentration   0.32
  edge_density    0.31
  ellipticity     0.10
Least useful feature: ellipticity
```

In the matrix above:

*   Each number is a feature’s class mean, in standard deviations from the overall mean, (because we applied StandardScaler)
*   "0" means the class is average on that feature, and ±0.5 means half a standard deviation above or below the average
* The rows are the classes "disturbed", "merging", "spiral" (alphabetical order of the class folders)


The list below is the "spread", in decreasing order.

E.g. for edge_intensity the minimum value is ≈-0.15 and the maximum value is ≈0.15, so the "descriptiveness" of this feature is quantified by a spread of ≈0.31

### Keeping the best features

We need to reduce the number of features to 5.

To do so, we compute the correlation matrix and the spread of each class.
We set a correlation threshold of 0.8, meaning that if any two features |correlation|>=0.8, we shall drop the one with the least spread.
This way we dropped **mean** in favor of **std**.

Once no pair of features is correlated above the threshold, we start dropping the features with the smallest spreads until we have 5 features remaining.
**Ellipticity** and **Edge Density** got dropped this way.

<!-- cell 21 -->
```python
CORR_THRESHOLD = 0.8   # |r| above this counts as "measuring the same thing"
N_KEEP = 5             # assignment allows 3–5 features
N_MIN = 3

def drop(j):
    """Remove feature column j from all splits and from the names."""
    return (np.delete(X_train_feats, j, axis=1),
            np.delete(X_val_feats,   j, axis=1),
            np.delete(X_test_feats,  j, axis=1),
            np.delete(featlabels,    j))

# Step 1: remove redundant features (strongest correlated pair first)
while len(featlabels) > N_MIN:
    spread = class_spread(X_train_feats, y_train)
    corr = np.abs(np.corrcoef(X_train_feats.T))
    np.fill_diagonal(corr, 0)                      # ignore each feature's correlation with itself
    i, j = np.unravel_index(corr.argmax(), corr.shape)
    if corr[i, j] < CORR_THRESHOLD:
        break
    worst, kept = (i, j) if spread[i] < spread[j] else (j, i)
    print(f"Dropping {featlabels[worst]:<15} |r| = {corr[i, j]:.2f} with {featlabels[kept]}, "
          f"lower spread ({spread[worst]:.2f} < {spread[kept]:.2f})")
    X_train_feats, X_val_feats, X_test_feats, featlabels = drop(worst)

# Step 2: if still too many, remove the least class-separating features
while len(featlabels) > N_KEEP:
    spread = class_spread(X_train_feats, y_train)
    worst = spread.argmin()
    print(f"Dropping {featlabels[worst]:<15} lowest spread ({spread[worst]:.2f})")
    X_train_feats, X_val_feats, X_test_feats, featlabels = drop(worst)

# Summary of the final feature set
spread = class_spread(X_train_feats, y_train)
print("\nFinal features (spread):")
for name, s in zip(featlabels, spread):
    print(f"  {name:<15} {s:.2f}")
print("\nCorrelation matrix of final features:")
print(featlabels)
print(np.round(np.corrcoef(X_train_feats.T), 2))
```

Output:
```text
Dropping mean_intensity  |r| = 0.89 with std_intensity, lower spread (0.60 < 0.79)
Dropping ellipticity     lowest spread (0.10)
Dropping edge_density    lowest spread (0.31)
Final features (spread):
  std_intensity   0.79
  asymmetry       1.13
  color_ratio     0.94
  concentration   0.32
  radius          0.93
Correlation matrix of final features:
['std_intensity' 'asymmetry' 'color_ratio' 'concentration' 'radius']
[[ 1.   -0.21  0.11 -0.26 -0.71]
 [-0.21  1.   -0.25  0.03  0.61]
 [ 0.11 -0.25  1.   -0.06 -0.17]
 [-0.26  0.03 -0.06  1.    0.16]
 [-0.71  0.61 -0.17  0.16  1.  ]]
```

# 1. Unsupervised K-means Clustering (exercise 1b–c)

### Choosing the best number of initalizations for the kmeans

<!-- cell 24 -->
```python
ref = KMeans(n_clusters=3, random_state=42, n_init=300).fit(X_train_feats)

n_inits = [1, 2, 5, 10, 20, 30, 40, 50, 75, 100]
inertias, aris = [], []
for n in n_inits:
    km = KMeans(n_clusters=3, random_state=42, n_init=n).fit(X_train_feats)
    inertias.append(km.inertia_)
    aris.append(adjusted_rand_score(ref.labels_, km.labels_))
    print(f"n_init={n:>3}  inertia={km.inertia_:.4f}  ARI vs ref={aris[-1]:.4f}")

aris=np.array(aris)
inertias = np.array(inertias)

matches = np.isclose(aris, 1) & np.isclose(inertias, ref.inertia_)
matching_all = np.where(matches)[0]

if len(matching_all) == 0:
    print("No n_init in the sweep reached the reference solution, so try larger values")
    best_n = n_inits[np.argmin(inertias)]
else:
    best_n = n_inits[matching_all[0]]

print("Keeping n_init =", best_n)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=best_n).fit(X_train_feats)

```

Output:
```text
n_init=  1  inertia=6095.2147  ARI vs ref=0.9641
n_init=  2  inertia=6095.2147  ARI vs ref=0.9641
n_init=  5  inertia=6095.2147  ARI vs ref=0.9641
n_init= 10  inertia=6095.0236  ARI vs ref=0.9360
n_init= 20  inertia=6094.9558  ARI vs ref=0.9373
n_init= 30  inertia=6094.9558  ARI vs ref=0.9373
n_init= 40  inertia=6094.9558  ARI vs ref=0.9373
n_init= 50  inertia=6094.7465  ARI vs ref=1.0000
n_init= 75  inertia=6094.7465  ARI vs ref=1.0000
n_init=100  inertia=6094.7465  ARI vs ref=1.0000
Keeping n_init = 50
```

<!-- cell 25 -->
```python
from scipy.stats import mode

# Map each cluster to the most common true label in that cluster
cluster_labels = np.zeros(3, dtype=int)
for i in range(3):
    mask = (kmeans.labels_ == i)
    cluster_labels[i] = mode(y_train[mask], keepdims=False).mode

# Predict on test set
test_clusters = kmeans.predict(X_test_feats)  # TODO: predict cluster indices for the test set
y_pred_kmeans = cluster_labels[test_clusters]
```

<!-- cell 26 -->
```python
cm = confusion_matrix(y_test, y_pred_kmeans, normalize='true')
ConfusionMatrixDisplay(cm, display_labels=train_data.class_names).plot()
plt.title("K-means Confusion Matrix")
plt.savefig("./data/Vectorised/kmeans_confusion_matrix.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 27 -->
```python
tsne = TSNE(n_components=2, random_state=42)
X_test_2d = tsne.fit_transform(X_test_feats) # TODO: use fit_transform() to compute a 2D embedding X_test_2d of the test features X_test_feats
plt.figure()
for i, name in enumerate(train_data.class_names):
    plt.scatter(X_test_2d[y_test == i, 0], X_test_2d[y_test == i, 1], label=name)
plt.legend(title='True class')
plt.title("Hand-crafted features t-SNE")
plt.xticks([]); plt.yticks([]);
plt.savefig("./data/Vectorised/tsne_handcrafted_true_class.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 28 -->
```python
plt.figure()
for i, name in enumerate(train_data.class_names):
    plt.scatter(X_test_2d[y_pred_kmeans == i, 0], X_test_2d[y_pred_kmeans == i, 1], label=name)
plt.legend(title='Predicted\nK-means class')
plt.title("K-Means outputs t-SNE")
plt.xticks([]); plt.yticks([]);
plt.savefig("./data/Vectorised/tsne_kmeans_predicted_class.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# 2. MLP classifier (exercise 2)

At this point you are ready to code the model in large part by yourself!
Use the below code skeleton which outlines what you need to do. You are welcome to reuse code from the first lab if you want.

<!-- cell 31 -->
```python
class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: [10], out_features: 3):
        super(MLP, self).__init__()

        layers = []

        # Input → first hidden layer
        # TODO: append a linear layer (in_features -> hidden_features[0]) to layers
        # TODO: add a ReLU activation (or try other activation functions)
        layers.append(nn.Linear(in_features, hidden_features[0]))
        layers.append(nn.ReLU())

        # Hidden → hidden
        for i in range(len(hidden_features) - 1):
            layers.append(nn.Linear(hidden_features[i], hidden_features[i + 1]))
            layers.append(nn.Tanh()) # TODO: add tanh activation  # TODO: add linear + activation layers according to hidden_features

        # Last hidden → output layer
        # TODO: add the final linear layer. It should output raw logits (no softmax),
        # since nn.CrossEntropyLoss applies the softmax internally
        layers.append(nn.Linear(hidden_features[-1], out_features)) # TODO: add linear layer with input dimension hidden_features[-1] and output dimension out_features


        # Build the full network
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)



```

<!-- cell 32 -->
```python
# Convert to torch tensors
X_train_t = torch.tensor(X_train_feats).float()
y_train_t = torch.tensor(y_train).long()
X_val_t   = torch.tensor(X_val_feats).float()
y_val_t   = torch.tensor(y_val).long()
```

## Train

<!-- cell 34 -->
```python
torch.manual_seed(42) #set_seed()
mlp = MLP(in_features=X_train_feats.shape[1], hidden_features=[25, 15], out_features=3)  # TODO: set the number of output classes
optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)# TODO: define an Adam optimizer
criterion = nn.CrossEntropyLoss() # TODO: define the loss function (nn.CrossEntropyLoss)
n_epochs = 300

# Training loop
train_losses, val_losses = [], []
for epoch in tqdm(range(n_epochs)):  # TODO: choose a suitable number of epochs
    mlp.train()

    optimizer.zero_grad() # zero the gradients

    out = mlp(X_train_t)   # TODO: forward pass: apply the model to X_train_t
    loss = criterion(out, y_train_t)  # TODO: calculate the loss using criterion(out, y_train_t)

    # TODO: perform a backward pass and update the weights
    # Zero gradients, perform a backward pass, and update the weights.
    #optimizer.zero_grad() # prevents gradient stacking
    loss.backward()
    optimizer.step()

    mlp.eval()
    with torch.no_grad():
        val_out = mlp(X_val_t)  # TODO: forward pass on the validation set X_val_t
        val_loss = criterion(val_out, y_val_t)  # TODO: calculate the validation loss

    # TODO: store the training and validation losses in train_losses and val_losses
    train_losses.append(loss.detach().numpy())
    val_losses.append(val_loss.detach().numpy())


# TODO: make a plot with two curves: training and validation loss. Don't forget
# the legend. Suggested title "MLP Training Curve"
plt.figure()
plt.plot(range(n_epochs), train_losses, label = "Training loss")
plt.plot(range(n_epochs), val_losses, label = "Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.legend()
plt.title("MLP Training Curve")
plt.grid(alpha=0.5)
plt.savefig("./data/Vectorised/mlp_training_curve.pdf", bbox_inches='tight', dpi=200)
plt.show()

print("Final validation loss = ", val_losses[-1])
```

Output:
```text
[figure removed]
Final validation loss =  0.8683994
```

## Evaluate

<!-- cell 36 -->
```python
# Evaluate on test
mlp.eval()
with torch.no_grad():
    y_pred_mlp = mlp(torch.tensor(X_test_feats).float()).argmax(1).numpy()

# TODO: plot a confusion matrix similar to the one for K-means above.
# Suggested title "MLP Confusion Matrix"
cm_mlp = confusion_matrix(y_test, y_pred_mlp, normalize='true')
ConfusionMatrixDisplay(cm_mlp, display_labels=train_data.class_names).plot()
plt.title("MLP Confusion Matrix")
plt.savefig("./data/Vectorised/mlp_confusion_matrix.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 37 -->
```python
# Exercise 2c: t-SNE of the output of the final layer of the MLP for every test point
mlp.eval()
with torch.no_grad():
    mlp_out = mlp(torch.tensor(X_test_feats).float()).numpy() # TODO: apply the MLP to the test features X_test_feats (as a float tensor) and convert the output to numpy

tsne = TSNE(n_components=2, random_state=42)
mlp_out_2d = tsne.fit_transform(mlp_out) # TODO: use fit_transform() to compute a 2D embedding of mlp_out

plt.figure()
for i, name in enumerate(train_data.class_names):
    plt.scatter(mlp_out_2d[y_test == i, 0], mlp_out_2d[y_test == i, 1], label=name)
plt.legend(title='True class');
plt.title("MLP outputs t-SNE");
plt.xticks([]); plt.yticks([]);
plt.savefig("./data/Vectorised/tsne_mlp_outputs.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# 3. CNN (exercise 3)
Exercise 3(a) is a pen-and-paper question, answer it in your report.

<!-- cell 39 -->
```python
class CNN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 4, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # TODO: add three more blocks (Conv2d + ReLU + MaxPool2d) according to the CNN
            # architecture in Fig. 1, with 3x3 filters. The last block should have 32 output channels.
            nn.Conv2d(4, 8,   kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*8*8, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            # TODO: add Linear + ReLU + Linear according to Fig. 1. The last layer should output
            # raw logits (no softmax), since nn.CrossEntropyLoss applies the softmax internally
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

<!-- cell 40 -->
```python
in_channels = train_data[0][0].shape[0]  # 1 for grayscale, 3 for RGB (image tensors are [C, H, W])

set_seed()
cnn = CNN(in_channels = in_channels)
optimizer =  torch.optim.Adam(cnn.parameters(), lr=1e-3) # TODO: define an Adam optimizer
criterion =  nn.CrossEntropyLoss() # TODO: define the loss function (nn.CrossEntropyLoss)

train_data.transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean.tolist(), std.tolist()),
])

train_loader = DataLoader(train_data, batch_size=32, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))  # reproducible shuffling
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

train_loss_curve, val_loss_curve = [], []
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn.to(device) # this moves the model to GPU if available
```

Output:
```text
CNN(
  (features): Sequential(
    (0): Conv2d(3, 4, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(4, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (4): ReLU()
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (7): ReLU()
    (8): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (9): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (10): ReLU()
    (11): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  )
  (classifier): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=2048, out_features=64, bias=True)
    (2): ReLU()
    (3): Linear(in_features=64, out_features=3, bias=True)
  )
)
```

## Train (exercise 3b)

<!-- cell 42 -->
```python
n_epochs_cnn = 30 # TODO: choose a suitable number of epochs
for epoch in tqdm(range(n_epochs_cnn)):
    cnn.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        # TODO: zero the gradients, compute the forward pass, calculate the loss `loss`,
        optimizer.zero_grad() # zero the gradients # prevents gradient stacking

        out = cnn(imgs)   # TODO: forward pass: apply the model
        loss = criterion(out, labels)  # TODO: calculate the loss

        # TODO: perform a backward pass and update the weights
        # Zero gradients, perform a backward pass, and update the weights.
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    train_loss_curve.append(total_loss / len(train_loader))

    cnn.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            # TODO: calculate the validation loss of this batch and add it to val_loss
            val_out = cnn(imgs)  # forward pass on the validation
            val_loss += criterion(val_out, labels).item()  # TODO: calculate the validation loss

    val_loss_curve.append(val_loss / len(val_loader))

    tqdm.write(f"Epoch {epoch + 1}: Train Loss = {train_loss_curve[-1]:.4f}, Val Loss = {val_loss_curve[-1]:.4f}")


```

Output:
```text
Epoch 1: Train Loss = 1.0954, Val Loss = 1.0838
Epoch 2: Train Loss = 0.9143, Val Loss = 1.0507
Epoch 3: Train Loss = 0.7755, Val Loss = 1.0715
Epoch 4: Train Loss = 0.7268, Val Loss = 1.0014
Epoch 5: Train Loss = 0.6874, Val Loss = 0.8927
Epoch 6: Train Loss = 0.6533, Val Loss = 0.9359
Epoch 7: Train Loss = 0.6354, Val Loss = 0.8210
Epoch 8: Train Loss = 0.6103, Val Loss = 0.7320
Epoch 9: Train Loss = 0.5832, Val Loss = 0.7780
Epoch 10: Train Loss = 0.5596, Val Loss = 0.7829
Epoch 11: Train Loss = 0.5578, Val Loss = 0.8860
Epoch 12: Train Loss = 0.5520, Val Loss = 0.6781
Epoch 13: Train Loss = 0.5068, Val Loss = 0.7632
Epoch 14: Train Loss = 0.5054, Val Loss = 0.7458
Epoch 15: Train Loss = 0.4908, Val Loss = 0.6036
Epoch 16: Train Loss = 0.4837, Val Loss = 0.6500
Epoch 17: Train Loss = 0.4576, Val Loss = 0.8615
Epoch 18: Train Loss = 0.4937, Val Loss = 0.5907
Epoch 19: Train Loss = 0.4546, Val Loss = 0.7843
Epoch 20: Train Loss = 0.4556, Val Loss = 0.7657
Epoch 21: Train Loss = 0.4263, Val Loss = 0.6498
Epoch 22: Train Loss = 0.4189, Val Loss = 0.6506
Epoch 23: Train Loss = 0.4062, Val Loss = 0.6282
Epoch 24: Train Loss = 0.3861, Val Loss = 0.5992
Epoch 25: Train Loss = 0.3836, Val Loss = 0.7567
Epoch 26: Train Loss = 0.3735, Val Loss = 0.6205
Epoch 27: Train Loss = 0.3743, Val Loss = 0.6814
Epoch 28: Train Loss = 0.3575, Val Loss = 0.6408
Epoch 29: Train Loss = 0.3446, Val Loss = 0.6312
Epoch 30: Train Loss = 0.3485, Val Loss = 0.6056
```

<!-- cell 43 -->
```python
# TODO: make a plot with two curves: training and validation loss, similar to
# before. Suggested title "CNN Training Curve"
plt.figure()
plt.plot(range(len(train_loss_curve)), train_loss_curve, label = "Training loss")
plt.plot(range(len(train_loss_curve)), val_loss_curve, label = "Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("CNN Training Curve")
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("./data/Vectorised/cnn_training_curve.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

## Evaluate (exercise 3c)

<!-- cell 45 -->
```python
# Evaluate CNN
cnn.eval()
y_true, y_pred_cnn = [], []
with torch.no_grad():
    for imgs, labels in DataLoader(test_data, batch_size=32):
        imgs = imgs.to(device)
        outputs = cnn(imgs)
        y_true.extend(labels.numpy())
        y_pred_cnn.extend(outputs.argmax(1).cpu().numpy())

# TODO: plot a confusion matrix similar to before.
# Suggested title "CNN Confusion Matrix"
cm_cnn = confusion_matrix(y_test, y_pred_cnn, normalize='true')
ConfusionMatrixDisplay(cm_cnn, display_labels=train_data.class_names).plot()
plt.title("CNN Confusion Matrix")
plt.savefig("./data/Vectorised/cnn_confusion_matrix.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 46 -->
```python
outs, labs = [], []
cnn.eval()
with torch.no_grad():
    for imgs, labels in DataLoader(test_data, batch_size=32):
        outs.append(cnn(imgs.to(device)).cpu())
        labs.append(labels)
cnn_out = torch.cat(outs).numpy()
cnn_labels = torch.cat(labs).numpy()

tsne = TSNE(n_components=2, random_state=42)
cnn_out_2d = tsne.fit_transform(cnn_out) # TODO: use fit_transform() to compute a 2D embedding of cnn_out

plt.figure()
for i, name in enumerate(train_data.class_names):
    plt.scatter(cnn_out_2d[cnn_labels == i, 0], cnn_out_2d[cnn_labels == i, 1], label=name)
plt.legend(title='True class');
plt.title("CNN outputs t-SNE");
plt.xticks([]); plt.yticks([]);
plt.savefig("./data/Vectorised/tsne_cnn_outputs.pdf", bbox_inches='tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

## Learned features (exercise 3d)
The function below passes images through the first `level` layers of the CNN and returns the flattened activations. Use it to make one t-SNE plot per block, using the validation set.

<!-- cell 48 -->
```python
def get_activations(model, loader, level=1):
    """
    Pass images through the first `level` layers of the CNN and return the
    flattened activations.

    The layers are counted over model.features followed by model.classifier,
    e.g. level=len(model.features) gives the output of the last pooling layer.
    """
    model.eval()
    layers = list(model.features) + list(model.classifier)
    assert 1 <= level <= len(layers), f"level must be between 1 and {len(layers)}"

    feats, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            f = imgs.to(device)
            for layer in layers[:level]:
                f = layer(f)  # TODO: pass f through the layer
            feats.append(f.flatten(start_dim=1).cpu())   # shape [N, C*H*W]
            labels_all.append(labels.cpu())

    feats = torch.cat(feats, dim=0).numpy()
    labels_all = torch.cat(labels_all, dim=0).numpy()

    return feats, labels_all


# Exercise 3d: one t-SNE plot per block, using the validation set.
# Output of each convolutional block (after its MaxPool2d): levels 3, 6, 9, 12;
# hidden fully connected layer (after its ReLU): level 15. Check this with print(cnn)
# if you changed the architecture.
levels = {3: 'Block 1', 6: 'Block 2', 9: 'Block 3', 12: 'Block 4', 15: 'Hidden FC layer'}

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()

for ax, (level, block_name) in zip(axes, levels.items()):
    cnn_feats, cnn_labels = get_activations(cnn, val_loader, level=level)
    cnn_feats_2d = tsne.fit_transform(cnn_feats)
    for i, name in enumerate(train_data.class_names):
        ax.scatter(cnn_feats_2d[cnn_labels == i, 0], cnn_feats_2d[cnn_labels == i, 1], s=8, label=name)
    ax.set_title(f"{block_name} (dim {cnn_feats.shape[1]})")
    ax.set_xticks([]); ax.set_yticks([])

# Use the empty 6th panel for the legend
handles, labels = axes[0].get_legend_handles_labels()
axes[5].legend(handles, labels, title='True class', loc='center', markerscale=3)
axes[5].axis('off')

plt.suptitle("CNN learned features (t-SNE, validation set)")
plt.tight_layout();
plt.savefig("./data/Vectorised/cnn_learned_features_tsne.pdf", bbox_inches = 'tight', dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# Discussion (exercise 3e)
Compare the feature spaces of the hand-crafted features (K-means), the MLP and the CNN, and answer the remaining questions, including the final question about AI use, in your report.

<!-- cell 50 -->
```python
# 1. Compress the folder into a zip file
!zip -r Vectorised.zip ./data/Vectorised/

# 2. Download the zip file to your computer
from google.colab import files
files.download('Vectorised.zip')
```

Output:
```text
updating: data/Vectorised/ (stored 0%)
updating: data/Vectorised/mlp_confusion_matrix.pdf (deflated 35%)
updating: data/Vectorised/tsne_handcrafted_true_class.pdf (deflated 21%)
updating: data/Vectorised/cnn_learned_features_tsne.pdf (deflated 16%)
updating: data/Vectorised/tsne_mlp_outputs.pdf (deflated 21%)
updating: data/Vectorised/cnn_confusion_matrix.pdf (deflated 35%)
updating: data/Vectorised/tsne_kmeans_predicted_class.pdf (deflated 20%)
updating: data/Vectorised/example_images.pdf (deflated 0%)
updating: data/Vectorised/cnn_training_curve.pdf (deflated 31%)
updating: data/Vectorised/tsne_cnn_outputs.pdf (deflated 21%)
updating: data/Vectorised/kmeans_confusion_matrix.pdf (deflated 35%)
updating: data/Vectorised/mlp_training_curve.pdf (deflated 30%)
<IPython.core.display.Javascript object>
<IPython.core.display.Javascript object>
```
