<!-- Light copy of HW_4/Assignment_4_merged.ipynb: code, markdown and printed output only; figures and progress bars removed. -->

# Assignment IV – Physics-Aware Machine Learning

Welcome to assignment 4! In this notebook we will only help with minor parts of the code and the rest is for you to fill in. If you find any errors, or have any feedback, please contact `joelwall@kth.se` or `mats.persson@mi.physics.kth.se`.

In this assignment, you will experiment with a 1D quantum mechanic problem. In particular, the aim is to see if physics information can help when learning solutions to an equation.

Your tasks are to
- Study different approaches to solving the Schrödinger equation using machine learning
- Investigate whether the combination of training data and physics information gives a better solution than either of these individually.
- Investigate how machine learning can be used to solve *inverse* problems: reconstructing a potential from measurements, and designing a potential with desired energy levels, using physics-informed networks and generative models.


[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luk0-00/MLIP-26/blob/main/HW_4/Assignment_4_merged.ipynb)

# Setup
Run the cell below first. On a local clone the data files are already next to the notebook, so it does nothing; on Colab it downloads them from the repo.

<!-- cell 2 -->
```python
import os
import urllib.request

repo_raw = "https://raw.githubusercontent.com/luk0-00/MLIP-26/main/HW_4/"

for name in ["schrodinger_data.mat", "schrodinger_data_ood.mat"]:
    if os.path.exists(name):
        print(f"{name} already present.")
    else:
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(repo_raw + name, name + ".part")
        os.replace(name + ".part", name)  # only keep complete downloads
```

Output:
```text
schrodinger_data.mat already present.
schrodinger_data_ood.mat already present.
```

<!-- cell 3 -->
```python
# If you are having problems with the kernel crashing upon importing these libraries, restart the kernel and uncomment the following two lines:
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
from torch import nn
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

torch.manual_seed(42)
```

Output:
```text
cpu
<torch._C.Generator at 0x28ec437caf0>
```

<!-- cell 4 -->
```python
# Saves the current figure as a vector PDF in Report/Figures (the names are the ones used in the report).
# Call it before plt.show(), which clears the figure.
from pathlib import Path

FIG_DIR = Path("Report") / "Figures"

def save_fig(name):
    if name is None:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
```

# Load data

<!-- cell 6 -->
```python
d = scipy.io.loadmat('schrodinger_data.mat')
ood = scipy.io.loadmat('schrodinger_data_ood.mat') # TODO: load out of distribution dataset
print(d.keys())
print(ood.keys())

# Wavefunctions: d['sorted_eigenvectors_train'] has shape (n_potentials, 99, 5): the 5 lowest levels,
# normalized so that sum(psi**2)*dx = 1, with the ground state psi_0 = [:, :, 0] chosen positive.
```

Output:
```text
dict_keys(['__header__', '__version__', '__globals__', 'L_nm', 'x_nm', 'x_inter_nm', 'deltax_nm', 'hbar2DivBy2me_eVnm2', 'm_eff', 'hbar2DivBy2meff_eVnm2', 'fourier_KMAX', 'fourier_description', 'potentials_train', 'potentials_val', 'potential_coeffs_train', 'potential_coeffs_val', 'sorted_eigenvalues_train', 'sorted_eigenvalues_val', 'sorted_eigenvectors_train', 'sorted_eigenvectors_val'])
dict_keys(['__header__', '__version__', '__globals__', 'L_nm', 'x_nm', 'x_inter_nm', 'deltax_nm', 'hbar2DivBy2me_eVnm2', 'm_eff', 'hbar2DivBy2meff_eVnm2', 'fourier_KMAX', 'fourier_description', 'potentials_ood', 'sorted_eigenvalues_ood', 'sorted_eigenvectors_ood', 'ood_description'])
```

## Inspect the data

<!-- cell 8 -->
```python
plt.figure()
plt.plot(d['x_inter_nm'].squeeze(), d['potentials_train'][0].squeeze()) # TODO: plot first training potential
plt.xlabel('x [nm]')
plt.ylabel('V(x) [eV]')
plt.title('Potential')
plt.grid(alpha=0.3)
save_fig("p1_training_potential")
plt.show()
```

Output:
```text
[figure removed]
```

# Problem 1 – Learn spectrum from potential

## 1(a) CNN for the five lowest energy levels

<!-- cell 10 -->
```python
# --------------------
# Simple 1D CNN model
class EnergyCNN(nn.Module):
    def __init__(self, L, K):
        super().__init__()
        self.net = nn.Sequential(
            # TODO: define the CNN part of the network according to your liking. 
            nn.Conv1d(1, 16,   kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            
            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(32*32, 128), nn.ReLU(),
            nn.Linear(128, K)
        )
    def forward(self, x):
        return self.net(x)
```

<!-- cell 11 -->
```python
V_train_t = torch.tensor(d['potentials_train'], dtype=torch.float32).unsqueeze(1)
K = 5  # number of lowest energy levels to predict
E_train_t = torch.tensor(d['sorted_eigenvalues_train'][:, :K], dtype=torch.float32)

V_test_t  = torch.tensor(d['potentials_val'], dtype=torch.float32).unsqueeze(1)
E_test_t = torch.tensor(d['sorted_eigenvalues_val'][:, :K], dtype=torch.float32)

# TODO (optional but recommended): normalize the targets, e.g. (E - mean)/std computed on the training set,
def normalize(data, mean, std, invert = False):
    if not invert:
        return (data-mean)/std
    return data*std+mean

# and transform the predictions back before comparing with the true energies.
E_train_mean = E_train_t.mean(dim=0)
E_train_std  = E_train_t.std(dim=0) 

E_train_n = normalize(E_train_t, E_train_mean, E_train_std, invert=False)
E_test_n  = normalize(E_test_t,  E_train_mean, E_train_std, invert=False)

L = V_train_t.shape[2]

```

<!-- cell 12 -->
```python
torch.manual_seed(42)  # same initial weights at every run
cnn = EnergyCNN(L, K)

optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)# define optimizer
loss_fn = nn.MSELoss()
n_epochs = 150

# --------------------
# Training
t0 = time.time() # start time
train_losses, val_losses = [], []
for epoch in tqdm(range(n_epochs)):  # TODO: choose a suitable number of epochs
    cnn.train()

    optimizer.zero_grad() # zero the gradients

    out = cnn(V_train_t)   #  forward pass
    loss = loss_fn(out, E_train_n)  # calculate the loss 

    # backward pass
    loss.backward()
    optimizer.step()

    cnn.eval()
    with torch.no_grad():
        val_out = cnn(V_test_t)  # TODO: forward pass on the validation set 
        val_loss = loss_fn(val_out, E_test_n)  # TODO: calculate the validation loss

    # TODO: store the training and validation losses in train_losses and val_losses
    train_losses.append(loss.detach().numpy())
    val_losses.append(val_loss.detach().numpy())
    
t1 = time.time() # end time

training_time = t1 - t0 # compute difference

# --------------------
# Inference on test potential
t2 = time.time()
with torch.no_grad():
    E_pred = cnn(V_test_t).detach().numpy()
t3 = time.time()
inference_time = t3 - t2

print("Training time:   ", training_time)
print("Inference time:  ", inference_time)


E_pred_t = normalize(E_pred, E_train_mean.detach().numpy(), E_train_std.detach().numpy(), invert=True) #creates not normalized copy
```

Output:
```text
Training time:    38.441082239151
Inference time:   0.008959293365478516
```

<!-- cell 13 -->
```python
plt.figure()
plt.plot(range(n_epochs), train_losses, label = "Training loss")
plt.plot(range(n_epochs), val_losses, label = "Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.title("CNN Training Curve")
plt.grid(alpha=0.5)
save_fig("p1a_training_curve")
plt.show()

print("Final validation loss = ", val_losses[-1])
```

Output:
```text
[figure removed]
Final validation loss =  0.011380021
```

<!-- cell 14 -->
```python
# Save the trained energy CNN and its normalization, for Problem 5(d)
torch.save({"state_dict": cnn.state_dict(),
            "E_train_mean": E_train_mean,
            "E_train_std": E_train_std},
           "energy_cnn.pt")
# To load it (e.g. in P5), after defining the same EnergyCNN class:
#   ckpt = torch.load("energy_cnn.pt")
#   cnn = EnergyCNN(99, 5); cnn.load_state_dict(ckpt["state_dict"]); cnn.eval()
```

## 1(a) Visualize results

<!-- cell 16 -->
```python
def plot_spectra_results(E_pred, E_true, n_show=5, save_as=None):
    _,axs=plt.subplots(1,3, figsize=(10,2.6), sharex=True) 
    
    axs[0].plot(E_pred[0:n_show].squeeze().T)
    axs[1].plot(E_true[0:n_show].T.cpu().numpy())
    axs[2].plot(E_pred[0:n_show].squeeze().T-E_true[0:n_show].T.cpu().numpy())
    
    # plt.suptitle('Energy spectra for different potentials', y=1.05)
    axs[0].set_title('Predicted', fontsize=9)
    axs[1].set_title('True', fontsize=9)
    axs[2].set_title('Difference', fontsize=9)
    
    axs[0].set_ylabel('Eigen energy [eV]')
    axs[1].set_xlabel('Eigen energy number')
    
    for ax in axs:
        ax.grid(alpha=0.3)

    save_fig(save_as)
    plt.show()




plot_spectra_results(E_pred_t, E_test_t, n_show=10, save_as="p1a_spectra_val")
print("On first potential:")
print("Prediction\t", E_pred_t[0]," eV")
print("True\t\t", E_test_t[0].detach().numpy(), " eV")
print("Deviation\t", (E_pred_t[0]-E_test_t[0].detach().numpy())/E_test_t[0].detach().numpy()*100," %")
```

Output:
```text
[figure removed]
On first potential:
Prediction	 [-0.5014024   0.20040828  1.4654725   3.2012713   5.065565  ]  eV
True		 [-0.40329003  0.03237651  1.3251841   3.2850509   5.0657043 ]  eV
Deviation	 [ 2.4327986e+01  5.1899280e+02  1.0586329e+01 -2.5503280e+00
 -2.7486100e-03]  %
```

**1(a)** How accurate is the solution? Also report the error of each energy level over the whole validation set.

<!-- cell 18 -->
```python
print("On all potentials and first 5 levels:")
diff = E_pred_t - E_test_t.detach().numpy()
sq_diff_per_potential = (diff**2).mean(axis=0)

reference_spread = E_test_t.detach().numpy().std(axis=0)

print("Ref. RMS spread\t", reference_spread*1000, "meV")
print("RMS error\t", np.sqrt(sq_diff_per_potential)*1000, "meV")
print("RMS error fract.", (np.sqrt(sq_diff_per_potential)/np.sqrt(sq_diff_per_potential).sum())*100, "%")
print("RMS error/spread", np.sqrt(sq_diff_per_potential)/reference_spread)
```

Output:
```text
On all potentials and first 5 levels:
Ref. RMS spread	 [675.1263  572.93964 518.14526 503.04318 493.8899 ] meV
RMS error	 [60.442413 82.85468  74.43075  43.06039  22.146494] meV
RMS error fract. [21.36267  29.284027 26.306686 15.219196  7.827421] %
RMS error/spread [0.08952757 0.14461328 0.14364842 0.08559979 0.04484095]
```

## 1(b) Set up numerical solver

<!-- cell 20 -->
```python
hbar2DivBy2meff_eVnm2 = d['hbar2DivBy2meff_eVnm2'].item()  # hbar^2/(2 m*), with the effective mass m* = 0.067 m_e
deltax_nm = d['deltax_nm'].item()
n_inter = len(d['x_inter_nm'].squeeze())                   # 99 interior grid points

# Kinetic energy operator -hbar^2/(2m*) d^2/dx^2 with finite differences and psi = 0 at the walls
kinetic_energy_operator_eV = hbar2DivBy2meff_eVnm2 / deltax_nm**2 * (
    2 * np.eye(n_inter) - np.eye(n_inter, k=1) - np.eye(n_inter, k=-1))

def hamiltonian(V):
    return kinetic_energy_operator_eV + np.diag(V)

```

### 1(b) Time comparison: learned vs conventional solver

<!-- cell 22 -->
```python
repeat_times = 100

for i in range(10): #warmup
    with torch.no_grad():
        E_pred = cnn(V_test_t)

# test inference time for cnn learned potential, full batch
lear_times = []
for i in tqdm(range(repeat_times)):
    t0 = time.perf_counter()
    with torch.no_grad():
        E_pred = cnn(V_test_t)
    t1 = time.perf_counter()
    lear_times.append(t1-t0)

# test inference time for cnn, one potential at a time
lear_single_times = []
for j in tqdm(range(repeat_times)):
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(V_test_t.shape[0]):
            cnn(V_test_t[i:i+1])
    t1 = time.perf_counter()
    lear_single_times.append(t1-t0)

# test inference time for numerical potential
ana_times = []
for i in tqdm(range(repeat_times)):
    t0 = time.perf_counter()
    for realization in range(V_test_t.shape[0]):
        H = hamiltonian(V_test_t[realization][0]) # TODO: get hamiltonian for the current realization of V_test_t
        E = scipy.linalg.eigh(H, eigvals_only=True, subset_by_index=[0, K-1])
    t1 = time.perf_counter()
    ana_times.append(t1-t0)

# test inference time for numerical (tridiagonal) potential
ana_tri_times = []
for i in tqdm(range(repeat_times)):
    t0 = time.perf_counter()
    T_diag = np.diag(kinetic_energy_operator_eV)
    T_off  = np.diag(kinetic_energy_operator_eV, k=1)
    for realization in range(V_test_t.shape[0]):
        main_diag = T_diag + V_test_t[realization][0].detach().numpy() # TODO: get hamiltonian for the current realization of V_test_t
        E = scipy.linalg.eigh_tridiagonal(main_diag, T_off, eigvals_only=True, select='i', select_range=(0, K-1))
    t1 = time.perf_counter()
    ana_tri_times.append(t1-t0)


lear_times    = np.array(lear_times)
lear_single_times = np.array(lear_single_times)
ana_times     = np.array(ana_times)
ana_tri_times = np.array(ana_tri_times)

# mean, sample std (ddof=1) and standard error of the mean
mean_lear_time, std_lear_time = lear_times.mean(), lear_times.std(ddof=1)
mean_lear_single_time, std_lear_single_time = lear_single_times.mean(), lear_single_times.std(ddof=1)
mean_ana_time, std_ana_time = ana_times.mean(), ana_times.std(ddof=1)
mean_ana_tri_time, std_ana_tri_time = ana_tri_times.mean(), ana_tri_times.std(ddof=1)

sem_lear_time    = std_lear_time    / np.sqrt(repeat_times)
sem_lear_single_time = std_lear_single_time / np.sqrt(repeat_times)
sem_ana_time     = std_ana_time     / np.sqrt(repeat_times)
sem_ana_tri_time = std_ana_tri_time / np.sqrt(repeat_times)

def ratio_with_error(a, da, b, db):
    """a/b and its error, adding relative errors in quadrature."""
    r = a / b
    return r, r * np.sqrt((da / a)**2 + (db / b)**2)

print(f'Times for {V_test_t.shape[0]} potentials, mean ± standard error over {repeat_times} runs:')
print(f'  Learned (CNN)               {mean_lear_time*1e3:7.2f} ± {sem_lear_time*1e3:.2f} ms')
print(f'  Learned (CNN, one by one)   {mean_lear_single_time*1e3:7.2f} ± {sem_lear_single_time*1e3:.2f} ms')
print(f'  numerical (eigh)       {mean_ana_time*1e3:7.2f} ± {sem_ana_time*1e3:.2f} ms')
print(f'  numerical (eigh_tridiagonal)    {mean_ana_tri_time*1e3:7.2f} ± {sem_ana_tri_time*1e3:.2f} ms')

print('Speedup ratios:')
for label, a, da, b, db in [
    ('numerical / learned',      mean_ana_time,     sem_ana_time,     mean_lear_time,    sem_lear_time),
    ('numerical_trid / learned', mean_ana_tri_time, sem_ana_tri_time, mean_lear_time,    sem_lear_time),
    ('numerical / learned one by one',      mean_ana_time,     sem_ana_time,     mean_lear_single_time, sem_lear_single_time),
    ('numerical_trid / learned one by one', mean_ana_tri_time, sem_ana_tri_time, mean_lear_single_time, sem_lear_single_time),
    ('numerical / numerical_trid', mean_ana_time,  sem_ana_time,     mean_ana_tri_time, sem_ana_tri_time),
]:
    r, dr = ratio_with_error(a, da, b, db)
    print(f'  {label:30s} {r:6.2f} ± {dr:.2f}')
```

Output:
```text
Times for 500 potentials, mean ± standard error over 100 runs:
  Learned (CNN)                 11.98 ± 0.65 ms
  Learned (CNN, one by one)    114.66 ± 1.12 ms
  numerical (eigh)        161.10 ± 3.44 ms
  numerical (eigh_tridiagonal)      93.60 ± 1.82 ms
Speedup ratios:
  numerical / learned             13.44 ± 0.78
  numerical_trid / learned         7.81 ± 0.45
  numerical / learned one by one   1.41 ± 0.03
  numerical_trid / learned one by one   0.82 ± 0.02
  numerical / numerical_trid       1.72 ± 0.05
```

**Q:** What is the speedup factor by using the learned model? Note that we are studying a relatively simple “toy” problem here, meaning that it’s relatively easy to solve without machine learning. For what kinds of problems do you expect a larger
speedup?

**A:** Processing all 500 potentials as one batch, the CNN is about 13 times faster than `eigh` and about 8 times faster than `eigh_tridiagonal` in our final run. Evaluated one potential at a time, it is only about 1.4 times faster than `eigh` and slower than `eigh_tridiagonal` (0.82), so most of the gain comes from batching. For a 1D problem with 99 grid points the conventional solvers are already fast.

3D problems have 3x the number of spatial coordinates and a number of grid points $n=n_\text{1D}^3$, if $n_\text{1D}$ is the spatial mesh in 1D.
We expect the CNN to need fewer operations than the numerical solver, for a given accuracy level.
In short, a convolution is $O(n)$, a full-matrix eigenvalue solver is $O(n^3)$.

I'd say that complex physics problems in fields like fluid dynamics, protein folding, and reactor physics would gain the largest speedups.

## 1(c) Break-even analysis

How many inferences do you need to make before the time savings by using the learned mapping outweighs the time required for training? 

How does the answer change if you also include the time to generate the solutions in the training set?

<!-- cell 25 -->
```python
# time savings over 500 potential evaluations
saved_wrt_ana = mean_ana_time - mean_lear_time
saved_wrt_ana_tri = mean_ana_tri_time - mean_lear_time
# same, with the cnn evaluating one potential at a time
saved_single_wrt_ana = mean_ana_time - mean_lear_single_time
saved_single_wrt_ana_tri = mean_ana_tri_time - mean_lear_single_time

# now per evaluation
saved_wrt_ana/=500
saved_wrt_ana_tri/=500
saved_single_wrt_ana/=500
saved_single_wrt_ana_tri/=500

# break even number of evaluations (negative = the cnn is slower than the solver, so it never breaks even):
N_ana = training_time/saved_wrt_ana
N_ana_tri = training_time/saved_wrt_ana_tri
N_single_ana = training_time/saved_single_wrt_ana
N_single_ana_tri = training_time/saved_single_wrt_ana_tri

# including time to generate 5000 training samples from numerical solver
N_ana_solve     = (training_time+mean_ana_time *10)/saved_wrt_ana
N_ana_tri_solve = (training_time+mean_ana_tri_time *10)/saved_wrt_ana_tri
N_single_ana_solve     = (training_time+mean_ana_time *10)/saved_single_wrt_ana
N_single_ana_tri_solve = (training_time+mean_ana_tri_time *10)/saved_single_wrt_ana_tri


print(f"Training time: {training_time:.1f} s")
print(f"Generating 5000 training labels: {mean_ana_time*10:.2f} s (eigh), "
      f"{mean_ana_tri_time*10:.2f} s (tridiagonal)")
print(f"Time saved per inference, full batch: {saved_wrt_ana*1e6:.1f} µs (vs eigh), "
      f"{saved_wrt_ana_tri*1e6:.1f} µs (vs tridiagonal)")
print(f"Time saved per inference, one by one: {saved_single_wrt_ana*1e6:.1f} µs (vs eigh), "
      f"{saved_single_wrt_ana_tri*1e6:.1f} µs (vs tridiagonal)\n")

print(f"{'Break-even number of inferences':50s} {'vs eigh':>12s} {'vs tridiagonal':>15s}")
print(f"{'  full batch, training only':50s} {N_ana:12,.0f} {N_ana_tri:15,.0f}")
print(f"{'  full batch, training + generating the labels':50s} {N_ana_solve:12,.0f} {N_ana_tri_solve:15,.0f}")
print(f"{'  one by one, training only':50s} {N_single_ana:12,.0f} {N_single_ana_tri:15,.0f}")
print(f"{'  one by one, training + generating the labels':50s} {N_single_ana_solve:12,.0f} {N_single_ana_tri_solve:15,.0f}")
```

Output:
```text
Training time: 38.4 s
Generating 5000 training labels: 1.61 s (eigh), 0.94 s (tridiagonal)
Time saved per inference, full batch: 298.2 µs (vs eigh), 163.2 µs (vs tridiagonal)
Time saved per inference, one by one: 92.9 µs (vs eigh), -42.1 µs (vs tridiagonal)
Break-even number of inferences                         vs eigh  vs tridiagonal
  full batch, training only                             128,894         235,495
  full batch, training + generating the labels          134,296         241,230
  one by one, training only                             413,863        -912,658
  one by one, training + generating the labels          431,208        -934,881
```

## 1(d) Out of distribution

<!-- cell 27 -->
```python
V_ood_t = torch.tensor(ood['potentials_ood'], dtype=torch.float32).unsqueeze(1)
E_ood_t = torch.tensor(ood['sorted_eigenvalues_ood'], dtype=torch.float32)

# print([s.strip() for s in ood['ood_description']])
print(list(dict.fromkeys(s.strip() for s in ood['ood_description'])))

x = d['x_inter_nm'].squeeze()
V_train_np = d['potentials_train']
ood_labels = [s.strip() for s in ood['ood_description']]

plt.figure(figsize=(6.4, 4.8))

# In-distribution reference: pointwise 1-99 % range of the training potentials, and the first 15 of them
lo, hi = np.percentile(V_train_np, [1, 99], axis=0)
plt.fill_between(x, lo, hi, color='0.88', zorder=0, label='training, 1–99 % range')
plt.plot(x, V_train_np[:15].T, color='0.6', lw=0.6, zorder=1,
         label=['training examples'] + ['_nolegend_'] * 14)

# First potential of each out-of-distribution type
colors = ['#0072B2', '#E69F00', '#D55E00', '#009E73', '#000000']
for color, label in zip(colors, dict.fromkeys(ood_labels)):
    plt.plot(x, ood['potentials_ood'][ood_labels.index(label)], color=color, lw=1.8, label=label)

plt.xlabel('x [nm]')
plt.ylabel('V(x) [eV]')
plt.title('Out-of-distribution potentials vs training set')
plt.xlim(-2.5, 2.5)
plt.grid(alpha=0.3)
plt.legend(fontsize=9, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.14), frameon=False)
save_fig("p1d_ood_potential")
plt.show()
```

Output:
```text
['offset +3 eV', 'tilt 6 eV across well', '3.5x stronger', 'short wavelength', 'sharp square well']
[figure removed]
```

<!-- cell 28 -->
```python
E_pred_ood = normalize(cnn(V_ood_t).detach().numpy(), E_train_mean.detach().numpy(), E_train_std.detach().numpy(), invert=True)
plot_spectra_results(E_pred_ood, E_ood_t[:,:5], n_show=10, save_as="p1d_spectra_ood")
```

Output:
```text
[figure removed]
```

<!-- cell 29 -->
```python
print("Out-of-distribution potentials, first 5 levels:")
diff_ood = E_pred_ood - E_ood_t[:, :K].numpy()
mse_per_level_ood = (diff_ood**2).mean(axis=0)

print("RMS error OOD\t", np.sqrt(mse_per_level_ood)*1000, "meV")
print("RMS error val\t", np.sqrt(sq_diff_per_potential)*1000, "meV")
print("Ratio OOD/val\t", np.sqrt(mse_per_level_ood)/np.sqrt(sq_diff_per_potential))

# The descriptions come in pairs: RMS error per type of OOD potential
ood_types = [s.strip() for s in ood['ood_description']]
print("\nRMS error per OOD type [meV]:")
for t in dict.fromkeys(ood_types):
    idx = [i for i, s in enumerate(ood_types) if s == t]
    print(f"  {t:25s}", np.round(np.sqrt((diff_ood[idx]**2).mean(axis=0))*1000))
```

Output:
```text
Out-of-distribution potentials, first 5 levels:
RMS error OOD	 [527.5972  557.4049  537.3683  178.42471 130.88483] meV
RMS error val	 [60.442413 82.85468  74.43075  43.06039  22.146494] meV
Ratio OOD/val	 [8.728924  6.727501  7.2197084 4.1435924 5.909957 ]
RMS error per OOD type [meV]:
  offset +3 eV              [1033.  109.   78.  130.   51.]
  tilt 6 eV across well     [402. 836. 405.  37. 182.]
  3.5x stronger             [ 122.  802. 1100.  355.  146.]
  short wavelength          [161. 443. 214.  50.  72.]
  sharp square well         [350.  50. 136. 110. 154.]
```

## 1(e) Ground-state wavefunction

Can you also train a neural network for predicting the ground state of the system, i.e. the wave function corresponding to the lowest energy level, together with the corresponding eigenvalue?

In the dataset, the ground state has been chosen to be positive everywhere. Why is it possible
to make this choice for the ground state, and why is it helpful when training the network?

<!-- cell 31 -->
```python
x = d['x_inter_nm'].squeeze()
psi = d['sorted_eigenvectors_train']

fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)

for i in range(5):
    axs[0].plot(x, psi[i, :, 0], label=rf"$\psi_{i}^{{(0)}}$")
axs[0].set_title("GS of first 5 potentials")

for i in range(5):
    axs[1].plot(x, psi[0, :, i], label=rf"$\psi_0^{{({i})}}$")
axs[1].set_title("First 5 eigenfunc. for the 1st potential")

for ax in axs:
    ax.set_ylabel(r"$\psi$ [nm$^{-1/2}$]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(alpha=0.3)
axs[1].set_xlabel("x [nm]")

plt.tight_layout()
save_fig("p1e_example_states")
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 32 -->
```python
class WavefunctionCNN(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.net = nn.Sequential(
            # TODO: define the CNN part of the network according to your liking. 
            nn.Conv1d(1, 16,   kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            
            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(32*32, 128), nn.ReLU(),
        )
        self.E_head = nn.Linear(128, 1)

        self.psi_head = nn.Sequential(
            nn.Linear(128, L),

            # nn.Unflatten(1, (1, L)),
            # nn.Conv1d(1, 8,   kernel_size=5, padding=2),
            # nn.ReLU(),
            # nn.Conv1d(8, 1,   kernel_size=5, padding=2),
            # nn.Flatten()
        )

        

    def forward(self, x):
        features = self.net(x)
        return self.psi_head(features), self.E_head(features).squeeze(1)

```

<!-- cell 33 -->
```python
evec_train = torch.tensor(d['sorted_eigenvectors_train'][:, :, 0], dtype=torch.float32)
eval_train = torch.tensor(d['sorted_eigenvalues_train'][:, 0], dtype=torch.float32)

evec_test = torch.tensor(d['sorted_eigenvectors_val'][:, :, 0], dtype=torch.float32)
eval_test = torch.tensor(d['sorted_eigenvalues_val'][:, 0], dtype=torch.float32)

```

<!-- cell 34 -->
```python
L = V_train_t.shape[2]

torch.manual_seed(42)  # same initial weights at every run
wf_cnn = WavefunctionCNN(L)
n_epochs = 300

optimizer = torch.optim.Adam(wf_cnn.parameters(), lr=3e-3) # define optimizer
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
loss_wf = nn.MSELoss()
loss_E  = nn.MSELoss()


def weighted_sum(l1, w1, l2, w2):
    w_sum = w1+w2
    w1/=w_sum
    w2/=w_sum
    return w1*l1 + w2*l2


# --------------------
# Training

train_losses_wf, val_losses_wf = [], []
train_losses_E, val_losses_E = [], []
for epoch in tqdm(range(n_epochs)):  # TODO: choose a suitable number of epochs
    wf_cnn.train()

    optimizer.zero_grad() # zero the gradients

    out_wf, out_E = wf_cnn(V_train_t)   #  forward pass
    tmp_loss_wf = loss_wf(out_wf, evec_train)  # calculate the loss on wavefunctions
    tmp_loss_E  = loss_E (out_E,  eval_train)  # calculate the loss on GS eigenvalue

    tmp_loss_tot = weighted_sum(tmp_loss_wf, 2, tmp_loss_E,  1)

    # backward pass
    tmp_loss_tot.backward()
    optimizer.step()
    scheduler.step()      # adjust the learning rate for the next epoch

    wf_cnn.eval()
    with torch.no_grad():
        val_out_wf, val_out_E = wf_cnn(V_test_t)  # TODO: forward pass on the validation set 
        tmp_val_loss_wf = loss_wf(val_out_wf, evec_test)  # calculate the loss 
        tmp_val_loss_E  = loss_E (val_out_E,  eval_test)  # calculate the loss

    # TODO: store the training and validation losses in train_losses and val_losses
    train_losses_wf.append(tmp_loss_wf.item())
    val_losses_wf.append(tmp_val_loss_wf.item())

    train_losses_E.append(tmp_loss_E.item())
    val_losses_E.append(tmp_val_loss_E.item())
    
```

<!-- cell 35 -->
```python
fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharex=True)

curves = [
    (axs[0], train_losses_wf, val_losses_wf, r"GS eigenfunction [nm$^{-1}$]"),
    (axs[1], train_losses_E,  val_losses_E,  r"GS eigenvalue [eV$^2$]"),
]
for ax, train, val, name in curves:
    ax.semilogy(range(n_epochs), train, label="Training loss")
    ax.semilogy(range(n_epochs), val,   label="Validation loss")
    ax.set_title(f"Loss on {name}")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.5)
axs[0].set_ylabel("MSE loss")

plt.suptitle("CNN training curves")
plt.tight_layout()
save_fig("p1e_training_curves")
plt.show()

print("Final validation loss wf =", val_losses_wf[-1])
print("Final validation loss E  =", val_losses_E[-1])
```

Output:
```text
[figure removed]
Final validation loss wf = 0.002774992724880576
Final validation loss E  = 0.0013679834082722664
```

<!-- cell 36 -->
```python
def plot_wavefunction_results(psi_pred, psi_true, x, n_show=5, save_as=None):
    to_np = lambda a: a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    psi_pred = to_np(psi_pred)[:n_show]
    psi_true = to_np(psi_true)[:n_show]

    _, axs = plt.subplots(1, 3, figsize=(12, 4), sharex=True)

    axs[0].plot(x, psi_pred.T)
    axs[1].plot(x, psi_true.T)
    axs[2].plot(x, (psi_pred - psi_true).T)

    plt.suptitle('Ground-state wavefunctions for different potentials', y=1)
    axs[0].set_title('Predicted', fontsize=9)
    axs[1].set_title('True', fontsize=9)
    axs[2].set_title('Difference', fontsize=9)

    axs[0].set_ylabel(r'$\psi_0$ [nm$^{-1/2}$]')
    for ax in axs:
        ax.set_xlabel('x [nm]')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    save_fig(save_as)
    plt.show()


with torch.no_grad():
    psi_pred, E0_pred = wf_cnn(V_test_t)
plot_wavefunction_results(psi_pred, evec_test, d['x_inter_nm'].squeeze(), n_show=15, save_as="p1e_wavefunctions")
```

Output:
```text
[figure removed]
```

<!-- cell 37 -->
```python
print("Ground state on all validation potentials:")
E0_err  = E0_pred.numpy() - eval_test.numpy()
psi_err = psi_pred.numpy() - evec_test.numpy()
dx = d['deltax_nm'].item()

E0_rms     = np.sqrt((E0_err**2).mean())
E0_spread  = eval_test.numpy().std()

# Relative L2 error ||psi_pred - psi_true|| / ||psi_true|| for each potential.
# The true psi_0 are normalized (sum psi^2 dx = 1), so the denominator is 1.
psi_true_norm = np.sqrt((evec_test.numpy()**2).sum(axis=1) * dx)   # check: should be 1
psi_l2_err    = np.sqrt((psi_err**2).sum(axis=1) * dx) / psi_true_norm

print(f"E0   RMS error {E0_rms*1000:6.1f} meV, spread {E0_spread*1000:6.1f} meV, error/spread {E0_rms/E0_spread:.3f}")
print(f"psi0 relative L2 error: mean {psi_l2_err.mean():.3f}, median {np.median(psi_l2_err):.3f}, "
      f"max {psi_l2_err.max():.3f}   (norm of true psi_0: {psi_true_norm.mean():.4f})")
print((psi_l2_err > 0.3).sum(), "of", len(psi_l2_err), "above 30%")
```

Output:
```text
Ground state on all validation potentials:
E0   RMS error   37.0 meV, spread  675.1 meV, error/spread 0.055
psi0 relative L2 error: mean 0.095, median 0.069, max 0.548   (norm of true psi_0: 1.0000)
13 of 500 above 30%
```

**Q: In the dataset, the ground state has been chosen to be positive everywhere. Why is it possible to make this choice for the ground state, and why is it helpful when training the network?**

**A:** The Schrödinger equation is linear, so an eigenfunction multiplied by $-1$ is still a normalized, real eigenfunction of the same system. The sign also has no physical consequence, since observable quantities depend on $|\psi|^2$.

Since the sign is arbitrary, very similar potentials could be randomly assigned opposite signs to their target wavefunction. 
The network would then learn from the targets by trying to minimize the mean squared error loss:
$$
MSE = \frac{1}{n} \sum_{i=1}^n (\psi_i - \hat \psi_i)^2
$$
If the target $\psi_i$ has random sign (so it would average to 0), the prediction $\hat \psi_i$ that minimizes the expression tends to 0.
This would flatten all our predicted eigenfunctions to zero across the whole considered space.

If instead we fix the targets so that $\psi_i^{(0)}>0$ always, this ambiguity is avoided entirely.
We make this choice for the ground state because the GS eigenfunction of a particle has no nodes, so it's either all negative or all positive.

# Problem 2 – toy model
In this problem the Schrödinger equation is reduced to two grid points, for which the exact solution is known, so that the effect of adding physics information to a network can be studied in detail.

# 2(a) Discretisation
We divide the domain $x\in[-\frac{L}{2},\frac{L}{2}]$ into three equal intervals, so that there are two interior points $x_1 < x_2$ and the wave function vanishes at the walls,
$$x_0 = -\frac{L}{2}, \quad x_1, \quad x_2, \quad x_3 = \frac{L}{2}, \quad \Delta x = \frac{L}{3}, \quad \psi_0 = \psi_3 = 0.$$
The second derivative is approximated by the central finite difference
$$\left.\frac{\partial^2 \psi}{\partial x^2}\right|_{x_i} \approx \frac{\psi_{i-1} - 2\psi_i + \psi_{i+1}}{\Delta x^2}.$$
Inserting this into Eq. (1) at $x_1$ and $x_2$ and using $\psi_0 = \psi_3 = 0$ gives
$$(2d + V_1)\,\psi_1 - d\,\psi_2 = E\,\psi_1, \qquad -d\,\psi_1 + (2d + V_2)\,\psi_2 = E\,\psi_2,$$
which is Eq. (3) with
$$d = \frac{\hbar^2}{2m^*\Delta x^2} = \frac{9\hbar^2}{2m^*L^2}.$$

# 2(b) Solution of the 2×2 problem
Non-trivial solutions exist only if $\det(EI - H) = 0$, that is,
$$(E - 2d - V_1)(E - 2d - V_2) - d^2 = 0.$$
With $V_1 = V_0 - \frac{\Delta V}{2}$, $V_2 = V_0 + \frac{\Delta V}{2}$ and $\varepsilon = E - 2d - V_0$, this becomes
$$\left(\varepsilon + \frac{\Delta V}{2}\right)\left(\varepsilon - \frac{\Delta V}{2}\right) - d^2 = \varepsilon^2 - \left(\frac{\Delta V}{2}\right)^2 - d^2 = 0,$$
so that $\varepsilon = \pm\sqrt{d^2 + (\Delta V/2)^2}$ and
$$E_\mp = 2d + V_0 \mp \sqrt{d^2 + \left(\frac{\Delta V}{2}\right)^2},$$
which is Eq. (4).

The first row of $(H - EI)\psi = 0$ reads $(2d + V_1 - E)\psi_1 - d\psi_2 = 0$, which gives
$$\frac{\psi_2}{\psi_1} = \frac{2d + V_1 - E}{d} = 2 - \frac{E - V_1}{d} \equiv r,$$
in agreement with Eq. (5). Together with $\psi_1^2 + \psi_2^2 = 1$ this gives $\psi_1^2(1 + r^2) = 1$, and with the convention $\psi_1 > 0$,
$$\psi_1 = \frac{1}{\sqrt{1 + r^2}}, \qquad \psi_2 = \frac{r}{\sqrt{1 + r^2}}.$$

From here on we work in units where $d = 1$ and define $s = \sqrt{1 + \Delta V^2/4}$. Inserting $E_\mp$ in $r$ gives $E = 2 + V_0 - s$ and $r = s - \Delta V/2 > 0$ for the ground state, so both components are positive and the wave function has no node. For the excited state, $E = 2 + V_0 + s$ and $r = -s - \Delta V/2 < 0$, so the components have opposite signs and there is one node. The wave function therefore depends only on $\Delta V$, while $V_0$ only shifts the energy. The code below checks these expressions against a numerical eigenvalue solver.

<!-- cell 40 -->
```python
# Saves the current figure as a vector PDF in Report/Figures; call it before plt.show().
# Report figures are resized to the width they are printed at (6.7 in for the full page, 3.3 in for one
# column), so that the fonts stay readable, and the figure title is left out because the caption replaces it.
from pathlib import Path

FIG_DIR = Path("Report") / "Figures"
REPORT_SIZES = {
    'p2c_ground': (6.7, 2.6, (0, 0.1, 1, 1)),
    'p2c_excited': (6.7, 2.6, (0, 0.1, 1, 1)),
    'p2d_ground': (6.7, 2.6, (0, 0.1, 1, 1)),
    'p2d_excited_naive': (6.7, 2.6, (0, 0.1, 1, 1)),
    'p2d_excited_fixed': (6.7, 2.6, (0, 0.1, 1, 1)),
    'p2e_energy_shift': (3.3, 3.4),
}

def save_fig(name):
    if name is None:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    title = fig._suptitle
    if title is not None:
        title.set_visible(False)
    if name in REPORT_SIZES:
        w, h, *rect = REPORT_SIZES[name]                # optional rect keeps room for a figure legend
        fig.set_size_inches(w, h)
        fig.tight_layout(rect=rect[0] if rect else None)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if title is not None:
        title.set_visible(True)
```

<!-- cell 41 -->
```python
torch.set_default_dtype(torch.float64)   # double precision is cheap for networks this small

def analytic(V0, dV, state="ground"):
    """Exact E, psi1, psi2 of the 2x2 model, in units d = 1 and with psi1 > 0."""
    V0 = np.asarray(V0, dtype=float)
    dV = np.asarray(dV, dtype=float)
    s = np.sqrt(1 + dV**2 / 4)
    if state == "ground":
        E, r = 2 + V0 - s, s - dV / 2
    elif state == "excited":
        E, r = 2 + V0 + s, -s - dV / 2
    else:
        raise ValueError(state)
    psi1 = 1 / np.sqrt(1 + r**2)
    return E, psi1, r * psi1

# check against a numerical eigenvalue solver for a few random (V0, dV)
rng = np.random.default_rng(0)
for V0, dV in rng.uniform(-3, 3, size=(5, 2)):
    V1, V2 = V0 - dV / 2, V0 + dV / 2
    H = np.array([[2 + V1, -1], [-1, 2 + V2]])
    w, v = np.linalg.eigh(H)          # ascending eigenvalues, eigenvectors in columns
    v = v * np.sign(v[0])             # sign convention psi1 > 0
    ok_g = np.allclose([w[0], *v[:, 0]], analytic(V0, dV, "ground"))
    ok_e = np.allclose([w[1], *v[:, 1]], analytic(V0, dV, "excited"))
    print(f"V0={V0:5.2f} dV={dV:5.2f}  ground ok: {ok_g}  excited ok: {ok_e}")
```

Output:
```text
V0= 0.82 dV=-1.38  ground ok: True  excited ok: True
V0=-2.75 dV=-2.90  ground ok: True  excited ok: True
V0= 1.88 dV= 2.48  ground ok: True  excited ok: True
V0= 0.64 dV= 1.38  ground ok: True  excited ok: True
V0= 0.26 dV= 2.61  ground ok: True  excited ok: True
```

# 2(c) Data-only network
The network is a multilayer perceptron $f_\theta : (V_0, \Delta V) \mapsto (E, \psi_1, \psi_2)$ with two hidden layers of ten $\tanh$ neurons. The training set consists of the exact solutions at $(V_0, \Delta V) = (0, \frac{1}{2}), (-1, 1), (0, 2)$, and the loss is the mean squared error
$$\mathcal{L}_{\text{data}} = \frac{1}{9} \sum_{k=1}^{3} \left\| f_\theta\left(V_0^{(k)}, \Delta V^{(k)}\right) - (E, \psi_1, \psi_2)^{(k)} \right\|^2.$$
One network is trained for the ground state and one for the excited state, each with Adam for 1000 full-batch steps and a learning rate of $5 \cdot 10^{-3}$. The predictions are evaluated along the line $V_0 = 0$, $\Delta V \in [-5, 5]$. The point $(-1, 1)$ is not on this line, so only two of the three data points appear in the plots.

<!-- cell 43 -->
```python
# shared definitions for (c), (d) and (e)
X_data = torch.tensor([[0.0, 0.5], [-1.0, 1.0], [0.0, 2.0]])     # (V0, dV) of the three data points

# 9 x 21 collocation points for the physics terms in (d) and (e)
G = torch.cartesian_prod(torch.linspace(-2, 2, 9), torch.linspace(-5, 5, 21))

# evaluation line V0 = 0 used in all plots
dV_plot = np.linspace(-5, 5, 201)
X_plot = torch.tensor(np.stack([np.zeros_like(dV_plot), dV_plot], axis=1))

def make_mlp(hidden=10):
    """MLP (V0, dV) -> (E, psi1, psi2) with two hidden tanh layers."""
    return nn.Sequential(nn.Linear(2, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, 3))

def physics_terms(X, out, c=None):
    """Mean of ||H psi - E psi||^2 and of (psi1^2 + psi2^2 - 1)^2 over X; H + cI if c is given (part e)."""
    V0, dV = X[:, 0], X[:, 1]
    V1, V2 = V0 - dV / 2, V0 + dV / 2
    E, p1, p2 = out[:, 0], out[:, 1], out[:, 2]
    shift = 0 if c is None else c
    r1 = (2 + V1 + shift - E) * p1 - p2            # first row of (H + cI - E) psi
    r2 = -p1 + (2 + V2 + shift - E) * p2           # second row
    residual = (r1**2 + r2**2).mean()
    norm = ((p1**2 + p2**2 - 1) ** 2).mean()
    return residual, norm

def train(state, physics=False, seed=0, E_diff=0.0, trainable_c=False, extra=None,
          epochs=1000, lr=5e-3, w_phys=1.0):
    """Train one network; returns (net, c, loss history)."""
    torch.manual_seed(seed)
    net = make_mlp()
    c = nn.Parameter(torch.zeros(())) if trainable_c else None
    params = list(net.parameters()) + ([c] if c is not None else [])
    opt = torch.optim.Adam(params, lr=lr)

    E, p1, p2 = analytic(X_data[:, 0].numpy(), X_data[:, 1].numpy(), state)
    Y = torch.tensor(np.stack([E + E_diff, p1, p2], axis=1))   # targets, energies shifted in part (e)

    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        loss = ((net(X_data) - Y) ** 2).mean()                  # data term
        if physics:
            out_G = net(G)
            res, norm = physics_terms(G, out_G, c)
            loss = loss + w_phys * (res + norm)                 # physics terms
            if extra is not None:
                loss = loss + extra(G, out_G)                   # extra penalty for the excited state in (d)
        loss.backward()
        opt.step()
        history.append(loss.item())
    return net, c, history

def predict(net, X=X_plot):
    with torch.no_grad():
        return net(X).numpy()

def plot_comparison(state, nets, title, save_as=None):
    """E, psi1 and psi2 against dV at V0 = 0, with the exact curve, the networks and the data."""
    exact = analytic(0, dV_plot, state)
    data = analytic(X_data[:, 0].numpy(), X_data[:, 1].numpy(), state)
    on_line = X_data[:, 0].numpy() == 0
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for j, (ax, lab) in enumerate(zip(axes, [r"$E$ [d]", r"$\psi_1$", r"$\psi_2$"])):
        ax.plot(dV_plot, exact[j], "k-", lw=2.5, label="analytical")
        for name, net in nets.items():
            ax.plot(dV_plot, predict(net)[:, j], "--", lw=1.8, label=name)
        ax.plot(X_data[on_line, 1].numpy(), data[j][on_line], "ro", ms=8, label="data (V0=0)")
        ax.set_xlabel(r"$\Delta V$ [d]")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_fig(save_as)
    plt.show()

def max_error(net, state, E_diff=0.0):
    E, p1, p2 = analytic(0, dV_plot, state)
    return np.abs(predict(net) - np.stack([E + E_diff, p1, p2], axis=1)).max(axis=0)
```

<!-- cell 44 -->
```python
nets_c = {}
for state in ["ground", "excited"]:
    nets_c[state], _, hist = train(state, physics=False)
    print(f"{state:8s} final training loss {hist[-1]:.2e}   max |error| on V0=0 line (E, psi1, psi2):",
          np.round(max_error(nets_c[state], state), 3))
    plot_comparison(state, {"data-only MLP": nets_c[state]}, f"2(c) {state} state, data only",
                    save_as=f"p2c_{state}")
```

Output:
```text
ground   final training loss 2.14e-35   max |error| on V0=0 line (E, psi1, psi2): [1.589 0.384 0.391]
[figure removed]
excited  final training loss 1.66e-10   max |error| on V0=0 line (E, psi1, psi2): [6.385 0.703 0.436]
[figure removed]
```

# Comments on (2c)
Both networks fit the training data almost exactly, with final losses of $2 \cdot 10^{-35}$ for the ground state and $2 \cdot 10^{-10}$ for the excited state. Close to the two data points on the line the predictions follow the analytical curves, but away from them they drift. For $\Delta V < 0$, where there are no data, the ground-state energy stays near 1 instead of falling to $-0.69$, and $\psi_1$ even becomes negative. The largest errors on the line are $1.6\,d$ in the ground-state energy and $6.4\,d$ in the excited-state energy, and up to 0.4 and 0.7, respectively, in the wave-function components. Three points cannot determine a function of two variables, and nothing in the loss requires the outputs to be a normalised eigenpair of $H$, so the network returns one of many smooth functions that pass through the data.

# 2(d) Adding physics information
Two physics terms are added to the loss, the residual of the eigenvalue equation and the normalisation condition. They are evaluated at $N_c = 9 \times 21$ collocation points $(V_0, \Delta V) \in [-2, 2] \times [-5, 5]$. These points need no labels, because $H$ follows directly from the inputs. The total loss is
$$\mathcal{L} = \mathcal{L}_{\text{data}} + \frac{1}{N_c} \sum_{\text{colloc.}} \left( \| H\psi - E\psi \|^2 + (\psi_1^2 + \psi_2^2 - 1)^2 \right),$$
where $(E, \psi_1, \psi_2)$ are the network outputs. The physics terms vanish exactly when the output is a normalised eigenpair of $H$. The network and the training settings are the same as in (c), and we start with the ground state.

<!-- cell 47 -->
```python
# ground state with the physics terms
net_g_phys, _, hist = train("ground", physics=True)
print("data only     max |error| (E, psi1, psi2):", np.round(max_error(nets_c["ground"], "ground"), 3))
print("with physics  max |error| (E, psi1, psi2):", np.round(max_error(net_g_phys, "ground"), 3))
plot_comparison("ground", {"data only": nets_c["ground"], "data + physics": net_g_phys},
                "2(d) ground state", save_as="p2d_ground")
```

Output:
```text
data only     max |error| (E, psi1, psi2): [1.589 0.384 0.391]
with physics  max |error| (E, psi1, psi2): [0.026 0.006 0.006]
[figure removed]
```

# Comments on (2d), ground state
Adding the physics terms helps considerably for the ground state. The network now follows the analytical curves along the entire line, including $\Delta V < 0$ where there are no data. The largest error drops from 1.6 to 0.026 in $E$ and from about 0.4 to 0.006 in $\psi_1$ and $\psi_2$. The physics terms restrict the output to an eigenpair of $H$ at every collocation point, and the data only have to select which eigenpair.

<!-- cell 49 -->
```python
# excited state with the same physics terms
net_e_phys, _, hist = train("excited", physics=True)
print("with physics  max |error| (E, psi1, psi2):", np.round(max_error(net_e_phys, "excited"), 3))
plot_comparison("excited", {"data only": nets_c["excited"], "data + physics": net_e_phys},
                "2(d) excited state, naive physics loss", save_as="p2d_excited_naive")

# network output compared with both eigenpairs along V0 = 0
out = predict(net_e_phys)
Eg, p1g, p2g = analytic(0, dV_plot, "ground")
Ee, _, _ = analytic(0, dV_plot, "excited")
for i in range(0, 201, 25):
    print(f"dV={dV_plot[i]:5.1f}  E_net={out[i,0]:6.2f}  E_ground={Eg[i]:6.2f}  E_excited={Ee[i]:6.2f}  "
          f"psi_net=({out[i,1]:5.2f},{out[i,2]:5.2f})  psi_ground=({p1g[i]:4.2f},{p2g[i]:4.2f})")
```

Output:
```text
with physics  max |error| (E, psi1, psi2): [5.378 1.425 0.79 ]
[figure removed]
dV= -5.0  E_net= -0.68  E_ground= -0.69  E_excited=  4.69  psi_net=(-0.19,-0.98)  psi_ground=(0.19,0.98)
dV= -3.8  E_net= -0.12  E_ground= -0.12  E_excited=  4.12  psi_net=(-0.25,-0.98)  psi_ground=(0.24,0.97)
dV= -2.5  E_net=  0.40  E_ground=  0.40  E_excited=  3.60  psi_net=(-0.33,-0.95)  psi_ground=(0.33,0.94)
dV= -1.2  E_net=  0.79  E_ground=  0.82  E_excited=  3.18  psi_net=(-0.50,-0.85)  psi_ground=(0.48,0.87)
dV=  0.0  E_net=  2.93  E_ground=  1.00  E_excited=  3.00  psi_net=( 0.68,-0.71)  psi_ground=(0.71,0.71)
dV=  1.2  E_net=  3.16  E_ground=  0.82  E_excited=  3.18  psi_net=( 0.46,-0.87)  psi_ground=(0.87,0.48)
dV=  2.5  E_net=  3.60  E_ground=  0.40  E_excited=  3.60  psi_net=( 0.33,-0.93)  psi_ground=(0.94,0.33)
dV=  3.8  E_net=  4.11  E_ground= -0.12  E_excited=  4.12  psi_net=( 0.24,-0.97)  psi_ground=(0.97,0.24)
dV=  5.0  E_net=  4.70  E_ground= -0.69  E_excited=  4.69  psi_net=( 0.19,-0.99)  psi_ground=(0.98,0.19)
```

# Comments on (2d), excited state
The same approach fails for the excited state. For $\Delta V > 0$ the prediction is correct, but for $\Delta V < 0$ the network returns the ground-state energy, and the table shows that its wave function there is the ground state with the opposite sign, $\psi = -\psi_\text{ground}$. Around $\Delta V = 0$ the energy jumps between the two branches, and the largest errors are 5.4 in $E$ and 1.4 in $\psi_1$.

The physics terms are minimised by any normalised eigenpair of $H$, and both eigenvectors are allowed with either sign. Only the data distinguish between these four solutions, and all three data points have $\Delta V > 0$. Nothing therefore keeps the network on the excited branch for $\Delta V < 0$, where the ground state with a negative sign satisfies the physics loss equally well. The same ambiguity exists for the ground-state network, which in our run stayed on the correct branch.

To fix this, we add two penalty terms at the collocation points that encode what we know from (b). The excited level always lies above the midpoint $\frac{1}{2}\operatorname{tr} H = 2d + V_0$ and the ground level below it, so we penalise $[\max(0, 2d + V_0 - E)]^2$. The sign convention is enforced by penalising $[\max(0, -\psi_1)]^2$.

<!-- cell 51 -->
```python
def excited_constraints(X, out):
    """Penalties that select the excited branch and the sign psi1 >= 0."""
    V0 = X[:, 0]
    E, p1 = out[:, 0], out[:, 1]
    branch = (torch.relu(2 + V0 - E) ** 2).mean()   # E must lie above the midpoint 2d + V0
    sign = (torch.relu(-p1) ** 2).mean()            # psi1 >= 0
    return branch + sign

net_e_fixed, _, hist = train("excited", physics=True, extra=excited_constraints)
print("naive physics  max |error| (E, psi1, psi2):", np.round(max_error(net_e_phys, "excited"), 3))
print("with fix       max |error| (E, psi1, psi2):", np.round(max_error(net_e_fixed, "excited"), 3))
plot_comparison("excited", {"data only": nets_c["excited"], "naive physics": net_e_phys,
                            "physics + branch/sign penalty": net_e_fixed},
                "2(d) excited state with fix", save_as="p2d_excited_fixed")
```

Output:
```text
naive physics  max |error| (E, psi1, psi2): [5.378 1.425 0.79 ]
with fix       max |error| (E, psi1, psi2): [0.062 0.014 0.023]
[figure removed]
```

# Comments on the corrected excited state
With the two penalties the network stays on the excited branch over the whole line. The largest errors fall from 5.4 to 0.062 in $E$, and to 0.014 and 0.023 in $\psi_1$ and $\psi_2$, of the same order as for the ground state. The penalties use only the structure of the analytical solution and no extra labels, so the excited state is learned from the same three data points as before.

# 2(e) Measured data that disagree with the model
We now assume that the measured energy at each data point is $E_{\text{diff}} = 0.5\,d$ higher than predicted by the model, while the wave functions are unchanged. Three ground-state networks are trained on the shifted targets. The first uses the data only, as in (c), and the second adds the physics terms of (d), which now contradict the data. The third replaces $H$ by $H + cI$ in the physics terms, with a scalar $c$ trained together with the network weights. Adding $cI$ shifts every eigenvalue by $c$ and leaves the eigenvectors unchanged, so $c = E_{\text{diff}}$ removes the conflict between data and physics.

<!-- cell 54 -->
```python
# three ground-state networks trained on energies shifted by E_diff
E_diff = 0.5
nets_e = {}
nets_e["data only"], _, _ = train("ground", physics=False, E_diff=E_diff)
nets_e["data + physics"], _, _ = train("ground", physics=True, E_diff=E_diff)
nets_e["data + physics + cI"], c_learned, _ = train("ground", physics=True, E_diff=E_diff, trainable_c=True)
print(f"learned c = {c_learned.item():.4f}  (true E_diff = {E_diff})")

E_true, _, _ = analytic(0, dV_plot, "ground")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(dV_plot, E_true, "k:", lw=2, label="model eigenvalue $E$")
ax.plot(dV_plot, E_true + E_diff, "k-", lw=2.5, label=r"'measured' $E+E_{diff}$")
for name, net in nets_e.items():
    ax.plot(dV_plot, predict(net)[:, 0], "--", lw=1.8, label=name)
    print(f"{name:22s} max |E error| vs E+E_diff: {max_error(net, 'ground', E_diff)[0]:.3f}")
Ed_pts, _, _ = analytic(X_data[:, 0].numpy(), X_data[:, 1].numpy(), "ground")
on_line = X_data[:, 0].numpy() == 0
ax.plot(X_data[on_line, 1].numpy(), Ed_pts[on_line] + E_diff, "ro", ms=8, label="data (V0=0)")
ax.set_xlabel(r"$\Delta V$ [d]")
ax.set_ylabel(r"$E$ [d]")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
save_fig("p2e_energy_shift")
plt.show()
```

Output:
```text
learned c = 0.5073  (true E_diff = 0.5)
data only              max |E error| vs E+E_diff: 1.001
data + physics         max |E error| vs E+E_diff: 0.535
data + physics + cI    max |E error| vs E+E_diff: 0.036
[figure removed]
```

# Comments on (2e)
The data-only network fits the shifted points but extrapolates poorly, as in (c), with a maximum error of 1.0 with respect to $E + E_{\text{diff}}$. With physics information the data and the physics terms are in conflict, and the network compromises between them. Near the measured points it rises towards the data but stays below them, and far from them it follows the unshifted model eigenvalue. Its largest error with respect to the measured energies is 0.54.

With the trainable correction, $c$ converges to 0.507, close to the true shift of 0.5. The corrected Hamiltonian then agrees with the measurements, and the prediction follows $E + E_{\text{diff}}$ for all $\Delta V$, with a maximum error of 0.036. This relies on guessing the form of the missing term correctly. A constant shift is represented exactly by $cI$, but a correction of the wrong form would leave a remaining mismatch.

# Problem 3 – physics-informed CNN
Helpers: the kinetic-energy matrix $T$ and its inverse as torch tensors, the action of $H$ on a batch of wavefunctions, and an example of a split into labelled and unlabelled potentials.

<!-- cell 57 -->
```python
# Saves the current figure as a vector PDF in Report/Figures; call it before plt.show().
# Report figures are resized to the width they are printed at (6.7 in for the full page, 3.3 in for one
# column), so that the fonts stay readable, and the figure title is left out because the caption replaces it.
from pathlib import Path

FIG_DIR = Path("Report") / "Figures"
REPORT_SIZES = {
    'p3a_plain': (6.7, 2.6),
    'p3a_precond': (6.7, 2.6),
    'p3a_comparison': (6.7, 2.7),
    'p3b_errors_vs_N': (6.7, 2.6),
    'p3c_errors_vs_noise': (6.7, 4.4),
}

def save_fig(name):
    if name is None:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    title = fig._suptitle
    if title is not None:
        title.set_visible(False)
    if name in REPORT_SIZES:
        w, h, *rect = REPORT_SIZES[name]                # optional rect keeps room for a figure legend
        fig.set_size_inches(w, h)
        fig.tight_layout(rect=rect[0] if rect else None)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if title is not None:
        title.set_visible(True)
```

<!-- cell 58 -->
```python
torch.set_default_dtype(torch.float32)  # Problem 2 sets float64, which would carry over in the merged notebook

# Reproducible training on the GPU: deterministic cuDNN kernels, and a warning for any operation
# that has no deterministic version (CUBLAS_WORKSPACE_CONFIG must be set before CUDA is first used)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)


class WavefunctionCNN(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.net = nn.Sequential(
            # TODO: define the CNN part of the network according to your liking. 
            nn.Conv1d(1, 16,   kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            
            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(32*32, 128), nn.ReLU(),
        )
        self.E_head = nn.Linear(128, 1)

        self.psi_head = nn.Sequential(
            nn.Linear(128, L),

            # nn.Unflatten(1, (1, L)),
            # nn.Conv1d(1, 8,   kernel_size=5, padding=2),
            # nn.ReLU(),
            # nn.Conv1d(8, 1,   kernel_size=5, padding=2),
            # nn.Flatten()
        )

        

    def forward(self, x):
        features = self.net(x)
        return self.psi_head(features), self.E_head(features).squeeze(1)
```

<!-- cell 59 -->
```python
T_t = torch.tensor(kinetic_energy_operator_eV, dtype=torch.float32, device=device)
T_inv_t = torch.tensor(np.linalg.inv(kinetic_energy_operator_eV), dtype=torch.float32, device=device)  # inverted in float64

def apply_H(psi, V):
    """H psi for a batch of wavefunctions psi and potentials V, both of shape (batch, 99)."""
    return psi @ T_t.T + V * psi

# Example: N labelled potentials, the rest are used without labels
N = 20
V_all = torch.tensor(d['potentials_train'], dtype=torch.float32)
psi0_all = torch.tensor(d['sorted_eigenvectors_train'][:, :, 0], dtype=torch.float32)  # ground states
E0_all = torch.tensor(d['sorted_eigenvalues_train'][:, 0], dtype=torch.float32)
V_lab, psi0_lab, E0_lab = V_all[:N], psi0_all[:N], E0_all[:N]   # labelled
V_unlab = V_all[N:]                                              # unlabelled: potentials only

# Sanity check: the true ground states satisfy H psi = E psi
psi_chk, V_chk, E_chk = psi0_all[:5].to(device), V_all[:5].to(device), E0_all[:5].to(device)
r = apply_H(psi_chk, V_chk) - E_chk[:, None] * psi_chk
print('max residual of true ground states (eV nm^-1/2):', r.abs().max().item())

```

Output:
```text
max residual of true ground states (eV nm^-1/2): 3.1322240829467773e-05
```

<!-- cell 60 -->
```python
# Validation set, in the same (N, 99) form as the helpers above (no channel dimension:
# add .unsqueeze(1) only when calling the network). New names, so they don't clash with P1's.
V_val    = torch.tensor(d['potentials_val'], dtype=torch.float32)                      # (500, 99)
psi0_val = torch.tensor(d['sorted_eigenvectors_val'][:, :, 0], dtype=torch.float32)   # (500, 99)
E0_val   = torch.tensor(d['sorted_eigenvalues_val'][:, 0], dtype=torch.float32)       # (500,)

L = V_all.shape[1]   # 99 grid points
print(V_val.shape, psi0_val.shape, E0_val.shape, L)
```

Output:
```text
torch.Size([500, 99]) torch.Size([500, 99]) torch.Size([500]) 99
```

## Training function and plotting helpers

`train_cnn` trains a fresh `WavefunctionCNN` for a given number of labelled potentials, training type, residual, noise level and loss weights, and returns the model, the loss curves and the validation errors. It is used for all parts of Problem 3.

<!-- cell 62 -->
```python
def weighted_sum(l1, w1, l2, w2):
    w_sum = w1+w2
    w1/=w_sum
    w2/=w_sum
    return w1*l1 + w2*l2


# generalized training function
def train_cnn(V_train, psi_train, E_train,      # full training set, shapes (5000, 99), (5000, 99), (5000,)
              V_val, psi_val, E_val,            # validation set
              N_trained: int, train_type: str, residual: str,
              noise_level: float = 0.0, weights=None, n_epochs: int = 300, seed: int = 0):

    # check the options, to catch typos early
    allowed_types = ("data", "phys_labelled", "phys_all")
    allowed_residuals = ("plain", "precond")
    if train_type not in allowed_types:
        raise ValueError(f"train_type must be one of {allowed_types}, got {train_type!r}")
    if train_type != "data" and residual not in allowed_residuals:
        raise ValueError(f"residual must be one of {allowed_residuals}, got {residual!r}")

    # loss weights: start from the defaults, and let any key passed in `weights` override them,
    # e.g. weights={"res": 5} changes only the residual weight
    default_weights = {"psi": 1.0, "E": 1.0, "res": 1.0, "norm": 1.0}
    weights = {**default_weights, **(weights or {})}

    # all tensors and the network on the GPU if there is one
    V_train, psi_train, E_train, V_val, psi_val, E_val = (
        t.to(device) for t in (V_train, psi_train, E_train, V_val, psi_val, E_val))

    # define cnn, optimizer, losses
    torch.manual_seed(seed)
    wf_cnn = WavefunctionCNN(L).to(device)
    optimizer = torch.optim.Adam(wf_cnn.parameters(), lr=3e-3)# define optimizer
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    loss_wf = nn.MSELoss()
    loss_E  = nn.MSELoss()


    # slicing the dataset 
    V_train_first = V_train[:N_trained]
    psi_train_first = psi_train[:N_trained]
    E_train_first = E_train[:N_trained]

    # physics setup: which potentials the physics terms are evaluated on
    if train_type == "data":
        V_phys = None   # no physics terms
    elif train_type == "phys_labelled":
        V_phys = V_train_first    # TODO: the N_trained labelled potentials
    elif train_type == "phys_all":
        V_phys = V_train    # TODO: all training potentials (labelled + unlabelled)
    else:
        raise ValueError(f"train_type got a bad value: {train_type}. Available options are: \"data\", \"phys_labelled\", \"phys_all\"")


    # noising
    psi_train_first = psi_train_first + torch.randn_like(psi_train_first)*noise_level
    E_train_first   = E_train_first   + torch.randn_like(E_train_first)*noise_level


    # storing the losses
    train_losses_wf, val_losses_wf = [], []
    train_losses_E, val_losses_E = [], []

    phys_res, phys_norm = [], []

    # -------------------- actual training loop --------------------
    for epoch in tqdm(range(n_epochs)):  # TODO: choose a suitable number of epochs
        wf_cnn.train()

        optimizer.zero_grad() # zero the gradients

        out_wf, out_E = wf_cnn(V_train_first.unsqueeze(1))   # forward pass

        tmp_loss_wf = loss_wf(out_wf, psi_train_first)  # calculate the loss on wavefunctions
        tmp_loss_E  = loss_E (out_E,  E_train_first)  # calculate the loss on GS eigenvalue
        tmp_loss_data = weighted_sum(tmp_loss_wf, weights["psi"], tmp_loss_E,  weights["E"])

        if V_phys is not None:
            phys_out_wf, phys_out_E = wf_cnn(V_phys.unsqueeze(1))
            residual_term = apply_H(phys_out_wf, V_phys) - phys_out_E[:, None]*phys_out_wf

            if residual=="precond":
                residual_term = residual_term @ T_inv_t.T

            tmp_loss_residual = (residual_term**2).mean()

            norm_term = (((phys_out_wf**2*deltax_nm).sum(axis=1)-1)**2).mean()
            tmp_loss_phys = weighted_sum(tmp_loss_residual, weights["res"], norm_term,  weights["norm"])

            tmp_loss_tot = weighted_sum(tmp_loss_data, weights["psi"]+weights["E"], tmp_loss_phys,  weights["res"]+weights["norm"])
        else:
            tmp_loss_tot = tmp_loss_data

        # backward pass
        tmp_loss_tot.backward()
        optimizer.step()
        scheduler.step()      # adjust the learning rate for the next epoch

        wf_cnn.eval()
        with torch.no_grad():
            val_out_wf, val_out_E = wf_cnn(V_val.unsqueeze(1))  # forward pass on the validation set 
            tmp_val_loss_wf = loss_wf(val_out_wf, psi_val)  # calculate the loss 
            tmp_val_loss_E  = loss_E (val_out_E,  E_val)  # calculate the loss

        # store the training and validation losses in train_losses and val_losses
        train_losses_wf.append(tmp_loss_wf.item())
        val_losses_wf.append(tmp_val_loss_wf.item())

        train_losses_E.append(tmp_loss_E.item())
        val_losses_E.append(tmp_val_loss_E.item())

        phys_res.append(tmp_loss_residual.item() if V_phys is not None else np.nan)
        phys_norm.append(norm_term.item() if V_phys is not None else np.nan)

    # compute metrics
    E0_err  = (val_out_E - E_val).cpu().numpy()
    psi_err = (val_out_wf - psi_val).cpu().numpy()
    E_RMS  = np.sqrt((E0_err**2).mean())
    Psi_L2 = np.sqrt((psi_err**2).sum(axis=1) * deltax_nm).mean() # /norm=1 by construction
    
    # wrap losses in dicts
    all_losses = {
        'training': {
            'wf': np.array(train_losses_wf),
            'E': np.array(train_losses_E)
        },
        'validation': {
            'wf': np.array(val_losses_wf),
            'E': np.array(val_losses_E)
        },
        'physics':{
            'res': phys_res,
            'norm': phys_norm
        }
    }
    return wf_cnn, all_losses, (E_RMS, Psi_L2)
    
        
```

<!-- cell 63 -->
```python
def print_run_summary(losses, errors, weights):
    """Final errors, plus each loss term at the start and end of training and its share of the total loss."""
    E_RMS, Psi_L2 = errors
    print(f"Validation errors:  E0 RMS = {E_RMS*1000:.1f} meV,  psi0 relative L2 = {Psi_L2:.3f}\n")

    terms = {  # name: (weight key, logged values)
        "data psi": ("psi",  losses["training"]["wf"]),
        "data E":   ("E",    losses["training"]["E"]),
        "residual": ("res",  np.asarray(losses["physics"]["res"])),
        "norm":     ("norm", np.asarray(losses["physics"]["norm"])),
    }
    # weighted contribution w * L of each active term, at the first and last epoch
    contrib = {name: (weights[k] * v[0], weights[k] * v[-1])
               for name, (k, v) in terms.items() if not np.isnan(v[0])}
    tot_start = sum(c[0] for c in contrib.values())
    tot_end   = sum(c[1] for c in contrib.values())

    print(f"{'term':10s} {'weight':>8s} {'start':>11s} {'end':>11s} {'share start':>12s} {'share end':>10s}")
    for name, (k, v) in terms.items():
        if name not in contrib:
            print(f"{name:10s} {'-':>8s} {'(not used)':>11s}")
            continue
        c0, c1 = contrib[name]
        print(f"{name:10s} {weights[k]:8.2g} {v[0]:11.3e} {v[-1]:11.3e} {100*c0/tot_start:11.1f}% {100*c1/tot_end:9.1f}%")

    print(f"\nValidation loss at the end:  psi {losses['validation']['wf'][-1]:.3e},  E {losses['validation']['E'][-1]:.3e}\n")

```

<!-- cell 64 -->
```python
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

def plot_run_comparison(results, reference=None, title=None, save_as=None):
    """Bar chart of the final validation errors of several runs.

    results:   dict {run label: (E_RMS in eV, psi0 relative L2)}, as returned by train_cnn
    reference: label of the run drawn as a dashed line in both panels (e.g. the data-only run)
    """
    labels = list(results)
    E_meV = [results[k][0] * 1000 for k in labels]
    psiL2 = [results[k][1] for k in labels]
    colors = SERIES_COLORS[:len(labels)]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), dpi= 300)
    panels = [(axs[0], E_meV, r"$E_0$ RMS error [meV]", "{:.0f}"),
              (axs[1], psiL2, r"$\psi_0$ relative $L^2$ error", "{:.2f}")]
    for ax, vals, ylabel, fmt in panels:
        bars = ax.bar(labels, vals, color=colors, width=0.6, edgecolor="white", linewidth=2)
        ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=3, fontsize=9, color="#191919")
        if reference is not None:
            ref = vals[labels.index(reference)]
            ax.axhline(ref, color="#666666", linestyle="--", linewidth=1, zorder=0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle(title or "Validation errors (lower is better)")
    plt.tight_layout()
    save_fig(save_as)
    plt.show()

```

## 3(a) Physics terms with N = 20 labelled potentials

Training on N = 20 labelled potentials: data only, then with the physics terms (residual and normalization), first with the plain residual $\|H\psi - E\psi\|^2$, then with the preconditioned residual $\|T^{-1}(H\psi - E\psi)\|^2$.

<!-- cell 66 -->
```python
# All results of the N = 20 runs for 3(a), filled in by the two run cells below:
#   results[residual][run label] = {"model": ..., "losses": ..., "errors": (E_RMS, Psi_L2), "weights": ...}
# with residual "plain" or "precond". Each run cell overwrites only its own entry,
# so the cells can be re-run in any order.
results = {}
```

Study on plain residual

<!-- cell 68 -->
```python
n_epochs = 300

data_weights = {"psi": 1.0, "E": 1.0, "res": 1.0, "norm": 1.0}

data_model, data_losses, data_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='data', residual='plain',
                                    weights=data_weights, n_epochs=n_epochs)


# print_run_summary(data_losses, data_errors, data_weights)

phys_label_weights = {"psi": 1.0, "E": 1.0, "res": 3.0e-4, "norm": 1}
phys_label_model, phys_label_losses, phys_label_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='phys_labelled', residual='plain',
                                    weights=phys_label_weights, n_epochs=n_epochs)


# print_run_summary(phys_label_losses, phys_label_errors, phys_label_weights)

phys_all_weights = {"psi": 1.0, "E": 1.0, "res": 3.0e-4, "norm": 1}
phys_all_model, phys_all_losses, phys_all_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='phys_all', residual='plain',
                                    weights=phys_all_weights, n_epochs=n_epochs)


# print_run_summary(phys_all_losses, phys_all_errors, phys_all_weights)

# store this cell's runs in the results dict
results["plain"] = {
    "data only": {"model": data_model, "losses": data_losses, "errors": data_errors, "weights": data_weights},
    "physics labelled": {"model": phys_label_model, "losses": phys_label_losses, "errors": phys_label_errors, "weights": phys_label_weights},
    "physics all": {"model": phys_all_model, "losses": phys_all_losses, "errors": phys_all_errors, "weights": phys_all_weights},
}

```

Output:
```text
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
```

Study on preconditioned residual

<!-- cell 70 -->
```python
n_epochs = 300

data_weights = {"psi": 1.0, "E": 1.0, "res": 1.0, "norm": 1.0}

data_model, data_losses, data_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='data', residual='precond',
                                    weights=data_weights, n_epochs=n_epochs)


# print_run_summary(data_losses, data_errors, data_weights)

phys_label_weights = {"psi": 1.0, "E": 1.0, "res": 1, "norm": 1}
phys_label_model, phys_label_losses, phys_label_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='phys_labelled', residual='precond',
                                    weights=phys_label_weights, n_epochs=n_epochs)


# print_run_summary(phys_label_losses, phys_label_errors, phys_label_weights)

phys_all_weights = {"psi": 1.0, "E": 1.0, "res": 1, "norm": 1}
phys_all_model, phys_all_losses, phys_all_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='phys_all', residual='precond',
                                    weights=phys_all_weights, n_epochs=n_epochs)


# print_run_summary(phys_all_losses, phys_all_errors, phys_all_weights)


phys_all_no_res_weights = {"psi": 1.0, "E": 1.0, "res": 0, "norm": 1}
phys_all_no_res_model, phys_all_no_res_losses, phys_all_no_res_errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                    N_trained=20, train_type='phys_all', residual='precond',
                                    weights=phys_all_no_res_weights, n_epochs=n_epochs)

# store this cell's runs in the results dict
results["precond"] = {
    "data only": {"model": data_model, "losses": data_losses, "errors": data_errors, "weights": data_weights},
    "physics labelled": {"model": phys_label_model, "losses": phys_label_losses, "errors": phys_label_errors, "weights": phys_label_weights},
    "physics all": {"model": phys_all_model, "losses": phys_all_losses, "errors": phys_all_errors, "weights": phys_all_weights},
    "normalization only": {"model": phys_all_no_res_model, "losses": phys_all_no_res_losses, "errors": phys_all_no_res_errors, "weights": phys_all_no_res_weights},
}

```

Plots of errors on $E_i$ and $\psi_i$ for 
- $N$ datapoints only
- w/ physics information on the $N$ datapoints 
- w/ physics information on the whole dataset

<!-- cell 72 -->
```python
plot_run_comparison({label: run["errors"] for label, run in results["plain"].items()},
                    reference="data only",
                    title="N = 20, plain residual: validation errors (lower is better)",
                    save_as="p3a_plain")

plot_run_comparison({label: run["errors"] for label, run in results["precond"].items()
                     if label != "normalization only"},
                    reference="data only",
                    title="N = 20, preconditioned residual: validation errors (lower is better)",
                    save_as="p3a_precond")

# the plotted errors as numbers
for residual in ("plain", "precond"):
    for label, run in results[residual].items():
        print(f"{residual:8s} {label:20s} E0 RMS {run['errors'][0]*1000:6.1f} meV   psi0 L2 {run['errors'][1]:.3f}")
```

Output:
```text
[figure removed]
[figure removed]
plain    data only            E0 RMS  216.6 meV   psi0 L2 0.260
plain    physics labelled     E0 RMS  241.5 meV   psi0 L2 0.518
plain    physics all          E0 RMS  269.0 meV   psi0 L2 0.402
precond  data only            E0 RMS  216.6 meV   psi0 L2 0.260
precond  physics labelled     E0 RMS  203.3 meV   psi0 L2 0.258
precond  physics all          E0 RMS  101.3 meV   psi0 L2 0.150
precond  normalization only   E0 RMS  240.2 meV   psi0 L2 0.252
```

Both residuals in one figure. The data-only and normalization-only runs don't depend on the residual type.

**Q:** How does [the preconditioning] change the results? Explain why the preconditioned residual works better. 

**A:** residual = $(H − E)\psi = (H − E)\psi_\text{true} + (H − E)\delta = (H − E)\delta$, where $\delta$ is the error associated with the prediction $\psi$ of $\psi_\text{true}$.

$H - E = T + (V - E)$, where $T$ is symmetric, so the error $\delta$ can be written as a combination of the eigenvectors of $T$. For this $T$ (a finite-difference second derivative with $\psi = 0$ at the walls), the eigenvectors are sine waves on the grid.

- eigenvec. w/ lowest eigenval. $T_{min}$ is half sine
- eigenvec. w/ highest eigenval. $T_{max}$ is zig-zag (sign changes every grid point)

<!-- cell 75 -->
```python
T_eigenval = np.linalg.eigvalsh(kinetic_energy_operator_eV)

T_min = T_eigenval.min()
T_max = T_eigenval.max()

print(f"Min. T eigenvalue: \t{T_min:.3f}\teV")
print(f"Max. T eigenvalue: \t{T_max:.3f}\teV")
```

Output:
```text
Min. T eigenvalue: 	0.224	eV
Max. T eigenvalue: 	909.622	eV
```

residual loss = $\sum$ residual $^2 = \sum$ $\|(H − E)\delta\|^2$

-  eigenvec. w/ lowest eigenval. loss:  $T_{min} = 0.22$ eV is so small that the $(V-E)\delta$ term, of order 1 eV, dominates, so the loss is $\sim (1 \text{eV})^2\|\delta\|^2$
-  eigenvec. w/ highest eigenval. loss: $\approx \|T_{max} \delta\|^2 = (910 \text{eV})^2\|\delta\|^2$

So the same $\delta$ would penalize, by about six orders of magnitude more, the high-energy high-frequency components of the error.
The loss and its gradients are dominated by the high-frequency parts of the error, so the smooth errors get almost no training signal.

The preconditioner applies $T^{-1}$ to both sides of the equation. In doing so it basically removes the scaling by the eigenvalue, leaving $T^{-1}T\delta = \delta$ as a measure of the loss. This way all frequencies get penalized approximately the same. The remaining term $T^{-1}(V-E)\delta$ is not negligible for the smoothest components, but it stays of the order of $\delta$, so the imbalance disappears.

This has effects on the physics-informed CNNs:
- Data only runs are untouched (only the physics terms are touched)
- Every physics-informed network obtains better results compared to the plain residual (they were worse than data-only before).

<!-- cell 77 -->
```python
plot_run_comparison({
        "data only\nprecond":          results["precond"]["data only"]["errors"],
        "norm. only\nprecond":         results["precond"]["normalization only"]["errors"],
        "phys. all,\nplain": results["plain"]["physics all"]["errors"],
        "phys. all,\nprecond": results["precond"]["physics all"]["errors"],
    },
    reference="data only\nprecond",
    title="N = 20: plain vs preconditioned residual (lower is better)",
    save_as="p3a_comparison")
```

Output:
```text
[figure removed]
```

The figure above compares, for N = 20, the data-only CNN, the CNN with only the normalization term (residual weight 0, so the residual type doesn't matter), and the CNN with physics terms on all potentials, with the plain and with the preconditioned residual. 

The normalization alone gives about the same errors as data only, and the plain residual makes them worse; only the physics-informed preconditioned residual improves on data only (E₀: 217 → 101 meV, ψ₀: 0.26 → 0.15). 
The gain therefore comes from the preconditioned residual, not from the normalization term.

## 3(b) Dependence on the number of labelled potentials

Validation accuracy for N = 10, 20, 50, 100, 500 labelled potentials, for the three training types: (i) data only, (ii) data + physics terms on the N labelled potentials, (iii) data + physics terms on all training potentials. Preconditioned residual, same weights as in 3(a).

<!-- cell 80 -->
```python
n_epochs = 300
Ns = (10, 20, 50, 100, 500)
allowed_types = ("data", "phys_labelled", "phys_all")
data_weights = {"psi": 1.0, "E": 1.0, "res": 1, "norm": 1} # same as 3(a) 

results_err = {}

for typ in allowed_types:
    temp = []
    for N in Ns:
        _, _, errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val, 
                                        N_trained=N, train_type=typ, residual='precond',
                                        weights=data_weights, n_epochs=n_epochs)
        temp.append(errors)
    results_err[typ] = np.array(temp)

# the errors as numbers: E0 RMS (meV) / psi0 relative L2 for each N
print("N     " + "".join(f"{n:>14d}" for n in Ns))
for typ in allowed_types:
    print(f"{typ:14s}" + "".join(f"{e*1000:7.0f}/{p:.3f}" for e, p in results_err[typ]))
```

Output:
```text
N                 10            20            50           100           500
data              339/0.446    217/0.260    163/0.193    107/0.150     52/0.111
phys_labelled     316/0.439    203/0.258    168/0.186    116/0.148     54/0.120
phys_all          123/0.166    101/0.150     78/0.139     70/0.131     47/0.114
```

<!-- cell 81 -->
```python
import matplotlib.ticker as mticker

TYPE_LABELS = {"data": "data only", "phys_labelled": "physics labelled", "phys_all": "physics all"}

def plot_errors_vs_N(Ns, results_err, title=None, save_as=None):
    """Validation errors against the number of labelled potentials, one line per training type.

    results_err: dict {train_type: array of shape (len(Ns), 2)}, columns (E_RMS in eV, psi0 relative L2)
    """
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    panels = [(axs[0], 0, 1000, r"$E_0$ RMS error [meV]"),
              (axs[1], 1, 1,    r"$\psi_0$ relative $L^2$ error")]
    for ax, col, scale, ylabel in panels:
        for k, (typ, errs) in enumerate(results_err.items()):
            ax.plot(Ns, np.asarray(errs)[:, col] * scale, marker="o", markersize=6, linewidth=2,
                    color=SERIES_COLORS[k], label=TYPE_LABELS.get(typ, typ))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        # readable log-scale y ticks at 1, 2, 5 x 10^k, written as plain numbers
        ax.yaxis.set_major_locator(mticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("number of labelled potentials N")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False)
    fig.suptitle(title or "Validation errors vs number of labelled potentials (lower is better)")
    plt.tight_layout()
    save_fig(save_as)
    plt.show()


plot_errors_vs_N(Ns, results_err,
                 title=f"Preconditioned residual, {n_epochs} epochs: validation errors vs N (lower is better)",
                 save_as="p3b_errors_vs_N")
```

Output:
```text
[figure removed]
```

**Q:** When is the physics information most useful, and why?

**A:** Referring to the figure above: Using physics info on the labelled data is about the same as using the data alone.
Since the $\psi_i$ and $E_i$ are already fitted, the residuals add little more information.
<br>
On the other hand, if the physics from all data is used, the gains are substantial and bigger in proportion for lower numbers of labelled data N.
If we have a small N, most of the available information is held in the Schrödinger equation applied to the rest of the potentials in the dataset, which explains why the gain is better at small N. As N grows, so does the percentage of potentials used during training, which explains the seeming convergence of errors at high N.


**Q:** Note that in this one-dimensional problem it is actually cheap to compute labels for all potentials with a conventional solver. 
In what kinds of problems would labelled data be expensive while unlabelled data is cheap?

**A:** Whenever the creation of training data is really expensive, be it computationally e.g. obtained by solving 3D p.d.e. problems for fluid dynamics, reactor physics etc., or experimentally. 
Unlabelled data is basically just an input, while the labels require finding the solution of the problem given that input.
The physics term is just a _check_ (cheap), it never _solves_ the equation (expensive).


## 3(c) Robustness to noisy labels

Gaussian noise of increasing standard deviation (up to 0.2 nm $^{-1/2}$ for the wavefunctions and 0.2 eV for the energies) is added to the labels of the training potentials; the potentials themselves are exact. The three training types are trained for N = 50 and N = 500, and evaluated on the noise-free validation labels. Preconditioned residual, same weights as in 3(a) and 3(b).

<!-- cell 84 -->
```python
n_epochs = 300
noise_levels = (0, 0.05, 0.1, 0.2)   # std of the label noise: nm^-1/2 for psi_0, eV for E_0
Ns_noise = (50, 500)                 
allowed_types = ("data", "phys_labelled", "phys_all")
data_weights = {"psi": 1.0, "E": 1.0, "res": 1, "norm": 1} # same as 3(a)

# results_noise[N][train_type] = array of shape (len(noise_levels), 2): (E_RMS in eV, psi0 relative L2) per noise level
results_noise = {}

for N in Ns_noise:
    results_noise[N] = {}
    for typ in allowed_types:
        temp = []
        for noise in noise_levels:
            _, _, errors = train_cnn(V_all,psi0_all,E0_all,V_val,psi0_val,E0_val,
                                     N_trained=N, train_type=typ, residual='precond',
                                     noise_level=noise, weights=data_weights, n_epochs=n_epochs)
            temp.append(errors)
        results_noise[N][typ] = np.array(temp)

# the errors as numbers: E0 RMS (meV) / psi0 relative L2 for each noise level
for N in Ns_noise:
    print(f"N = {N}, noise " + "  ".join(f"{s:>10}" for s in noise_levels))
    for typ in allowed_types:
        print(f"  {typ:14s}" + "".join(f"{e*1000:7.0f}/{p:.3f}" for e, p in results_noise[N][typ]))
```

Output:
```text
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
N = 50, noise          0        0.05         0.1         0.2
  data              163/0.193    176/0.208    199/0.240    289/0.398
  phys_labelled     168/0.186    176/0.191    180/0.201    210/0.244
  phys_all           78/0.139     78/0.142     81/0.153     87/0.189
N = 500, noise          0        0.05         0.1         0.2
  data               52/0.111     54/0.118     72/0.125    144/0.172
  phys_labelled      54/0.120     54/0.121     57/0.125     72/0.141
  phys_all           47/0.114     49/0.116     54/0.119     68/0.132
```

<!-- cell 85 -->
```python
def plot_errors_vs_noise(noise_levels, results_noise, title=None, save_as=None):
    """Validation errors against the label-noise level: one row per N, one line per training type.

    results_noise: dict {N: {train_type: array of shape (len(noise_levels), 2)}},
                   columns (E_RMS in eV, psi0 relative L2)
    """
    Ns_plot = list(results_noise)
    fig, axs = plt.subplots(len(Ns_plot), 2, figsize=(10, 3.6 * len(Ns_plot)), sharex=True, squeeze=False)

    for row, N in enumerate(Ns_plot):
        panels = [(axs[row, 0], 0, 1000, r"$E_0$ RMS error [meV]"),
                  (axs[row, 1], 1, 1,    r"$\psi_0$ relative $L^2$ error")]
        for ax, col, scale, ylabel in panels:
            for k, (typ, errs) in enumerate(results_noise[N].items()):
                ax.plot(noise_levels, np.asarray(errs)[:, col] * scale, marker="o", markersize=6,
                        linewidth=2, color=SERIES_COLORS[k], label=TYPE_LABELS.get(typ, typ))
            ax.set_title(f"N = {N}", fontsize=10)
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            ax.set_xticks(noise_levels)
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)

    for ax in axs[-1]:
        ax.set_xlabel(r"label noise std  [nm$^{-1/2}$ for $\psi_0$, eV for $E_0$]")
    axs[-1, 0].legend(frameon=False, loc="upper left")
    fig.suptitle(title or "Validation errors vs label noise (lower is better)")
    plt.tight_layout()
    save_fig(save_as)
    plt.show()


plot_errors_vs_noise(noise_levels, results_noise,
                     title=f"Preconditioned residual, {n_epochs} epochs: validation errors vs label noise (lower is better)",
                     save_as="p3c_errors_vs_noise")
```

Output:
```text
[figure removed]
```

**Q:**  Evaluate the accuracy on the validation set using the noise-free labels.
Which type of network is most robust to noise in the training data, and why?

**A:** Varying the amount of noise on the labelled data, we can see that the data-only network is the most reactive to the change. 
The physics informed networks are less responsive to the addition of noise and, as shown previously, their performance seems to converge as $N$ grows.
Interestingly, for high $N$ the performance at low noise is pretty much the same for all of the networks, while as the noise increases the physics-informed CNNs prove much more robust than the data-only CNN counterpart.

An explanation of this comes from the fact that the physics terms of the physics-informed CNN, which work on the exact potentials, do not actually see the noise, which is only added to the labels.

# Problem 4 – PINNs
In this problem a network that takes the position $x$ as input is trained to satisfy the Schrödinger equation for a single potential, the first one in the validation set. The helpers below evaluate $V(x)$ at any position from its Fourier coefficients, in a differentiable way and in double precision, and compute integrals over the well with Gauss–Legendre quadrature.

<!-- cell 88 -->
```python
# Saves the current figure as a vector PDF in Report/Figures; call it before plt.show().
# Report figures are resized to the width they are printed at (6.7 in for the full page, 3.3 in for one
# column), so that the fonts stay readable, and the figure title is left out because the caption replaces it.
from pathlib import Path

FIG_DIR = Path("Report") / "Figures"
REPORT_SIZES = {
    'p4_reference': (6.7, 2.5),
    'p4b_energy_training': (6.7, 2.6),
    'p4b_wavefunctions': (6.7, 2.5),
    'p4c_variational': (6.7, 3.3),
    'p4d_reconstruction': (6.7, 4.2),
}

def save_fig(name):
    if name is None:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    title = fig._suptitle
    if title is not None:
        title.set_visible(False)
    if name in REPORT_SIZES:
        w, h, *rect = REPORT_SIZES[name]                # optional rect keeps room for a figure legend
        fig.set_size_inches(w, h)
        fig.tight_layout(rect=rect[0] if rect else None)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if title is not None:
        title.set_visible(True)
```

<!-- cell 89 -->
```python
L_nm = d['L_nm'].item()
KMAX = int(d['fourier_KMAX'].item())
coeffs_val = d['potential_coeffs_val']   # columns: a0, a_1..a_KMAX, b_1..b_KMAX

def V_of_x(x, coeffs):
    """V(x) in eV at positions x (torch tensor, nm) for one potential with Fourier coefficients coeffs."""
    c = torch.as_tensor(coeffs, dtype=x.dtype)
    k = torch.arange(1, KMAX + 1, dtype=x.dtype)
    phase = 2 * np.pi * x[..., None] * k / L_nm
    return c[0] + torch.cos(phase) @ c[1:KMAX + 1] + torch.sin(phase) @ c[KMAX + 1:]

x_grid = torch.tensor(d['x_inter_nm'].squeeze(), dtype=torch.float64)
print('check against the stored potential:',
      np.abs(V_of_x(x_grid, coeffs_val[0]).numpy() - d['potentials_val'][0]).max())

# Gauss-Legendre quadrature on [-L/2, L/2]:  integral of f(x) dx  ~  (w_q * f(x_q)).sum()
nodes, weights = np.polynomial.legendre.leggauss(200)
x_q = torch.tensor(nodes * L_nm / 2)
w_q = torch.tensor(weights * L_nm / 2)
print('check: integral of 1 =', w_q.sum().item(), ' integral of x^2 =', (w_q * x_q**2).sum().item(), '(exact', L_nm**3 / 12, ')')

```

Output:
```text
check against the stored potential: 1.3322676295501878e-15
check: integral of 1 = 5.0  integral of x^2 = 10.416666666666547 (exact 10.416666666666666 )
```

# Reference solution
The dataset values come from the finite-difference matrix on the 99-point grid and therefore contain a small discretisation error. A PINN solves the continuous equation, so we compare it with the same finite-difference problem solved on a 20 times finer grid ($\Delta x = 0.0025$ nm), which we take as the exact solution. Positions are given in nm and energies in eV, and all calculations in this problem use double precision.

<!-- cell 91 -->
```python
import scipy.linalg

torch.set_default_dtype(torch.float64)         # the assignment's hint: PINNs train more easily in float64
torch.set_num_threads(1)                       # small networks run faster on one thread
torch.manual_seed(0)
c_kin = hbar2DivBy2meff_eVnm2                  # hbar^2 / (2 m*) in eV nm^2

# plot settings and a colour-blind-safe palette
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]

coeffs0 = coeffs_val[0]                              # Fourier coefficients of validation potential 0
V_grid0 = d['potentials_val'][0]                     # V on the 99-point grid
E_dataset = d['sorted_eigenvalues_val'][0, :5]        # dataset energies (eV)
psi_dataset = d['sorted_eigenvectors_val'][0]         # (99, 5), sum(psi^2) * dx = 1

# reference solution on a 20 times finer grid
n_fine = 1999
h = L_nm / (n_fine + 1)
x_fine = torch.linspace(-L_nm / 2 + h, L_nm / 2 - h, n_fine)
V_fine = V_of_x(x_fine, coeffs0).numpy()
E_ref = scipy.linalg.eigh_tridiagonal(2 * c_kin / h**2 + V_fine, -c_kin / h**2 * np.ones(n_fine - 1),
                                      select='i', select_range=(0, 4), eigvals_only=True)
print("c_kin = hbar^2/2m* =", round(c_kin, 4), "eV nm^2")
print("dataset energies   (dx = 0.05 nm)  :", np.round(E_dataset, 5))
print("reference energies (dx = 0.0025 nm):", np.round(E_ref, 5))

# the potential with its five lowest levels, and the three lowest dataset wave functions
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(x_fine, V_fine, "k-", lw=2)
for n in range(5):
    axes[0].axhline(E_ref[n], color="0.55", ls=":", lw=1)
    axes[0].text(2.55, E_ref[n], f"$E_{n}$", va="center", fontsize=9)
axes[0].set_xlabel("x (nm)"); axes[0].set_ylabel("V(x) and energy levels (eV)")
axes[0].set_title("Validation potential 0 with its five lowest levels")
for n in range(3):
    axes[1].plot(x_grid, psi_dataset[:, n], color=COLORS[n], ls=STYLES[n], lw=1.8, label=fr"$\psi_{n}$")
axes[1].axhline(0, color="0.8", lw=0.8)
axes[1].set_xlabel("x (nm)"); axes[1].set_ylabel(r"$\psi(x)$ (nm$^{-1/2}$)")
axes[1].set_title("Dataset wave functions"); axes[1].legend()
fig.tight_layout(); save_fig("p4_reference"); plt.show()
```

Output:
```text
c_kin = hbar^2/2m* = 0.5687 eV nm^2
dataset energies   (dx = 0.05 nm)  : [-0.40329  0.03238  1.32518  3.28505  5.0657 ]
reference energies (dx = 0.0025 nm): [-0.40303  0.03349  1.32693  3.2897   5.07763]
[figure removed]
```

# 4(a) PINN loss with a fixed energy
The network $\psi_\theta(x)$ takes the position as input, and its derivatives $\psi_\theta'$ and $\psi_\theta''$ are obtained by automatic differentiation. At collocation points $x_1, \dots, x_N$ inside the well, the residual of the Schrödinger equation is
$$r_\theta(x) = -\frac{\hbar^2}{2m^*}\psi_\theta''(x) + V(x)\psi_\theta(x) - E\psi_\theta(x).$$
For a fixed $E$, the loss is the mean squared residual plus a term that enforces $\psi = 0$ at the walls,
$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} r_\theta(x_i)^2 + \lambda_{\text{BC}}\left[\psi_\theta\left(-\tfrac{L}{2}\right)^2 + \psi_\theta\left(\tfrac{L}{2}\right)^2\right],$$
where $\lambda_{\text{BC}}$ weights the boundary term.

The equation is linear and homogeneous, so $\psi \equiv 0$ satisfies it for every $E$ together with the boundary conditions. The network can reach this solution by setting the weights of its last layer to zero, which gives the global minimum $\mathcal{L} = 0$ and contains no information about $E$ or $\psi$. Since this minimum is easy for the optimiser to find, an extra term is needed, for example a normalisation penalty $\left(\int \psi_\theta^2\,dx - 1\right)^2$ with the integral computed by quadrature. With this term, a solution with zero loss exists only when $E$ is exactly an eigenvalue, and any other energy leaves a non-zero loss.

In principle one could train one PINN for each $E$ on a grid and look for the energies where the loss drops to zero. Each grid point requires a full training run, and the grid must be fine because the loss vanishes only at the eigenvalues themselves. A run that has not fully converged also leaves a small loss at every energy, so the dips are hard to locate and closely spaced levels may not be resolved. A conventional eigenvalue solver finds all the levels at a fraction of this cost.

# 4(b) PINN with a trainable energy
We now make $E$ a trainable parameter, optimised together with the network weights. The boundary conditions are built into the network as $\psi_\theta(x) = \left(x + \frac{L}{2}\right)\left(\frac{L}{2} - x\right)\text{NN}_\theta(x)$, so the loss only contains the residual and the normalisation term,
$$\mathcal{L}(\theta, E) = \frac{1}{N} \sum_i r_\theta(x_i)^2 + \left(\int \psi_\theta^2\,dx - 1\right)^2,$$
with $N = 199$ evenly spaced points and the integral computed with the 200-point Gauss–Legendre rule.

$\text{NN}_\theta$ has three hidden layers of 32 $\tanh$ neurons, with the input scaled to $[-1, 1]$. We use $\tanh$ rather than ReLU, since the second derivative of ReLU is zero almost everywhere and would carry no information about $\psi''$. The derivatives are computed by calling `torch.autograd.grad` twice with `create_graph=True`, which keeps them differentiable so that the loss can be back-propagated to the weights.

To see how the result depends on the starting value, we train from five initial energies between $-1$ and $6$ eV. Each run uses Adam for 8000 steps, with a learning rate decaying from $3 \cdot 10^{-3}$ to $3 \cdot 10^{-5}$ on a cosine schedule. The final energy is assigned to the nearest reference level, and the number of nodes of the wave function is counted as a check.

<!-- cell 94 -->
```python
class PsiNet(nn.Module):
    """psi(x) = (x + L/2)(L/2 - x) * NN(x): zero at both walls for any weights."""
    def __init__(self, width=32, depth=3):
        super().__init__()
        layers, n_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.Tanh()]
            n_in = width
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                                   # x: 1-D tensor of positions (nm)
        nn_out = self.net((x / (L_nm / 2)).unsqueeze(-1)).squeeze(-1)
        return (x + L_nm / 2) * (L_nm / 2 - x) * nn_out

def derivs(net, x):
    """psi, psi' and psi'' at x by automatic differentiation."""
    x = x.clone().requires_grad_(True)
    psi = net(x)
    dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi.sum(), x, create_graph=True)[0]
    return psi, dpsi, d2psi

x_col = torch.linspace(-L_nm / 2, L_nm / 2, 201)[1:-1]     # 199 interior collocation points
V_col = V_of_x(x_col, coeffs0)                               # exact V there, from the Fourier series
V_q = V_of_x(x_q, coeffs0)                                   # V at the quadrature nodes

def train_pinn(E_init, iters=8000, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    net = PsiNet()
    E = nn.Parameter(torch.tensor(float(E_init)))            # the energy is trained too
    opt = torch.optim.Adam(list(net.parameters()) + [E], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr / 100)
    history = []                                              # (loss, E) per step
    for it in range(iters):
        opt.zero_grad()
        psi, _, d2psi = derivs(net, x_col)
        residual = -c_kin * d2psi + V_col * psi - E * psi      # Schrodinger residual
        norm = (w_q * net(x_q) ** 2).sum()                      # integral of psi^2
        loss = (residual ** 2).mean() + (norm - 1) ** 2
        loss.backward()
        opt.step(); sched.step()
        history.append((loss.item(), E.item()))
    return net, np.array(history)

def count_nodes(net):
    with torch.no_grad():
        p = net(x_fine).numpy()
    p = p[np.abs(p) > 1e-3 * np.abs(p).max()]                 # ignore numerical zeros
    return int((np.diff(np.sign(p)) != 0).sum())

def compare_psi(net, n):
    """Max |psi_net - psi_dataset_n| on the grid, after matching the sign."""
    with torch.no_grad():
        p = net(x_grid).numpy()
    ref = psi_dataset[:, n]
    return np.abs(np.sign(p @ ref) * p - ref).max()

E_inits = [-1.0, 0.0, 1.5, 3.5, 6.0]
pinn_runs = {}
for E_init in E_inits:
    t0 = time.time()
    net, hist = train_pinn(E_init)
    with torch.no_grad():
        norm = (w_q * net(x_q) ** 2).sum().item()
    E_fin = hist[-1, 1]
    level = int(np.argmin(np.abs(E_ref - E_fin)))
    pinn_runs[E_init] = dict(net=net, hist=hist, E=E_fin, level=level, norm=norm, time=time.time() - t0)
    print(f"E_init = {E_init:5.1f} eV -> E = {E_fin:8.5f} eV | nearest level E_{level} = {E_ref[level]:8.5f} | "
          f"nodes {count_nodes(net)} | int psi^2 = {norm:.3f} | final loss {hist[-1, 0]:.1e} | {time.time() - t0:.0f} s")
```

Output:
```text
E_init =  -1.0 eV -> E = -0.40085 eV | nearest level E_0 = -0.40303 | nodes 0 | int psi^2 = 1.000 | final loss 4.0e-04 | 10 s
E_init =   0.0 eV -> E = -0.40057 eV | nearest level E_0 = -0.40303 | nodes 0 | int psi^2 = 1.000 | final loss 3.7e-04 | 10 s
E_init =   1.5 eV -> E = -0.40056 eV | nearest level E_0 = -0.40303 | nodes 0 | int psi^2 = 1.000 | final loss 3.6e-04 | 10 s
E_init =   3.5 eV -> E =  1.32699 eV | nearest level E_2 =  1.32693 | nodes 2 | int psi^2 = 1.000 | final loss 5.8e-04 | 10 s
E_init =   6.0 eV -> E =  5.94377 eV | nearest level E_4 =  5.07763 | nodes 3 | int psi^2 = 0.000 | final loss 1.0e+00 | 10 s
```

<!-- cell 95 -->
```python
# energy during training for every starting value
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (E_init, run) in enumerate(pinn_runs.items()):
    ax.plot(run["hist"][:, 1], color=COLORS[i], ls=STYLES[i], lw=1.8, label=f"start {E_init:g} eV")
for n in range(5):
    ax.axhline(E_ref[n], color="0.55", ls=":", lw=1)
    ax.text(8150 + 450 * (n % 2), E_ref[n], f"$E_{n}$", va="center", fontsize=9)   # alternate sides: E0, E1 are close
ax.set_xlabel("training step"); ax.set_ylabel("trainable energy E (eV)")
ax.set_title("Trainable energy during training")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
ax.set_ylim(-1.3, 7.5)
fig.tight_layout(); save_fig("p4b_energy_training"); plt.show()

# comparison with the dataset and the reference; collapsed runs are marked
print(f"{'start':>6} {'level':>5} {'E_PINN':>10} {'E_dataset':>10} {'E_ref':>10} {'PINN-ref':>9} {'data-ref':>9} {'max|dpsi|':>9}")
for E_init, run in pinn_runs.items():
    n = run["level"]
    if run["norm"] < 0.5:
        print(f"{E_init:6.1f}   collapsed to psi ~ 0 (int psi^2 = {run['norm']:.1e}), E stuck at {run['E']:.3f} eV")
        continue
    print(f"{E_init:6.1f} {n:5d} {run['E']:10.5f} {E_dataset[n]:10.5f} {E_ref[n]:10.5f} "
          f"{run['E'] - E_ref[n]:9.1e} {E_dataset[n] - E_ref[n]:9.1e} {compare_psi(run['net'], n):9.1e}")

# one wave function for each level found, against the dataset
shown = {}
for E_init, run in pinn_runs.items():
    if run["norm"] > 0.5 and run["level"] not in shown:
        shown[run["level"]] = run
fig, axes = plt.subplots(1, len(shown), figsize=(4.5 * len(shown), 3.3), squeeze=False)
for ax, (n, run) in zip(axes[0], sorted(shown.items())):
    with torch.no_grad():
        p = run["net"](x_fine).numpy()
    p *= np.sign(p @ np.interp(x_fine.numpy(), x_grid.numpy(), psi_dataset[:, n]))
    ax.plot(x_fine, p, color=COLORS[0], lw=2, label="PINN")
    ax.plot(x_grid[::3], psi_dataset[::3, n], "o", mfc="none", mec="k", ms=4, label="dataset")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("x (nm)"); ax.set_ylabel(fr"$\psi_{n}(x)$ (nm$^{{-1/2}}$)")
    ax.set_title(fr"PINN state with E = {run['E']:.4f} eV (level $E_{n}$)"); ax.legend()
fig.tight_layout(); save_fig("p4b_wavefunctions"); plt.show()
```

Output:
```text
[figure removed]
 start level     E_PINN  E_dataset      E_ref  PINN-ref  data-ref max|dpsi|
  -1.0     0   -0.40085   -0.40329   -0.40303   2.2e-03  -2.6e-04   7.4e-02
   0.0     0   -0.40057   -0.40329   -0.40303   2.5e-03  -2.6e-04   7.8e-02
   1.5     0   -0.40056   -0.40329   -0.40303   2.5e-03  -2.6e-04   7.9e-02
   3.5     2    1.32699    1.32518    1.32693   6.3e-05  -1.7e-03   2.2e-03
   6.0   collapsed to psi ~ 0 (int psi^2 = 2.7e-06), E stuck at 5.944 eV
[figure removed]
```

# Comments on (4b)
The runs starting at $-1.0$, $0.0$ and $1.5$ eV converge to the ground state, with $E$ between $-0.4009$ and $-0.4006$ eV and a wave function without nodes. The run starting at $3.5$ eV converges to the second excited state, $E = 1.32699$ eV with two nodes, even though $E_3 = 3.29$ eV is closer to its starting value. No run finds the first excited state $E_1 = 0.033$ eV, although the run starting at $0.0$ eV begins right next to it. The run starting at $6.0$ eV collapses to the trivial solution. Its $\int \psi^2\,dx$ falls to about $3 \cdot 10^{-6}$ and the loss stays at 1, the value of the normalisation term alone. The gradient of the loss with respect to $E$ is $-\frac{2}{N}\sum_i r_\theta(x_i)\psi_\theta(x_i)$, which is quadratic in $\psi$, so once $\psi \approx 0$ the energy stops moving, here at $5.94$ eV.

The final level is therefore not simply the one nearest to the starting energy. The run starting at 1.5 eV, only 0.17 eV above $E_2$, still ends in the ground state, which suggests that the smooth, nodeless $\psi_0$ is the easiest state for the network to represent. Higher starting energies can settle in an excited state, but far from a level, and especially at high energies, the residual is reduced most easily by shrinking $\psi$ towards zero.

The PINN results are not expected to be identical to the dataset. The dataset comes from the 99-point finite-difference matrix, whose levels lie $2.6 \cdot 10^{-4}$ eV below the reference for $E_0$ and $1.7 \cdot 10^{-3}$ eV below it for $E_2$, while the PINN solves the continuous equation with an error set by its training. For $E_2$ the PINN is closer to the reference than the dataset, with an energy error of $6.3 \cdot 10^{-5}$ eV and a wave function that matches the dataset to $2.2 \cdot 10^{-3}$ nm$^{-1/2}$. The ground-state runs are less accurate. Their energies lie $2.2$–$2.5 \cdot 10^{-3}$ eV above the reference, and their wave functions differ from the dataset by up to $7.9 \cdot 10^{-2}$ nm$^{-1/2}$ because they miss the small shoulder of $\psi_0$ on the left side of the well.

# 4(c) Variational formulation
Here the loss is the Rayleigh quotient
$$E[\psi_\theta] = \frac{\int \left(\frac{\hbar^2}{2m^*}(\psi_\theta')^2 + V\psi_\theta^2\right)dx}{\int \psi_\theta^2\,dx},$$
with both integrals computed by Gauss–Legendre quadrature and the boundary conditions built in as before. Only the first derivative is needed, and there is no trainable energy and no normalisation term, since the quotient does not change when $\psi$ is multiplied by a constant. The network is the same as in 4(b) and is trained for 3000 steps with the same optimiser settings.

For the first excited state we train a second network $\phi_\theta$ and evaluate the quotient on its component orthogonal to the trained and frozen ground state $\psi_0$,
$$\tilde{\phi} = \phi_\theta - \frac{\int \phi_\theta \psi_0\,dx}{\int \psi_0^2\,dx}\,\psi_0, \qquad \tilde{\phi}' = \phi_\theta' - \frac{\int \phi_\theta \psi_0\,dx}{\int \psi_0^2\,dx}\,\psi_0'.$$
This Gram–Schmidt step makes $\tilde{\phi}$ orthogonal to $\psi_0$ by construction, so no penalty term is needed.

<!-- cell 98 -->
```python
def first_derivs(net, x):
    """psi and psi' at x by automatic differentiation."""
    x = x.clone().requires_grad_(True)
    psi = net(x)
    dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    return psi, dpsi

def train_rayleigh(iters=3000, lr=3e-3, seed=0, ground_net=None):
    torch.manual_seed(seed)
    net = PsiNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr / 100)
    if ground_net is not None:                       # frozen ground state, for the excited state
        p0, dp0 = first_derivs(ground_net, x_q)
        p0, dp0 = p0.detach(), dp0.detach()
    history = []
    for it in range(iters):
        opt.zero_grad()
        psi, dpsi = first_derivs(net, x_q)
        if ground_net is not None:                   # project out the ground state (Gram-Schmidt)
            a = (w_q * psi * p0).sum() / (w_q * p0 * p0).sum()
            psi, dpsi = psi - a * p0, dpsi - a * dp0
        numerator = (w_q * (c_kin * dpsi ** 2 + V_q * psi ** 2)).sum()
        denominator = (w_q * psi ** 2).sum()
        E = numerator / denominator                  # Rayleigh quotient = loss
        E.backward()
        opt.step(); sched.step()
        history.append(E.item())
    return net, np.array(history)

t0 = time.time(); var0, hist_v0 = train_rayleigh(); time_v0 = time.time() - t0
t0 = time.time(); var1, hist_v1 = train_rayleigh(seed=1, ground_net=var0); time_v1 = time.time() - t0

def variational_psi(net, x, ground_net=None):
    """Normalised (and, for the excited state, projected) wave function of a Rayleigh-trained network at x."""
    with torch.no_grad():
        p, pq = net(x), net(x_q)
        if ground_net is not None:
            p0, p0q = ground_net(x), ground_net(x_q)
            a = (w_q * pq * p0q).sum() / (w_q * p0q ** 2).sum()
            p, pq = p - a * p0, pq - a * p0q
        return (p / torch.sqrt((w_q * pq ** 2).sum())).numpy()

def psi_error(p, n):
    """Max |psi - psi_dataset_n| on the grid after matching the sign."""
    ref = psi_dataset[:, n]
    return np.abs(np.sign(p @ ref) * p - ref).max()

pinn_ground = pinn_runs[-1.0]                    # ground-state PINN from 4(b), for comparison
print(f"{'method':<22}{'E (eV)':>10}{'E - E_ref':>11}{'max|dpsi|':>11}{'time (s)':>10}")
print(f"{'PINN, ground (b)':<22}{pinn_ground['E']:10.5f}{pinn_ground['E'] - E_ref[0]:11.1e}"
      f"{compare_psi(pinn_ground['net'], 0):11.1e}{pinn_ground['time']:10.1f}")
print(f"{'Rayleigh, ground':<22}{hist_v0[-1]:10.5f}{hist_v0[-1] - E_ref[0]:11.1e}"
      f"{psi_error(variational_psi(var0, x_grid), 0):11.1e}{time_v0:10.1f}")
print(f"{'Rayleigh, 1st excited':<22}{hist_v1[-1]:10.5f}{hist_v1[-1] - E_ref[1]:11.1e}"
      f"{psi_error(variational_psi(var1, x_grid, var0), 1):11.1e}{time_v1:10.1f}")
print("dataset E0, E1:", np.round(E_dataset[:2], 5), "  reference E0, E1:", np.round(E_ref[:2], 5))
print("lowest Rayleigh quotient seen during the ground-state training minus E_ref[0]:", f"{hist_v0.min() - E_ref[0]:.1e}")
```

Output:
```text
method                    E (eV)  E - E_ref  max|dpsi|  time (s)
PINN, ground (b)        -0.40085    2.2e-03    7.4e-02      10.0
Rayleigh, ground        -0.40272    3.0e-04    3.8e-03       1.9
Rayleigh, 1st excited    0.03350    1.4e-05    1.5e-03       2.0
dataset E0, E1: [-0.40329  0.03238]   reference E0, E1: [-0.40303  0.03349]
lowest Rayleigh quotient seen during the ground-state training minus E_ref[0]: 3.0e-04
```

<!-- cell 99 -->
```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
ax = axes[0]
ax.semilogy(np.abs(pinn_ground["hist"][:, 1] - E_ref[0]), color=COLORS[1], ls="--", lw=1.5, label="PINN, ground state")
ax.semilogy(hist_v0 - E_ref[0], color=COLORS[0], lw=1.8, label="Rayleigh quotient, ground state")
ax.semilogy(hist_v1 - E_ref[1], color=COLORS[2], ls="-.", lw=1.8, label="Rayleigh quotient, 1st excited")
ax.set_xlabel("training step"); ax.set_ylabel(r"$|E - E_\mathrm{ref}|$ (eV)")
ax.set_title("Energy error during training")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, fontsize=8, frameon=False)

ax = axes[1]
for n, net, style in [(0, var0, "-"), (1, var1, "-.")]:
    p = variational_psi(net, x_fine, var0 if n == 1 else None)
    p *= np.sign(p @ np.interp(x_fine.numpy(), x_grid.numpy(), psi_dataset[:, n]))
    ax.plot(x_fine, p, color=COLORS[2 * n], ls=style, lw=2, label=fr"Rayleigh $\psi_{n}$")
    ax.plot(x_grid[::3], psi_dataset[::3, n], "o", mfc="none", mec="k", ms=4,
            label="dataset" if n == 0 else None)
ax.axhline(0, color="0.8", lw=0.8)
ax.set_xlabel("x (nm)"); ax.set_ylabel(r"$\psi(x)$ (nm$^{-1/2}$)")
ax.set_title("Variational wave functions")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8, frameon=False)
fig.tight_layout(); save_fig("p4c_variational"); plt.show()
```

Output:
```text
[figure removed]
```

# Comments on (4c)
The variational network is both more accurate and faster than the PINN. Its ground-state energy is $-0.40272$ eV, $3.0 \cdot 10^{-4}$ eV above the reference, against $2.2 \cdot 10^{-3}$ eV for the PINN, and training takes 1.9 s instead of 10.0 s. Part of the time difference comes from the smaller number of steps, 3000 instead of 8000, but each step is also about twice as fast because only the first derivative is needed. The energy-error plot shows that after 3000 steps the PINN energy is still about $10^{-2}$ eV from the reference, so the variational result is better at equal training length as well. The wave function matches the dataset to $3.8 \cdot 10^{-3}$ nm$^{-1/2}$, and the shoulder of $\psi_0$ that the PINN missed is reproduced. The first excited state is found at $E_1 = 0.03350$ eV, $1.4 \cdot 10^{-5}$ eV above the reference, with a wave-function error of $1.5 \cdot 10^{-3}$ nm$^{-1/2}$.

The loss can never go below the true ground-state energy. The eigenfunctions $\varphi_n$ of the Hamiltonian form an orthonormal basis, so any admissible $\psi$ can be written as $\psi = \sum_n c_n \varphi_n$. Integrating the kinetic term by parts, which is allowed because $\psi$ vanishes at the walls, gives
$$E[\psi] = \frac{\sum_n c_n^2 E_n}{\sum_n c_n^2} \ge E_0,$$
since $E_n \ge E_0$ for every $n$, with equality only for $\psi \propto \varphi_0$. During training every value of the quotient stays above the reference, whereas the PINN energy passes through $E_\text{ref}$ and has no such bound.

If $\psi$ is orthogonal to $\varphi_0$, then $c_0 = 0$ and the same argument gives $E[\psi] \ge E_1$. Minimising the quotient over functions orthogonal to the ground state therefore gives $E_1$, which is what the projection above implements. In practice the trial function is only orthogonal to the approximate $\psi_0$, so the bound $E \ge E_1$ no longer holds exactly and errors in the ground state carry over to the excited state.

# 4(d) Inverse problem: reconstructing the potential
We now assume that the ground-state wave function has been measured at the 99 grid points and that $E_0$ is known, while $V(x)$ is unknown. The measurement is simulated by adding Gaussian noise with standard deviation $\sigma = 0$, $0.005$ and $0.02$ nm$^{-1/2}$ to the dataset wave function, and the potential is reconstructed with two methods.

The first is the direct formula $V(x) = E_0 + \frac{\hbar^2}{2m^*}\frac{\psi_0''(x)}{\psi_0(x)}$, with $\psi_0''$ approximated by a three-point finite difference. The second is a PINN with two networks, $\psi_\theta(x)$ with the boundary conditions built in and $V_\phi(x)$, a plain MLP with three hidden layers of 32 $\tanh$ neurons. They are trained together on
$$\mathcal{L} = \frac{1}{99}\sum_j \left(\psi_\theta(x_j) - \psi_j^{\text{meas}}\right)^2 + \frac{1}{N}\sum_i \left(-\frac{\hbar^2}{2m^*}\psi_\theta''(x_i) + V_\phi(x_i)\psi_\theta(x_i) - E_0\psi_\theta(x_i)\right)^2,$$
where the first term fits the measurement and the second is the Schrödinger residual at the same 199 collocation points as before. We use Adam with a learning rate of $3 \cdot 10^{-3}$ and cosine decay over 20 000 steps. Many steps are needed because $\psi_\theta$ must be learned accurately before $\psi_\theta''/\psi_\theta$ gives a useful potential.

The errors of both methods are reported separately for the region where $\psi_0$ exceeds 25 % of its maximum and for the rest of the well.

<!-- cell 102 -->
```python
E0_meas = float(E_dataset[0])
psi0_true = psi_dataset[:, 0]
noise_levels = [0.0, 0.005, 0.02]
rng = np.random.default_rng(0)
psi_meas = {s: psi0_true + s * rng.standard_normal(n_inter) for s in noise_levels}

def V_direct(psi):
    """V = E0 + c psi''/psi with the 3-point finite difference and psi = 0 at the walls."""
    p = np.concatenate([[0.0], psi, [0.0]])
    d2 = (p[:-2] - 2 * p[1:-1] + p[2:]) / deltax_nm ** 2
    return E0_meas + c_kin * d2 / psi

# region where psi0 exceeds 25 % of its maximum
big_grid = psi0_true > 0.25 * psi0_true.max()
psi0_col = np.interp(x_col.numpy(), x_grid.numpy(), psi0_true)
big_col = psi0_col > 0.25 * psi0_col.max()
print(f"psi0 > 25% of max for x in [{x_grid[big_grid].min():.2f}, {x_grid[big_grid].max():.2f}] nm")

def rms(a): return np.sqrt(np.mean(a ** 2))

V_dir = {}
for s in noise_levels:
    V_dir[s] = V_direct(psi_meas[s])
    err = V_dir[s] - V_grid0
    print(f"direct formula, sigma = {s:<5}: rms |V error| where psi0 is large {rms(err[big_grid]):9.3g} eV, elsewhere {rms(err[~big_grid]):9.3g} eV")
```

Output:
```text
psi0 > 25% of max for x in [-0.25, 2.30] nm
direct formula, sigma = 0.0  : rms |V error| where psi0 is large  4.51e-13 eV, elsewhere  7.64e-13 eV
direct formula, sigma = 0.005: rms |V error| where psi0 is large      5.47 eV, elsewhere       236 eV
direct formula, sigma = 0.02 : rms |V error| where psi0 is large        28 eV, elsewhere  1.04e+04 eV
```

<!-- cell 103 -->
```python
class VNet(nn.Module):
    """Plain MLP for the unknown potential V(x)."""
    def __init__(self, width=32, depth=3):
        super().__init__()
        layers, n_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.Tanh()]
            n_in = width
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        return self.net((x / (L_nm / 2)).unsqueeze(-1)).squeeze(-1)

def train_inverse(psi_measured, iters=20000, lr=3e-3, w_res=1.0, seed=0):
    torch.manual_seed(seed)
    psi_net, V_net = PsiNet(), VNet()
    opt = torch.optim.Adam(list(psi_net.parameters()) + list(V_net.parameters()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr / 100)
    pm = torch.as_tensor(psi_measured)
    for it in range(iters):
        opt.zero_grad()
        data_loss = ((psi_net(x_grid) - pm) ** 2).mean()               # fit the measurement
        psi, _, d2psi = derivs(psi_net, x_col)
        residual = -c_kin * d2psi + V_net(x_col) * psi - E0_meas * psi    # Schrodinger residual
        loss = data_loss + w_res * (residual ** 2).mean()
        loss.backward()
        opt.step(); sched.step()
    return psi_net, V_net, data_loss.item(), (residual ** 2).mean().item()

V_true_col = V_col.numpy()
inverse_runs = {}
for s in noise_levels:
    t0 = time.time()
    psi_net, V_net, dl, rl = train_inverse(psi_meas[s])
    with torch.no_grad():
        Vp = V_net(x_col).numpy()
    err = Vp - V_true_col
    inverse_runs[s] = dict(psi_net=psi_net, V_net=V_net, V=Vp)
    print(f"PINN, sigma = {s:<5}: data loss {dl:.1e}, residual {rl:.1e} | rms |V error| where psi0 is large "
          f"{rms(err[big_col]):.3f} eV (max {np.abs(err[big_col]).max():.3f}), elsewhere {rms(err[~big_col]):.3f} eV | {time.time() - t0:.0f} s")
```

Output:
```text
PINN, sigma = 0.0  : data loss 2.7e-06, residual 5.9e-07 | rms |V error| where psi0 is large 0.076 eV (max 0.193), elsewhere 0.364 eV | 29 s
PINN, sigma = 0.005: data loss 2.6e-05, residual 4.7e-07 | rms |V error| where psi0 is large 0.102 eV (max 0.224), elsewhere 0.330 eV | 29 s
PINN, sigma = 0.02 : data loss 4.6e-04, residual 6.7e-07 | rms |V error| where psi0 is large 0.163 eV (max 0.441), elsewhere 0.645 eV | 28 s
```

<!-- cell 104 -->
```python
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
x_lo, x_hi = x_grid[big_grid].min().item(), x_grid[big_grid].max().item()
for j, s in enumerate(noise_levels):
    ax = axes[0, j]
    ax.axvspan(x_lo, x_hi, color="#56B4E9", alpha=0.15, lw=0)
    ax.plot(x_fine, V_fine, "k-", lw=2, label="true V")
    ax.plot(x_grid, V_dir[s], "s", color="0.45", ms=3, label="direct formula")
    ax.plot(x_col, inverse_runs[s]["V"], color=COLORS[1], ls="--", lw=2, label="PINN")
    ax.set_ylim(-4, 4)
    ax.set_title(fr"noise $\sigma$ = {s} nm$^{{-1/2}}$")
    if j == 0:
        ax.set_ylabel("V(x) (eV)")
        ax.legend(loc="upper left", fontsize=8)
        ax.text(x_lo + 0.05, -3.7, r"$\psi_0$ > 25 % of max", fontsize=8, color="#1f5f8b")
    ax = axes[1, j]
    with torch.no_grad():
        pf = inverse_runs[s]["psi_net"](x_fine).numpy()
    ax.plot(x_grid, psi_meas[s], "o", mfc="none", mec="0.4", ms=3, label="measured")
    ax.plot(x_fine, pf, color=COLORS[1], ls="--", lw=1.8, label=r"PINN $\psi_\theta$")
    ax.set_xlabel("x (nm)")
    if j == 0:
        ax.set_ylabel(r"$\psi_0(x)$ (nm$^{-1/2}$)"); ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Potential reconstructed from a noisy ground state",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); save_fig("p4d_reconstruction"); plt.show()
```

Output:
```text
[figure removed]
```

# Comments on (4d)
Without noise the error of the direct formula is below $10^{-12}$ eV. The dataset wave function is an eigenvector of the same finite-difference matrix, so each row of the eigenvalue equation returns $V_j$ up to rounding errors. With noise the formula breaks down. The second difference divides by $\Delta x^2 = 0.0025$ nm$^2$, so noise with $\sigma = 0.005$ in $\psi$ becomes noise of about $\sigma\sqrt{6}/\Delta x^2 \approx 5$ nm$^{-5/2}$ in $\psi''$, and this is then divided by $\psi$. The rms error is 5.5 eV where $\psi_0$ is large and 236 eV elsewhere, and it grows to 28 eV and $10^4$ eV for $\sigma = 0.02$. Differentiating noisy data amplifies the noise, which makes this inverse problem ill-posed.

The PINN is stable at all noise levels. Where $\psi_0$ is large, its rms error is 0.08, 0.10 and 0.16 eV for the three noise levels, and the shape of the potential is recovered in every case. The network acts as a regulariser, because $\psi_\theta$ is smooth and cannot follow the noise from point to point, and the residual ties $V_\phi$ to the curvature of this smooth function. Without noise the direct formula is far more accurate than the PINN, whose error is 0.08 eV, so the PINN is the better choice only for noisy measurements.

The potential can be reconstructed where $\psi_0$ is large, which for this potential means $-0.25 < x < 2.30$ nm. In the rest of the well, where $\psi_0$ is below about 0.2 nm$^{-1/2}$ and falls to zero at the walls, the rms error of the PINN is three to five times larger (0.33 to 0.65 eV). The potential enters the Schrödinger equation only through the product $V\psi$, so where $\psi \approx 0$ the residual hardly depends on $V$, and the network can only interpolate or extrapolate smoothly. The relative noise $\sigma/\psi$ is also largest there, reaching 20 % at $\psi = 0.1$ nm$^{-1/2}$ for $\sigma = 0.02$. The largest errors lie in this outer region, at the left wall for the two lower noise levels and at the peak at $x \approx -0.6$ nm for $\sigma = 0.02$, where the PINN reaches 3.4 eV against the true 1.8 eV.

# Problem 5 – inverse problem and design
In this problem we go from the energy levels back to the potential, first with a direct network and then with a conditional generative model. The helper below computes the lowest levels of a batch of potentials with an exact eigenvalue solver and is used throughout to check predicted and generated potentials.

<!-- cell 107 -->
```python
# Saves the current figure as a vector PDF in Report/Figures; call it before plt.show().
# Report figures are resized to the width they are printed at (6.7 in for the full page, 3.3 in for one
# column), so that the fonts stay readable, and the figure title is left out because the caption replaces it.
from pathlib import Path

FIG_DIR = Path("Report") / "Figures"
REPORT_SIZES = {
    'p5a_predicted_potentials': (6.7, 4.4, (0, 0, 1, 0.93)),
    'p5b_training_loss': (3.3, 2.4),
    'p5b_samples': (6.7, 2.6, (0, 0, 1, 0.86)),
    'p5c_posterior': (6.7, 5.2),
    'p5d_design': (6.7, 2.9),
}

def save_fig(name):
    if name is None:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    title = fig._suptitle
    if title is not None:
        title.set_visible(False)
    if name in REPORT_SIZES:
        w, h, *rect = REPORT_SIZES[name]                # optional rect keeps room for a figure legend
        fig.set_size_inches(w, h)
        fig.tight_layout(rect=rect[0] if rect else None)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if title is not None:
        title.set_visible(True)
```

<!-- cell 108 -->
```python
T64 = torch.tensor(kinetic_energy_operator_eV, dtype=torch.float64)

def energy_levels(V, k=4):
    """Lowest k energy levels (eV) of a batch of potentials V, shape (batch, 99)."""
    V = torch.as_tensor(V, dtype=torch.float64)
    H = T64 + torch.diag_embed(V)
    return torch.linalg.eigvalsh(H)[:, :k]

E4_train = d['sorted_eigenvalues_train'][:, :4]   # the four lowest levels E0..E3
E4_val = d['sorted_eigenvalues_val'][:, :4]
print('check:', np.abs(energy_levels(d['potentials_val'][:10]).numpy() - E4_val[:10]).max())
```

Output:
```text
check: 1.7486012637846216e-13
```

# Common setup
The networks in this problem are small, so they are trained on the CPU in single precision with fixed random seeds. Energy levels of predicted or generated potentials are always computed with `energy_levels` in double precision. As in Problem 1, inputs and outputs are standardised with training-set statistics, each of the four energies separately and the potentials with a single overall mean and standard deviation.

<!-- cell 110 -->
```python
from torch import optim  # the setup cell above the heading is dropped when merging

torch.set_default_dtype(torch.float32)   # Problem 4 sets float64, which would carry over in the merged notebook
torch.set_num_threads(8)   # a compromise between the large 5(b) network and the small 5(a) one
torch.manual_seed(0)
np.random.seed(0)

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
C_TRUE, C_MIRROR, C_PRED, C_SAMPLE, C_PRIOR = "black", "0.55", "#E69F00", "#0072B2", "0.75"   # figure colours

x_nm = d['x_inter_nm'].squeeze()
L_nm = float(d['L_nm'].item())
V_train, V_val = d['potentials_train'], d['potentials_val']
coeffs_train, coeffs_val = d['potential_coeffs_train'], d['potential_coeffs_val']

# standardisation constants, from the training set only
E_mu, E_sd = E4_train.mean(0), E4_train.std(0)     # per energy level
V_mu, V_sd = V_train.mean(), V_train.std()          # one pair for all grid points
print("energy means (eV):", E_mu.round(3), " stds:", E_sd.round(3))
print(f"potential mean {V_mu:.3f} eV, std {V_sd:.3f} eV")

def f32(a):
    return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)

def norm_E(E):  return f32((E - E_mu) / E_sd)
def norm_V(V):  return f32((V - V_mu) / V_sd)
def denorm_V(v): return v * V_sd + V_mu
```

Output:
```text
energy means (eV): [-0.257  0.908  2.118  3.665]  stds: [0.675 0.578 0.535 0.512]
potential mean -0.004 eV, std 1.120 eV
```

# 5(a) Direct mapping from energy levels to a potential
We train an MLP that takes the four standardised energies $(E_0,E_1,E_2,E_3)$ and returns the potential at the 99 grid points. It has three hidden layers of 256 SiLU neurons and is trained with the MSE loss and Adam (learning rate $10^{-3}$, batch size 128) for 150 epochs. A network of this size can memorise the training set, so 500 training potentials are held out and the weights from the epoch with the lowest error on them are kept. The validation set is used only for the final evaluation.

We report the validation MSE, plot the first four predictions together with the true potentials and their mirror images, and compute the energy levels of the predictions with the exact solver. We also measure how symmetric the predicted potentials are, since this helps to interpret what the network has learned.

<!-- cell 112 -->
```python
# hold out 500 training potentials for early stopping
perm = np.random.default_rng(0).permutation(len(V_train))
i_fit, i_stop = perm[:4500], perm[4500:]
X_fit, Y_fit = norm_E(E4_train[i_fit]), norm_V(V_train[i_fit])
X_stop, Y_stop = norm_E(E4_train[i_stop]), norm_V(V_train[i_stop])

torch.manual_seed(0)
direct_net = nn.Sequential(nn.Linear(4, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                           nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 99))
opt = optim.Adam(direct_net.parameters(), lr=1e-3)
best, best_state, curve = np.inf, None, []
t0 = time.time()
for epoch in range(150):
    order = torch.randperm(len(X_fit))
    for i in range(0, len(X_fit), 128):
        b = order[i:i + 128]
        opt.zero_grad()
        loss = ((direct_net(X_fit[b]) - Y_fit[b]) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        stop_loss = ((direct_net(X_stop) - Y_stop) ** 2).mean().item()
    curve.append(stop_loss)
    if stop_loss < best:                              # keep the best epoch
        best, best_state, best_epoch = stop_loss, {k: v.clone() for k, v in direct_net.state_dict().items()}, epoch
direct_net.load_state_dict(best_state)
print(f"trained in {time.time() - t0:.0f} s; best epoch {best_epoch} (held-out MSE {best:.3f} in standardised units)")

with torch.no_grad():
    V_pred = denorm_V(direct_net(norm_E(E4_val)).numpy().astype(np.float64))
mse_val = ((V_pred - V_val) ** 2).mean()
V_val_sym = 0.5 * (V_val + V_val[:, ::-1])           # mirror average (V(x) + V(-x)) / 2
print(f"validation MSE: {mse_val:.3f} eV^2   (MSE against the mirror-averaged true potential: {((V_pred - V_val_sym) ** 2).mean():.3f} eV^2)")

E_of_pred = energy_levels(V_pred).numpy()
print("energy levels of the predicted potentials vs the input levels, mean |error| per level (eV):",
      np.abs(E_of_pred - E4_val).mean(0).round(3))
print("same, as % of the typical spread of each level:", (100 * np.abs(E_of_pred - E4_val).mean(0) / E_sd).round(1))

def asymmetry(V):
    """||V(x) - V(-x)|| / ||V - mean(V)||, zero for a mirror-symmetric potential."""
    Vc = V - V.mean(1, keepdims=True)
    return np.linalg.norm(V - V[:, ::-1], axis=1) / np.linalg.norm(Vc, axis=1)
print(f"mean asymmetry: true validation potentials {asymmetry(V_val).mean():.2f}, predicted {asymmetry(V_pred).mean():.2f}")
```

Output:
```text
trained in 5 s; best epoch 13 (held-out MSE 0.607 in standardised units)
validation MSE: 0.771 eV^2   (MSE against the mirror-averaged true potential: 0.251 eV^2)
energy levels of the predicted potentials vs the input levels, mean |error| per level (eV): [0.403 0.12  0.112 0.08 ]
same, as % of the typical spread of each level: [59.7 20.8 21.  15.6]
mean asymmetry: true validation potentials 1.35, predicted 0.21
```

<!-- cell 113 -->
```python
# first four validation potentials, their mirror images and the predictions
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for ax, i in zip(axes.flat, range(4)):
    ax.plot(x_nm, V_val[i], color=C_TRUE, lw=2, label="true V(x)")
    ax.plot(x_nm, V_val[i, ::-1], color=C_MIRROR, ls="--", lw=1.5, label="mirror image V(-x)")
    ax.plot(x_nm, V_pred[i], color=C_PRED, ls="-.", lw=2, label="network prediction")
    err = np.abs(E_of_pred[i] - E4_val[i]).max()
    ax.set_title(f"potential {i}, largest level error {err:.2f} eV", fontsize=9)
    ax.set_ylabel("V (eV)")
for ax in axes[1]:
    ax.set_xlabel("x (nm)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
save_fig("p5a_predicted_potentials")
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 114 -->
```python
# V(x) and V(-x) have the same levels, also on the grid
V_test = V_val[:200]
print("max |E(V(x)) - E(V(-x))| over 200 validation potentials:",
      np.abs(energy_levels(V_test).numpy() - energy_levels(V_test[:, ::-1].copy()).numpy()).max(), "eV")
J = np.eye(n_inter)[::-1]                              # reversal matrix
print("kinetic matrix unchanged by reversing the grid:", np.allclose(J @ kinetic_energy_operator_eV @ J, kinetic_energy_operator_eV))
```

Output:
```text
max |E(V(x)) - E(V(-x))| over 200 validation potentials: 0.0 eV
kinetic matrix unchanged by reversing the grid: True
```

# Comments on (5a)
The network trains in about 5 s. The held-out error is lowest at epoch 13 and does not improve afterwards, so the later epochs only overfit. The validation MSE is $0.77$ eV$^2$, while the variance of the potentials is $1.12^2\approx1.25$ eV$^2$, which means that the network explains only about 40 % of the variation.

The predictions are smooth and almost symmetric, with a mean asymmetry of 0.21 against 1.35 for the true potentials. Validation potential 1 has its well on the left, and the prediction is nearly flat, close to the average of the potential and its mirror image. Potential 2 is already close to symmetric and is predicted well. Measured against the mirror average $\tfrac12[V(x)+V(-x)]$, the MSE drops to $0.25$ eV$^2$.

The energy levels of the predicted potentials do not reproduce the input. The mean errors are $0.40$, $0.12$, $0.11$ and $0.08$ eV for $E_0$ to $E_3$, or 60 %, 21 %, 21 % and 16 % of the spread of each level in the training set. The ground state is affected most, because averaging a well on the left with one on the right gives two wells of half the depth, which raises $E_0$.

To show that $V(x)$ and $V(-x)$ have the same levels, let $\psi$ solve $-\frac{\hbar^2}{2m^*}\psi''(x)+V(x)\psi(x)=E\psi(x)$ with $\psi(\pm L/2)=0$ and define $\phi(x)=\psi(-x)$. Since $\phi''(x)=\psi''(-x)$,

$$-\frac{\hbar^2}{2m^*}\phi''(x)+V(-x)\phi(x)=\Big[-\frac{\hbar^2}{2m^*}\psi''+V\psi\Big](-x)=E\,\psi(-x)=E\,\phi(x).$$

The box is symmetric, so $\phi$ also vanishes at both walls. Every eigenvalue of $V(x)$ is therefore an eigenvalue of $V(-x)$, and the same argument in the other direction shows that the two spectra are identical. The result also holds exactly on the grid, because reversing the order of the grid points leaves the kinetic matrix unchanged. The check above gives a largest level difference of 0 eV over 200 potentials.

The energies therefore cannot distinguish $V(x)$ from $V(-x)$, and both orientations are equally likely in the training set. For a given spectrum, $p(V\mid E)$ has at least two equally likely answers, and a network trained with the MSE loss learns their mean. The predictions are thus closer to the mirror average than to the true potential, which also makes them smoother and more symmetric. Since the mean of two valid potentials is in general not a valid potential for the same spectrum, their levels are also wrong.

# 5(b) Conditional flow matching
Instead of a single potential, we now learn the whole distribution $p(V\mid E)$ with the flow-matching approach from Assignment III. A noise vector $x_0\sim\mathcal N(0,I)$ of length 99 and a standardised training potential $x_1$ are joined by the straight path $x_t=(1-t)\,x_0+t\,x_1$, whose velocity is $x_1-x_0$. A network $v_\theta(x_t,t,c)$, which also receives the energies $c$, is trained to predict this velocity with the loss

$$\mathcal L=\mathbb E_{t,x_0,x_1}\big\|v_\theta(x_t,t,c)-(x_1-x_0)\big\|^2 .$$

New potentials are generated by integrating $dx/dt=v_\theta(x,t,c)$ from fresh noise at $t=0$ to $t=1$ with 100 Heun steps.

The U-Net from Assignment III is replaced by an MLP with four hidden layers of 512 SiLU neurons. Its input is the noisy potential, 32 sine and cosine features of $t$ and the four standardised energies. To model a measurement, Gaussian noise with $\sigma=0.02$ eV is added to the conditioning energies, with new noise drawn in every batch. We train for 20 000 steps with batch size 256 and Adam, with a learning rate starting at $10^{-3}$ and decaying on a cosine schedule.

For the evaluation we draw one sample for each of the 500 validation spectra and compute its levels with the exact solver, so that the result can be compared directly with 5(a). For three spectra we also plot ten samples each.

<!-- cell 117 -->
```python
class FlowMLP(nn.Module):
    """Velocity field v(x_t, t, c) for conditional flow matching."""
    def __init__(self, dim=99, cond_dim=4, width=512, depth=4, n_freq=16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, np.log(1000.0), n_freq)))   # sinusoidal time features
        layers, n_in = [], dim + 2 * n_freq + cond_dim
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.SiLU()]
            n_in = width
        self.net = nn.Sequential(*layers, nn.Linear(width, dim))

    def forward(self, x, t, c):
        tf = t[:, None] * self.freqs[None, :]
        return self.net(torch.cat([x, torch.sin(tf), torch.cos(tf), c], dim=1))

sigma_E = 0.02                                       # eV, noise on the conditioning energies
steps, batch = 20000, 256
torch.manual_seed(0)
flow = FlowMLP()
opt = optim.Adam(flow.parameters(), lr=1e-3)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

Y_all = norm_V(V_train)                              # standardised training potentials
E_all = f32(E4_train)
E_mu_t, E_sd_t = f32(E_mu), f32(E_sd)
flow_loss = []
t0 = time.time()
for step in tqdm(range(steps), mininterval=10):
    idx = torch.randint(0, len(Y_all), (batch,))
    x1 = Y_all[idx]                                   # data
    x0 = torch.randn_like(x1)                         # noise
    t = torch.rand(batch)
    c = (E_all[idx] + sigma_E * torch.randn(batch, 4) - E_mu_t) / E_sd_t   # noisy energies, standardised
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    loss = ((flow(xt, t, c) - (x1 - x0)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    flow_loss.append(loss.item())
flow_train_time = time.time() - t0
print(f"flow matching trained in {flow_train_time:.0f} s; final loss (mean of last 500 steps) {np.mean(flow_loss[-500:]):.3f}")
```

Output:
```text
flow matching trained in 50 s; final loss (mean of last 500 steps) 0.261
```

<!-- cell 118 -->
```python
# training loss per batch and its running mean
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy(flow_loss, color=C_PRIOR, lw=0.5, label="per batch")
w = 200
ax.semilogy(np.arange(w - 1, len(flow_loss)), np.convolve(flow_loss, np.ones(w) / w, mode="valid"),
            color=C_SAMPLE, lw=2, label=f"running mean over {w} steps")
ax.set_xlabel("training step")
ax.set_ylabel("flow-matching loss (MSE of velocity)")
ax.set_title("Conditional flow matching: training loss")
ax.legend()
fig.tight_layout()
save_fig("p5b_training_loss")
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 119 -->
```python
@torch.no_grad()
def sample_flow(E_cond, n=None, n_steps=100, seed=0):
    """Potentials (eV) for one spectrum (4,) with n samples, or for a batch of spectra (m, 4) with one sample each."""
    g = torch.Generator().manual_seed(seed)
    E_cond = np.atleast_2d(E_cond)
    if n is not None:
        E_cond = np.repeat(E_cond, n, axis=0)
    c = norm_E(E_cond)
    x = torch.randn(len(c), 99, generator=g)
    dt = 1.0 / n_steps
    for k in range(n_steps):                          # Heun integration of dx/dt = v(x, t, c)
        t = torch.full((len(c),), k * dt)
        v1 = flow(x, t, c)
        v2 = flow(x + dt * v1, t + dt, c)
        x = x + 0.5 * dt * (v1 + v2)
    return denorm_V(x.numpy().astype(np.float64))

# one sample for each of the 500 validation spectra
V_gen_all = sample_flow(E4_val, seed=1)
E_gen_all = energy_levels(V_gen_all).numpy()
err_gen = np.abs(E_gen_all - E4_val)
print("flow samples: mean |E error| per level (eV):", err_gen.mean(0).round(3))
print("direct net  : mean |E error| per level (eV):", np.abs(E_of_pred - E4_val).mean(0).round(3))
print(f"fraction of samples with all four levels within 0.04 eV: flow {np.mean(err_gen.max(1) < 0.04):.2f}, "
      f"direct net {np.mean(np.abs(E_of_pred - E4_val).max(1) < 0.04):.2f}")
print(f"mean asymmetry: true {asymmetry(V_val).mean():.2f}, flow samples {asymmetry(V_gen_all).mean():.2f}, direct net {asymmetry(V_pred).mean():.2f}")

# ten samples for each of three spectra
show = [0, 1, 2]
samples_b = {i: sample_flow(E4_val[i], n=10, seed=10 + i) for i in show}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, i in zip(axes, show):
    S = samples_b[i]
    errs = np.abs(energy_levels(S).numpy() - E4_val[i]).max(1)
    for j, s in enumerate(S):
        ax.plot(x_nm, s, color=C_SAMPLE, lw=0.8, alpha=0.6, label="generated samples" if j == 0 else None)
    ax.plot(x_nm, V_val[i], color=C_TRUE, lw=2.2, label="true V(x)")
    ax.plot(x_nm, V_val[i, ::-1], color=C_MIRROR, ls="--", lw=1.5, label="mirror image V(-x)")
    ax.set_title(f"spectrum {i}\nmedian level error {np.median(errs):.3f} eV", fontsize=9)
    ax.set_xlabel("x (nm)")
axes[0].set_ylabel("V (eV)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
save_fig("p5b_samples")
plt.show()
```

Output:
```text
flow samples: mean |E error| per level (eV): [0.026 0.037 0.029 0.023]
direct net  : mean |E error| per level (eV): [0.403 0.12  0.112 0.08 ]
fraction of samples with all four levels within 0.04 eV: flow 0.42, direct net 0.00
mean asymmetry: true 1.35, flow samples 1.36, direct net 0.21
[figure removed]
```

# Comments on (5b)
Training takes about 50 s. The loss falls quickly from about 2 to 0.3 and then slowly to 0.26. It cannot reach zero, because many pairs of noise and data pass through the same point $x_t$ and the target velocity is therefore partly random for a given $x_t$.

The samples look like training potentials, and their mean asymmetry is 1.36 against 1.35 for the true potentials. For a given spectrum the samples include both $V(x)$ and $V(-x)$ as well as other shapes with nearly the same levels.

The mean level errors of the generated potentials are $0.026$, $0.037$, $0.029$ and $0.023$ eV. This is of the same order as the 0.02 eV noise on the conditioning energies and 3 to 16 times smaller than for the direct network. In total 42 % of the samples have all four levels within 0.04 eV, against only 1 of 500 predictions of the direct network. The network of (5a) returns one averaged potential that is not itself a solution, whereas the generative model returns many candidates that are each close to valid. Their spread shows how ambiguous the inverse problem is. The price is a training time about ten times longer and the need for many samples to describe the answer.

# 5(c) The measurement problem
We take validation potential 0, the asymmetric double well from Problem 4, add noise with $\sigma=0.02$ eV to its four levels and draw 200 samples from the model. These samples approximate $p(V\mid E_\text{meas})$. To judge whether a property is determined by the measurement, we compare its spread over the samples with its spread over the 5000 training potentials, which act as the prior. A ratio well below 1 means that the measurement constrains the property, while a ratio near 1 means that it adds no information.

We used an AI tool to suggest candidate properties and kept those we could justify physically. The average potential should be well determined, since adding a constant to $V$ shifts every level by the same amount. The length of the classically allowed region below the ground state, $\ell_0=\int[V<E_0]\,dx$, should also be constrained, because confinement energies scale as $1/\ell^2$. The depth of the deepest point should be partly constrained, since it largely sets $E_0$. The size of the left–right asymmetry does not change under mirroring, so it may be constrained even though its sign is not.

Two kinds of properties should be poorly determined. The first is which side of the dot is deeper, measured by the position of the global minimum and by the sign of the difference between the left and right averages, since $V(x)$ and $V(-x)$ have the same levels. The second is fine structure, meaning the Fourier components with $k\ge4$ (wavelength $\le1.25$ nm). The four lowest wave functions extend over most of the well, so their energies average out detail on short length scales.

To compare Fourier components, each sample is fitted with the same 17-term basis that generated the training potentials, and the spread of each coefficient is compared with the training set for $k=1$ to 6. The terms with $k=7$ and 8 are almost zero in every training potential and are left out. Finally, the comparison is repeated for 30 validation spectra with 100 samples each, to check that potential 0 is not a special case.

<!-- cell 122 -->
```python
i_c = 0
E_meas = E4_val[i_c] + 0.02 * np.random.default_rng(1).standard_normal(4)   # simulated measurement
print("true energies    :", E4_val[i_c].round(3))
print("measured energies:", E_meas.round(3))
post = sample_flow(E_meas, n=200, seed=2)
E_post = energy_levels(post).numpy()
print("posterior samples reproduce the measured levels to (mean |error| per level, eV):", np.abs(E_post - E_meas).mean(0).round(3))

# least-squares Fourier coefficients (a0, a1..a8, b1..b8) on the grid
k = np.arange(1, 9)
B = np.concatenate([np.ones((n_inter, 1)), np.cos(2 * np.pi * np.outer(x_nm, k) / L_nm),
                    np.sin(2 * np.pi * np.outer(x_nm, k) / L_nm)], axis=1)
def fourier(V):
    return np.linalg.lstsq(B, np.atleast_2d(V).T, rcond=None)[0].T

def allowed_length(V, E):
    """Length (nm) of the region where V < E (classically allowed)."""
    return (np.atleast_2d(V) < np.reshape(E, (-1, 1))).sum(1) * deltax_nm

def left_minus_right(V):
    """Mean of V on the left half minus the mean on the right half."""
    V = np.atleast_2d(V)
    return V[:, :49].mean(1) - V[:, 50:].mean(1)

V_true = V_val[i_c]
props = {  # name: (posterior values, prior values over the training set, true value)
    "average potential (eV)":        (post.mean(1), V_train.mean(1), V_true.mean()),
    "allowed length below E0 (nm)":   (allowed_length(post, E_post[:, 0]), allowed_length(V_train, E4_train[:, 0]),
                                       allowed_length(V_true, E4_val[i_c, 0])[0]),
    "deepest point min V (eV)":       (post.min(1), V_train.min(1), V_true.min()),
    "left - right average (eV)":      (left_minus_right(post), left_minus_right(V_train), left_minus_right(V_true)[0]),
    "position of minimum (nm)":       (x_nm[post.argmin(1)], x_nm[V_train.argmin(1)], x_nm[V_true.argmin()]),
}
print(f"\n{'property':<30}{'true':>8}{'posterior mean':>16}{'post. std':>10}{'prior std':>10}{'ratio':>7}")
for name, (pv, pr, tv) in props.items():
    print(f"{name:<30}{tv:8.2f}{pv.mean():16.2f}{pv.std():10.2f}{pr.std():10.2f}{pv.std() / pr.std():7.2f}")
xm = props["position of minimum (nm)"][0]
print(f"\nglobal minimum on the left half in {np.mean(xm < 0):.0%} of samples (true potential: left, at x = {x_nm[V_true.argmin()]:.2f} nm)")
lr = props["left - right average (eV)"][0]
print(f"left-right difference: |value| = {np.abs(lr).mean():.2f} +- {np.abs(lr).std():.2f} eV (true |value| {abs(props['left - right average (eV)'][2]):.2f}), "
      f"but positive in {np.mean(lr > 0):.0%} of samples")

# posterior / prior spread of the Fourier coefficients, k = 1..6
c_post, c_prior = fourier(post), coeffs_train
ratio_a = c_post[:, 1:7].std(0) / c_prior[:, 1:7].std(0)
ratio_b = c_post[:, 9:15].std(0) / c_prior[:, 9:15].std(0)
print("\nposterior/prior spread of Fourier coefficients, k = 1..6")
print("  cosine a_k:", ratio_a.round(2), "  (a0:", round(c_post[:, 0].std() / c_prior[:, 0].std(), 2), ")")
print("  sine   b_k:", ratio_b.round(2))
print("prior spread of a_k for k = 7, 8:", c_prior[:, 7:9].std(0).round(4),
      "eV; small-scale noise in generated samples (rms outside the Fourier basis):",
      round(np.sqrt(((post - fourier(post) @ B.T) ** 2).mean()), 4), "eV")
```

Output:
```text
true energies    : [-0.403  0.032  1.325  3.285]
measured energies: [-0.396  0.049  1.332  3.259]
posterior samples reproduce the measured levels to (mean |error| per level, eV): [0.031 0.029 0.034 0.03 ]
property                          true  posterior mean post. std prior std  ratio
average potential (eV)           -0.62           -0.51      0.08      0.50   0.17
allowed length below E0 (nm)      3.40            2.86      0.36      0.75   0.48
deepest point min V (eV)         -2.21           -2.09      0.41      0.76   0.53
left - right average (eV)         0.85            0.03      0.45      1.05   0.43
position of minimum (nm)         -1.80           -0.08      1.71      1.43   1.20
global minimum on the left half in 52% of samples (true potential: left, at x = -1.80 nm)
left-right difference: |value| = 0.38 +- 0.25 eV (true |value| 0.85), but positive in 52% of samples
posterior/prior spread of Fourier coefficients, k = 1..6
  cosine a_k: [0.62 0.77 0.64 1.06 1.05 0.79]   (a0: 0.18 )
  sine   b_k: [0.33 1.36 1.51 0.97 1.   0.73]
prior spread of a_k for k = 7, 8: [0.0009 0.0001] eV; small-scale noise in generated samples (rms outside the Fourier basis): 0.0161 eV
```

<!-- cell 123 -->
```python
# The same comparison for 30 validation spectra, 100 samples each
prop_fns = {
    "average potential":      lambda V, E0: V.mean(1),
    "allowed length below E0": lambda V, E0: allowed_length(V, E0),
    "deepest point min V":    lambda V, E0: V.min(1),
    "|left - right average|": lambda V, E0: np.abs(left_minus_right(V)),
}
prior_std = {n: f(V_train, E4_train[:, 0]).std() for n, f in prop_fns.items()}
rng_c = np.random.default_rng(5)
ratios = {n: [] for n in prop_fns}; inside = {n: [] for n in prop_fns}; same_side = []
for i in range(30):
    Em = E4_val[i] + 0.02 * rng_c.standard_normal(4)
    P = sample_flow(Em, n=100, seed=100 + i)
    E0_P = energy_levels(P, k=1).numpy()[:, 0]
    for n, f in prop_fns.items():
        pv, tv = f(P, E0_P), f(V_val[i:i + 1], E4_val[i:i + 1, 0])[0]
        ratios[n].append(pv.std() / prior_std[n])
        lo, hi = np.percentile(pv, [2.5, 97.5])
        inside[n].append(lo <= tv <= hi)
    same_side.append(np.mean(np.sign(left_minus_right(P)) == np.sign(left_minus_right(V_val[i:i + 1])[0])))
print(f"{'property (30 spectra)':<26}{'median posterior/prior spread':>31}{'true value inside 95% range':>30}")
for n in prop_fns:
    print(f"{n:<26}{np.median(ratios[n]):31.2f}{np.mean(inside[n]):30.0%}")
print(f"\nfraction of samples on the correct side (sign of left - right): mean {np.mean(same_side):.2f} "
      f"(0.5 = no information), range {np.min(same_side):.2f} to {np.max(same_side):.2f}")
```

Output:
```text
property (30 spectra)       median posterior/prior spread   true value inside 95% range
average potential                                    0.13                           87%
allowed length below E0                              0.49                           93%
deepest point min V                                  0.46                           93%
|left - right average|                               0.59                           90%
fraction of samples on the correct side (sign of left - right): mean 0.51 (0.5 = no information), range 0.38 to 0.62
```

<!-- cell 124 -->
```python
# samples, two property histograms and the Fourier spread ratios
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
ax = axes[0, 0]
for j, s in enumerate(post[:60]):
    ax.plot(x_nm, s, color=C_SAMPLE, lw=0.6, alpha=0.35, label="posterior samples (60 of 200)" if j == 0 else None)
ax.plot(x_nm, V_true, color=C_TRUE, lw=2.2, label="true V(x)")
ax.plot(x_nm, V_true[::-1], color=C_MIRROR, ls="--", lw=1.6, label="mirror image V(-x)")
ax.set_xlabel("x (nm)"); ax.set_ylabel("V (eV)")
ax.set_title("Samples for one measured spectrum")
ax.set_ylim(-4.3, 7.0)
ax.legend(loc="upper center", fontsize=7.5, ncol=2, handlelength=1.5, columnspacing=1.0)

def hist_pair(ax, name, bins, xlabel, title):
    pv, pr, tv = props[name]
    ax.hist(pr, bins=bins, density=True, color=C_PRIOR, label="prior (training set)")
    ax.hist(pv, bins=bins, density=True, histtype="step", color=C_SAMPLE, lw=2, label="posterior (200 samples)")
    ax.axvline(tv, color=C_TRUE, lw=2, label="true value")
    ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.set_title(title)

hist_pair(axes[0, 1], "average potential (eV)", np.linspace(-2, 2, 61), "average potential (eV)",
          "Average potential")
axes[0, 1].set_ylim(0, 6.5)
axes[0, 1].legend(loc="upper right", fontsize=8)
hist_pair(axes[1, 0], "position of minimum (nm)", np.linspace(-2.5, 2.5, 41), "position of the global minimum (nm)",
          "Position of the global minimum")
axes[1, 0].axvline(-props["position of minimum (nm)"][2], color=C_MIRROR, ls="--", lw=1.6, label="mirrored true value")
axes[1, 0].set_ylim(0, 1.5)
axes[1, 0].legend(loc="upper center", fontsize=8)

ax = axes[1, 1]
kk = np.arange(1, 7)
ax.bar(kk - 0.18, ratio_a, width=0.36, color=C_SAMPLE, label=r"cosine $a_k$ (unchanged by mirroring)")
ax.bar(kk + 0.18, ratio_b, width=0.36, color="white", edgecolor=C_SAMPLE, hatch="///", label=r"sine $b_k$ (flips sign)")
ax.axhline(1, color="0.4", ls=":", lw=1)
ax.text(6.45, 1.03, "no information", ha="right", va="bottom", fontsize=8, color="0.3")
ax.set_xticks(kk)
ax.set_xlabel("Fourier wave number k")
ax.set_ylabel("posterior spread / prior spread")
ax.set_ylim(0, 2.0)
ax.set_title("Spread of the Fourier coefficients")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save_fig("p5c_posterior")
plt.show()
```

Output:
```text
[figure removed]
```

# Comments on (5c)
The 200 samples reproduce the measured levels to about 0.03 eV, so all of them are consistent with the measurement.

The average potential is the best determined property. The samples give $-0.51\pm0.08$ eV against the true $-0.62$ eV, and the spread is 0.17 of the prior spread (median 0.13 over 30 spectra). The allowed length below $E_0$, the depth of the deepest point and the size of the left–right asymmetry are partly determined, with median ratios between 0.46 and 0.59 over 30 spectra.

Which side is deeper is not determined at all. The global minimum lies on the left in 52 % of the samples, and its histogram has one peak at the true position ($-1.8$ nm) and one at the mirrored position ($+1.8$ nm). Over 30 spectra, on average 51 % of the samples have the correct sign of the left–right difference, as expected from the mirror symmetry shown in (5a).

For the Fourier components with $k=4$ and 5, the posterior spread equals the prior spread (ratios 0.97 to 1.06), so the fine structure of the samples comes from the training distribution alone. The $k=6$ components are slightly constrained (0.79 and 0.73), which we did not expect. Among the coarse components, $a_1$ to $a_3$ are constrained (0.6 to 0.8), whereas $b_2$ and $b_3$ spread more than the prior (1.36 and 1.51). A sine term changes sign under mirroring, so if the measurement fixes $|b_k|$ at a sizeable value, the samples split between $\pm|b_k|$ and their spread can exceed that of the prior. The tilt $b_1$ has the smallest ratio of the non-constant terms (0.33), because the samples agree that its magnitude is small.

The learned posterior is slightly too narrow. Over 30 spectra, the true value lies inside the central 95 % of the samples in only 87 to 93 % of the cases. For this spectrum the true allowed length (3.40 nm) and asymmetry (0.85 eV, against $0.38\pm0.25$ eV in the samples) lie in the upper tail of the samples, which suggests that strongly asymmetric double wells are rare in the training set. The generator also adds about 0.016 eV of small-scale noise that the training potentials do not have, which is why the components with $k\ge7$ were left out.

# 5(d) The design problem
The target is $E=(0.20,\,0.95,\,2.10,\,3.55)$ eV with a tolerance of $\pm0.04$ eV on each level. We generate 1000 candidates with the flow model conditioned on this spectrum and keep those whose levels, computed with the solver, lie within the tolerance. To estimate robustness, every valid candidate receives the same 20 random fabrication errors $\delta V=0.05\,(V_j-a_{0,j})$, and its robustness score is the largest level shift averaged over these 20 errors.

We look for a design with a small robustness score and a small $\max_x|V(x)|$. A design whose nominal levels lie near the edge of the window leaves the specification after almost any error, so we only consider candidates for which the largest nominal error plus the robustness score stays below 0.04 eV. Among these we pick the one that minimises the sum of the two criteria, each divided by its median over the valid candidates. The figure also shows the Pareto front of the two criteria. For each design we report the yield, which is the fraction of the 20 perturbed copies that still meet the specification.

The screening is then repeated with the CNN from Problem 1 in place of the solver. The design it selects is verified with the solver, and the evaluation times of both methods are used for a break-even estimate as in 1(c).

<!-- cell 127 -->
```python
# EnergyCNN as defined in Problem 1. Weights and energy normalisation come from energy_cnn.pt
# (upload it in Colab); if the file is missing, the network is retrained with the Problem 1 settings.
class EnergyCNN(nn.Module):
    def __init__(self, L, K):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16,   kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32,  kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),

            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(32*32, 128), nn.ReLU(),
            nn.Linear(128, K)
        )
    def forward(self, x):
        return self.net(x)

K_cnn = 5                                              # predicts the five lowest levels
if os.path.exists("energy_cnn.pt"):
    ckpt = torch.load("energy_cnn.pt", map_location="cpu")
    cnn = EnergyCNN(n_inter, K_cnn)
    cnn.load_state_dict(ckpt["state_dict"])
    E5_mu = ckpt["E_train_mean"].cpu().numpy()         # energy normalisation from Problem 1
    E5_sd = ckpt["E_train_std"].cpu().numpy()
    cnn_train_time_s = 50.3                               # CNN training time (s) of an earlier Problem 1 run; the final run took 38.4 s
    print("loaded the Problem 1 CNN and its normalisation from energy_cnn.pt")
else:                                                  # fallback: retrain with the Problem 1 settings
    print("energy_cnn.pt not found: retraining the Problem 1 CNN with the Problem 1 settings")
    V_train_t = torch.tensor(V_train, dtype=torch.float32).unsqueeze(1)          # (5000, 1, 99)
    E_train_t = torch.tensor(d['sorted_eigenvalues_train'][:, :K_cnn], dtype=torch.float32)
    E_train_mean, E_train_std = E_train_t.mean(dim=0), E_train_t.std(dim=0)
    E_train_n = (E_train_t - E_train_mean) / E_train_std
    torch.manual_seed(42)                              # same seed as in Problem 1
    cnn = EnergyCNN(n_inter, K_cnn)
    opt = optim.Adam(cnn.parameters(), lr=1e-3)
    t0 = time.time()
    for epoch in range(150):                           # full batch, as in Problem 1
        opt.zero_grad()
        loss = nn.functional.mse_loss(cnn(V_train_t), E_train_n)
        loss.backward()
        opt.step()
    cnn_train_time_s = time.time() - t0
    E5_mu, E5_sd = E_train_mean.numpy(), E_train_std.numpy()
    print(f"retrained in {cnn_train_time_s:.0f} s (final normalised training loss {loss.item():.4f})")
cnn.eval()

@torch.no_grad()
def cnn_levels(V, k=4):
    """Lowest k levels (eV) predicted by the CNN for a batch of potentials V, shape (batch, 99)."""
    out = torch.cat([cnn(f32(V[i:i + 2000]).unsqueeze(1)) for i in range(0, len(V), 2000)]).numpy()
    return (out * E5_sd + E5_mu)[:, :k]

print("CNN mean |error| per level on the validation set (eV):", np.abs(cnn_levels(V_val) - E4_val).mean(0).round(4))
```

Output:
```text
loaded the Problem 1 CNN and its normalisation from energy_cnn.pt
CNN mean |error| per level on the validation set (eV): [0.045  0.0559 0.0529 0.0298]
```

<!-- cell 128 -->
```python
E_target = np.array([0.20, 0.95, 2.10, 3.55])
tol = 0.04
cand = sample_flow(E_target, n=1000, seed=3)

def screen(levels_fn, label):
    """Validity, robustness and selection using the energy evaluator levels_fn; also times it."""
    t0 = time.time()
    E_c = levels_fn(cand)
    valid = np.abs(E_c - E_target).max(1) < tol
    Vv, Ev = cand[valid], E_c[valid]
    pert = (Vv[:, None, :] + dV[None, :, :]).reshape(-1, n_inter)
    Ep = levels_fn(pert).reshape(len(Vv), K, 4)
    shift = np.abs(Ep - Ev[:, None, :]).max(2).mean(1)       # robustness score (eV)
    yield_ = (np.abs(Ep - E_target).max(2) < tol).mean(1)    # fraction of perturbed copies still in spec
    margin_used = np.abs(Ev - E_target).max(1)               # largest nominal level error
    maxV = np.abs(Vv).max(1)
    score = shift / np.median(shift) + maxV / np.median(maxV)
    eligible = margin_used + shift < tol                     # still in spec after a typical error
    best = int(np.flatnonzero(eligible)[np.argmin(score[eligible])]) if eligible.any() else int(np.argmin(score))
    n_evals = len(cand) + len(pert)
    elapsed = time.time() - t0
    print(f"{label}: {valid.sum()} of {len(cand)} candidates valid, {eligible.sum()} keep a safety margin; "
          f"{n_evals} energy evaluations in {elapsed:.2f} s ({1e6 * elapsed / n_evals:.0f} microseconds each)")
    return dict(valid=valid, idx=np.flatnonzero(valid), shift=shift, maxV=maxV, best=best, time=elapsed,
                n_evals=n_evals, E=E_c, yield_=yield_, eligible=eligible, score=score)

K = 20
rng = np.random.default_rng(0)
js = rng.integers(0, len(V_train), K)
dV = 0.05 * (V_train[js] - coeffs_train[js, 0][:, None])       # the same 20 fabrication errors for every candidate

solver_levels = lambda V: np.concatenate([energy_levels(V[i:i + 2000]).numpy() for i in range(0, len(V), 2000)])
res_s = screen(solver_levels, "solver")
res_c = screen(cnn_levels, "CNN   ")

def pareto(shift, maxV):
    """Candidates that no other candidate beats on both shift and max|V|."""
    order = np.argsort(maxV)
    front, best_shift = [], np.inf
    for i in order:
        if shift[i] < best_shift:
            front.append(i)
            best_shift = shift[i]
    return np.array(front)

sel_s = res_s["idx"][res_s["best"]]                      # chosen design, index into cand
sel_c = res_c["idx"][res_c["best"]]
b = res_s["best"]
print(f"\nsolver-chosen design: candidate {sel_s}, robustness {res_s['shift'][b]:.4f} eV, max|V| {res_s['maxV'][b]:.2f} eV, "
      f"yield under fabrication errors {res_s['yield_'][b]:.0%}")
print("  its levels:", solver_levels(cand[[sel_s]])[0].round(3), " target:", E_target)
print(f"  median over valid candidates: robustness {np.median(res_s['shift']):.4f} eV, max|V| {np.median(res_s['maxV']):.2f} eV, "
      f"yield {np.median(res_s['yield_']):.0%}")
b0 = int(np.argmin(res_s["score"]))                      # best score without the safety-margin requirement
print(f"  (best score ignoring the margin: candidate {res_s['idx'][b0]}, levels {res_s['E'][res_s['idx'][b0]].round(3)}, "
      f"yield only {res_s['yield_'][b0]:.0%})")

# CNN screening compared with the solver
v_s, v_c = res_s["valid"], res_c["valid"]
print(f"\nCNN vs solver validity: both valid {np.sum(v_s & v_c)}, CNN-only (false positives) {np.sum(v_c & ~v_s)}, "
      f"solver-only (missed by CNN) {np.sum(v_s & ~v_c)}")
print("CNN mean |error| on the 1000 candidates (eV):", np.abs(res_c["E"] - res_s["E"]).mean(0).round(4))
E_sel_c = solver_levels(cand[[sel_c]])[0]
print(f"CNN-chosen design: candidate {sel_c} ({'same as' if sel_c == sel_s else 'different from'} the solver's choice); "
      f"verified with the solver: levels {E_sel_c.round(3)}, valid: {bool(np.abs(E_sel_c - E_target).max() < tol)}")
if v_s[sel_c]:
    j = np.flatnonzero(res_s["idx"] == sel_c)[0]
    print(f"  true robustness {res_s['shift'][j]:.4f} eV, max|V| {res_s['maxV'][j]:.2f} eV, yield {res_s['yield_'][j]:.0%}")

# break-even estimate as in 1(c)
t_solver = res_s["time"] / res_s["n_evals"]
t_cnn = res_c["time"] / res_c["n_evals"]
n_break_even = cnn_train_time_s / (t_solver - t_cnn)
print(f"\nper evaluation: solver {1e6 * t_solver:.0f} us, CNN {1e6 * t_cnn:.0f} us; CNN training {cnn_train_time_s:.0f} s")
print(f"break-even after about {n_break_even:,.0f} evaluations; this whole design study needed {res_s['n_evals']:,}")
```

Output:
```text
solver: 593 of 1000 candidates valid, 88 keep a safety margin; 12860 energy evaluations in 2.12 s (165 microseconds each)
CNN   : 206 of 1000 candidates valid, 4 keep a safety margin; 5120 energy evaluations in 0.01 s (3 microseconds each)
solver-chosen design: candidate 446, robustness 0.0189 eV, max|V| 0.36 eV, yield under fabrication errors 90%
  its levels: [0.195 0.932 2.118 3.556]  target: [0.2  0.95 2.1  3.55]
  median over valid candidates: robustness 0.0235 eV, max|V| 0.99 eV, yield 70%
  (best score ignoring the margin: candidate 780, levels [0.212 0.913 2.115 3.555], yield only 55%)
CNN vs solver validity: both valid 160, CNN-only (false positives) 46, solver-only (missed by CNN) 433
CNN mean |error| on the 1000 candidates (eV): [0.0271 0.028  0.0301 0.0269]
CNN-chosen design: candidate 649 (different from the solver's choice); verified with the solver: levels [0.207 0.917 2.096 3.544], valid: True
  true robustness 0.0207 eV, max|V| 0.79 eV, yield 60%
per evaluation: solver 165 us, CNN 3 us; CNN training 50 s
break-even after about 309,576 evaluations; this whole design study needed 12,860
```

<!-- cell 129 -->
```python
# robustness vs max|V| for the valid candidates, and the selected design with its levels
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
el = res_s["eligible"]
ax.scatter(res_s["maxV"][~el], 1000 * res_s["shift"][~el], s=10, marker="x", color=C_PRIOR, label="valid, too close to the spec edge")
ax.scatter(res_s["maxV"][el], 1000 * res_s["shift"][el], s=10, color="0.45", label="valid with safety margin")
front = pareto(np.where(el, res_s["shift"], np.inf), res_s["maxV"])
ax.plot(res_s["maxV"][front], 1000 * res_s["shift"][front], "-o", color=C_SAMPLE, ms=4, lw=1.5, label="Pareto front (with margin)")
ax.plot(res_s["maxV"][res_s["best"]], 1000 * res_s["shift"][res_s["best"]], "*", color=C_PRED, ms=16,
        mec="k", label="selected design")
ax.set_xlabel(r"largest potential magnitude $\max_x|V(x)|$ (eV)")
ax.set_ylabel("mean largest level shift (meV)")
ax.set_title("Valid candidates")
ax.legend(loc="upper left", fontsize=8)

ax = axes[1]
Vsel = cand[sel_s]
E_sel = solver_levels(cand[[sel_s]])[0]
ax.plot(x_nm, Vsel, color=C_TRUE, lw=2, label="selected potential")
for n in range(4):
    ax.axhspan(E_target[n] - tol, E_target[n] + tol, color="#56B4E9", alpha=0.25, lw=0)
    ax.axhline(E_sel[n], color=C_PRED, ls="--", lw=1.5, label="its energy levels" if n == 0 else None)
    ax.text(2.6, E_target[n], f"$E_{n}$", va="center", fontsize=9)

from matplotlib.patches import Patch

handles, labels = ax.get_legend_handles_labels()
handles.append(Patch(color="#56B4E9", alpha=0.25)); labels.append("target ± 0.04 eV")
ax.set_xlabel("x (nm)"); ax.set_ylabel("V and energy (eV)")
ax.set_title("Selected design")
ax.legend(handles, labels, loc="center left", bbox_to_anchor=(0.0, 0.49), fontsize=8)
fig.tight_layout()
save_fig("p5d_design")
plt.show()
```

Output:
```text
[figure removed]
```

# Comments on (5d)
According to the solver, 593 of the 1000 candidates meet the specification. Their median robustness score is 23.5 meV and their median $\max|V|$ is 0.99 eV. The scatter plot shows that shallow potentials tend to be both smaller and more robust, so the two goals mostly agree. Many valid candidates lie close to the edge of the window, and only 88 of them keep a safety margin.

The selected design is candidate 446, with levels $(0.195, 0.932, 2.118, 3.556)$ eV, a robustness score of 18.9 meV and $\max|V|=0.36$ eV. It is a shallow well with a nearly flat bottom and small bumps. This is reasonable, since an empty box already has the levels $(0.224, 0.898, 2.019, 3.587)$ eV and only gentle bumps are needed to move each level into its window. The design stays within specification for 90 % of the simulated fabrication errors, against 70 % for the median valid candidate. Without the margin condition, candidate 780 would have been chosen. It has a slightly better score, but its $E_1=0.913$ eV is only 3 meV inside the window and its yield is 55 %.

The CNN is poorly suited to this screening. Its mean errors on the validation set are $0.045$, $0.056$, $0.053$ and $0.030$ eV, so for $E_0$ to $E_2$ the error alone exceeds the tolerance. It accepts 206 candidates, of which only 160 are valid, and misses 433 of the 593 valid ones. By its own estimates only 4 candidates keep a safety margin, and it selects candidate 649 with levels $(0.207, 0.917, 2.096, 3.544)$ eV. The solver confirms that this design is valid, but $E_1$ is only 7 meV inside the window. Compared with the solver's choice it is larger ($\max|V|=0.79$ eV), slightly less robust (20.7 meV) and has a yield of only 60 %.

One CNN evaluation takes about 3 µs, against about 165 µs for the batched solver, a speedup of roughly 50. The code uses a training time of 50.3 s from an earlier Problem 1 run and prints a break-even point of about $3.1\cdot10^5$ evaluations; with the 38.4 s of the final run it would be about $2.4\cdot10^5$. Either way the CNN only pays off far beyond the needs of this study, which needed 12 860 evaluations, and the solver completed them in about 2 s. Including the time to generate the training labels, as in 1(c), moves the break-even point even further away. Here the solver is cheaper as well as exact, and a surrogate whose errors are comparable to the tolerance cannot be used to screen against it. A learned surrogate becomes worthwhile when far more candidates are screened or each solve is much more expensive, for example for 2D or 3D structures, and when its error is well below the tolerance. Even then, the selected designs should be verified with the solver.
