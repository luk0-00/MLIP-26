<!-- Light copy of Assignment_1_Final.ipynb (completed HW1 notebook; not in the repo, HW_1/ there holds the empty template): code, markdown and printed output only; figures and progress bars removed. -->

# Assignment 1 – Classification & Regression

Welcome to assignment 1! In this notebook we will help with some parts of the code and the rest is for you to fill in. If you find any errors, or have any feedback, please contact `joelwall@kth.se` or `mats.persson@mi.physics.kth.se`.

**Your name(s)**:
**Michele Cortesi, Luca Vizzaccaro**

<!-- cell 1 -->
```python
# Make sure you have installed the required packages in your Python environment
# It is recommended to use a virtual environment for this e.g. via conda or venv

# If you are having problems with the kernel crashing upon plotting, restart the kernel and uncomment the following two lines:
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
import torch
import torch.nn as nn
import numpy as np
import scipy
import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 13})

```

We begin by loading the data. Make sure that `measuredData.mat` is in the same folder as your notebook or change the path below

<!-- cell 3 -->
```python
repo_name = "MLIP-26"
repo_url = f"https://github.com/luk0-00/{repo_name}.git"

if not os.path.exists(repo_name):
    print(f"Cloning {repo_name}...")
    !git clone {repo_url}
else:
    print(f"'{repo_name}' already exists. Pulling latest changes...")
    !git -C {repo_name} pull

# Now load your file normally
data = scipy.io.loadmat(f'{repo_name}/HW_1/measuredData.mat')
print("Successfully loaded! Keys:", data.keys())
```

Output:
```text
'MLIP-26' already exists. Pulling latest changes...
Already up to date.
Successfully loaded! Keys: dict_keys(['__header__', '__version__', '__globals__', 'EMeas1', 'EMeas2', 'EMeasUnknown', 'theta1', 'theta2', 'thetaUnknown'])
```

Clean the data i.e. remove any NaN's and infinite values.

<!-- cell 5 -->
```python
print(data.keys())
```

Output:
```text
dict_keys(['__header__', '__version__', '__globals__', 'EMeas1', 'EMeas2', 'EMeasUnknown', 'theta1', 'theta2', 'thetaUnknown'])
```

<!-- cell 6 -->
```python
print('Before cleaning:') # Check that cleaning the unknown arrays was needed
for key in ['EMeasUnknown', 'thetaUnknown']:
    print(key, data[key].shape, '#NaN:', np.isnan(data[key]).sum(), '#inf:', np.isinf(data[key]).sum(), '#<= 0:' , (data[key]<=0).sum())
# Remove inf values from the data
inf_mask = ~np.isinf(data['EMeasUnknown']) & ~np.isinf(data['thetaUnknown'])

# Remove NaN values from the data
nan_mask = ~np.isnan(data['EMeasUnknown']) & ~np.isnan(data['thetaUnknown'])

# Remove unphysical values from data (energy strictly more than 0)
gtzero_mask = data['EMeasUnknown']>0

mask = inf_mask*nan_mask*gtzero_mask  # combine the inf_mask, nan_mask and gtzero_mask to create a final mask that filters out inf, NaN and <= 0 values
data['EMeasUnknown'] = data['EMeasUnknown'][mask]
data['thetaUnknown'] = data['thetaUnknown'][mask]

print('After cleaning:') # Final check:
for key in ['EMeasUnknown', 'thetaUnknown']:
    print(key, data[key].shape, '#NaN:', np.isnan(data[key]).sum(), '#inf:', np.isinf(data[key]).sum(), '#<= 0:' , (data[key]<=0).sum())

#print(data['EMeasUnknown'].max()) #confirms that all energies are < 650 keV
```

Output:
```text
Before cleaning:
EMeasUnknown (1, 888) #NaN: 0 #inf: 7 #<= 0: 1
thetaUnknown (1, 888) #NaN: 11 #inf: 0 #<= 0: 1
After cleaning:
EMeasUnknown (869,) #NaN: 0 #inf: 0 #<= 0: 0
thetaUnknown (869,) #NaN: 0 #inf: 0 #<= 0: 0
```

To be able to classify all points as class A or class B, we will model the targets $y$ for the data points for which we know the ground truth, using one-hot encoding and then perform binary classification.

If a particle belong to class A we let $y=1$, and if it belongs to class B we let $y=0$. Thus, the one-hot encoding can be though of as modelling the probability $p$ of belonging to class A as a delta distribution over the target, whereas the probability of belonging to class B is modelled as $1 - p$.

Let's create the targets for the known data points as a common vector of one-hot encoded entries

<!-- cell 8 -->
```python
torch.manual_seed(100)
# create labels: 1 = class A, 0 = class B
y_A = np.ones(data['EMeas1'].shape[1])
y_B = np.zeros(data['EMeas2'].shape[1])

idxsA = torch.randperm(len(y_A)) # randomly draw indices from train dataset
idxsB = torch.randperm(len(y_B))

idxsA = idxsA[:int(len(y_A)*0.20)] # select n_valid=20%
idxsB = idxsB[:int(len(y_B)*0.20)]


y_A_valid = y_A[idxsA] # those indexes are the validation set
y_B_valid = y_B[idxsB]
y_A = np.delete(y_A, idxsA) # remove those indexes form the training set
y_B = np.delete(y_B, idxsB)

# concatenate the labels to a single target vector
y_train = np.concatenate((y_A, y_B))
y_valid = np.concatenate((y_A_valid, y_B_valid))

# convert to torch tensor and float
y_train = torch.tensor(y_train, dtype=torch.float32)
y_valid = torch.tensor(y_valid, dtype=torch.float32)

print('y_train shape:', y_train.shape)
print('y_valid shape:', y_valid.shape)
```

Output:
```text
y_train shape: torch.Size([80])
y_valid shape: torch.Size([20])
```

Lets set up the corresponding inputs, and the unknown inputs that does not have any labels / targets yet

<!-- cell 10 -->
```python
theta_A = data['theta1'].squeeze()
theta_B = data['theta2'].squeeze()

theta_A_valid = theta_A[idxsA] # indexes are the validation set
theta_B_valid = theta_B[idxsB]
theta_A = np.delete(theta_A, idxsA) # remove validation indexes form the training set
theta_B = np.delete(theta_B, idxsB)

theta_train = np.concatenate((theta_A, theta_B))
theta_valid = np.concatenate((theta_A_valid, theta_B_valid))

energy_A = data['EMeas1'].squeeze()
energy_B = data['EMeas2'].squeeze()
energy_A_valid = energy_A[idxsA] # indexes are the validation set
energy_B_valid = energy_B[idxsB]
energy_A = np.delete(energy_A, idxsA) # remove validation indexes form the training set
energy_B = np.delete(energy_B, idxsB)
energy_train = np.concatenate((energy_A, energy_B))
energy_valid = np.concatenate((energy_A_valid, energy_B_valid))

# stack training to one training input matrix
x_train = np.vstack((theta_train, energy_train)).T
x_train = torch.tensor(x_train, dtype=torch.float32)
# stack validation to matrix
x_valid = np.vstack((theta_valid, energy_valid)).T
x_valid = torch.tensor(x_valid, dtype=torch.float32)

theta_test = data['thetaUnknown']
energy_test = data['EMeasUnknown']

x_test = np.vstack((theta_test, energy_test)).T
x_test = torch.tensor(x_test, dtype=torch.float32)

print('x_train shape:', x_train.shape)
print('x_valid shape:', x_valid.shape)
print('x_test shape:', x_test.shape)
```

Output:
```text
x_train shape: torch.Size([80, 2])
x_valid shape: torch.Size([20, 2])
x_test shape: torch.Size([869, 2])
```

Now lets plot the dataset to get a feeling of what we have to work with. We have a couple of data points that we know belongs to either class A or B. But for the majority of points, we don't know.

<!-- cell 12 -->
```python
def plot_data():

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(1,1,1)
    ax.scatter(theta_test, energy_test, c='black', s=1, label='Unknown')
    ax.scatter(theta_A, energy_A, c='red', s=100, marker='x', label='Class A')
    ax.scatter(theta_B, energy_B, c='blue', s=100, marker='x', label='Class B')
    ax.scatter([theta_A_valid,theta_B_valid],[energy_A_valid,energy_B_valid], edgecolors='lime', facecolors='none', s=10,label='Validation')
    ax.set_ylabel('E (keV)')
    ax.set_xlabel(r'$\theta$ (rad)')
    ax.set_title('Measured Data')
    ax.grid(alpha=0.5)
    ax.legend()
    return fig, ax

plot_data()
plt.savefig("Whole_dataset.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# Part 1: The logistic regression model

We begin by defining the model for our logistic regression task. Given $x$, it should return
$$
y = \sigma(\mathbf{W}x+b),
$$
where $$\sigma(x) = \frac{1}{1+e^{-x}}$$
is the logistic (sigmoid) function and $\mathbf{W},b$ are the model parameters.

For each data point, we will have two input variables ($\theta$, $E$) and one output variable (probability of belonging to class A), hence $x\in\mathbb{R}^2$, $y \in [0,1]$, $\mathbf{W} \in \mathbb{R}^{1 \times 2}$, and $b \in \mathbb{R}$.

We define the model as a class in line with how you would define neural network models using PyTorch.

<!-- cell 14 -->
```python
class LogisticRegression(nn.Module): # We inherit from nn.Module to make torch understand that this is a model

    # In the init method, we define all parameters of the model
    def __init__(self, in_features=2, out_features=1):
        super().__init__()

        # nn.Parameter defines a learnable parameter in torch, it can be optimized during training
        self.W = nn.Parameter(torch.zeros(in_features, out_features))
        self.b = nn.Parameter(torch.ones(out_features))

    # Every PyTorch model must have a forward method:
    # this defines how the model operates on input data.
    def forward(self, x):
        #print("W shape",self.W.shape)
        #print("b shape",self.b.shape)


        # Here it was very important to use torch instead of np.exp otherwise it breaks adam's gradients (torch.sigmoid is also ok)
        y = torch.sigmoid(x @ self.W+self.b) # TODO: implement the forward pass according to the logistic regression model

        # if done as below it can give troubles with gradient calculations
        #1/(1+torch.exp(-(x @ self.W+self.b))) # TODO: implement the forward pass according to the logistic regression model
        return y

    # Predict method to output class labels based on a threshold of 0.5
    @torch.no_grad()
    def predict(self, x):
        self.eval()
        y_pred = self.forward(x)
        pred = (y_pred >= 0.5).float()
        self.train()
        return pred

    # This method should return the decision boundary for the model
    # Update the code according to your answer to Problem 1b)
    @torch.no_grad() # this decorator makes sure that no gradients are computed when calling this method, this makes it more efficient
    def decision_boundary(self, x):
        theta = x[:,0]
        W = self.W.detach().squeeze()
        b = self.b.detach().squeeze()

        # We are considering an equation w1*x1 + w2*x2 +b == 0 --> shape of the boundary is x2= (-w1*x1-b)/w2 unless w2 is 0
        boundary = ((-W[0]*theta)-b)/W[1] # TODO: update according to your answer to Problem 1b)

        return theta, boundary
```

## Cross-entropy loss

We will now define the CE loss function to use it as an objective in the fitting of the model. Insert the definition of the CE loss below (see equation 1 in the assignment sheet for a definition)

<!-- cell 16 -->
```python
def cross_entropy_loss(y_pred, y_true):
    # note that here y_pred has shape (100,1) while y_true has shape(100,)
    y_pred = y_pred.view_as(y_true)

    # Ensure y_pred is clamped to avoid log(0)
    y_pred = torch.clamp(y_pred, 1e-7, 1 - 1e-7)

    # Compute binary cross-entropy loss, possibly using the right sign and not spending the night over it to realise
    loss = y_true*torch.log(y_pred) + (1-y_true)*torch.log(1-y_pred) # TODO: implement cross-entropy loss, you can use torch.log

    # Return mean loss over all samples
    return -loss.mean()
```

## Fitting the model

Lets now combine the model and the loss function to find good parameter estimates. We will use the built-in Adam optimizer `torch.optim.Adam` in PyTorch to minimize the loss function.

<!-- cell 18 -->
```python
def fit_model(model, optimizer, x_train, y_train, loss_fn, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        # Forward pass: compute predicted y by passing x to the model
        y_pred = model(x_train)
        y_pred = y_pred.squeeze()  # Remove singleton dimension

        # Compute loss
        loss = loss_fn(y_pred, y_train)

        # Zero gradients, perform a backward pass, and update the weights.
        optimizer.zero_grad() # prevents gradient stacking
        loss.backward()
        optimizer.step()

        if (epoch+1) % 1000 == 0:
            print(f'Epoch {epoch+1:0>{len(str(num_epochs))}}/{num_epochs}, Loss: {loss.item():.4f}', end='\r')

```

<!-- cell 19 -->
```python
torch.manual_seed(42)  # for reproducibility
logistic_model = LogisticRegression()
optimizer = torch.optim.Adam(logistic_model.parameters(), lr=1e-2) # TODO: set learning rate
num_epochs = 10000  #  "10 000 epochs"
fit_model(logistic_model, optimizer, x_train, y_train, cross_entropy_loss, num_epochs)

#Let's print the values of W and off b
print(logistic_model.W, logistic_model.b)

# Let's print the final loss after training for future reference (low=good)
with torch.no_grad():
    final_loss = cross_entropy_loss(logistic_model(x_train).squeeze(), y_train)
print('Final training loss:', final_loss.item())

```

Output:
```text
Parameter containing:
tensor([[60.5906],
        [-0.0794]], requires_grad=True) Parameter containing:
tensor([-7.2457], requires_grad=True)
Final training loss: 0.18757149577140808
```

<!-- cell 20 -->
```python
# Plot data again
fig, ax = plot_data()

# Plot decision boundary
ax.plot(*logistic_model.decision_boundary(x_train), c='green', label='Decision Boundary')
ax.legend()
ax.set_title("Measured Data and Logistic Regression Boundary")
plt.savefig("LR_boundary.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

# Part 2: neural network

We shall now try to find a neural network based classifier and see how that affects the decision boundary. We use the built-in `nn.Linear` to define a neural network layer corresponding to the function $x \mapsto \mathbf{W}x + b$ that we explicitly defined above.

<!-- cell 22 -->
```python
class NeuralNet(nn.Module):
    def __init__(self, in_features=2, hidden_features=[10], out_features=1):
        super(NeuralNet, self).__init__()

        layers = []

        # Input → first hidden layer
        layers.append(nn.Linear(in_features, hidden_features[0]))
        layers.append(nn.Tanh()) # TODO: add tanh activation

        # Hidden → hidden
        for i in range(len(hidden_features) - 1):
            layers.append(nn.Linear(hidden_features[i], hidden_features[i + 1]))
            layers.append(nn.Tanh()) # TODO: add tanh activation

        # Last hidden → output layer with Sigmoid activation
        layers.append(nn.Linear(hidden_features[-1], out_features)) # TODO: add linear layer with input dimension hidden_features[-1] and output dimension out_features
        layers.append(nn.Sigmoid())

        # Build the full network
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        scale =  torch.tensor([1, 100])    # Let's rescale the energy to prevent skewing gradients down the road
        return self.model(x / scale)          # so the network sees scaled inputs

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        y_pred = self.forward(x)
        pred = (y_pred >= 0.5).float()
        self.train()
        return pred

    @torch.no_grad()
    def decision_boundary(self, x):
        # For neural networks, we typically cannot derive a closed-form decision boundary
        # Here, we will compute the boundary numerically
        theta_vals = torch.linspace(theta_train.min(), theta_train.max(), steps=300)
        energy_vals = torch.linspace(energy_train.min(), energy_train.max(), steps=300)
        grid_theta, grid_energy = torch.meshgrid(theta_vals, energy_vals, indexing='ij')
        grid_points = torch.vstack([grid_theta.ravel(), grid_energy.ravel()]).T
        outputs = self.predict(grid_points).reshape(grid_theta.shape)

        # compute vertical and horizontal diffs
        diff_y = outputs.diff(dim=0).abs()
        diff_x = outputs.diff(dim=1).abs()

        # pad them to restore original shape
        diff_y = nn.functional.pad(diff_y, (0, 0, 0, 1))  # pad one row at bottom
        diff_x = nn.functional.pad(diff_x, (0, 1, 0, 0))  # pad one column at right

        # Find the contour where output probability is 0.5
        boundary_indices = (diff_y.bool() | diff_x.bool())

        boundary_theta = grid_theta[boundary_indices]
        boundary_energy = grid_energy[boundary_indices]

        return boundary_theta, boundary_energy
```

Make sure you get a reasonable fit of the model. Try running the code below a couple of times to ensure you get a good fit.

<!-- cell 24 -->
```python
num_epochs = 7500 # TODO: set number of epochs

torch.manual_seed(42) #reinitialize rng
nn_model_32_16 = NeuralNet(hidden_features= [32, 16])# TODO: insert the hidden layer dimensions as a python list, [10] would yield one hidden layer with 10 neurons
optimizer_32_16 = torch.optim.Adam(nn_model_32_16.parameters(), lr=1e-3) # TODO: set learning rate
fit_model(nn_model_32_16, optimizer_32_16, x_train, y_train, cross_entropy_loss, num_epochs)
#print(nn_model_32_16)


torch.manual_seed(42) #reinitialize rng
nn_model_4_2   = NeuralNet(hidden_features= [4, 2])
optimizer_4_2   = torch.optim.Adam(nn_model_4_2.parameters(), lr=1e-3)
fit_model(nn_model_4_2,   optimizer_4_2, x_train, y_train, cross_entropy_loss, num_epochs)
print(nn_model_4_2)



#Let's output the loss of this net
with torch.no_grad():
    nn_loss_32 = cross_entropy_loss(nn_model_32_16(x_train).squeeze(), y_train)
    nn_loss_4  = cross_entropy_loss(nn_model_4_2  (x_train).squeeze(), y_train)


linear_layers = [layer for layer in nn_model_32_16.model if isinstance(layer, nn.Linear)]
hidden_nodes = np.array([layer.out_features for layer in linear_layers[:-1]])
param_n_32_16 = np.array([i.numel() for i in nn_model_32_16.model.parameters()]).sum()
print(f'NN {hidden_nodes}:\t Final training loss: {nn_loss_32.item():.3e}. Number of trainable parameters: {param_n_32_16:d}')

linear_layers = [layer for layer in nn_model_4_2.model if isinstance(layer, nn.Linear)]
hidden_nodes = np.array([layer.out_features for layer in linear_layers[:-1]])
param_n_4_2 = np.array([i.numel() for i in nn_model_4_2.model.parameters()]).sum()
print(f'NN {hidden_nodes}:\t Final training loss: {nn_loss_4.item():.3e}. Number of trainable parameters: {param_n_4_2:d}')
```

Output:
```text
NeuralNet(
  (model): Sequential(
    (0): Linear(in_features=2, out_features=4, bias=True)
    (1): Tanh()
    (2): Linear(in_features=4, out_features=2, bias=True)
    (3): Tanh()
    (4): Linear(in_features=2, out_features=1, bias=True)
    (5): Sigmoid()
  )
)
NN [32 16]:	 Final training loss: 3.389e-05. Number of trainable parameters: 641
NN [4 2]:	 Final training loss: 1.791e-03. Number of trainable parameters: 25
```

<!-- cell 25 -->
```python
fig, axs = plot_data()

# Plot decision boundary (using scatter avoids the needs of ordering the boundary points)
axs.scatter(*nn_model_32_16.decision_boundary(x_train), c='green', s=1, label='Decision Boundary [32, 16]') #TODO: Fill in ???
axs.scatter(*nn_model_4_2.decision_boundary(x_train), c='orange', alpha=0.7, s=1, label='Decision Boundary [4, 2]')
axs.legend()
axs.set_title("Measured Data and Neural Network Boundary")
plt.savefig("NN_boundary.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

## Part 2.1: Comparison of classification accuracy
A short paragraph to visualize how well each classifier (nn_model_32_16, nn_model_4_2 or logistic_model) performs on the training and validation set.


<!-- cell 27 -->
```python
LR_predictions = logistic_model.predict(x_train).squeeze()
NN_predictions_32 = nn_model_32_16.predict(x_train).squeeze()
NN_predictions_4  = nn_model_4_2.predict(x_train).squeeze()

LR_score = (LR_predictions==y_train).float().mean()
NN_score_32 = (NN_predictions_32==y_train).float().mean()
NN_score_4 = (NN_predictions_4==y_train).float().mean()

print(f"Accuracy ON TRAINING SET (N={len(LR_predictions):d}):")
print(f"Logistic regression accuracy: {(LR_score*100):.2f}%")
print(f"Neural network [32, 16] accuracy: {(NN_score_32*100):.2f}%")
print(f"Neural network [4,   2] accuracy: {(NN_score_4*100):.2f}%")

LR_predictions = logistic_model.predict(x_valid).squeeze()
NN_predictions_32 = nn_model_32_16.predict(x_valid).squeeze()
NN_predictions_4  = nn_model_4_2.predict(x_valid).squeeze()

LR_score = (LR_predictions==y_valid).float().mean()
NN_score_32 = (NN_predictions_32==y_valid).float().mean()
NN_score_4 = (NN_predictions_4==y_valid).float().mean()

print(f"Accuracy ON VALIDATION SET (N={len(LR_predictions):d}):")
print(f"Logistic regression accuracy: {(LR_score*100):.2f}%")
print(f"Neural network [32, 16] accuracy: {(NN_score_32*100):.2f}%")
print(f"Neural network [4,   2] accuracy: {(NN_score_4*100):.2f}%")
```

Output:
```text
Accuracy ON TRAINING SET (N=80):
Logistic regression accuracy: 97.50%
Neural network [32, 16] accuracy: 100.00%
Neural network [4,   2] accuracy: 100.00%
Accuracy ON VALIDATION SET (N=20):
Logistic regression accuracy: 100.00%
Neural network [32, 16] accuracy: 100.00%
Neural network [4,   2] accuracy: 100.00%
```

# Part 3: Regression on the energy of the two particles

We will now predict the class of each test data point using one of our classifiers trained above. Then we will fit one curve to each of these classes in order to estimate the two energies.

We begin by classfying the data points

<!-- cell 29 -->
```python
# TODO: choose what model to use for classification:
y_pred_32 = nn_model_32_16.predict(x_test)
y_pred_4  = nn_model_4_2.predict(x_test)

difference = np.where(y_pred_32.squeeze() != y_pred_4.squeeze())[0]
x_different = x_test[difference]

# if the difference between the [32,16] and the [4,2] NN is more than 5% of the
# total number test data:
if len(difference) >= int(0.05 *len(x_test)): # use the more complex [32,16] NN
  pred_A = x_test[y_pred_32.squeeze() == 1]
  pred_B = x_test[y_pred_32.squeeze() == 0]
  print(f"Number of mismatching predictions between the [32,16] and the [4,2] NNs: {len(difference):d}/{len(x_test):d}")
  print ("==> Using the [32, 16] NN model")
else:                                         # else use the simpler [4,2] NN
  pred_A = x_test[y_pred_4.squeeze() == 1]
  pred_B = x_test[y_pred_4.squeeze() == 0]
  print(f"Number of mismatching predictions between the [32,16] and the [4,2] NNs: {len(difference):d}/{len(x_test):d}")
  print ("==> Using the [4, 2] NN model")

theta_pred_A = pred_A[:, 0]
theta_pred_B = pred_B[:, 0]

energy_pred_A = pred_A[:, 1]
energy_pred_B = pred_B[:, 1]

# Plot the classified test data
plt.scatter(theta_pred_A, energy_pred_A, c='red', s=1, label='Predicted Class A')
plt.scatter(theta_pred_B, energy_pred_B, c='blue', s=1, label='Predicted Class B')
plt.scatter(x_different[:,0], x_different[:,1], marker = 'X', facecolor = 'darkred', edgecolors='yellow', label= 'Mismatch ')
plt.ylabel('E (keV)')
plt.xlabel(r'$\theta$ (rad)')
plt.title('Classes Predicted by [32, 16] and [4, 2] NN Classifiers')
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("Predictions_raw.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
Number of mismatching predictions between the [32,16] and the [4,2] NNs: 1/869
==> Using the [4, 2] NN model
[figure removed]
```

We compute the variables used in the Taylor expansion

<!-- cell 31 -->
```python
# here I used the predicted data
t_A = 1 - torch.cos(theta_pred_A) # TODO: define the Taylor variable: 1 - cos(theta) for class A, you can use torch.cos
t_B = 1 - torch.cos(theta_pred_B) # TODO: define the Taylor variable: 1 - cos(theta) for class B


# E'(t) = E_0/(1+A*t) = E_0*(1 - A*t + A^2*t^2 - A^3*t^3 + O(t^4))        w/ A=E_0/(m_e*c^2)
# E(t)  = E_0 - E'(t) = E_0*(1- (1 - A*t + A^2*t^2 - A^3*t^3 + O(t^4))) = E_0*A*t - E_0*A^2*t^2 + E_0*A^3*t^3 + O(t^4)
```

<!-- cell 32 -->
```python
# TODO: Make a similar plot as above but this time of energy vs transformed angle. Don't forget legend and labels on the axes.
plt.title('Classes Predicted by the [4, 2] NN Classifier\n(Using transformed angle)')
plt.scatter(t_A, energy_pred_A, c='red', s=1, label='Predicted Class A')
plt.scatter(t_B, energy_pred_B, c='blue', s=1, label='Predicted Class B')
plt.ylabel('E (keV)')
plt.xlabel(r'$t = 1-\cos(\theta)$')
plt.grid(alpha=0.5)
plt.legend()
plt.savefig("Predictions_transf.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

Here we set up a regression model to fit against the data in order to extract numerical estimates of the Taylor coefficients

<!-- cell 34 -->
```python
class RegressionModel(nn.Module):
    def __init__(self, in_features=3, out_features=1):
        super(RegressionModel, self).__init__()
        self.degree = in_features #added this to make it work for any degree passed to RegressionModel(). Default 3
        self.W = nn.Linear(in_features, out_features, bias=False) # no bias term b (we'll just use W)

    def forward(self, x):
        out = torch.stack([x**(n+1) for n in range(self.degree)], dim=1)
        #out = torch.stack([x, x**2, x**3], dim=1)
        out = self.W(out)  # TODO: apply the linear layer self.W to the features
        return out
```

We define one model per class and fit them

<!-- cell 36 -->
```python
torch.manual_seed(4242)
model_A = RegressionModel()
model_B = RegressionModel()

optimizer_A = torch.optim.Adam(model_A.parameters(), lr=1e3)
optimizer_B = torch.optim.Adam(model_B.parameters(), lr=1e3)

loss_fn = nn.MSELoss() # TODO: define what loss function to use for the regression

num_epochs = 25000 # TODO: define number of epochs

fit_model(model_A, optimizer_A, t_A, energy_pred_A, loss_fn, num_epochs)
fit_model(model_B, optimizer_B, t_B, energy_pred_B, loss_fn, num_epochs)
```

and plot the results

<!-- cell 38 -->
```python
x_range = torch.linspace(0, t_A.max(), 200)

with torch.no_grad():
    energy_fit_A = model_A(x_range).squeeze()
    energy_fit_B = model_B(x_range).squeeze()


#plt.figure(figsize=(10,6))
plt.title('Classes Predicted by the [4, 2] NN Classifier\n with Third Degree Fit (Using transformed angle)')
plt.scatter(t_A, energy_pred_A, c='red', s=1, label='Predicted Class A')
plt.scatter(t_B, energy_pred_B, c='blue', s=1, label='Predicted Class B')
plt.plot(x_range,energy_fit_A, c='green', label='Fit for Class A')
plt.plot(x_range,energy_fit_B, c='orange',label='Fit for Class B')
plt.ylabel('E (keV)')
plt.xlabel(r'$t = 1-\cos(\theta)$')
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("Predictions_transf_fit.pdf",bbox_inches='tight',dpi=200)
plt.show()
# TODO: Make a similar plot as above, but this time also include curves showing the fitted energy for each class. Don't forget legend and labels on the axes.
#Suggested title: 'Prediction for Each Class'


```

Output:
```text
[figure removed]
```

And finally we compute the energy estimates by rewriting the found coefficients in terms of the incident energy via the formula for the Taylor coefficients

<!-- cell 40 -->
```python
# E'(t) = E_0/(1+A*t) = E_0*(1 - A*t + A^2*t^2 - A^3*t^3 + O(t^4))        w/ A=E_0/(m_e*c^2); [A]=#number (keV/keV)
# E(t)  = E_0 - E'(t) = E_0*(1- (1 - A*t + A^2*t^2 - A^3*t^3 + O(t^4))) = E_0*A*t - E_0*A^2*t^2 + E_0*A^3*t^3 + O(t^4)
# It seems that |W_n| = E_0 * (A)^n = E_0^(n+1)/(m_e*c^2)^n.  [W_n] = [E_0 * A^n] = keV * #number = keV
# If follows that E_0 = |W_n|^(1/(n+1)) * m_e^(n/(n+1))
# Using the numerical value for (m_e c^2):
me=510.99895069 #keV (from Wikipedia)

def convert_coeff_to_energy(coeff, order):
    # coeff: the coefficient from the Taylor expansion
    # order: the order of the term (1 for linear, 2 for quadratic, etc.)
    coeff = coeff.detach().cpu().numpy()[order-1] # coefficients are [1st order, 2nd order, ...]  => index 0,1,...
    coeff = abs(coeff)
    E_estimate = np.power(coeff*np.power(me,order),1./(order+1)) # TODO: implement the conversion from Taylor coefficient to energy estimate
    return E_estimate

coeffs_A = model_A.W.weight.data.squeeze()
coeffs_B = model_B.W.weight.data.squeeze()

estimated_energy_A = convert_coeff_to_energy(coeffs_A,1) # TODO: calculate the estimated energy, using the linear fitted term.
estimated_energy_B = convert_coeff_to_energy(coeffs_B,1) # TODO: calculate the estimated energy, using the linear fitted term.

print(f"Estimated Energy for Class A: {estimated_energy_A:.3f} keV")
print(f"Estimated Energy for Class B: {estimated_energy_B:.3f} keV")
```

Output:
```text
Estimated Energy for Class A: 1155.502 keV
Estimated Energy for Class B: 1308.376 keV
```

<!-- cell 41 -->
```python
with torch.no_grad():
  energy_fitted_A = model_A(t_A).squeeze()
  energy_fitted_B = model_B(t_B).squeeze()

residuals_A = energy_pred_A-energy_fitted_A
residuals_B = energy_pred_B-energy_fitted_B

plt.title("Residuals predicted-fit")
plt.scatter(t_A,residuals_A,s=4,c='r')
plt.scatter(t_B,residuals_B,s=4,c='b')
plt.ylabel("Residual $E_{meas} − E_{fit}$ (keV)")
plt.xlabel(r"t=1-cos($\theta$)")
plt.grid(alpha=0.5)
plt.savefig("Residuals_after_fit.pdf",bbox_inches='tight',dpi=200)
```

Output:
```text
[figure removed]
```

<!-- cell 42 -->
```python
k = 30  # number of bins
#define bins so that each has the same number of datapoints
edges_A = np.quantile(t_A.numpy(), np.linspace(0, 1, k + 1))
edges_B = np.quantile(t_B.numpy(), np.linspace(0, 1, k + 1))

bins_A=scipy.stats.binned_statistic(t_A,residuals_A,'std',bins = edges_A)
bins_B=scipy.stats.binned_statistic(t_B,residuals_B,'std',bins = edges_B)

centered_bins_A = (bins_A.bin_edges[:-1] + bins_A.bin_edges[1:]) / 2
centered_bins_B = (bins_B.bin_edges[:-1] + bins_B.bin_edges[1:]) / 2

sigma_A =  bins_A.statistic
sigma_B =  bins_B.statistic

m_q_A = np.polyfit(centered_bins_A, sigma_A, deg=1)
s_A = np.polyval(m_q_A, t_A)
m_q_B = np.polyfit(centered_bins_B, sigma_B, deg=1)
s_B = np.polyval(m_q_B, t_B)

plt.title(f"Standard deviation of residuals ({k:d} bins)")
plt.scatter(centered_bins_A,sigma_A,s=4,c='r', label = r'$\sigma_A^{bins}$')
plt.plot(t_A,s_A, c='r', ls='-.',lw=1, label = r'Linear fit on $\sigma_A^{bins}$')
plt.scatter(centered_bins_B,sigma_B,s=4,c='b', label = r'$\sigma_B^{bins}$')
plt.plot(t_B,s_B, c='b', ls='-.',lw=1, label = r'Linear fit on $\sigma_B^{bins}$')
plt.ylabel("Standard deviation of the bin (keV)")
plt.xlabel(r"t=1-cos($\theta$)")
plt.grid(alpha=0.5)
plt.legend()
plt.savefig("Residuals_std_and_fit.pdf",bbox_inches='tight',dpi=200)
```

Output:
```text
[figure removed]
```

<!-- cell 43 -->
```python
torch.manual_seed(4242)
model_A_w = RegressionModel()
model_B_w = RegressionModel()

loss_fn_w = nn.GaussianNLLLoss() # TODO: define what loss function to use for the regression
var_A = torch.tensor(s_A**2, dtype=torch.float32)
var_B = torch.tensor(s_B**2, dtype=torch.float32)

num_epochs = 25000 # TODO: define number of epochs

optimizer_A_w = torch.optim.Adam(model_A_w.parameters(), lr=1e3)
optimizer_B_w = torch.optim.Adam(model_B_w.parameters(), lr=1e3)

fit_model(model_A_w, optimizer_A_w, t_A, energy_pred_A, lambda p, y: loss_fn_w(p, y, var_A), num_epochs)
fit_model(model_B_w, optimizer_B_w, t_B, energy_pred_B, lambda p, y: loss_fn_w(p, y, var_B), num_epochs)

```

<!-- cell 44 -->
```python
with torch.no_grad():
    energy_fit_A_w = model_A_w(x_range).squeeze()
    energy_fit_B_w = model_B_w(x_range).squeeze()


#plt.figure(figsize=(10,6))
plt.title('Classes Predicted by the [4, 2] NN Classifier\n with Third Degree Fit, Weighted (Using transformed angle)')
plt.scatter(t_A, energy_pred_A, c='red', s=1, label='Predicted Class A')
plt.scatter(t_B, energy_pred_B, c='blue', s=1, label='Predicted Class B')
plt.plot(x_range,energy_fit_A_w, c='green', label='Fit for Class A')
plt.plot(x_range,energy_fit_B_w, c='orange',label='Fit for Class B')
plt.ylabel('E (keV)')
plt.xlabel(r'$t = 1-\cos(\theta)$')
plt.legend()
plt.grid(alpha=0.5)
plt.savefig("Predictions_transf_fit_weighted.pdf",bbox_inches='tight',dpi=200)
plt.show()
```

Output:
```text
[figure removed]
```

<!-- cell 45 -->
```python
E_A_w = convert_coeff_to_energy(model_A_w.W.weight.data.squeeze(), 1)
E_B_w = convert_coeff_to_energy(model_B_w.W.weight.data.squeeze(), 1)
print(f"Weighted fit:   E_A = {E_A_w:.3f} keV,  E_B = {E_B_w:.3f} keV")
print(f"Unweighted fit: E_A = {estimated_energy_A:.3f} keV,  E_B = {estimated_energy_B:.3f} keV")
```

Output:
```text
Weighted fit:   E_A = 1161.124 keV,  E_B = 1318.385 keV
Unweighted fit: E_A = 1155.502 keV,  E_B = 1308.376 keV
```
