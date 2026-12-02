"""Generates the PyTorch notebooks (real + smoke-test variants)."""
import os, re, sys, json
import nbformat as nbf

OUT = '/home/claude/out/notebooks'
TEST = '/home/claude/nbtest'
os.makedirs(OUT, exist_ok=True)
os.makedirs(TEST, exist_ok=True)

COMMON_IMPORTS = r"""import time
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

# helper module shipped with the notebooks (pt_utils.py): Trainer, summary, callbacks, ...
from pt_utils import (get_device, set_seed, init_keras_weights, summary, make_loader,
                      accuracy_metric, Trainer)

device = get_device()
set_seed(42)
print('PyTorch', torch.__version__, '| device:', device)"""

FAKE_MNIST = r"""# --- smoke-test data (synthetic digits), only used by tests ---
rng = np.random.RandomState(0)
def _fake(n):
    y = rng.randint(0, 10, n)
    x = rng.rand(n, 28, 28).astype('float32') * 0.3
    for i in range(n):
        x[i, y[i] * 2:y[i] * 2 + 4, :] += 0.7
    return x, y
x_train, y_train = _fake(1500)
x_test, y_test = _fake(300)"""

NB = {}


def md(s): return ('md', s)
def code(s): return ('code', s)
def data(real, fake): return ('data', real, fake)
def patch(s): return ('patch', s)


# =============================================================================
# 00 getting_started
# =============================================================================
NB['00_getting_started_pytorch'] = [
    md("# Import PyTorch\n*(getting_started.ipynb: Keras / TensorFlow -> PyTorch)*"),
    code("import torch\nimport torchvision"),
    md("# Check the PyTorch version"),
    code("print(torch.__version__)\nprint(torchvision.__version__)"),
    md("# Check whether GPU can be used or not\n"
       "`device_lib.list_local_devices()` (TensorFlow) -> `torch.cuda.*` (PyTorch)"),
    code("print('CUDA available:', torch.cuda.is_available())\n"
         "if torch.cuda.is_available():\n"
         "    for i in range(torch.cuda.device_count()):\n"
         "        p = torch.cuda.get_device_properties(i)\n"
         "        print('GPU %d: %s | memory %.1f GB | compute capability %d.%d' % (i, p.name, p.total_memory / 1e9, p.major, p.minor))\n"
         "else:\n"
         "    print('No GPU detected, PyTorch will run on the CPU')\n\n"
         "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
         "print('Selected device:', device)"),
    md("## Colab: Runtime > Change runtime type > GPU, then run the cell above again"),
]

# =============================================================================
# 01 MNIST MLP
# =============================================================================
NB['01_MNIST_MLP_pytorch'] = [
    md("""# Overview
- MNIST dataset
  + Goal: recognizing handwritten digits
  + Input: a 28x28 image
  + Output: class label (0, 1,..., 9)
- Defining an MLP for MNIST
- Training and evaluating an MLP

### Keras -> PyTorch (what changes in this notebook)
| Keras | PyTorch |
|---|---|
| `Input` + functional `Model(...)` | a class derived from `nn.Module` with `forward()` |
| `Dense(512, activation='relu')` | `nn.Linear(in, 512)` + `F.relu` (input size must be given) |
| `Dense(10, activation='softmax')` + `categorical_crossentropy` | `nn.Linear(512, 10)` returns **logits**, `nn.CrossEntropyLoss` applies log-softmax itself |
| `to_categorical` (one-hot labels) | integer class labels (no one-hot needed) |
| `model.compile` / `fit` / `evaluate` / `predict` | `Trainer` from `pt_utils.py` (explicit training loop inside) |
| `SGD(lr=0.01)` | `torch.optim.SGD(model.parameters(), lr=0.01)` |"""),
    md("# Import libraries"),
    code(COMMON_IMPORTS),
    code("num_classes = 10   # 10 classes: 0, 1,..., 9"),
    md("# (1) Data"),
    data(r"""from torchvision import datasets

# the data, split between train and test sets (downloaded to ./data on first run)
train_set = datasets.MNIST('./data', train=True, download=True)
test_set = datasets.MNIST('./data', train=False, download=True)

x_train = train_set.data.numpy().astype('float32') / 255      # (60000, 28, 28)
x_test = test_set.data.numpy().astype('float32') / 255        # (10000, 28, 28)
y_train = train_set.targets.numpy()                           # integer labels 0..9
y_test = test_set.targets.numpy()

print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')""", FAKE_MNIST),
    code(r"""# Keras: keras.utils.to_categorical(2, num_classes=3)
# PyTorch: CrossEntropyLoss takes class indices, so one-hot is only needed for illustration
#   [0, 1, 2]
# 0  1  0  0
# 1  0  1  0
# 2  0  0  1
F.one_hot(torch.tensor(2), num_classes=3)"""),
    md("# (2) Declare model"),
    code(r"""class MnistMLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # matrix ---> vector
        self.flatten = nn.Flatten()
        # FC layers + dropout
        self.fc1 = nn.Linear(28 * 28, 512)
        self.dropout1 = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(512, 512)
        self.dropout2 = nn.Dropout(p=0.2)
        self.fc3_10ways = nn.Linear(512, num_classes)      # no softmax here -> logits

    def forward(self, x):
        x = self.flatten(x)
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        return self.fc3_10ways(x)

    def features(self, x):
        # activations of 'fc2' (Keras: Model(inputs, model.get_layer('fc2').output))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))


model = init_keras_weights(MnistMLP(num_classes))      # Keras default init (Glorot-uniform, zero bias)

# print model summary
summary(model, input_size=(28, 28), device='cpu')
model = model.to(device)"""),
    md("# (3) Train defined model\n- The training history (loss, accuracy) is returned by `fit` and stored in `history`\n"
       "- In case your system runs out of memory (OOM), try to decrease batch size"),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.01
trainer = Trainer(model, loss, torch.optim.SGD(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# train the model
batch_size = 128
epochs = 30

train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
test_loader = make_loader(x_test, y_test, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Compare with the Keras notebook: GTX 1080 about 1.44 minutes, Core i7 about 3.05 minutes for 30 epochs"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(r"""plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history['loss'], label='train'); plt.plot(history['val_loss'], label='test'); plt.title('loss'); plt.legend()
plt.subplot(1, 2, 2); plt.plot(history['acc'], label='train'); plt.plot(history['val_acc'], label='test'); plt.title('accuracy'); plt.legend()
plt.show()"""),
    code(r"""# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = y_test[random_test_index]

# predict test image with trained model (softmax turns the logits into probabilities)
probs = trainer.predict(np.expand_dims(test_img, axis=0), post=lambda o: torch.softmax(o, dim=1))
pred_label = np.argmax(probs)

plt.imshow(test_img, cmap='gray')
plt.title('true label = %d, predicted label = %d' % (test_label, pred_label))
plt.show()"""),
    md("### Intermediate features (Keras: `Model(inputs=model.input, outputs=[model.get_layer('fc2').output, model.output])`)"),
    code(r"""model.eval()
with torch.no_grad():
    x_one = torch.from_numpy(np.expand_dims(test_img, axis=0)).to(device)
    y_feat = model.features(x_one).cpu().numpy()
    y_pred = torch.softmax(model(x_one), dim=1).cpu().numpy()

print(y_feat.shape, y_pred.shape)          # (1, 512) (1, 10)
print('sum of probabilities:', y_pred.sum(axis=1), '| argmax:', np.argmax(y_pred, axis=1))"""),
]

# =============================================================================
# 02 Function approximation MLP
# =============================================================================
NB['02_Func_apxm_MLP_pytorch'] = [
    md("""# Function approximation with an MLP (Gaussian surface)
Converted from `Func_apxm_MLP.ipynb` (Keras -> PyTorch). `Dense(units, activation='sigmoid')` becomes
`nn.Linear` + `torch.sigmoid`, `loss='mean_squared_error'` becomes `nn.MSELoss`."""),
    md("# (1) import libraries"),
    code(r"""import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import numpy as np
from scipy.stats import multivariate_normal

import torch
import torch.nn as nn

import time
from IPython.display import clear_output

from pt_utils import get_device, set_seed, init_keras_weights, make_loader, Trainer

device = get_device()
set_seed(42)
print('device:', device)"""),
    md("# (2) data preparation"),
    code(r"""# training ------------------------------
A = 32j
x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
x1x2 = np.column_stack([x1.flat, x2.flat])

mu = np.array([0.0, 0.0])
covariance = np.diag([1, 1])

y = multivariate_normal.pdf(x1x2, mean=mu, cov=covariance)
y = y.reshape(x1.shape)

x_train = x1x2.astype('float32')
y_train = y.flatten().astype('float32')

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x1, x2, y)
plt.title('training data')
plt.show()

# testing -------------------------------
A = 10j

x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
x1x2 = np.column_stack([x1.flat, x2.flat])

mu = np.array([0.0, 0.0])
covariance = np.diag([1, 1])

y = multivariate_normal.pdf(x1x2, mean=mu, cov=covariance)
y = y.reshape(x1.shape)

x_test = x1x2.astype('float32')
y_test = y.flatten().astype('float32')

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x1, x2, y)
plt.title('testing data')
plt.show()"""),
    md("# (3) MLP"),
    code(r"""class GaussMLP(nn.Module):
    def __init__(self, B=16):
        super().__init__()
        # 2 input nodes -> FC layer with B hidden nodes (sigmoid) -> 1 output node (sigmoid)
        self.fc = nn.Linear(2, B)
        self.gauss_apxm = nn.Linear(B, 1)

    def forward(self, x):
        x = torch.sigmoid(self.fc(x))
        return torch.sigmoid(self.gauss_apxm(x)).squeeze(-1)      # (N,) to match y


def gauss_mlp(B=16):
    return init_keras_weights(GaussMLP(B))


def train_and_eval(A, B, C, lr=0.01, batch_size=128):
    # define + compile the model
    model = gauss_mlp(B=B)
    trainer = Trainer(model, nn.MSELoss(), torch.optim.SGD(model.parameters(), lr=lr), device=device)

    # items for training (same sampling as the Keras notebook)
    sel_indx = np.random.choice(range(1, tot_train), size=A, replace=False)
    trainer.fit(make_loader(x_train[sel_indx], y_train[sel_indx], batch_size, shuffle=True),
                make_loader(x_test, y_test, batch_size), epochs=C, verbose=0)

    train_err = trainer.evaluate(make_loader(x_train, y_train, 1024))
    test_err = trainer.evaluate(make_loader(x_test, y_test, 1024))
    return train_err, test_err"""),
    md("# (4) training and evaluating MLP"),
    md("### (4.1) Number of training samples (A) (no. of hidden nodes (B) = 16 and no. of epochs (C) = 100)"),
    code(r"""train_error = []
test_error = []
tot_train = 1001
A_array = []

B = 16
C = 100
for A in np.arange(100, tot_train, 100):
    tr_e, te_e = train_and_eval(A, B, C)
    train_error.append(tr_e)
    test_error.append(te_e)
    A_array.append(A)

    # plot the relationship between A (training samples) and loss
    clear_output()
    plt.plot(A_array, train_error, label='training')
    plt.plot(A_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of training samples (A)')
    plt.xlabel('#-samples')
    plt.ylabel('Error')
    plt.show()"""),
    md("### (4.2) Number of hidden nodes (B) (no. of training samples (A) = 800 and no. of epochs (C) = 100)"),
    code(r"""train_error = []
test_error = []
B_array = []
tot_train = 1001

A = 800
B = 8
C = 100
while B <= 512:
    tr_e, te_e = train_and_eval(A, B, C)
    train_error.append(tr_e)
    test_error.append(te_e)
    B_array.append(B)

    # plot the relationship between B (hidden nodes) and loss
    clear_output()
    plt.plot(B_array, train_error, label='training')
    plt.plot(B_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of hidden nodes (B)')
    plt.xlabel('Number of hidden nodes')
    plt.ylabel('Error')
    plt.show()

    B *= 2"""),
    md("### (4.3) Number of epochs (C) (no. of training samples (A) = 800 and no. of hidden nodes (B) = 128)"),
    code(r"""train_error = []
test_error = []
tot_train = 1001
C_array = []

A = 800
B = 128
for C in np.arange(10, 200, 10):
    tr_e, te_e = train_and_eval(A, B, int(C))
    train_error.append(tr_e)
    test_error.append(te_e)
    C_array.append(C)

    # plot the relationship between C (epochs) and loss
    clear_output()
    plt.plot(C_array, train_error, label='training')
    plt.plot(C_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of epochs (C)')
    plt.xlabel('Epochs')
    plt.ylabel('Error')
    plt.show()"""),
]

# =============================================================================
# 03 MNIST CNN
# =============================================================================
NB['03_MNIST_CNN_pytorch'] = [
    md("""# Overview
- MNIST dataset
  + Goal: recognizing handwritten digits
  + Input: a 28x28 image
  + Output: class label (0, 1,..., 9)
- Defining a CNN+MLP for MNIST
- Training and evaluating a CNN+MLP

### Keras -> PyTorch (specific to CNNs)
- Keras is **channels-last** `(N, 28, 28, 1)`, PyTorch is **channels-first** `(N, 1, 28, 28)`.
- `Conv2D(filters, (3,3), padding='same')` -> `nn.Conv2d(in_ch, filters, 3, padding=1)`; PyTorch needs the number of *input* channels.
- `MaxPooling2D((2,2))` -> `nn.MaxPool2d(2)` (stride = pool size in both libraries, floor on odd sizes).
- `Dropout(rate)` -> `nn.Dropout(p=rate)`; active in `model.train()`, disabled in `model.eval()` (Keras does this automatically in `fit` / `predict`)."""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nfrom collections import OrderedDict"),
    code("num_classes = 10   # 10 classes: 0, 1,..., 9"),
    md("# (1) Data"),
    data(r"""from torchvision import datasets

train_set = datasets.MNIST('./data', train=True, download=True)
test_set = datasets.MNIST('./data', train=False, download=True)

# (N, 28, 28) -> (N, 1, 28, 28)  channels-first
x_train = (train_set.data.numpy().astype('float32') / 255)[:, None]
x_test = (test_set.data.numpy().astype('float32') / 255)[:, None]
y_train = train_set.targets.numpy()
y_test = test_set.targets.numpy()

print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')""", FAKE_MNIST + "\nx_train, x_test = x_train[:, None], x_test[:, None]"),
    md("# (2) Declare model"),
    code(r"""class MnistCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # conv, pooling layers + dropout
        self.features = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(1, 64, 3, padding=1)), ('relu1', nn.ReLU()),
            ('pool1', nn.MaxPool2d(2)), ('conv_dropout1', nn.Dropout(0.2)),

            ('conv2', nn.Conv2d(64, 128, 3, padding=1)), ('relu2', nn.ReLU()),
            ('pool2', nn.MaxPool2d(2)), ('conv_dropout2', nn.Dropout(0.2)),

            ('conv3', nn.Conv2d(128, 256, 3, padding=1)), ('relu3', nn.ReLU()),
            ('pool3', nn.MaxPool2d(2)), ('conv_dropout3', nn.Dropout(0.2)),
        ]))
        # similar to the MLP example! matrix ---> vector
        self.flatten = nn.Flatten()
        # FC layers + dropout  (28 -> 14 -> 7 -> 3 after three poolings: 256 * 3 * 3 = 2304)
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc_dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512)
        self.fc_dropout2 = nn.Dropout(0.2)
        self.fc3_10ways = nn.Linear(512, num_classes)         # logits (softmax is inside the loss)

    def forward(self, x):
        x = self.flatten(self.features(x))
        x = self.fc_dropout1(F.relu(self.fc1(x)))
        x = self.fc_dropout2(F.relu(self.fc2(x)))
        return self.fc3_10ways(x)

    def extract(self, x):
        # Keras: Model(inputs, model.get_layer('fc2').output) and GlobalAveragePooling2D()(pool3.output)
        p3 = self.features(x)
        h = F.relu(self.fc1(self.flatten(p3)))
        return {'pool3_gap': p3.mean(dim=(2, 3)), 'fc2': F.relu(self.fc2(h))}


model = init_keras_weights(MnistCNN(num_classes))
summary(model, input_size=(1, 28, 28), device='cpu')     # expected: 1,817,610 parameters (same as Keras)
model = model.to(device)"""),
    md("# (3) Train defined model\n- The training history (loss, accuracy) is returned by `fit` and stored in `history`\n"
       "- In case your system runs out of memory (OOM), try to decrease batch size"),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.01
trainer = Trainer(model, loss, torch.optim.SGD(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# train the model
batch_size = 128
epochs = 30

train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
test_loader = make_loader(x_test, y_test, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 4.22 minutes, Core i7 about 105.5 minutes for 30 epochs"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(r"""# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]               # (1, 28, 28)
test_label = y_test[random_test_index]

probs = trainer.predict(np.expand_dims(test_img, axis=0), post=lambda o: torch.softmax(o, dim=1))
pred_label = np.argmax(probs)

plt.imshow(test_img[0], cmap='gray')
plt.title('true label = %d, predicted label = %d' % (test_label, pred_label))
plt.show()"""),
    md("# (5) PCA visualisation of the raw data and of the learned features"),
    code(r"""import seaborn as sns
from sklearn.decomposition import PCA

@torch.no_grad()
def batched_features(model, x, key, batch_size=1000):
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        out.append(model.extract(torch.from_numpy(x[i:i + batch_size]).to(device))[key].cpu())
    return torch.cat(out).numpy()

def plot_pca(feat, title):
    pca_2d = PCA(n_components=2).fit_transform(feat)
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=pca_2d[:, 0], y=pca_2d[:, 1], hue=y_train, palette='viridis', s=6)
    plt.xlabel('PC1'); plt.ylabel('PC2')
    plt.title(title, {'fontsize': 15})
    plt.show()

# raw pixels
data_org = x_train.reshape(x_train.shape[0], -1)
print(data_org.shape)
plot_pca(data_org, 'Visualization of MNIST dataset using PCA (raw pixels)')

# features of the 'fc2' layer
y_feat = batched_features(model, x_train, 'fc2')
print(y_feat.shape)                         # (60000, 512)
plot_pca(y_feat, 'PCA of fc2 features')

# global-average-pooled features of 'pool3'
y2_feat = batched_features(model, x_train, 'pool3_gap')
print(y2_feat.shape)                        # (60000, 256)
plot_pca(y2_feat, 'PCA of global-average-pooled pool3 features')"""),
]

# =============================================================================
# 04 / 05 Human gender CNN
# =============================================================================
GENDER_DATA_REAL = r"""x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

# Keras (N, 64, 64, 1) channels-last -> PyTorch (N, 1, 64, 64); one-hot labels -> class indices
x_train, x_test = to_nchw(x_train).astype('float32'), to_nchw(x_test).astype('float32')
y_train, y_test = np.argmax(y_train, axis=1), np.argmax(y_test, axis=1)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)"""

GENDER_DATA_FAKE = r"""# --- smoke-test data (synthetic faces), only used by tests ---
rng = np.random.RandomState(0)
def _fake(n):
    y = rng.randint(0, 2, n)
    x = rng.rand(n, 1, 64, 64).astype('float32')
    x[y == 1, :, :, :32] += 0.6
    return x, y
x_train, y_train = _fake(600)
x_test, y_test = _fake(200)"""

GENDER_MODEL = r"""def conv_block(in_ch, out_ch, n_convs, p=0.2):
    # n x (Conv 3x3 'same' + ReLU) -> MaxPool 2x2 -> Dropout
    layers = []
    for i in range(n_convs):
        layers += [nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1), nn.ReLU()]
    layers += [nn.MaxPool2d(2), nn.Dropout(p)]
    return nn.Sequential(*layers)


class GenderCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # 64x64 portrait image -> 5 conv blocks (64 -> 32 -> 16 -> 8 -> 4 -> 2)
        self.features = nn.Sequential(
            conv_block(1, 16, 2), conv_block(16, 32, 3), conv_block(32, 64, 3),
            conv_block(64, 128, 3), conv_block(128, 256, 3))
        # matrix ---> vector
        self.flatten = nn.Flatten()
        # FC layers + dropout
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2 * 2, 1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, num_classes))                 # logits

    def forward(self, x):
        return self.classifier(self.flatten(self.features(x)))


model = init_keras_weights(GenderCNN(num_classes))
summary(model, input_size=(1, 64, 64), device='cpu')    # expected: 4,063,570 parameters (same as Keras)
model = model.to(device)"""

GENDER_PRED = r"""def int2gender(num):
    if num == 0:
        return 'female'
    else:
        return 'male'

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]                  # (1, 64, 64)
test_label = y_test[random_test_index]

# predict test image with trained model
probs = trainer.predict(np.expand_dims(test_img, axis=0), post=lambda o: torch.softmax(o, dim=1))
pred_label = np.argmax(probs)

plt.imshow(test_img[0], cmap='gray')
plt.title('true label = %s, predicted label = %s' % (int2gender(test_label), int2gender(pred_label)))
plt.show()"""

NB['04_Human_Gender_CNN_pytorch'] = [
    md("""# Overview
- WIKI dataset (face images + gender + age + ...)
  + Goal: classifying human gender
  + Input: a 64x64 image
  + Output: gender (female or male)
- Defining a CNN+MLP for WIKI dataset
- Training and evaluating the CNN+MLP

*(Keras -> PyTorch; see `03_MNIST_CNN_pytorch.ipynb` for the layer-by-layer mapping)*"""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nfrom pt_utils import to_nchw"),
    code("num_classes = 2   # male vs. female"),
    md("# (1) Data\n### Download data at https://drive.google.com/drive/folders/0BxINLo5jshCRYW8xODhNSlkyLTQ?resourcekey=0-RNJvvSSE67Q1bMqQi3A1RQ&usp=sharing\nThis source code and npy files MUST be in the same location"),
    data(GENDER_DATA_REAL, GENDER_DATA_FAKE),
    md("# (2) Declare model"),
    code(GENDER_MODEL),
    md("# (3) Train defined model\n- The training history (loss, accuracy) is returned by `fit` and stored in `history`\n- In case your system runs out of memory (OOM), try to decrease batch size"),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.0001
trainer = Trainer(model, loss, torch.optim.Adam(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# train the model
batch_size = 128
epochs = 30

train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
test_loader = make_loader(x_test, y_test, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 2.94 minutes, Core i7 about 109 minutes for 30 epochs"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(GENDER_PRED),
]

NB['05_Human_Gender_CNN_1_pytorch'] = [
    md("""# Overview
- ModelCheckpoint: save model while training
- EarlyStopping: stop training early to avoid overfitting
- ReduceLROnPlateau: reduce learning rate while training
- TensorBoard: plot training and validation metrics

All four Keras callbacks are re-implemented in `pt_utils.py` with the same arguments and semantics
(`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, `TensorBoard`)."""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nfrom pt_utils import to_nchw, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard"),
    code("num_classes = 2   # male vs. female"),
    md("# (1) Data\n### Download data at https://drive.google.com/drive/folders/0BxINLo5jshCRYW8xODhNSlkyLTQ?resourcekey=0-RNJvvSSE67Q1bMqQi3A1RQ&usp=sharing\nThis source code and npy files MUST be in the same location"),
    data(GENDER_DATA_REAL, GENDER_DATA_FAKE),
    md("# (2) Declare model"),
    code(GENDER_MODEL),
    md("# (3) Train defined model"),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.001
trainer = Trainer(model, loss, torch.optim.Adam(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# train the model
batch_size = 128
epochs = 100000 # Since we are going to use EarlyStopping, the number of epochs should be as large as possible!

# ===============================
#      Training utilities
# ===============================
# ModelCheckpoint: save model while training (weights only -> .pt)
check_pointer = ModelCheckpoint(monitor='val_loss', save_best_only=True,
                                filepath='checkpoints/{epoch:06d}-{loss:.4f}-{acc:.4f}-{val_loss:.4f}-{val_acc:.4f}.pt')

# EarlyStopping: stop training early to avoid overfitting
early_stopping_after_epochs = 5
early_stopping = EarlyStopping(monitor='val_loss', patience=early_stopping_after_epochs)

# ReduceLROnPlateau: reduce learning rate while training (new_lr = lr x factor)
reduce_lr_after_epochs = 5
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=reduce_lr_after_epochs, min_lr=0.0001)

# TensorBoard: plot training and validation metrics (needs `pip install tensorboard`)
tf_board = TensorBoard(log_dir='./logs')
# Open cmd, run tensorboard --logdir=./logs then follow the instruction

train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
test_loader = make_loader(x_test, y_test, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs,
                      callbacks=[check_pointer, early_stopping, reduce_lr, tf_board])
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 3.19 minutes for 32 epochs. Validation accuracy was ~87.7% at epoch #27 "
       "(~82.6% without training utilities)."),
    md("### Load the best checkpoint and evaluate it again with the validation set"),
    code(r"""print('best checkpoint:', check_pointer.best_path)
model.load_state_dict(torch.load(check_pointer.best_path, map_location=device))
print(trainer.evaluate(test_loader))"""),
    md("### Checkpoint files"),
    code("import os\nprint(sorted(os.listdir('checkpoints')))"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(GENDER_PRED),
]

# =============================================================================
# 06 / 07 Emotion CNN
# =============================================================================
EMO_DATA_REAL = r"""trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

n_inputs = 2304
n_classes = 7
img_dim = 48

x_training = trainingset[:, 0:n_inputs]
y_training = trainingset[:, n_inputs:n_inputs + n_classes]

x_testing = testingset[:, 0:n_inputs]
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

# (N, 2304) -> (N, 1, 48, 48) channels-first, float32; one-hot labels -> class indices
x_training = x_training.reshape(x_training.shape[0], 1, 48, 48).astype('float32')
x_testing = x_testing.reshape(x_testing.shape[0], 1, 48, 48).astype('float32')
y_train_idx = np.argmax(y_training, axis=1)
y_test_idx = np.argmax(y_testing, axis=1)
print(x_training.shape, x_testing.shape)"""

EMO_DATA_FAKE = r"""# --- smoke-test data (synthetic faces), only used by tests ---
rng = np.random.RandomState(0)
def _fake(n):
    y = rng.randint(0, 7, n)
    oh = np.eye(7)[y]
    x = rng.rand(n, 2304)
    for i in range(n):
        x[i, y[i] * 300:y[i] * 300 + 200] += 0.8
    return np.hstack([x, oh])
trainingset, testingset = _fake(500), _fake(150)
n_inputs, n_classes, img_dim = 2304, 7, 48
x_training = trainingset[:, :n_inputs].reshape(-1, 1, 48, 48).astype('float32')
x_testing = testingset[:, :n_inputs].reshape(-1, 1, 48, 48).astype('float32')
y_training, y_testing = trainingset[:, n_inputs:], testingset[:, n_inputs:]
y_train_idx, y_test_idx = np.argmax(y_training, axis=1), np.argmax(y_testing, axis=1)"""

EMO_MODEL = r"""class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        # 48x48 face image. 'same' -> padding=1, 'valid' -> padding=0
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),            # 48x48
            nn.Conv2d(64, 64, 3, padding=0), nn.ReLU(),           # 46x46
            nn.MaxPool2d(2), nn.Dropout(0.25),                    # 23x23

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),          # 23x23
            nn.Conv2d(128, 128, 3, padding=0), nn.ReLU(),         # 21x21
            nn.Conv2d(128, 218, 3, padding=1), nn.ReLU(),         # 21x21
            nn.Conv2d(218, 218, 3, padding=0), nn.ReLU(),         # 19x19
            nn.MaxPool2d(2), nn.Dropout(0.25))                    # 9x9
        # matrix ---> vector, FC layers + dropout
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(218 * 9 * 9, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, num_classes))                         # logits

    def forward(self, x):
        return self.classifier(self.features(x))


model = init_keras_weights(EmotionCNN(num_classes))
summary(model, input_size=(1, 48, 48), device='cpu')    # expected: 19,028,287 parameters (same as Keras)
model = model.to(device)"""

EMO_PRED = r"""def get_emotion(prob):
    indx = np.argmax(prob)

    if indx == 0:
        return 'angry'
    elif indx == 1:
        return 'disgust'
    elif indx == 2:
        return 'fear'
    elif indx == 3:
        return 'happy'
    elif indx == 4:
        return 'sad'
    elif indx == 5:
        return 'surprise'
    elif indx == 6:
        return 'neutral'

img_indx = np.uint32(np.random.rand() * (testingset.shape[0] - 1))
sample = x_testing[img_indx]                          # (1, 48, 48)

pred_cls = trainer.predict(sample[None], post=lambda o: torch.softmax(o, dim=1))[0]

plt.imshow(sample[0], cmap='gray')
plt.show()
print('> testing image index: %d\n> true emotion: %s\n> predicted emotion: %s' % (
    img_indx, get_emotion(y_testing[img_indx, :]), get_emotion(pred_cls)))"""

NB['06_Emotion_Reg_CNN_pytorch'] = [
    md("""# Overview
- FER2013 dataset (face images + facial expression)
  + Goal: classifying facial expression
  + Input: a 48x48 image
  + Output: facial expression (angry, disgust, fear, happy, neutral, sad, and surprise)
- Defining a CNN+MLP, training and evaluating it  *(Keras -> PyTorch)*"""),
    md("# Import libraries"),
    code(COMMON_IMPORTS),
    code("num_classes = 7   # angry, disgust, fear, happy, neutral, sad, and surprise"),
    md("# (1) Data\n### Download data at https://drive.google.com/drive/folders/0BxINLo5jshCRbXpRcnl2SjJkdlk?resourcekey=0-7qr7Ro7hgkmFknsN1yParQ&usp=sharing\nThis source code and csv files MUST be in the same location"),
    data(EMO_DATA_REAL, EMO_DATA_FAKE),
    md("# (2) Declare model"),
    code(EMO_MODEL),
    md("# (3) Train defined model"),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.0001
trainer = Trainer(model, loss, torch.optim.Adam(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# train the model
batch_size = 128
epochs = 15

train_loader = make_loader(x_training, y_train_idx, batch_size, shuffle=True)
test_loader = make_loader(x_testing, y_test_idx, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 6.11 minutes, Core i7 about 302.6 minutes (~5.04 hours) for 15 epochs"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(EMO_PRED),
]

NB['07_Emotion_Reg_CNN_1_pytorch'] = [
    md("""# Overview
### Data augmentation + EarlyStopping to avoid overfitting
- FER2013 dataset, 48x48 input, 7 facial expressions  *(Keras -> PyTorch)*
- Keras `ImageDataGenerator(rotation_range=45, width_shift_range=0.2, height_shift_range=0.2, horizontal_flip=True)`
  + `fit_generator` -> `torchvision.transforms` (`RandomAffine`, `RandomHorizontalFlip`) inside a `Dataset`, then a normal `fit`.
- Note: Keras fills the empty border with the nearest pixel (`fill_mode='nearest'`), torchvision fills with 0."""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nfrom torch.utils.data import Dataset, DataLoader\nfrom torchvision import transforms\nfrom pt_utils import EarlyStopping"),
    code("num_classes = 7   # angry, disgust, fear, happy, neutral, sad, and surprise"),
    md("# (1) Data\n### Download data at https://drive.google.com/drive/folders/0BxINLo5jshCRbXpRcnl2SjJkdlk?resourcekey=0-7qr7Ro7hgkmFknsN1yParQ&usp=sharing\nThis source code and csv files MUST be in the same location"),
    data(EMO_DATA_REAL, EMO_DATA_FAKE),
    md("# (2) Declare model"),
    code(EMO_MODEL),
    md("# (3) Train defined model"),
    code(r"""# Data augmentation
# based on https://pytorch.org/vision/stable/transforms.html
augment = transforms.Compose([
    transforms.RandomAffine(degrees=45, translate=(0.2, 0.2)),   # rotation_range, width/height_shift_range
    transforms.RandomHorizontalFlip(p=0.5),                      # horizontal_flip=True
])

class AugmentedDataset(Dataset):
    # applies a fresh random transform every time a sample is read (like ImageDataGenerator.flow)
    def __init__(self, x, y, transform):
        self.x, self.y, self.transform = torch.from_numpy(x), torch.from_numpy(y).long(), transform
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return self.transform(self.x[i]), self.y[i]"""),
    code(r"""# declare learning rate, loss function, and model metric
loss = nn.CrossEntropyLoss()
lr = 0.0001
trainer = Trainer(model, loss, torch.optim.Adam(model.parameters(), lr=lr), metric=accuracy_metric(), device=device)

# EarlyStopping: stop training early to avoid overfitting
early_stopping_after_epochs = 5
early_stopping = EarlyStopping(monitor='val_loss', patience=early_stopping_after_epochs)

# train the model
batch_size = 128
epochs = 100

train_loader = DataLoader(AugmentedDataset(x_training, y_train_idx, augment), batch_size=batch_size, shuffle=True)
test_loader = make_loader(x_testing, y_test_idx, batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs, callbacks=[early_stopping])
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 22.7 minutes for 57 epochs. The accuracy +2% without overfitting!"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(EMO_PRED),
]

# =============================================================================
# 08 CNN + LSTM
# =============================================================================
NB['08_MNIST_CNN_LSTM_pytorch'] = [
    md("""# Overview
- MNIST dataset
  + Goal: estimating summation of handwritten digit images
  + Input: a set of 28x28 images
  + Output: summation of given handwritten digit images
- Defining a CNN+LSTM for MNIST summation *(Keras -> PyTorch)*

### Keras -> PyTorch (sequence models)
- `TimeDistributed(layer)` has no direct equivalent: fold time into the batch, `(B, T, C, H, W) -> (B*T, C, H, W)`, apply the 2D layers, then unfold.
- `LSTM(128, return_sequences=True)` -> `nn.LSTM(in, 128, batch_first=True)` (returns all steps); `return_sequences=False` -> take the last step `out[:, -1]`.
- `nn.LSTM` keeps two bias vectors per layer (Keras one), so the parameter count is 1,024 higher than in Keras."""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nfrom torch.utils.data import Dataset, DataLoader"),
    md("# (1) Data"),
    data(r"""from torchvision import datasets

train_set = datasets.MNIST('./data', train=True, download=True)
test_set = datasets.MNIST('./data', train=False, download=True)

X_train_raw = train_set.data.numpy().astype('float32') / 255
X_test_raw = test_set.data.numpy().astype('float32') / 255
y_train_temp = train_set.targets.numpy()
y_test_temp = test_set.targets.numpy()

print('X_train_raw shape:', X_train_raw.shape)
print(X_train_raw.shape[0], 'train samples')
print(X_test_raw.shape[0], 'test samples')""", r"""# --- smoke-test data (random 'digits'), only used by tests ---
rng = np.random.RandomState(0)
y_train_temp, y_test_temp = rng.randint(0, 10, 1500), rng.randint(0, 10, 300)
X_train_raw, X_test_raw = rng.rand(1500, 28, 28).astype('float32'), rng.rand(300, 28, 28).astype('float32')"""),
    md("""## Original data
- Input: 28x28 image
- Output: label (0, 1,..., 9)

## Data preprocessing
- Read images from MNIST
- Compute their summation

## New data
- Input: eight 28x28 images (zero-padded when fewer than eight are drawn)
- Output: summation of the labels

The sampling below follows the Keras notebook exactly (same seed, same order of random calls). The
8-image tensors are built on the fly in a `Dataset`, so we do not need the 3 GB float64 array of the Keras version."""),
    code(r"""np.random.seed(2018)
maxToAdd = 8
size = 28

def make_sum_indices(n, X_raw, y_raw):
    # indices[i] = ids of the MNIST images shown in example i (-1 = empty slot), sums[i] = sum of their labels
    indices = -np.ones((n, maxToAdd), dtype=np.int64)
    sums = np.zeros(n, dtype=np.float32)
    for i in range(n):
        numToAdd = int(np.ceil(np.random.rand() * maxToAdd))          # how many MNIST images to put in the sequence
        ids = np.random.choice(X_raw.shape[0], size=numToAdd)         # sample that many images
        indices[i, :numToAdd] = ids
        sums[i] = np.sum(y_raw[ids])                                  # sum up the labels for the new output
    return indices, sums

class MnistSumDataset(Dataset):
    def __init__(self, images, indices, sums):
        self.images, self.indices, self.sums = torch.from_numpy(images), indices, torch.from_numpy(sums)
    def __len__(self):
        return len(self.sums)
    def __getitem__(self, i):
        ids = self.indices[i]
        k = int((ids >= 0).sum())
        x = torch.zeros(maxToAdd, 1, size, size)                      # (T, C, H, W)
        x[:k, 0] = self.images[ids[:k]]
        return x, self.sums[i]

idx_train, sum_train = make_sum_indices(X_train_raw.shape[0], X_train_raw, y_train_temp)
idx_test, sum_test = make_sum_indices(X_test_raw.shape[0], X_test_raw, y_test_temp)

train_set = MnistSumDataset(X_train_raw, idx_train, sum_train)
test_set = MnistSumDataset(X_test_raw, idx_test, sum_test)
print('x_train shape: ', (len(train_set),) + tuple(train_set[0][0].shape))
print('x_test shape: ', (len(test_set),) + tuple(test_set[0][0].shape))"""),
    md("# (2) Declare model"),
    code(r"""class CnnLstm(nn.Module):
    def __init__(self):
        super().__init__()
        # conv, pooling layers + dropout (shared by every time step == TimeDistributed)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Flatten())                                   # 28 -> 14 -> 7 -> 3 : 256 * 3 * 3 = 2304 features
        # LSTM + dropout
        self.lstm1 = nn.LSTM(2304, 128, batch_first=True)   # return_sequences=True
        self.lstm2 = nn.LSTM(128, 128, batch_first=True)    # return_sequences=False -> last step only
        self.lstm_dropout = nn.Dropout(0.22)
        self.fc = nn.Linear(128, 1)                         # regression output

    def forward(self, x):                                   # x: (B, T, 1, 28, 28)
        B, T = x.shape[:2]
        x = self.cnn(x.reshape(B * T, *x.shape[2:]))        # TimeDistributed: (B*T, 2304)
        x = x.reshape(B, T, -1)                             # (B, T, 2304)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = self.lstm_dropout(x[:, -1])                     # last time step
        return self.fc(x).squeeze(-1)                       # (B,)


model = init_keras_weights(CnnLstm())
summary(model, input_size=(maxToAdd, 1, 28, 28), device='cpu')   # Keras: 1,747,073 (+1,024 extra LSTM biases here)
model = model.to(device)"""),
    md("# (3) Train defined model"),
    code(r"""# declare learning rate, loss function (mean absolute error: this is a regression task)
loss = nn.L1Loss()
lr = 0.01
trainer = Trainer(model, loss, torch.optim.SGD(model.parameters(), lr=lr), device=device)

# train the model
batch_size = 128
epochs = 30

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size=batch_size)

starting_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))"""),
    md("### Training time\n- Keras notebook: GTX 1080 about 26.6 minutes, Core i7 about 808 minutes (~13.5 hours) for 30 epochs"),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Mean absolute error of testing set:', score)"""),
    code(r"""# select a test example randomly
random_test_index = np.random.choice(len(test_set), size=1)[0]
x_ex, y_ex = test_set[random_test_index]

plt.figure(figsize=(10, 5))
for indx in range(maxToAdd):
    plt.subplot(1, maxToAdd, indx + 1)
    plt.axis('off')
    plt.imshow(x_ex[indx, 0].numpy(), cmap='gray')

# estimate summation of testing images
est_sum = trainer.predict(x_ex.unsqueeze(0).numpy())[0]

print('> actual summation = %d' % y_ex.item())
print('> estimated summation = %.3f' % est_sum)
plt.show()"""),
]

# =============================================================================
# 09 SegNet
# =============================================================================
NB['09_SegNet_pytorch'] = [
    md("""# Overview
- SegNet for image segmentation (hand parts)
- Input: depth image (acquired via Kinect camera)
- Output: hand components (palm, 5 fingers, background = 7 classes)

Based on https://github.com/imlab-uiip/keras-segnet *(Keras -> PyTorch)*

### Keras -> PyTorch (segmentation specifics)
- `Reshape((n_classes, h*w))` + `Permute` + `Activation('softmax')` + one-hot pixels are not needed: the network
  outputs `(N, 7, 96, 96)` logits and `nn.CrossEntropyLoss` takes an `(N, 96, 96)` map of class ids.
- `BatchNormalization()` (momentum 0.99, eps 1e-3) -> `nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)` (PyTorch momentum is `1 - keras_momentum`).
- `UpSampling2D()` (nearest) -> `nn.Upsample(scale_factor=2, mode='nearest')`."""),
    md("# Import libraries"),
    code(COMMON_IMPORTS + "\nimport os\nfrom skimage.io import imread\nfrom skimage.transform import resize"),
    code("n_classes = 7\nkernel = 3\nimg_h = img_w = 96"),
    md("# (1) Data\n#### Hand images: https://drive.google.com/file/d/1MRiBnDW9dE7mNb5bL-jzhmtTd2CSklvL/view?usp=sharing"),
    data(r"""# gray value in the label image -> class id
GRAY2CLASS = {255: 0,   # palm
              43: 1, 85: 2, 128: 3, 170: 4, 212: 5,   # finger 1..5
              0: 6}     # background

def gray2classes(label_img):
    # (h, w) gray image -> (h, w) map of class ids (-1 for unknown gray values, ignored by the loss)
    label_map = -np.ones(label_img.shape, dtype=np.int64)
    for gray, cls in GRAY2CLASS.items():
        label_map[label_img == gray] = cls
    return label_map

def prepare_segnet_data(root_path):
    loi = sorted(os.listdir(root_path))
    data_x = np.zeros((len(loi), 1, img_h, img_w), dtype=np.float32)        # channels-first
    data_y = np.zeros((len(loi), img_h, img_w), dtype=np.int64)

    for im_ind, fn in enumerate(loi):
        fn = os.path.join(root_path, fn)
        labels_fn = fn.replace('depth', 'labels')

        img = np.uint8(resize(imread(fn), (img_h, img_w), order=0, mode='constant', preserve_range=True))
        label = np.uint8(resize(imread(labels_fn), (img_h, img_w), order=0, mode='constant', preserve_range=True))

        data_x[im_ind, 0] = img
        data_y[im_ind] = gray2classes(label)
    return data_x, data_y

root_path = './data/segnet/train/depth'
x_train, y_train = prepare_segnet_data(root_path)

root_path = './data/segnet/test/depth'
x_test, y_test = prepare_segnet_data(root_path)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)""", None),
    patch("# --- smoke test: use a few images only ---\nx_train, y_train, x_test, y_test = x_train[:16], y_train[:16], x_test[:8], y_test[:8]"),
    code(r"""ind = min(1000, len(x_test) - 1)
plt.imshow(x_test[ind, 0], cmap='gray')
plt.show()

plt.figure(figsize=(18, 5))
for c in range(n_classes):
    plt.subplot(1, 7, c + 1)
    plt.imshow((y_test[ind] == c).astype(np.uint8), cmap='gray')
plt.show()"""),
    md("# (2) Declare model"),
    code(r"""def conv_bn_relu(in_ch, out_ch):
    # Conv2D(same) + BatchNormalization + Activation('relu')
    return [nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch, eps=1e-3, momentum=0.01),
            nn.ReLU()]

def make_stage(channels, in_ch, pool=False, up=False):
    layers = [nn.Upsample(scale_factor=2, mode='nearest')] if up else []
    for out_ch in channels:
        layers += conv_bn_relu(in_ch, out_ch)
        in_ch = out_ch
    if pool:
        layers += [nn.MaxPool2d(2)]
    return layers


class SegNet(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        encoding_layers = (
            make_stage([64, 64], 1, pool=True) +            # 96 -> 48
            make_stage([128, 128], 64, pool=True) +         # 48 -> 24
            make_stage([256, 256, 256], 128, pool=True) +   # 24 -> 12
            make_stage([512, 512, 512], 256, pool=True) +   # 12 -> 6
            make_stage([512, 512, 512], 512, pool=True))    # 6 -> 3
        decoding_layers = (
            make_stage([512, 512, 512], 512, up=True) +     # 3 -> 6
            make_stage([512, 512, 256], 512, up=True) +     # 6 -> 12
            make_stage([256, 256, 128], 256, up=True) +     # 12 -> 24
            make_stage([128, 64], 128, up=True) +           # 24 -> 48
            [nn.Upsample(scale_factor=2, mode='nearest')] + # 48 -> 96
            conv_bn_relu(64, 64) +
            [nn.Conv2d(64, n_classes, 1), nn.BatchNorm2d(n_classes, eps=1e-3, momentum=0.01)])
        self.encoder = nn.Sequential(*encoding_layers)
        self.decoder = nn.Sequential(*decoding_layers)

    def forward(self, x):
        # (N, 1, 96, 96) -> logits (N, 7, 96, 96). Softmax over the 7 classes is done inside the loss,
        # so Keras' Reshape / Permute / Activation('softmax') are not needed.
        return self.decoder(self.encoder(x))


autoencoder = init_keras_weights(SegNet(n_classes))
summary(autoencoder, input_size=(1, img_h, img_w), device='cpu')      # expected: 29,458,211 params (same as Keras)
autoencoder = autoencoder.to(device)"""),
    md("# (3) Train defined model\n- In case your system runs out of memory (OOM), try to use smaller batch size"),
    code(r"""lr = 0.0001
batch_size = 8
nb_epoch = 15

# loss = categorical_crossentropy over the 7 classes of every pixel, accuracy = pixel accuracy
trainer = Trainer(autoencoder, nn.CrossEntropyLoss(ignore_index=-1),
                  torch.optim.Adam(autoencoder.parameters(), lr=lr),
                  metric=accuracy_metric(ignore_index=-1), device=device)

train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
test_loader = make_loader(x_test, y_test, batch_size)

start_time = time.time()
history = trainer.fit(train_loader, test_loader, epochs=nb_epoch, verbose=1)

training_time = time.time() - start_time
print('> training time: ' + str(training_time) + 's')"""),
    md("# (4) Evaluate trained model"),
    code(r"""score = trainer.evaluate(test_loader)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(r"""def class_to_rgb(output_dis):
    rgb_out = np.ones((img_h, img_w, 3), dtype=float)       # (np.float was removed from recent NumPy)

    rgb_out[np.where(output_dis == 0)] = [0, 0, 0]
    rgb_out[np.where(output_dis == 1)] = [0, 0, 0.5]
    rgb_out[np.where(output_dis == 2)] = [0, 0.5, 0]
    rgb_out[np.where(output_dis == 3)] = [0.5, 0, 0]
    rgb_out[np.where(output_dis == 4)] = [0.5, 0, 0.5]
    rgb_out[np.where(output_dis == 5)] = [0.5, 0.5, 0]
    rgb_out[np.where(output_dis == 6)] = [1, 1, 1]

    return rgb_out"""),
    code(r"""plt.subplot(1, 2, 1)
ran_ind = np.random.choice(range(int(x_test.shape[0])), 1)[0]
plt.imshow(x_test[ran_ind, 0], cmap='gray')

plt.subplot(1, 2, 2)
segnet_out = trainer.predict(x_test[ran_ind:ran_ind + 1])           # (1, 7, 96, 96) logits
segnet_rgb = class_to_rgb(np.argmax(segnet_out[0], axis=0))           # argmax over the class axis
plt.imshow(segnet_rgb)

plt.show()"""),
]

# =============================================================================
# 10 Object detection
# =============================================================================
NB['10_obj_detection_pytorch'] = [
    md("""# Overview
- Simple object detector (sliding window done by a fully-convolutional network)
- Input: RGB image
- Output: cars' locations

Based on https://github.com/HTuennermann/Vehicle-Detection-and-Tracking *(Keras -> PyTorch)*

### Keras -> PyTorch
- `Lambda(lambda x: x/127.5 - 1.)` -> done at the start of `forward`.
- The "dense" layers are `Conv2d` layers (8x8 and 1x1 kernels), so the same weights work on 64x64 patches **and** on a whole image.
- `Sequential` + `load_weights('localize.h5')` -> same architecture + `load_state_dict(torch.load('localize.pt'))`.
- Keras `metrics=['accuracy']` with a single `tanh` output rounds the prediction; the same rule is used below."""),
    md("# Import libraries"),
    code("import glob\nfrom skimage.io import imread\nfrom sklearn.model_selection import train_test_split\n" + COMMON_IMPORTS),
    md("# (1) Data\n#### Car images: https://drive.google.com/file/d/1rqitUFrFhB84tFVtg1Ad1TVz6coCWpNZ/view?usp=sharing"),
    data(r"""cars = glob.glob("./data/obj_detection/vehicles/*/*.png")
non_cars = glob.glob("./data/obj_detection/non-vehicles/*/*.png")

Y = np.concatenate([np.ones(len(cars)), np.zeros(len(non_cars)) - 1]).astype('float32')   # +1 car, -1 non-car
X = []
for name in cars:
    X.append(imread(name))
for name in non_cars:
    X.append(imread(name))
X = np.array(X)                       # (N, 64, 64, 3) uint8""", None),
    code(r"""X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30, random_state=42)

# channels-last (N, 64, 64, 3) -> channels-first (N, 3, 64, 64); kept as uint8, scaled inside the model
X_train = np.ascontiguousarray(X_train.transpose(0, 3, 1, 2))
X_test = np.ascontiguousarray(X_test.transpose(0, 3, 1, 2))
print('X_train shape:', X_train.shape)
print(X_train.shape[0], 'train samples')
print(X_test.shape[0], 'test samples')"""),
    patch("# --- smoke test: subset ---\nX_train, Y_train, X_test, Y_test = X_train[:256], Y_train[:256], X_test[:128], Y_test[:128]"),
    md("# (2) Declare model"),
    code(r"""class CarDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 3, padding=1)
        self.conv2 = nn.Conv2d(10, 10, 3, padding=1)
        self.pool = nn.MaxPool2d(8)
        self.drop1 = nn.Dropout(0.25)
        self.dense1 = nn.Conv2d(10, 128, 8)              # 8x8 "dense" layer as a convolution
        self.drop2 = nn.Dropout(0.5)
        self.dense2 = nn.Conv2d(128, 1, 1)               # 1x1 "dense" layer as a convolution

    def forward(self, x):
        x = x.float() / 127.5 - 1.                       # Lambda layer
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.drop1(self.pool(x))
        x = self.drop2(F.relu(self.dense1(x)))
        return torch.tanh(self.dense2(x))                # (N, 1, h', w'): (N, 1, 1, 1) for 64x64 patches, a heat map for bigger images


model = init_keras_weights(CarDetector())
summary(model, input_size=(3, 64, 64), device='cpu')      # expected: 83,367 parameters (same as Keras)
model = model.to(device)"""),
    md("# (3) Train defined model"),
    code(r"""# Keras: model.add(Flatten()); compile(loss='mse', optimizer='adam', metrics=['accuracy'])
mse = lambda out, y: F.mse_loss(out.flatten(1).squeeze(1), y)
def round_accuracy(out, y):                                # Keras binary accuracy: round(prediction) == label
    return (torch.round(out.flatten(1).squeeze(1)) == y).sum().item(), y.numel()

trainer = Trainer(model, mse, torch.optim.Adam(model.parameters(), lr=0.001), metric=round_accuracy, device=device)

epochs = 5
train_loader = make_loader(X_train, Y_train, 128, shuffle=True)
test_loader = make_loader(X_test, Y_test, 128)

trainer.fit(train_loader, test_loader, epochs=epochs, verbose=1)
score = trainer.evaluate(test_loader)
print('Test score:', score[0])
print('Test accuracy:', score[1])
torch.save(model.state_dict(), "localize.pt")"""),
    md("# (4) Evaluate trained model"),
    code(r"""heatmodel = CarDetector()
heatmodel.load_state_dict(torch.load("localize.pt", map_location='cpu'))
heatmodel.eval()                                           # works on images of any size (fully convolutional)"""),
    code(r"""@torch.no_grad()
def locate(thr=0.99):
    data = imread("test.jpg").copy()                       # (720, 1280, 3) uint8

    inp = torch.from_numpy(data).permute(2, 0, 1).unsqueeze(0)           # (1, 3, H, W)
    heatmap = heatmodel(inp)[0, 0].numpy()                  # (h', w')
    sel_heatmap = heatmap > thr

    xx, yy = np.meshgrid(np.arange(heatmap.shape[1]), np.arange(heatmap.shape[0]))
    x = xx[sel_heatmap]
    y = yy[sel_heatmap]

    for i, j in zip(x, y):                                 # the 8x8 max-pooling => 8 pixel stride, 64x64 windows
        data[j * 8:j * 8 + 64, i * 8] = (0, 255, 0)
        data[j * 8:j * 8 + 64, i * 8 + 64] = (0, 255, 0)

        data[j * 8, i * 8:i * 8 + 64] = (0, 255, 0)
        data[j * 8 + 64, i * 8:i * 8 + 64] = (0, 255, 0)
    return heatmap, sel_heatmap, data

hm, sel_hm, annotated = locate()

plt.figure(figsize=(10, 20))

plt.subplot(3, 1, 1)
plt.title("Heatmap")
plt.imshow(hm)

plt.subplot(3, 1, 2)
plt.title("Car Area")
plt.imshow(sel_hm)

plt.subplot(3, 1, 3)
plt.title("Detected Cars")
plt.imshow(annotated)
plt.show()"""),
]


# =============================================================================
def build(name, cells, variant):
    nb = nbf.v4.new_notebook()
    out = []
    for c in cells:
        kind = c[0]
        if kind == 'md':
            out.append(nbf.v4.new_markdown_cell(c[1]))
        elif kind == 'code':
            src = c[1]
            if variant == 'test':
                src = re.sub(r'^(epochs|nb_epoch) = \d+', lambda m: m.group(1) + ' = 2', src, flags=re.M)
                src = re.sub(r'(?<=for C in np\.arange\()10, 200, 10', '10, 30, 10', src)
                src = src.replace('np.arange(100, tot_train, 100)', 'np.arange(100, 301, 100)')
                src = src.replace('while B <= 512:', 'while B <= 32:')
                src = src.replace('epochs=C, verbose=0', 'epochs=min(C, 3), verbose=0')
            out.append(nbf.v4.new_code_cell(src))
        elif kind == 'data':
            if variant == 'test' and c[2] is not None:
                out.append(nbf.v4.new_code_cell(c[2]))
            else:
                out.append(nbf.v4.new_code_cell(c[1]))
        elif kind == 'patch' and variant == 'test':
            out.append(nbf.v4.new_code_cell(c[1]))
    nb.cells = out
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}}
    path = os.path.join(OUT if variant == 'real' else TEST, name + '.ipynb')
    nbf.write(nb, path)


if __name__ == '__main__':
    for n, cells in NB.items():
        build(n, cells, 'real')
        build(n, cells, 'test')
    print('built', len(NB), 'notebooks')
