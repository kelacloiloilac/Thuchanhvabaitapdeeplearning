"""
pt_utils.py - small helper module used by every converted notebook.

It reproduces, in plain PyTorch, the Keras features the original notebooks rely on:
    model.summary()               -> summary(model, input_size)
    glorot_uniform / zeros init   -> init_keras_weights(model)
    model.compile() + model.fit() -> Trainer(...).fit(...)
    model.evaluate()              -> Trainer.evaluate(...)
    model.predict()               -> Trainer.predict(...)
    ModelCheckpoint / EarlyStopping / ReduceLROnPlateau / TensorBoard callbacks
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ----------------------------------------------------------------------------
# device / reproducibility
# ----------------------------------------------------------------------------
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# weight initialisation (Keras defaults)
# ----------------------------------------------------------------------------
def init_keras_weights(model):
    """Keras defaults: Dense/Conv2D -> Glorot-uniform kernel + zero bias,
    LSTM -> Glorot-uniform input kernel, orthogonal recurrent kernel, zero bias
    with the forget-gate bias set to 1 (unit_forget_bias=True).
    PyTorch's own default is Kaiming-uniform, which behaves differently with plain SGD."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LSTM):
            h = m.hidden_size
            for name, p in m.named_parameters():
                if name.startswith('weight_ih'):
                    nn.init.xavier_uniform_(p)
                elif name.startswith('weight_hh'):
                    for i in range(4):                       # orthogonal per gate block
                        nn.init.orthogonal_(p.data[i * h:(i + 1) * h])
                elif name.startswith('bias_ih'):
                    nn.init.zeros_(p)
                    p.data[h:2 * h] = 1.0                    # forget gate (gate order: i, f, g, o)
                elif name.startswith('bias_hh'):
                    nn.init.zeros_(p)
    return model


# ----------------------------------------------------------------------------
# model.summary()
# ----------------------------------------------------------------------------
def count_params(model):
    """(total, trainable, non_trainable). Non-trainable = BatchNorm running mean/var,
    which is what Keras reports as 'Non-trainable params'."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    buffers = sum(b.numel() for n, b in model.named_buffers() if 'num_batches_tracked' not in n)
    return trainable + frozen + buffers, trainable, frozen + buffers


def summary(model, input_size, device=None):
    """Keras-like summary. input_size excludes the batch dimension, e.g. (1, 28, 28)."""
    device = device or next(model.parameters()).device
    rows, hooks = [], []

    def make_hook(name):
        def hook(m, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            n = sum(p.numel() for p in m.parameters(recurse=False))
            n += sum(b.numel() for k, b in m.named_buffers(recurse=False) if 'num_batches_tracked' not in k)
            rows.append((name, m.__class__.__name__, '(' + ', '.join(['None'] + [str(s) for s in o.shape[1:]]) + ')', n))
        return hook

    for name, m in model.named_modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    line = '=' * 78
    print('Model: %s' % model.__class__.__name__)
    print('_' * 78)
    print('%-26s %-18s %-22s %10s' % ('Layer (name)', 'Type', 'Output shape', 'Param #'))
    print(line)
    for name, typ, shape, n in rows:
        print('%-26s %-18s %-22s %10d' % (name[:26], typ, shape[:22], n))
    print(line)
    total, trainable, frozen = count_params(model)
    print('Total params: {:,}'.format(total))
    print('Trainable params: {:,}'.format(trainable))
    print('Non-trainable params: {:,}'.format(frozen))
    print('_' * 78)
    return total


# ----------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------
def to_nchw(x):
    """Keras image tensors are channels-last (N, H, W, C); PyTorch wants (N, C, H, W)."""
    x = np.asarray(x)
    if x.ndim == 3:
        return np.ascontiguousarray(x[:, None])
    return np.ascontiguousarray(np.moveaxis(x, -1, 1))


def make_loader(x, y, batch_size=128, shuffle=False):
    """numpy -> DataLoader. float32 inputs; integer labels become int64 (class indices),
    float labels stay float32 (regression)."""
    x = torch.as_tensor(np.asarray(x))
    if x.dtype != torch.uint8:
        x = x.float()
    y = np.asarray(y)
    y = torch.as_tensor(y).long() if np.issubdtype(y.dtype, np.integer) else torch.as_tensor(y).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


# ----------------------------------------------------------------------------
# metrics: fn(output, target) -> (n_correct, n_total)
# ----------------------------------------------------------------------------
def accuracy_metric(ignore_index=-100):
    """Categorical accuracy. Works for (N, C) logits with (N,) targets and for
    (N, C, H, W) logits with (N, H, W) targets (segmentation)."""
    def fn(out, target):
        pred = out.argmax(dim=1)
        valid = target != ignore_index
        return ((pred == target) & valid).sum().item(), valid.sum().item()
    return fn


# ----------------------------------------------------------------------------
# callbacks (Keras semantics)
# ----------------------------------------------------------------------------
class Callback:
    def on_train_begin(self, trainer): pass
    def on_epoch_end(self, epoch, logs, trainer): pass
    def on_train_end(self, trainer): pass


class EarlyStopping(Callback):
    """Stop when `monitor` has not improved for `patience` epochs (Keras semantics)."""
    def __init__(self, monitor='val_loss', patience=5, min_delta=0.0, restore_best_weights=False):
        self.monitor, self.patience, self.min_delta = monitor, patience, min_delta
        self.restore_best_weights = restore_best_weights

    def on_train_begin(self, trainer):
        self.best, self.wait, self.best_state = np.inf, 0, None

    def on_epoch_end(self, epoch, logs, trainer):
        cur = logs[self.monitor]
        if cur < self.best - self.min_delta:
            self.best, self.wait = cur, 0
            if self.restore_best_weights:
                self.best_state = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= self.patience:
                trainer.stop_training = True
                print('Epoch %d: early stopping' % (epoch + 1))
                if self.restore_best_weights and self.best_state is not None:
                    trainer.model.load_state_dict(self.best_state)


class ReduceLROnPlateau(Callback):
    """new_lr = lr * factor when `monitor` stalls for `patience` epochs.
    Thin wrapper around torch.optim.lr_scheduler.ReduceLROnPlateau. PyTorch reduces when
    num_bad_epochs > patience, Keras when wait >= patience, hence patience - 1."""
    def __init__(self, monitor='val_loss', factor=0.1, patience=10, min_lr=0.0, min_delta=1e-4):
        self.monitor, self.factor, self.patience = monitor, factor, patience
        self.min_lr, self.min_delta = min_lr, min_delta

    def on_train_begin(self, trainer):
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            trainer.optimizer, mode='min', factor=self.factor, patience=max(self.patience - 1, 0),
            threshold=self.min_delta, threshold_mode='abs', min_lr=self.min_lr)

    def on_epoch_end(self, epoch, logs, trainer):
        old = trainer.optimizer.param_groups[0]['lr']
        self.sched.step(logs[self.monitor])
        new = trainer.optimizer.param_groups[0]['lr']
        if new < old:
            print('Epoch %d: ReduceLROnPlateau reducing learning rate to %.6g' % (epoch + 1, new))


class ModelCheckpoint(Callback):
    """Save model.state_dict() (weights only, like Keras save_weights).
    `filepath` may use {epoch}, {loss}, {acc}, {val_loss}, {val_acc}."""
    def __init__(self, filepath, monitor='val_loss', save_best_only=True):
        self.filepath, self.monitor, self.save_best_only = filepath, monitor, save_best_only
        self.best, self.best_path = np.inf, None

    def on_epoch_end(self, epoch, logs, trainer):
        cur = logs[self.monitor]
        if (not self.save_best_only) or cur < self.best:
            self.best = cur
            path = self.filepath.format(epoch=epoch + 1, **logs)
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            torch.save(trainer.model.state_dict(), path)
            self.best_path = path


class TensorBoard(Callback):
    """Needs `pip install tensorboard`; run `tensorboard --logdir=./logs` afterwards."""
    def __init__(self, log_dir='./logs'):
        self.log_dir = log_dir
        self.writer = None

    def on_train_begin(self, trainer):
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
        except Exception as e:                                           # tensorboard not installed
            print('TensorBoard disabled (%s)' % e)

    def on_epoch_end(self, epoch, logs, trainer):
        if self.writer is not None:
            for k, v in logs.items():
                self.writer.add_scalar('epoch_' + k, v, epoch)

    def on_train_end(self, trainer):
        if self.writer is not None:
            self.writer.close()


# ----------------------------------------------------------------------------
# Trainer: compile / fit / evaluate / predict in one object
# ----------------------------------------------------------------------------
class Trainer:
    """
    Keras                                        PyTorch (this class)
    model.compile(loss, optimizer, metrics)  ->  Trainer(model, loss_fn, optimizer, metric)
    model.fit(x, y, validation_data, ...)    ->  trainer.fit(train_loader, val_loader, epochs, callbacks)
    model.evaluate(x, y)                     ->  trainer.evaluate(loader)   -> (loss, acc) or loss
    model.predict(x)                         ->  trainer.predict(x)
    """
    def __init__(self, model, loss_fn, optimizer, metric=None, device=None):
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.loss_fn, self.optimizer, self.metric = loss_fn, optimizer, metric
        self.stop_training = False
        self.history = {}

    # one pass over a loader ------------------------------------------------
    def _run(self, loader, train):
        self.model.train(train)
        tot_loss = n_samples = correct = total = 0
        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                out = self.model(xb)
                loss = self.loss_fn(out, yb)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()
                bs = xb.shape[0]
                tot_loss += loss.item() * bs
                n_samples += bs
                if self.metric is not None:
                    c, t = self.metric(out, yb)
                    correct += c
                    total += t
        res = {'loss': tot_loss / n_samples}
        if self.metric is not None:
            res['acc'] = correct / max(total, 1)
        return res

    def fit(self, train_loader, val_loader=None, epochs=1, callbacks=(), verbose=1):
        self.stop_training = False
        self.history = {}
        for cb in callbacks:
            cb.on_train_begin(self)
        for epoch in range(epochs):
            t0 = time.time()
            logs = self._run(train_loader, train=True)
            if val_loader is not None:
                logs.update({'val_' + k: v for k, v in self._run(val_loader, train=False).items()})
            for k, v in logs.items():
                self.history.setdefault(k, []).append(v)
            if verbose:
                msg = ' - '.join('%s: %.4f' % (k, v) for k, v in logs.items())
                print('Epoch %d/%d - %.0fs - %s - lr: %.2g' % (
                    epoch + 1, epochs, time.time() - t0, msg, self.optimizer.param_groups[0]['lr']))
            for cb in callbacks:
                cb.on_epoch_end(epoch, logs, self)
            if self.stop_training:
                break
        for cb in callbacks:
            cb.on_train_end(self)
        return self.history

    def evaluate(self, loader):
        res = self._run(loader, train=False)
        return (res['loss'], res['acc']) if 'acc' in res else res['loss']

    @torch.no_grad()
    def predict(self, x, batch_size=256, post=None):
        """x: numpy array / tensor. `post` is applied to the raw output (e.g. torch.softmax)."""
        self.model.eval()
        x = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x)
        outs = []
        for i in range(0, len(x), batch_size):
            out = self.model(x[i:i + batch_size].float().to(self.device))
            outs.append((post(out) if post else out).cpu())
        return torch.cat(outs).numpy()
