"""Training of one network on pooled patients or across hospitals.

Algorithms: FedAvg, FedProx (proximal term), FedBN (batch normalization of the last block stays
local) and SCAFFOLD (correction of each local gradient).
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Scorer:
    """Scores (log-odds) of a trained network, averaged over the image and its mirror image."""

    def __init__(self, trainer, net):
        self.trainer, self.net = trainer, net

    def __call__(self, patients):
        return self.trainer.predict(self.net, patients)


class LocalNormScorer:
    """FedBN: a training hospital uses its own layers, a new hospital uses their average."""

    def __init__(self, trainer, net, shared, own, names):
        self.trainer, self.net, self.shared, self.own, self.names = trainer, net, shared, own, names

    def __call__(self, patients):
        patients = np.asarray(patients)
        out, site = np.zeros(len(patients), np.float32), self.trainer.site[patients]
        for h in np.unique(site):
            local = self.own[self.names.index(h)] if h in self.names else {}
            self.net.load_state_dict({**self.shared, **local})
            out[site == h] = self.trainer.predict(self.net, patients[site == h])
        return out


class Trainer:
    """Holds the images on the device and trains ResNet-18 networks on slices."""

    def __init__(self, cfg, images, y, site, make_net, device=None):
        self.cfg, self.site, self.make_net = cfg, np.asarray(site), make_net
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.images = torch.as_tensor(images).to(self.device)
        self.y = torch.tensor(np.array(y), dtype=torch.float32).to(self.device)
        self.amp = self.device == "cuda"

    # Image operations that depend on the network type
    def mirror(self, x):
        return x.flip(-1)

    def augment(self, x):
        n, device = len(x), x.device
        flip = torch.rand(n, device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), self.mirror(x), x)
        gain = 1 + 0.1 * torch.randn(n, 1, 3, 1, 1, device=device)
        offset = 0.1 * torch.randn(n, 1, 3, 1, 1, device=device)
        dx, dy = random.randint(-8, 8), random.randint(-8, 8)
        return torch.roll(x * gain + offset, (dy, dx), (-2, -1))

    def shared_names(self, net):
        """Entries that are averaged across hospitals."""
        return list(net.state_dict())

    def snapshot(self, net, names=None):
        state = net.state_dict()
        return {k: state[k].detach().clone() for k in names or state}

    def learning_rate(self, step, steps):
        return self.cfg["lr"] * 0.5 * (1 + np.cos(np.pi * step / steps))

    def train_epoch(self, net, patients, lr, anchor=None, correction=None, labels=None, offset=None):
        """One pass over the patients.

        anchor: shared weights (FedProx); correction: added to each gradient (SCAFFOLD);
        labels: labels that replace the recorded ones; offset: fixed number added to each score.
        """
        net.train()
        labels = self.y if labels is None else labels
        weights = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(weights, lr=lr, weight_decay=self.cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        order = np.random.permutation(patients)
        for batch in np.array_split(order, max(1, round(len(order) / self.cfg["batch"]))):
            optimizer.zero_grad()
            with torch.autocast(self.device, enabled=self.amp):
                score = net(self.augment(self.images[batch].float()))
                score = score + (0 if offset is None else offset[batch])
                loss = F.binary_cross_entropy_with_logits(score, labels[batch])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            for name, p in net.named_parameters():
                if p.grad is None:
                    continue
                if anchor is not None:
                    p.grad.add_(self.cfg["prox"] * (p.detach() - anchor[name]))
                if correction is not None:
                    p.grad.add_(correction[name])
            nn.utils.clip_grad_norm_(weights, self.cfg["clip"])
            scaler.step(optimizer)
            scaler.update()

    @torch.no_grad()
    def predict(self, net, patients):
        net.eval()
        patients, out = np.asarray(patients), []
        for batch in np.array_split(patients, max(1, len(patients) // 16)):
            x = self.images[batch].float()
            with torch.autocast(self.device, enabled=self.amp):
                out.append(((net(x) + net(self.mirror(x))) / 2).float().cpu())
        return torch.cat(out).numpy()

    def full_gradient(self, net, patients):
        net.eval()
        net.zero_grad()
        patients = np.asarray(patients)
        for batch in np.array_split(patients, max(1, len(patients) // 8)):
            loss = F.binary_cross_entropy_with_logits(net(self.images[batch].float()), self.y[batch], reduction="sum")
            loss.div(len(patients)).backward()
        gradient = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}
        net.zero_grad()
        return gradient

    def fit(self, groups, seed, algorithm="fedavg", names=None, epochs=None, offset=None, on_round=None):
        """Train on one group of patients, or across hospitals with one client for each group."""
        set_seed(seed)
        patients = np.concatenate(groups)
        rate = self.y[patients].cpu().mean().item() if offset is None else 0.5
        net = self.make_net(self.cfg, rate).to(self.device)
        if len(groups) == 1:
            epochs = epochs or self.cfg["rounds"]
            for step in range(epochs):
                self.train_epoch(net, patients, self.learning_rate(step, epochs), offset=offset)
            return Scorer(self, net)
        return self._fit_federated(net, groups, algorithm, names, offset, on_round)

    def _fit_federated(self, net, groups, algorithm, names, offset, on_round):
        share = np.array([len(g) for g in groups], float)
        share /= share.sum()
        averaged = self.shared_names(net)
        if algorithm == "fedbn":
            net.local_batch_norm = True
            local = [k for k in averaged if k.startswith(net.local_names())]
            own = [self.snapshot(net, local) for _ in groups]
        if algorithm == "scaffold":
            trained = {k: p for k, p in net.named_parameters() if p.requires_grad}
            client = [{k: torch.zeros_like(p) for k, p in trained.items()} for _ in groups]
            server = {k: torch.zeros_like(p) for k, p in trained.items()}
        for r in range(self.cfg["rounds"]):
            lr = self.learning_rate(r, self.cfg["rounds"])
            start = self.snapshot(net, averaged)
            total = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in start.items()}
            new_client = []
            for j, (group, weight) in enumerate(zip(groups, share)):
                net.load_state_dict(start, strict=False)
                extra = {}
                if algorithm == "fedbn":
                    net.load_state_dict(own[j], strict=False)
                if algorithm == "fedprox":
                    extra["anchor"] = start
                if algorithm == "scaffold":
                    new_client.append(self.full_gradient(net, group))
                    extra["correction"] = {k: server[k] - client[j][k] for k in server}
                for _ in range(self.cfg["local_epochs"]):
                    self.train_epoch(net, group, lr, offset=offset, **extra)
                if algorithm == "fedbn":
                    own[j] = self.snapshot(net, local)
                state = net.state_dict()
                for k in averaged:
                    total[k] += weight * state[k].float()
            if algorithm == "scaffold":
                client = new_client
                server = {k: sum(w * c[k] for w, c in zip(share, client)) for k in server}
            net.load_state_dict({k: v.to(start[k].dtype) for k, v in total.items()}, strict=False)
            if on_round is not None:
                on_round(net, r)
        if algorithm == "fedbn":
            return LocalNormScorer(self, net, self.snapshot(net), own, names)
        return Scorer(self, net)

    def adapt(self, start, patients, labels, seed, epochs, rate=0.3):
        """Fine-tune shared weights on a few patients, or train from the first weights (start=None)."""
        set_seed(seed)
        net = self.make_net(self.cfg, rate).to(self.device)
        if start is not None:
            net.load_state_dict(start)
        for step in range(epochs):
            self.train_epoch(net, patients, self.learning_rate(step, epochs), labels=labels)
        return Scorer(self, net)

    @torch.no_grad()
    def fixed_features(self):
        """Features of the pretrained network without training, mean over slices."""
        body = self.make_net(self.cfg, 0.5).body.eval().to(self.device)
        out = []
        for i in range(len(self.images)):
            x = self.images[i].float()
            out.append(((body(x) + body(self.mirror(x))) / 2).mean(0).float().cpu().numpy())
        return np.stack(out)


class VolumeTrainer(Trainer):
    """The same training for 3D volumes (patient, sequence, x, y, z)."""

    def mirror(self, x):
        return x.flip(2)

    def augment(self, x):
        n, device = len(x), x.device
        flip = torch.rand(n, device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), self.mirror(x), x)
        gain = 1 + 0.1 * torch.randn(n, 3, 1, 1, 1, device=device)
        offset = 0.1 * torch.randn(n, 3, 1, 1, 1, device=device)
        x = torch.where(x != 0, x * gain + offset, x)
        return torch.roll(x, [random.randint(-5, 5) for _ in range(3)], (2, 3, 4))

    def shared_names(self, net):
        """Only the trained layers change, so only these are averaged."""
        return [k for k, p in net.named_parameters() if p.requires_grad]

    @torch.no_grad()
    def fixed_features(self):
        body = self.make_net(self.cfg, 0.5).body.eval().to(self.device)
        out = []
        for i in range(len(self.images)):
            x = self.images[i].float()[:, None]
            with torch.autocast(self.device, enabled=self.amp):
                f = (body(x) + body(self.mirror(x))) / 2
            out.append(f.float().flatten().cpu().numpy())
        return np.stack(out)
