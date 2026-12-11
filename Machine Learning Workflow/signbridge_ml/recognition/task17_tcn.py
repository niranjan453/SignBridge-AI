"""Experimental pure-NumPy Mask-Aware 1D Temporal Convolutional Network (Task 17).

Isolated research module; not wired into production serving or Task 11/12 paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

EPSILON = 1e-6


@dataclass
class MaskAwareTCN:
    """Lightweight 1D-Conv (k=3) + mask-weighted temporal pooling + linear head."""

    hidden_dim: int = 32
    kernel_size: int = 3
    classes_: np.ndarray | None = None
    medians_: np.ndarray | None = None
    means_: np.ndarray | None = None
    scales_: np.ndarray | None = None
    conv_w_: np.ndarray | None = None  # (kernel_size, in_dim, hidden_dim)
    conv_b_: np.ndarray | None = None  # (hidden_dim,)
    head_w_: np.ndarray | None = None  # (2 * hidden_dim, num_classes)
    head_b_: np.ndarray | None = None  # (num_classes,)

    def parameter_count(self) -> int:
        total = 0
        for arr in (self.conv_w_, self.conv_b_, self.head_w_, self.head_b_):
            if arr is not None:
                total += int(arr.size)
        return total

    def _preprocess(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Impute & standardize using train-only stats, then concat binary mask."""
        x = np.asarray(values, dtype=np.float64)
        m = np.asarray(mask, dtype=np.bool_)
        filled = np.where(m, x, self.medians_[None, None, :])
        scaled = (filled - self.means_[None, None, :]) / self.scales_[None, None, :]
        return np.concatenate((scaled, m.astype(np.float64)), axis=2)  # (N, T, 2*C)

    def _forward(self, x_seq: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
        """Forward pass returning logits (N, K) and cache for backprop."""
        n, t, _ = x_seq.shape
        pad = self.kernel_size // 2
        x_pad = np.pad(x_seq, ((0, 0), (pad, pad), (0, 0)), mode="constant")
        # Unfold windows: (N, T, k, in_dim)
        windows = np.stack([x_pad[:, i : i + t, :] for i in range(self.kernel_size)], axis=2)
        h_pre = np.einsum("ntkd,kdh->nth", windows, self.conv_w_) + self.conv_b_[None, None, :]
        h = np.maximum(0.0, h_pre)  # ReLU (N, T, H)

        # Mask-aware temporal pooling: weight each bin by its valid-channel fraction
        bin_weights = mask.mean(axis=2, keepdims=True)  # (N, T, 1)
        w_sum = np.maximum(bin_weights.sum(axis=1), EPSILON)  # (N, 1)
        h_mean = (h * bin_weights).sum(axis=1) / w_sum  # (N, H)
        h_max_idx = h.argmax(axis=1)  # (N, H)
        h_max = np.take_along_axis(h, h_max_idx[:, None, :], axis=1)[:, 0, :]  # (N, H)
        feat = np.concatenate((h_mean, h_max), axis=1)  # (N, 2H)
        logits = feat @ self.head_w_ + self.head_b_[None, :]
        cache = {
            "windows": windows,
            "h_pre": h_pre,
            "h": h,
            "bin_weights": bin_weights,
            "w_sum": w_sum,
            "h_max_idx": h_max_idx,
            "feat": feat,
        }
        return logits, cache

    def fit(
        self,
        train_values: np.ndarray,
        train_mask: np.ndarray,
        train_labels: Sequence[str],
        *,
        val_values: np.ndarray | None = None,
        val_mask: np.ndarray | None = None,
        val_labels: Sequence[str] | None = None,
        epochs: int = 80,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
    ) -> list[dict]:
        rng = np.random.default_rng(seed)
        x = np.asarray(train_values, dtype=np.float64)
        m = np.asarray(train_mask, dtype=np.bool_)
        y_str = np.asarray(train_labels, dtype=str)
        classes = np.unique(y_str)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[c] for c in y_str], dtype=np.int64)
        self.classes_ = classes

        # Train-only median/mean/scale per channel
        n, t, c = x.shape
        medians = np.zeros(c, dtype=np.float64)
        for j in range(c):
            obs = x[:, :, j][m[:, :, j]]
            if len(obs):
                medians[j] = float(np.median(obs))
        filled = np.where(m, x, medians[None, None, :])
        means = filled.mean(axis=(0, 1))
        scales = filled.std(axis=(0, 1))
        scales[~np.isfinite(scales) | (scales < EPSILON)] = 1.0
        self.medians_, self.means_, self.scales_ = medians, means, scales

        in_dim = 2 * c
        h_dim = self.hidden_dim
        self.conv_w_ = rng.normal(0.0, np.sqrt(2.0 / (self.kernel_size * in_dim)), (self.kernel_size, in_dim, h_dim))
        self.conv_b_ = np.zeros(h_dim, dtype=np.float64)
        self.head_w_ = rng.normal(0.0, np.sqrt(1.0 / (2 * h_dim)), (2 * h_dim, len(classes)))
        self.head_b_ = np.zeros(len(classes), dtype=np.float64)

        x_train = self._preprocess(x, m)
        x_val = self._preprocess(val_values, val_mask) if val_values is not None else None
        yv_idx = np.array([class_to_idx[str(lbl)] for lbl in val_labels], dtype=np.int64) if val_labels is not None else None

        # Adam state
        params = [self.conv_w_, self.conv_b_, self.head_w_, self.head_b_]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]

        best_val_loss = float("inf")
        best_weights = [p.copy() for p in params]
        history: list[dict] = []

        for epoch in range(1, epochs + 1):
            logits, cache = self._forward(x_train, m)
            logits_shift = logits - logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits_shift)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            ce_loss = float(-np.log(np.maximum(probs[np.arange(n), y_idx], 1e-12)).mean())
            l2_loss = 0.5 * weight_decay * float(sum((p ** 2).sum() for p in (self.conv_w_, self.head_w_)))
            train_loss = ce_loss + l2_loss
            train_acc = float((logits.argmax(axis=1) == y_idx).mean())

            # Backprop
            d_logits = probs.copy()
            d_logits[np.arange(n), y_idx] -= 1.0
            d_logits /= n

            d_head_w = cache["feat"].T @ d_logits + weight_decay * self.head_w_
            d_head_b = d_logits.sum(axis=0)
            d_feat = d_logits @ self.head_w_.T
            d_h_mean = d_feat[:, :h_dim]
            d_h_max = d_feat[:, h_dim:]

            d_h = (d_h_mean[:, None, :] * cache["bin_weights"]) / cache["w_sum"][:, None, :]
            n_idx = np.arange(n)[:, None]
            h_idx = np.arange(h_dim)[None, :]
            d_h[n_idx, cache["h_max_idx"], h_idx] += d_h_max

            d_h_pre = d_h * (cache["h_pre"] > 0)
            d_conv_w = np.einsum("ntkd,nth->kdh", cache["windows"], d_h_pre) + weight_decay * self.conv_w_
            d_conv_b = d_h_pre.sum(axis=(0, 1))

            grads = [d_conv_w, d_conv_b, d_head_w, d_head_b]
            for idx_p, (p, g) in enumerate(zip(params, grads)):
                m_adam[idx_p] = 0.9 * m_adam[idx_p] + 0.1 * g
                v_adam[idx_p] = 0.999 * v_adam[idx_p] + 0.001 * (g ** 2)
                m_hat = m_adam[idx_p] / (1.0 - 0.9 ** epoch)
                v_hat = v_adam[idx_p] / (1.0 - 0.999 ** epoch)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            row = {"epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4)}
            if x_val is not None and yv_idx is not None:
                v_logits, _ = self._forward(x_val, np.asarray(val_mask, dtype=np.bool_))
                v_shift = v_logits - v_logits.max(axis=1, keepdims=True)
                v_exp = np.exp(v_shift)
                v_probs = v_exp / v_exp.sum(axis=1, keepdims=True)
                v_loss = float(-np.log(np.maximum(v_probs[np.arange(len(yv_idx)), yv_idx], 1e-12)).mean())
                v_acc = float((v_logits.argmax(axis=1) == yv_idx).mean())
                row["val_loss"] = round(v_loss, 4)
                row["val_acc"] = round(v_acc, 4)
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_weights = [p.copy() for p in params]
            history.append(row)

        if val_values is not None:
            for p, bw in zip(params, best_weights):
                p[...] = bw
        return history

    def predict_proba(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        x_seq = self._preprocess(values, mask)
        logits, _ = self._forward(x_seq, np.asarray(mask, dtype=np.bool_))
        shift = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(shift)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def predict(self, values: np.ndarray, mask: np.ndarray) -> list[str | None]:
        m = np.asarray(mask, dtype=np.bool_)
        usable = m.any(axis=(1, 2))
        probs = self.predict_proba(values, m)
        preds: list[str | None] = [None] * len(m)
        for i in np.flatnonzero(usable):
            preds[int(i)] = str(self.classes_[int(probs[i].argmax())])
        return preds

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            hidden_dim=np.array([self.hidden_dim]),
            kernel_size=np.array([self.kernel_size]),
            classes=self.classes_,
            medians=self.medians_,
            means=self.means_,
            scales=self.scales_,
            conv_w=self.conv_w_,
            conv_b=self.conv_b_,
            head_w=self.head_w_,
            head_b=self.head_b_,
        )

    @classmethod
    def load(cls, path: str | Path) -> "MaskAwareTCN":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                hidden_dim=int(d["hidden_dim"][0]),
                kernel_size=int(d["kernel_size"][0]),
                classes_=d["classes"].copy(),
                medians_=d["medians"].copy(),
                means_=d["means"].copy(),
                scales_=d["scales"].copy(),
                conv_w_=d["conv_w"].copy(),
                conv_b_=d["conv_b"].copy(),
                head_w_=d["head_w"].copy(),
                head_b_=d["head_b"].copy(),
            )
