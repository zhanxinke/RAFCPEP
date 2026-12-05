"""Differentiable losses for the single ESM + graph classifier.

Poly-1 / Poly-Focal: https://arxiv.org/abs/2204.12511 (ICLR 2022).
With soft labels, polynomial terms are averaged over the two target classes.
R-Drop consistency: https://arxiv.org/abs/2106.14448 (NeurIPS 2021).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def soft_mcc(logits, targets):
    probabilities = logits.sigmoid()
    tp = (probabilities * targets).sum()
    tn = ((1 - probabilities) * (1 - targets)).sum()
    fp = (probabilities * (1 - targets)).sum()
    fn = ((1 - probabilities) * targets).sum()
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)).clamp_min(1e-8).sqrt()
    return (tp * tn - fp * fn) / denominator


class ClassificationLoss(nn.Module):
    def __init__(self, kind="bce", smoothing=0., gamma=2., mcc_weight=.2,
                 poly_epsilon=1., brier_weight=.5, positive_weight=1.):
        super().__init__()
        if kind not in {"bce", "focal", "bce_mcc", "poly1", "poly_focal", "bce_brier", "bce_weighted"}:
            raise ValueError("Unknown classification loss")
        if (not all(math.isfinite(x) for x in [smoothing, gamma, mcc_weight, poly_epsilon, brier_weight, positive_weight])
                or not 0 <= smoothing < 1 or min(gamma, mcc_weight, brier_weight) < 0
                or poly_epsilon < -1 or positive_weight <= 0):
            raise ValueError("Invalid loss hyperparameters")
        self.kind, self.smoothing, self.gamma, self.mcc_weight = kind, smoothing, gamma, mcc_weight
        self.poly_epsilon, self.brier_weight = poly_epsilon, brier_weight
        self.positive_weight = positive_weight

    def forward(self, logits, targets):
        softened = targets * (1 - self.smoothing) + .5 * self.smoothing
        losses = F.binary_cross_entropy_with_logits(logits, softened, reduction="none")
        if self.kind == "bce_weighted":
            return F.binary_cross_entropy_with_logits(logits, softened, pos_weight=logits.new_tensor(self.positive_weight))
        if self.kind == "focal":
            probabilities = logits.sigmoid()
            correct_probability = probabilities * targets + (1 - probabilities) * (1 - targets)
            return ((1 - correct_probability).pow(self.gamma) * losses).mean()
        if self.kind == "bce_mcc":
            return losses.mean() + self.mcc_weight * (1 - soft_mcc(logits, targets))
        if self.kind in {"poly1", "poly_focal", "bce_brier"}:
            probabilities = logits.sigmoid()
            if self.kind == "poly1":
                correction = softened * (1 - probabilities) + (1 - softened) * probabilities
                return (losses + self.poly_epsilon * correction).mean()
            if self.kind == "bce_brier":
                return losses.mean() + self.brier_weight * F.mse_loss(probabilities, softened)
            positive_log_error, negative_log_error = F.logsigmoid(-logits), F.logsigmoid(logits)
            positive = ((self.gamma * positive_log_error).exp() * F.softplus(-logits)
                        + self.poly_epsilon * ((self.gamma + 1) * positive_log_error).exp())
            negative = ((self.gamma * negative_log_error).exp() * F.softplus(logits)
                        + self.poly_epsilon * ((self.gamma + 1) * negative_log_error).exp())
            return (softened * positive + (1 - softened) * negative).mean()
        return losses.mean()


def symmetric_bernoulli_kl(first_logits, second_logits):
    """Half of KL(p||q)+KL(q||p), using the stable Bernoulli logit identity."""
    return (.5 * (first_logits.sigmoid() - second_logits.sigmoid()) * (first_logits - second_logits)).mean()
