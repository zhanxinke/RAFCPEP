"""Training and metric helpers from the archived final model."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits
from losses import symmetric_bernoulli_kl


def run_epoch(model, loader, device, optimizer=None, accumulation_steps=1, label_smoothing=0., criterion=None, clip_grad=0., rdrop_weight=0.):
    if accumulation_steps < 1:
        raise ValueError("Gradient accumulation steps must be positive")
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    labels = []
    probabilities = []
    with torch.set_grad_enabled(training):
        for batch_index, (embeddings, graph, lengths, targets) in enumerate(loader):
            if embeddings is not None:
                embeddings = embeddings.to(device)
            if graph is not None:
                graph = graph.to(device)
            logits = model(embeddings, graph, lengths)
            loss_targets = targets.to(device)
            if training and label_smoothing:
                loss_targets = loss_targets * (1 - label_smoothing) + .5 * label_smoothing
            loss = criterion(logits, targets.to(device)) if training and criterion is not None else binary_cross_entropy_with_logits(logits, loss_targets)
            if training and rdrop_weight:
                other_logits = model(embeddings, graph, lengths)
                other_loss = (criterion(other_logits, targets.to(device)) if criterion is not None
                              else binary_cross_entropy_with_logits(other_logits, loss_targets))
                loss = .5 * (loss + other_loss) + rdrop_weight * symmetric_bernoulli_kl(logits, other_logits)
            if training:
                group_start = batch_index - batch_index % accumulation_steps
                if batch_index == group_start:
                    optimizer.zero_grad(set_to_none=True)
                if loader.batch_size is None:
                    raise ValueError("Gradient accumulation requires a fixed DataLoader batch size")
                examples_in_group = min(
                    loader.batch_size * accumulation_steps,
                    len(loader.dataset) - group_start * loader.batch_size,
                )
                (loss * (len(targets) / examples_in_group)).backward()
                if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader):
                    if clip_grad:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, error_if_nonfinite=True)
                    optimizer.step()
            loss_sum += loss.item() * len(targets)
            if not training:
                labels.append(targets.numpy())
                probabilities.append(logits.sigmoid().cpu().numpy())
    return loss_sum / len(loader.dataset), labels, probabilities


def evaluate(model, loader, device):
    loss, labels, probabilities = run_epoch(model, loader, device)
    return loss, np.concatenate(labels).astype(int), np.concatenate(probabilities)


def metrics(labels, probabilities, threshold):
    values = {"count": int(len(labels)), "positives": int(labels.sum())}
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    values.update(
        accuracy=float((tp + tn) / len(labels)) if len(labels) else None,
        sensitivity=float(tp / (tp + fn)) if tp + fn else None,
        specificity=float(tn / (tn + fp)) if tn + fp else None,
        tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn),
    )
    values.update(mcc=None, auprc=None, auroc=None)
    if len(np.unique(labels)) == 2:
        values.update(
            mcc=float(matthews_corrcoef(labels, probabilities >= threshold)),
            auprc=float(average_precision_score(labels, probabilities)),
            auroc=float(roc_auc_score(labels, probabilities)),
        )
    return values


