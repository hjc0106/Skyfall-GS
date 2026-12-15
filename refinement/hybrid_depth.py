"""Finite-positive Pearson depth loss used by the native pseudo-depth path."""
import hashlib
import torch

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def masked_pearson_depth_loss(target, prediction, *, context="depth"):
    """Pearson loss on shared finite-positive pairs; undefined losses are errors."""
    if target.numel() != prediction.numel():
        raise ValueError(f"{context}: target/render depth pixel counts differ")
    target = target.reshape(-1).detach().to(device=prediction.device, dtype=torch.float32)
    prediction = prediction.reshape(-1).float()
    valid = torch.isfinite(target) & torch.isfinite(prediction) & (target > 0) & (prediction > 0)
    support = int(valid.sum().item())
    if support < 2:
        raise ValueError(f"{context}: undefined Pearson depth loss with {support} finite-positive pairs")
    x, y = target[valid], prediction[valid]
    # Scaling before centering avoids overflow without changing correlation.
    x, y = x / x.max(), y / y.detach().max()
    x, y = x - x.mean(), y - y.mean()
    xnorm, ynorm = torch.linalg.vector_norm(x), torch.linalg.vector_norm(y)
    if not bool(torch.isfinite(xnorm) & torch.isfinite(ynorm) & (xnorm > 0) & (ynorm > 0)):
        raise ValueError(f"{context}: undefined Pearson depth loss (constant target/render on {support} pairs)")
    loss = 1.0 - torch.dot(x / xnorm, y / ynorm).clamp(-1.0, 1.0)
    if not bool(torch.isfinite(loss)):
        raise ValueError(f"{context}: nonfinite Pearson depth loss on {support} pairs")
    return loss, support
