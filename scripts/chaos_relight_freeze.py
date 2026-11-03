"""Strict parameter selection for local pilots; no resume schedule or geometry optimizer."""

import hashlib

GEOMETRY = ("_xyz", "_scaling", "_rotation", "_opacity")


def geometry_hashes(model):
    return {
        name: hashlib.sha256(
            getattr(model, name).detach().contiguous().cpu().numpy().tobytes()
        ).hexdigest()
        for name in GEOMETRY
    }


def make_optimizer(model, stage, iteration=0, color_lr=0.0025, attribute_lr=0.05):
    import torch

    if getattr(model, "appearance_enabled", False):
        raise ValueError("Disable appearance before frozen pilot")
    allowed = {
        "normal": {"_normal"},
        "material": {"_albedo"} | ({"_roughness"} if iteration >= 2000 else set()),
        "color": {"_features_dc", "_features_rest"},
    }[stage]
    parameters = []
    for name, value in vars(model).items():
        if isinstance(value, torch.nn.Parameter):
            value.grad = None
            value.requires_grad_(name in allowed)
            if name in allowed:
                parameters.append(
                    {
                        "params": [value],
                        "name": name,
                        "lr": color_lr if stage == "color" else attribute_lr,
                    }
                )
        elif isinstance(value, torch.nn.Module):
            for param in value.parameters():
                param.requires_grad_(False)
                param.grad = None
    if {g["name"] for g in parameters} != allowed:
        raise ValueError("Required independent stage attributes absent")
    optimizer = torch.optim.Adam(parameters, eps=1e-15)
    model.optimizer = optimizer
    return optimizer
