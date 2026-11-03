"""A real optimizer step must leave geometry unchanged for every allowed stage."""

import sys, unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from chaos_relight_freeze import geometry_hashes, make_optimizer


class FrozenPilot(unittest.TestCase):
    def test_optimizer_cannot_change_geometry(self):
        for stage, step in [
            ("normal", 0),
            ("color", 0),
            ("material", 0),
            ("material", 2000),
        ]:
            with self.subTest(stage=stage, step=step):
                names = [
                    "_xyz",
                    "_scaling",
                    "_rotation",
                    "_opacity",
                    "_normal",
                    "_albedo",
                    "_roughness",
                    "_metallic",
                    "_features_dc",
                    "_features_rest",
                ]
                model = SimpleNamespace(
                    **{n: torch.nn.Parameter(torch.ones(4, 3)) for n in names}
                )
                before = geometry_hashes(model)
                original = {n: getattr(model, n).detach().clone() for n in names}
                optimizer = make_optimizer(model, stage, iteration=step)
                loss = sum(getattr(model, n).square().sum() for n in names)
                loss.backward()
                optimizer.step()
                self.assertEqual(before, geometry_hashes(model))
                self.assertTrue(
                    all(
                        getattr(model, n).grad is None
                        for n in ["_xyz", "_scaling", "_rotation", "_opacity"]
                    )
                )
                changed = {
                    n for n in names if not torch.equal(original[n], getattr(model, n))
                }
                self.assertEqual(
                    changed,
                    {
                        "normal": {"_normal"},
                        "color": {"_features_dc", "_features_rest"},
                        "material": {"_albedo"}
                        | ({"_roughness"} if step >= 2000 else set()),
                    }[stage],
                )
                self.assertTrue(torch.equal(original["_metallic"], model._metallic))


if __name__ == "__main__":
    unittest.main()
