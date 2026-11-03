import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from chaos_relight_common import read_skyfall_arrays
from chaos_relight_flowedit import pad_for_flux, unpad_flux, ensure_idle


class RelightIO(unittest.TestCase):
    def test_flux_padding_preserves_camera_pixels(self):
        rgb = np.random.default_rng(0).integers(0, 256, (577, 768, 3), dtype=np.uint8)
        image = Image.fromarray(rgb)
        padded, padding = pad_for_flux(image)
        self.assertEqual(padded.size, (768, 592))
        self.assertEqual(padding, [0, 15])
        np.testing.assert_array_equal(np.array(unpad_flux(padded, image.size)), rgb)
        with self.assertRaises(ValueError):
            unpad_flux(Image.new("RGB", (768, 576)), image.size)

    def test_gaussian_sh_layout_and_filter(self):
        names = (
            ["x", "y", "z"]
            + [f"f_dc_{i}" for i in range(3)]
            + [f"f_rest_{i}" for i in range(9)]
            + ["opacity"]
            + [f"scale_{i}" for i in range(3)]
            + [f"rot_{i}" for i in range(4)]
        )
        p = np.zeros(2, dtype=[(n, "<f4") for n in names])
        p["rot_0"] = 1
        for i in range(9):
            p[f"f_rest_{i}"] = i + 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.ply"
            PlyData([PlyElement.describe(p, "vertex")]).write(path)
            arrays = read_skyfall_arrays(path)
        np.testing.assert_array_equal(
            arrays["_features_rest"][0], [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
        )
        np.testing.assert_array_equal(arrays["filter_3D"], np.zeros((2, 1)))
        self.assertEqual(arrays["_features_dc"].shape, (2, 1, 3))

    def test_busy_gpu_is_rejected_before_model_loading(self):
        with patch("subprocess.check_output", return_value="0, 74000, 100"):
            with self.assertRaises(RuntimeError):
                ensure_idle(0)
        with patch("subprocess.check_output", return_value="1, 0, 0"):
            self.assertEqual(ensure_idle(1)["gpu_index"], 1)


if __name__ == "__main__":
    unittest.main()
