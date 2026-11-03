"""Exercise pinned FlowEdit/diffusers pack, schedule and unpack on CPU, without weights."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submodules/FlowEdit"))
from FlowEdit_utils import FlowEditFLUX


class ZeroTransformer:
    config = SimpleNamespace(in_channels=64, guidance_embeds=False)

    def __call__(self, hidden_states, **kwargs):
        return (torch.zeros_like(hidden_states),)


class TinyPipe:
    vae_scale_factor = 16
    transformer = ZeroTransformer()
    prepare_latents = FluxPipeline.prepare_latents
    _pack_latents = staticmethod(FluxPipeline._pack_latents)
    _unpack_latents = staticmethod(FluxPipeline._unpack_latents)
    _prepare_latent_image_ids = staticmethod(FluxPipeline._prepare_latent_image_ids)

    def check_inputs(self, height, width, **kwargs):
        assert (height, width) == (32, 48)

    def encode_prompt(self, **kwargs):
        return torch.zeros(1, 2, 8), torch.zeros(1, 8), torch.zeros(2, 3)


class FluxAPI(unittest.TestCase):
    def test_sampler_schedule_and_pack_roundtrip_without_weights(self):
        pipe = TinyPipe()
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        source = torch.arange(384, dtype=torch.float32).reshape(1, 16, 4, 6)
        result = FlowEditFLUX(
            pipe,
            pipe.scheduler,
            source,
            "rocky canyon",
            "same canyon at evening",
            "",
            T_steps=4,
            n_avg=1,
            n_min=0,
            n_max=2,
        )
        self.assertEqual(result.shape, source.shape)
        torch.testing.assert_close(result, source, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
