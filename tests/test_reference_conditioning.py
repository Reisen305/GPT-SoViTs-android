import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fuse_pipeline import validate_conditioning


ARTIFACTS = ROOT / "build/foxy-rocm103"


def conditioning(phones: int, semantics: int, bert_rows: int | None = None) -> dict:
    return {
        "prompt_semantic": torch.zeros((1, semantics), dtype=torch.int64),
        "prompt_phone_ids": torch.zeros((1, phones), dtype=torch.int64),
        "prompt_bert": torch.zeros(
            (phones if bert_rows is None else bert_rows, 1024), dtype=torch.float32
        ),
        "reference_spectrogram": torch.zeros((1, 1025, 1), dtype=torch.float32),
        "speaker_embedding": torch.zeros((1, 20480), dtype=torch.float32),
    }


class ReferenceConditioningTest(unittest.TestCase):
    def test_accepts_transcript_that_matches_reference_audio(self):
        validate_conditioning(conditioning(phones=82, semantics=196))

    def test_rejects_transcript_parsed_in_wrong_language(self):
        # The Foxy reference is a Japanese line. Parsing it as all_zh collapsed 82 phones to 11,
        # and T2S then emitted EOS after ~15 steps, producing only 0.6 s of audio.
        with self.assertRaises(SystemExit) as raised:
            validate_conditioning(conditioning(phones=11, semantics=196))
        self.assertIn("semantic tokens", str(raised.exception))

    def test_rejects_bert_rows_that_do_not_match_phone_count(self):
        with self.assertRaises(SystemExit):
            validate_conditioning(conditioning(phones=82, semantics=196, bert_rows=11))

    def test_rejects_reference_without_enough_phones(self):
        with self.assertRaises(SystemExit):
            validate_conditioning(conditioning(phones=3, semantics=20))


class PackagedPresetDurationTest(unittest.TestCase):
    @unittest.skipUnless(
        (ARTIFACTS / "pipeline_core.pt").is_file()
        and (ARTIFACTS / "conditioning.safetensors").is_file(),
        "CPU artifacts are not built in this checkout",
    )
    def test_packaged_preset_is_not_truncated(self):
        from safetensors.torch import load_file

        values = load_file(str(ARTIFACTS / "conditioning.safetensors"), device="cpu")
        module = torch.jit.load(str(ARTIFACTS / "pipeline_core.pt"), map_location="cpu").eval()
        with torch.inference_mode():
            rate, pcm = module.forward(
                values["prompt_phone_ids"],
                values["prompt_bert"].float(),
                0.6,
                20,
                0.6,
                1.35,
                1.0,
                7,
            )
        self.assertEqual(32000, int(rate))
        self.assertGreater(pcm.numel(), 100_000)
        self.assertGreater(pcm.numel() / int(rate), 3.0)


if __name__ == "__main__":
    unittest.main()
