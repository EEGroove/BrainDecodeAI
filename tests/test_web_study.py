import io
import unittest

import numpy as np

from bci_tool.web_study import from_npz, prepare, split


class WebStudyTest(unittest.TestCase):
    def study(self):
        rng = np.random.default_rng(6)
        buffer = io.BytesIO()
        np.savez(
            buffer, eeg=rng.normal(size=(20, 3, 384)).astype(np.float32),
            labels=np.tile([0, 1], 10), fs=128,
            subjects=np.repeat(["s1", "s2"], 10), channels=["C3", "Cz", "C4"],
        )
        return from_npz(buffer.getvalue(), "study.npz")

    def test_custom_input_uses_actual_rate_and_holds_out_entire_subject(self):
        study = self.study()
        prepared = prepare(study, {"start": 0.5, "low": 8, "high": 30, "standardize": True})
        self.assertEqual(prepared.eeg.shape, (20, 3, 256))
        np.testing.assert_allclose(prepared.eeg.std(axis=-1), 1, atol=1e-6)
        _, train, test = split(study, "s2")
        self.assertEqual(set(study.subjects[train]), {"s1"})
        self.assertEqual(set(study.subjects[test]), {"s2"})

    def test_reject_cutoff_and_window_beyond_recording(self):
        study = self.study()
        for start, high in ((0, 64), (1.5, 30)):
            with self.subTest(start=start, high=high), self.assertRaises(ValueError):
                prepare(study, {"start": start, "low": 8, "high": high, "standardize": False})
