import io
import unittest

import numpy as np
import torch

from bci_tool.data import PARADIGMS, preprocess
from bci_tool.models import EEGNet, SSVEPCCA, predict_npz, save_model


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_cca_maps_every_frequency_to_its_source_label(self):
        paradigm = PARADIGMS["ssvep"]
        t = np.arange(paradigm.samples) / paradigm.fs
        waveforms = [
            np.stack([np.sin(2 * np.pi * f * t + channel) for channel in range(8)])
            for f in paradigm.frequencies
        ]
        np.testing.assert_array_equal(
            SSVEPCCA(paradigm).predict(np.asarray(waveforms)),
            np.arange(len(paradigm.labels)),
        )

    def test_mi_preprocessing_is_trial_local(self):
        paradigm = PARADIGMS["mi"]
        data = np.random.default_rng(2).normal(size=(2, len(paradigm.channels), paradigm.samples))
        expected = preprocess(data[:1], paradigm)
        data[1] *= 1_000
        np.testing.assert_allclose(preprocess(data, paradigm)[:1], expected)

    def test_checkpoint_inference_checks_montage_and_returns_scores(self):
        for paradigm in PARADIGMS.values():
            with self.subTest(paradigm=paradigm.name):
                model = EEGNet(paradigm).eval()
                scale = torch.ones((1, len(paradigm.channels), 1))
                buffer = io.BytesIO()
                save_model(buffer, model, scale, paradigm, [1, 2], 3)
                waveform = np.ones((len(paradigm.channels), paradigm.samples), dtype=np.float32)
                source = io.BytesIO()
                np.savez(source, eeg=waveform, fs=paradigm.fs, channels=paradigm.channels,
                         paradigm=paradigm.name)
                buffer.seek(0)
                source.seek(0)
                _, scores = predict_npz(buffer, source)
                self.assertEqual(scores.shape, (1, len(paradigm.labels)))
                self.assertAlmostEqual(float(scores.sum()), 1.0, places=6)

                reordered = io.BytesIO()
                np.savez(reordered, eeg=waveform, fs=paradigm.fs, channels=paradigm.channels[::-1],
                         paradigm=paradigm.name)
                buffer.seek(0)
                reordered.seek(0)
                with self.assertRaisesRegex(ValueError, "channel order"):
                    predict_npz(buffer, reordered)
