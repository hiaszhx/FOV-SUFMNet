"""Numerical and interface checks for the two independently switchable modules."""
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.decomposition import NMF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.unmixing import SpectralUnmixer, reconstruction_cues
from src.interpret.gradcam import GradCAM
from src.models.fov_sufmnet import FOVSUFMNet
from src.models.fusion import image_reliability
from src.models.spectral_encoder import SpectralPhysDecompStem, continuous_band_segments


def main():
    torch.set_num_threads(2)
    indices = np.r_[0:6, 900:906, 1000]
    wave = np.r_[0., .8, 2., 3., 4., 5., 900., 901., 902., 903., 904., 905., 1000.]
    assert [len(s) for s in continuous_band_segments(wave, np.arange(len(wave)))] == [6, 6, 1]
    stem = SpectralPhysDecompStem(len(wave)).double()
    stem.set_axis(wave, indices)
    t = torch.tensor(np.r_[wave[:6], wave[6:12] - 900, 0.]).reshape(1, 1, -1)
    for signal, first, second in [(1 + 0*t, 0*t, 0*t), (t, 1+0*t, 0*t), (t*t, 2*t, 2+0*t)]:
        signal = signal.clone()
        signal[:, :, 6:12] += 70
        smooth, d1, d2 = stem.decompose(signal)
        torch.testing.assert_close(smooth, signal)
        torch.testing.assert_close(d1[:, :, :-1], first[:, :, :-1])
        torch.testing.assert_close(d2[:, :, :-1], second[:, :, :-1])
        assert d1[0, 0, -1] == d2[0, 0, -1] == 0
    basis = np.array([[1., 0., 0.], [0., 1., 0.]])
    abundance = np.array([[2., 1.], [0., 0.]])
    x = abundance @ basis
    np.testing.assert_allclose(reconstruction_cues(x, abundance, basis), [[0., 2/3], [0., 0.]])
    np.testing.assert_allclose(reconstruction_cues(x, abundance / [2, 3], basis * [[2], [3]]),
                               reconstruction_cues(x, abundance, basis))
    unmix = SpectralUnmixer(2)
    unmix.nmf_ = NMF(n_components=2)
    unmix.nmf_.components_ = unmix.endmembers_ = basis
    x[0, 2] = 1.
    fitted = unmix.transform(x)
    np.testing.assert_allclose(fitted, abundance)
    np.testing.assert_array_equal(unmix.transform(x[:1]), fitted[:1])
    np.testing.assert_allclose(reconstruction_cues(x, fitted, basis)[0, 0], 1 / np.sqrt(6))
    image = torch.zeros(1, 1, 64, 64)
    torch.testing.assert_close(image_reliability(image), torch.zeros(1, 2))
    for modality in ("both", "image", "spectrum"):
        model = FOVSUFMNet(32, num_classes=3, modality=modality, spectral_phys_decomp=True,
                           fusion="physics_gated_cross_attention", abundance_dim=3).eval()
        if model.spectral_encoder.phys_stem is not None:
            model.spectral_encoder.phys_stem.set_axis(np.arange(32), np.arange(32))
        inputs = dict(image=torch.rand_like(image), spectrum=torch.rand(1, 1, 32),
                      abundance=torch.ones(1, 3), spectral_phys_cues=torch.tensor([[.2, .7]]))
        logits = model(**inputs)
        assert logits.shape == (1, 3) and logits.isfinite().all()
        if modality == "both":
            _, features = model(**inputs, return_features=True)
            assert features["image_weight"].requires_grad and model.fusion.last_gate.shape == (1, 256)
            torch.testing.assert_close(model.fusion.last_modal_weight.sum(1), torch.ones(1))
            torch.testing.assert_close(model.fusion.last_phys_cues[:, 2:], inputs["spectral_phys_cues"])
            cam = GradCAM(model, model.image_encoder.last_conv)
            heatmap = cam(**inputs, target_class=0)
            cam.remove()
            assert heatmap.shape == (64, 64) and np.isfinite(heatmap).all()
    print("PASS physical derivatives, gap isolation, NMF scale invariance, flat ROI, three modalities and Grad-CAM++")


if __name__ == "__main__":
    main()
