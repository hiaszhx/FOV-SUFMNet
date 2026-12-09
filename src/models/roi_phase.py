"""Marginalize the image encoder's two stride-two sampling stages on one measured ROI."""
import torch
import torch.nn.functional as F


PHASES = tuple((y, x) for y in (-1, 0, 1, 2) for x in (-1, 0, 1, 2))


def phase_features(encoder, image, shifts):
    pad = max(max(abs(y), abs(x)) for y, x in shifts)
    padded = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    h, w = image.shape[-2:]
    views = [padded[..., pad+y:pad+y+h, pad+x:pad+x+w] for y, x in shifts]
    return encoder(torch.cat(views)).reshape(len(views), image.shape[0], -1)


def integrated_image(encoder, image, training):
    if training:
        # A fixed number of views per step gives an unbiased mean of phase features.
        order = torch.randperm(len(PHASES), device="cpu")[:2].tolist()
        return phase_features(encoder, image, [PHASES[i] for i in order]).mean(dim=0)
    # Four chunks bound memory for full held-out batches and preserve dynamic batch size.
    return torch.stack([phase_features(encoder, image, PHASES[i:i+4]).mean(dim=0)
                        for i in range(0, len(PHASES), 4)]).mean(dim=0)
