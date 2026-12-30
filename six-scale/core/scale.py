"""Inference-only six-rate calibration and local evidence for MR-TRACE 19k."""
import numpy as np

RATES = (1, 2, 4, 8, 16, 32)
_BUDGET = 768
_MIN_POINTS = 66
_CHUNK = 1024


def _restore(x, d, n):
    if d == 1:
        return x
    bins = np.lib.stride_tricks.sliding_window_view(np.pad(x, 6, constant_values=-np.inf), 12)
    aligned = np.repeat(bins.max(axis=1), d)[d // 2:d // 2 + n]
    # Center the final, potentially incomplete bin on its actual samples.
    if n % d:
        start = max(0, n - (n % d + 1) // 2 - 6*d)
        np.maximum(aligned[start:], x[-1], out=aligned[start:])
    return aligned


def calibrate(raw):
    """Fuse the six window-averaged, pre-restoration logit vectors."""
    raw = tuple(np.asarray(a, dtype=np.float64) for a in raw)
    if len(raw) != 6 or raw[0].ndim != 1 or not len(raw[0]):
        raise ValueError("Expected six nonempty, one-dimensional logit vectors")
    n = len(raw[0])
    if any(x.shape != ((n+d-1)//d,) or not np.isfinite(x).all() for d, x in zip(RATES, raw)):
        raise ValueError("Invalid logit vector length or nonfinite logit")
    aligned = np.stack([_restore(x, d, n) for x, d in zip(raw, RATES)])
    eligible = [j for j, x in enumerate(raw) if len(x) >= 8*2048]
    strong = False
    if not eligible:
        std = aligned.std(axis=1)
        aligned /= np.maximum(1., std / max(float(np.median(std)), 1.e-10))[:, None]
    else:
        peaks = np.zeros(len(RATES))
        levels = []
        for j in eligible:
            chunks = np.array_split(aligned[j], 8)
            maxima = [a.max() for a in chunks]
            peaks[j] = np.median(maxima)
            averages = []
            for block, high in zip(chunks, maxima):
                offset = high if abs(high) >= 300. else 0.
                averages.append(offset + np.log(np.exp(block-offset).mean()))
            levels.append(np.median(averages))
        strong = max(levels) > 700 or np.exp(levels).mean() > 1.
        if strong:
            aligned -= 2. * np.maximum(peaks, 0.)[:, None]
        else:
            for d, x, z in zip(RATES, raw, aligned):
                if d > 1:
                    rise = z - np.repeat(x, d)[:n]
                    z -= np.median([a.mean() for a in np.array_split(rise, 8)])
    pos = (np.log1p(np.exp(aligned)) if aligned.max() < 700. else np.logaddexp(0., aligned))
    if strong:
        return pos.mean(axis=0)
    pos.sort(axis=0)
    return (pos[1:5].sum(axis=0) + .5*(pos[0]+pos[-1])) / 5.
