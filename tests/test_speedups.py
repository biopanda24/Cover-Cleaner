"""The speed-ups give the same results as the code they replaced."""
import numpy as np

from covercleaner import auto, defects, flat, geometry
from covercleaner.auto import auto_params
from covercleaner.geometry import BOW_SAMPLES, _curve, _side_frame, output_size
from covercleaner.pipeline import Pipeline


def _build_maps_reference(corners, bow=None):
    """The original (slower) straightening map."""
    c = np.asarray(corners, np.float64)
    W, H = output_size(c)
    center = c.mean(axis=0)
    bw = np.zeros((4, BOW_SAMPLES)) if bow is None else np.asarray(bow, np.float64)
    nrm = [_side_frame(c[i], c[(i + 1) % 4], center)[1] for i in range(4)]
    top = _curve(c[0], c[1], nrm[0], bw[0], W)
    right = _curve(c[1], c[2], nrm[1], bw[1], H)
    bottom = _curve(c[3], c[2], nrm[2], bw[2][::-1], W)
    left = _curve(c[0], c[3], nrm[3], bw[3][::-1], H)
    u = np.linspace(0, 1, W)[None, :, None]
    v = np.linspace(0, 1, H)[:, None, None]
    s = ((1 - v) * top[None] + v * bottom[None]
         + (1 - u) * left[:, None] + u * right[:, None]
         - ((1 - u) * (1 - v) * c[0] + u * (1 - v) * c[1]
            + u * v * c[2] + (1 - u) * v * c[3]))
    return s[..., 0].astype(np.float32), s[..., 1].astype(np.float32)


def _ransac_reference(s, e, deg=1, tol=1.5, iters=400, max_sag=0.0):
    """The original one-hypothesis-at-a-time RANSAC."""
    rng = np.random.default_rng(0)
    n = len(s)
    if n < deg + 1:
        return None
    span = float(np.ptp(s)) + 1e-9
    mid = float(s.min()) + span / 2
    best, best_cnt = None, -1
    for _ in range(iters):
        idx = rng.integers(0, n, deg + 1)
        ss = np.sort(s[idx])
        if np.diff(ss).min() < 0.15 * span / deg:
            continue
        coef = np.polyfit(s[idx], e[idx], deg)
        if deg == 2:
            if abs(coef[0]) * span * span / 4 > max_sag:
                continue
            slope = 2 * coef[0] * mid + coef[1]
        else:
            slope = coef[0]
        if abs(slope) > 0.08:
            continue
        inl = np.abs(e - np.polyval(coef, s)) < tol
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best = cnt, inl
    if best is None or best_cnt < deg + 2:
        return None
    inl = best
    for _ in range(2):
        coef = np.polyfit(s[inl], e[inl], deg)
        new = np.abs(e - np.polyval(coef, s)) < tol
        if new.sum() < deg + 2:
            break
        inl = new
    full = np.zeros(3)
    full[3 - len(coef):] = coef
    return full, inl


def test_straightening_map_unchanged():
    rng = np.random.default_rng(3)
    for trial in range(4):
        corners = np.array([[20, 15], [610, 12], [630, 820], [18, 800]], float) + rng.normal(0, 6, (4, 2))
        bow = rng.normal(0, 2, (4, BOW_SAMPLES)) if trial % 2 else None
        ref = _build_maps_reference(corners, bow)
        new = geometry.build_maps(corners, bow)
        assert np.array_equal(ref[0], new[0]) and np.array_equal(ref[1], new[1])


def test_ransac_unchanged():
    rng = np.random.default_rng(5)
    for deg, sag in ((1, 0.0), (2, 4.0)):
        for trial in range(6):
            s = np.sort(rng.uniform(0, 800, 300))
            e = 0.01 * s + (0.00001 * (s - 400) ** 2 if deg == 2 else 0) + rng.normal(0, 0.5, s.size)
            e[rng.integers(0, s.size, 40)] += rng.normal(0, 25, 40)        # outliers
            ref = _ransac_reference(s, e, deg=deg, max_sag=sag)
            new = geometry._ransac_poly(s, e, deg=deg, max_sag=sag)
            assert (ref is None) == (new is None)
            if ref is not None:
                assert np.array_equal(ref[0], new[0]) and np.array_equal(ref[1], new[1])


def _cover(n=400):
    rng = np.random.default_rng(2)
    img = np.full((n, n, 3), 0.85, np.float32)
    img[40:n - 40, 40:n - 40] = (0.3, 0.5, 0.7)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    for _ in range(12):                                   # dust specks
        y, x = rng.integers(60, n - 60, 2)
        img[y:y + 3, x:x + 3] = 0.05
    return np.clip(img, 0, 1)


def test_dust_detected_once_per_auto(monkeypatch):
    calls = []
    real = defects.detect_dust
    monkeypatch.setattr(defects, "detect_dust", lambda *a, **k: calls.append(1) or real(*a, **k))
    img = _cover()
    pipe = Pipeline(img)
    params, _ = auto_params(img, pipeline=pipe)
    pipe.run(params)
    assert len(calls) == 1


def test_flat_search_only_when_the_cleaner_is_on(monkeypatch):
    calls = []
    real = flat.find_flat_regions
    monkeypatch.setattr(flat, "find_flat_regions", lambda *a, **k: calls.append(1) or real(*a, **k))
    img = _cover()
    _, report = auto_params(img, pipeline=Pipeline(img))
    assert calls == [] and any("not checked" in r and "Experimental" in r for r in report)
    auto_params(img, pipeline=Pipeline(img), flat_cleaner=True)
    assert calls == [1]
