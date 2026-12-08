"""Itération 8 : deux caméras de résolutions différentes (Mac 640 × 480 + iPhone 1280 × 720).

1. Étalonnage stéréo sur 15 paires de damiers synthétiques (base vraie 10 cm) :
   AVANT = coins de la caméra 2 à sa taille native mais étalonnés avec la taille de la
   caméra 1 (ancien script); APRÈS = image de la caméra 2 réduite à 640 px de large et
   étalonnée avec SA taille.
2. Triangulation d'un poing à 45 cm avec l'étalonnage obtenu.
3. Protection de data/mono.npz : un étalonnage moins bon ne remplace pas le bon.
4. Détection des valeurs absurdes (ex. fx = 167 px, cx = 82 px pour une image de 640 px).

Lancer : python3 tests/test_iter8_resolutions.py
"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from g3d.calibration import (calibrate_mono, calibrate_stereo, find_corners, load_mono,  # noqa: E402
                             resize_to_width, save_mono, suspicious_intrinsics)
from g3d.config import CalibrationConfig  # noqa: E402
from g3d.depth import StereoRig  # noqa: E402
from synth import DIST, camera_K, project, random_board_poses, render_board, stereo_pair  # noqa: E402
import capture_calibration as cc  # noqa: E402

PATTERN, SQ, B = (9, 6), 2.5, 10.0
K1 = camera_K(600.0)                                         # Mac, 640 × 480
SIZE2 = (1280, 720)                                          # « iPhone »
K2 = np.array([[1350.0, 0, 642.0], [0, 1350.0, 358.0], [0, 0, 1]])
R12, T12 = stereo_pair(B)


def paires(seed=21, n=18):
    rng = np.random.default_rng(seed)
    p1, p2_natif, p2_reduit = [], [], []
    for rv, tv in random_board_poses(n, rng, PATTERN, SQ, z_range=(45, 70)):
        Rb, _ = cv2.Rodrigues(rv)
        img1 = render_board(K1, DIST, rv, tv, PATTERN, SQ, rng=rng)
        img2 = render_board(K2, DIST * 0.5, cv2.Rodrigues(R12 @ Rb)[0], R12 @ tv + T12, PATTERN, SQ,
                            rng=rng, size=SIZE2, ppc=60.0)
        c1 = find_corners(img1, PATTERN)
        c2n = find_corners(img2, PATTERN)
        c2r = find_corners(resize_to_width(img2, 640), PATTERN)
        if c1 is not None and c2n is not None and c2r is not None:
            p1.append(c1)
            p2_natif.append(c2n)
            p2_reduit.append(c2r)
    return p1, p2_natif, p2_reduit


def z_poing(st, echelle2):
    """Poing à 45 cm : pixels dans chaque caméra (la 2e à l'échelle utilisée), Z triangulé."""
    rig = StereoRig.from_calib(st)
    X = np.array([2.0, -1.0, 45.0])
    x1 = project(K1, np.eye(3), np.zeros(3), X)
    x2 = project(K2, R12, T12, X) * echelle2
    return rig.depth_cm(x1, x2)


def test_etalonnage():
    p1, p2n, p2r = paires()
    avant = calibrate_stereo(p1, p2n, (640, 480), PATTERN, SQ)                     # ancien script
    apres = calibrate_stereo(p1, p2r, (640, 480), PATTERN, SQ, image_size2=(640, 360))
    res = {}
    print(f"1. Étalonnage stéréo, {len(p1)} paires, base vraie {B:.0f} cm :")
    for nom, st, ech in (("avant", avant, 1.0), ("après", apres, 640 / SIZE2[0])):
        base = float(np.linalg.norm(st["T"]))
        z = z_poing(st, ech)
        res[nom] = (st["rms"], base, z)
        print(f"     {nom:<6} : RMS {st['rms']:.3f} px, base {base:.2f} cm, poing à 45 cm → Z = {z:.2f} cm")
    return res


def test_protection():
    rng = np.random.default_rng(3)
    pts = []
    for rv, tv in random_board_poses(14, rng, PATTERN, SQ):
        c = find_corners(render_board(K1, DIST, rv, tv, PATTERN, SQ, rng=rng), PATTERN)
        if c is not None:
            pts.append(c)
    cfg = CalibrationConfig()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        save_mono(str(out / "mono.npz"), calibrate_mono(pts, (640, 480), PATTERN, SQ))
        bon = load_mono(str(out / "mono.npz"))
        mauvais = [p + rng.normal(0, 2.0, p.shape).astype(np.float32) for p in pts]   # vues floues
        buf = io.StringIO()
        with redirect_stdout(buf):
            cc.etalonner(mauvais, [], (640, 480), cfg, out)
        apres = load_mono(str(out / "mono.npz"))
    garde = np.allclose(bon["K"], apres["K"])
    print(f"3. Bon mono.npz (RMS {bon['rms']:.3f} px) puis étalonnage flou (vues bruitées de 2 px) : "
          f"bon fichier conservé = {garde}")
    print("     " + buf.getvalue().strip().splitlines()[-1].strip())
    return garde


def test_suspect():
    ton_k = np.array([[167.3, 0, 82.1], [0, 158.1, 216.7], [0, 0, 1]])
    bon_k = np.array([[488.8, 0, 320.9], [0, 488.4, 244.6], [0, 0, 1]])
    a, b = suspicious_intrinsics(ton_k, (640, 480)), suspicious_intrinsics(bon_k, (640, 480))
    print(f"4. Valeurs absurdes signalées : « {a} »; bon étalonnage : {'rien' if not b else b}")
    return bool(a) and not b


if __name__ == "__main__":
    res = test_etalonnage()
    garde = test_protection()
    sus = test_suspect()
    rms, base, z = res["après"]
    assert rms < 0.5 and abs(base - B) < 0.3 and abs(z - 45) < 0.5, "étalonnage multi-résolution incorrect"
    assert garde and sus
    print("OK")
