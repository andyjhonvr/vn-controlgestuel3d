"""Itération 8 : étalonnage stéréo avec un damier tenu à la main et une 2e caméra en retard.

Cause observée à la webcam (3 déc.) : chaque caméra seule est bonne (0,3-0,4 px) mais le
RMS stéréo reste à 0,9-1,1 px. L'iPhone (Continuity Camera) livre ses images avec un
retard : si le damier bouge un peu à ce moment, les deux caméras ne voient pas la même
position du damier, et aucune position relative (R, T) ne peut expliquer la paire.

1. Scène « propre » (damier immobile) : la version robuste ne dégrade ni le RMS ni la base
   (elle peut retirer 1-2 vues dont les coins sont mal détectés).
2. Scène « à la main » : 18 paires, dont 6 où le damier a bougé de 2 mm et 0,6° entre les
   deux prises. AVANT = calibrate_stereo sur toutes les paires (ancien script);
   APRÈS = calibrate_stereo_robust (retrait des paires aberrantes + ajustement conjoint).
3. Filtre d'immobilité de la capture (board_motion_px) : damier posé vs tenu à la main.

Lancer : python3 tests/test_iter8_calib_robuste.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from g3d.calibration import (board_motion_px, calibrate_stereo, calibrate_stereo_robust,  # noqa: E402
                             find_corners)
from g3d.config import CalibrationConfig  # noqa: E402
from synth import DIST, camera_K, random_board_poses, render_board, stereo_pair  # noqa: E402

PATTERN, SQ, B = (9, 6), 2.5, 22.0
K1, K2 = camera_K(490.0), camera_K(730.0, 318.0, 244.0)     # Mac et iPhone (ordres de grandeur réels)
R12, T12 = stereo_pair(B, toe_in_deg=-20.0)              # tournée vers la zone de travail
CFG = CalibrationConfig()


def bouge(rv, tv, rng, mm=2.0, deg=0.6):
    """Pose du damier un peu déplacée (main qui bouge pendant le retard de la 2e caméra)."""
    axe = rng.normal(size=3)
    dR = cv2.Rodrigues(axe / np.linalg.norm(axe) * np.radians(deg))[0]
    d = rng.normal(size=3)
    return cv2.Rodrigues(dR @ cv2.Rodrigues(rv)[0])[0].reshape(3), tv + d / np.linalg.norm(d) * mm / 10


def paires(seed, n_bouge):
    rng = np.random.default_rng(seed)
    p1, p2, bougees = [], [], []
    poses = random_board_poses(40, rng, PATTERN, SQ, z_range=(45, 70))
    for rv, tv in poses:
        k = len(p1)
        rv2, tv2 = bouge(rv, tv, rng) if k % 3 == 0 and len(bougees) < n_bouge else (rv, tv)
        Rb = cv2.Rodrigues(np.asarray(rv2, np.float64))[0]
        c1 = find_corners(render_board(K1, DIST, rv, tv, PATTERN, SQ, rng=rng), PATTERN)
        c2 = find_corners(render_board(K2, DIST * 0.5, cv2.Rodrigues(R12 @ Rb)[0], R12 @ tv2 + T12,
                                       PATTERN, SQ, rng=rng, ppc=60.0), PATTERN)
        if c1 is None or c2 is None:
            continue
        if (rv2 is not rv):
            bougees.append(k)
        p1.append(c1)
        p2.append(c2)
        if len(p1) == 18:
            break
    return p1, p2, bougees


def resume(st):
    return st["rms"], float(np.linalg.norm(st["T"])), float(st["K1"][0, 0])


def scene(seed, n_bouge):
    p1, p2, bougees = paires(seed, n_bouge)
    avant = resume(calibrate_stereo(p1, p2, (640, 480), PATTERN, SQ))
    rob = calibrate_stereo_robust(p1, p2, (640, 480), PATTERN, SQ, None, CFG.max_view_error_px, CFG.min_views)
    retirees = sorted(i for i, _ in rob["removed"])
    return avant, resume(rob), bougees, retirees, len(p1)


def immobilite(seed=0):
    """Coins suivis sur 60 images : damier posé (bruit de détection 0,05 px) et damier tenu à
    la main (tremblement ~1,5 px). Proportion d'images où la capture est autorisée."""
    rng = np.random.default_rng(seed)
    base = np.stack(np.meshgrid(np.arange(9) * 30 + 150, np.arange(6) * 30 + 150), -1).reshape(-1, 1, 2).astype(np.float32)
    res = {}
    for nom, amp in (("posé", 0.0), ("tenu à la main", 1.5)):
        hist, ok = [], []
        for t in range(60):
            tremble = amp * np.array([np.sin(t / 2.3), np.cos(t / 3.1)])
            hist.append(base + tremble.astype(np.float32) + rng.normal(0, 0.05, base.shape).astype(np.float32))
            m = board_motion_px(hist, CFG.still_frames, CFG.still_max_missing)
            ok.append(m is not None and m <= CFG.still_max_px)
        res[nom] = np.mean(ok[CFG.still_frames:])
    hist = [base] * 9 + [None]                                     # damier perdu sur 1 image
    res["perdu 1 image"] = board_motion_px(hist, CFG.still_frames, CFG.still_max_missing) is None   # dernière image sans damier
    return res


if __name__ == "__main__":
    print(f"Base vraie {B:.0f} cm, fx1 vraie 490 px. Format : RMS stéréo / base / fx1\n")
    a, r, _, ret, n = scene(5, 0)
    print(f"1. Damier immobile ({n} paires) : avant {a[0]:.3f} px / {a[1]:.2f} cm / {a[2]:.1f}"
          f"  →  après {r[0]:.3f} px / {r[1]:.2f} cm / {r[2]:.1f}   paires retirées : {ret or 'aucune'}")
    ok_propre = len(ret) <= 2 and r[0] <= a[0] + 1e-6 and abs(r[1] - B) <= abs(a[1] - B) + 0.05

    lignes = []
    for seed in range(5):
        a, r, bou, ret, n = scene(10 + seed, 6)
        lignes.append((a, r, bou, ret))
        print(f"2. Damier à la main, graine {seed} ({n} paires, bougées {bou}) : "
              f"avant {a[0]:.3f} px / {a[1]:.2f} cm  →  après {r[0]:.3f} px / {r[1]:.2f} cm   retirées {ret}")
    av_rms = np.mean([l[0][0] for l in lignes])
    ap_rms = np.mean([l[1][0] for l in lignes])
    av_b = np.mean([abs(l[0][1] - B) for l in lignes])
    ap_b = np.mean([abs(l[1][1] - B) for l in lignes])
    trouvees = np.mean([len(set(l[2]) & set(l[3])) / len(l[2]) for l in lignes])
    fausses = sum(len(set(l[3]) - set(l[2])) for l in lignes)
    print(f"   moyenne : RMS {av_rms:.3f} → {ap_rms:.3f} px; erreur de base {10 * av_b:.1f} → {10 * ap_b:.1f} mm; "
          f"paires bougées retrouvées {100 * trouvees:.0f} %, bonnes paires retirées à tort {fausses}")

    imm = immobilite()
    print(f"3. Capture autorisée : damier posé {100 * imm['posé']:.0f} % des images, "
          f"tenu à la main {100 * imm['tenu à la main']:.0f} %; damier perdu 1 image → refus = {imm['perdu 1 image']}")

    assert ok_propre, "la version robuste dégrade une scène propre"
    assert ap_rms < 0.5 < av_rms and ap_b <= av_b and trouvees >= 0.5
    # La main qui tremble n'est acceptée qu'aux instants presque immobiles (voir test_iter8_capture.py)
    assert imm["posé"] == 1 and imm["tenu à la main"] < 0.5 and imm["perdu 1 image"]
    print("OK")
