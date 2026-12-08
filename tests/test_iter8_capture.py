"""Itération 8 : capture des vues de damier tenu À LA MAIN (simulation des coins suivis).

Constat (3 déc.) : avec la règle « 10 images, pire coin ≤ 0,6 px, touche espace »,
2 vues acceptées sur 20 essais. Ce qui compte vraiment pour la stéréo est le DÉCALAGE
entre les deux caméras au moment gardé : l'iPhone montre le damier tel qu'il était
`LAG` images plus tôt.

Simulation : 20 positions tenues 3 s chacune (tremblement de la main = bruit filtré),
déplacement de 1 s entre deux positions, bruit de détection des coins (0,1 px Mac,
0,2 px iPhone), damier non détecté sur 5 % des images, iPhone en retard de 4 images.
AVANT : une pression sur espace à un instant au hasard de chaque position, ancienne règle.
APRÈS : capture automatique, nouvelle règle (6 images dont 1 peut manquer, médiane des coins
≤ 1,5 px, vue nouvelle : inclinaison ≥ 8° ou centre ≥ 40 px).
Mesures : vues gardées sur 20, et décalage entre caméras au moment gardé (px).

Lancer : python3 tests/test_iter8_capture.py
"""
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from g3d.calibration import board_motion_px, board_pose_key, is_new_view  # noqa: E402
from g3d.config import CalibrationConfig  # noqa: E402

CFG = CalibrationConfig()
FPS, LAG, N_POS = 30, 4, 20
GRID = np.stack(np.meshgrid(np.arange(9) * 22.0, np.arange(6) * 22.0), -1).reshape(-1, 2)


def cle(c):
    return board_pose_key(c, (640, 480), CFG.pattern, CFG.square_cm)


def ancienne_regle(hist, n=10, seuil=0.6):
    last = list(hist)[-n:]
    if len(last) < n or any(c is None for c in last):
        return False
    ref = last[-1]
    return max(np.abs(c - ref).max() for c in last) <= seuil


def trajectoire(rng, tremblement):
    """Position (x, y) du damier image par image dans la caméra 1, et indices des positions."""
    pos, phase, centre = [], [], np.array([200.0, 150.0])
    for k in range(N_POS):
        cible = np.array([rng.uniform(20, 420), rng.uniform(20, 330)])    # damier ~180 × 110 px dans 640 × 480
        for t in range(FPS):                                       # déplacement de 1 s
            pos.append(centre + (cible - centre) * (t + 1) / FPS)
            phase.append(-1)
        centre, x = cible, np.zeros(2)
        for _ in range(3 * FPS):                                   # tenue de 3 s
            x = 0.8 * x + rng.normal(0, tremblement, 2)            # tremblement filtré
            pos.append(centre + x)
            phase.append(k)
    return np.array(pos), np.array(phase)


def session(seed, tremblement, apres):
    rng = np.random.default_rng(seed)
    pos, phase = trajectoire(rng, tremblement)
    h1, h2 = deque(maxlen=10), deque(maxlen=10)
    gardees, decalages, t_last = [], [], -1e9
    appui = {k: rng.integers(15, 3 * FPS) for k in range(N_POS)}   # instant de l'appui (AVANT)
    debut = {}
    for t in range(len(pos)):
        k = phase[t]
        if k >= 0:
            debut.setdefault(k, t)
        vu = rng.random() > 0.05
        c1 = GRID + pos[t] + rng.normal(0, 0.1, GRID.shape) if vu else None
        t2 = max(0, t - LAG)
        c2 = (GRID * 1.5 + pos[t2] * 1.5 + rng.normal(0, 0.2, GRID.shape)) if rng.random() > 0.05 else None
        h1.append(c1)
        h2.append(c2)
        if apres:
            m1 = board_motion_px(h1, CFG.still_frames, CFG.still_max_missing)
            m2 = board_motion_px(h2, CFG.still_frames, CFG.still_max_missing)
            immobile = m1 is not None and m2 is not None and m1 <= CFG.still_max_px and m2 <= CFG.still_max_px
            nouvelle = c1 is not None and is_new_view(cle(c1), [cle(g) for g in gardees],
                                                      CFG.auto_min_angle_deg, CFG.auto_min_shift_px)
            garder = immobile and nouvelle and (t - t_last) / FPS >= CFG.auto_interval_s
        else:
            garder = k >= 0 and t - debut[k] == appui[k] and ancienne_regle(h1) and ancienne_regle(h2)
        if garder:
            gardees.append(c1)
            decalages.append(float(np.linalg.norm(pos[t] - pos[t2])))
            t_last = t
    return len(gardees), decalages


if __name__ == "__main__":
    resultats = {}
    for nom, trem in (("main calme", 0.15), ("main normale", 0.3), ("main qui tremble", 0.5)):
        for apres in (False, True):
            n, dec = zip(*[session(s, trem, apres) for s in range(20)])
            dec = [d for liste in dec for d in liste]
            resultats[(nom, apres)] = (np.mean(n), np.mean(dec) if dec else float("nan"),
                                       np.percentile(dec, 95) if dec else float("nan"))
        av, ap = resultats[(nom, False)], resultats[(nom, True)]
        print(f"{nom:<17}: vues gardées sur {N_POS} : {av[0]:4.1f} → {ap[0]:4.1f}   "
              f"décalage entre caméras : {av[1]:.2f} → {ap[1]:.2f} px (95 % < {ap[2]:.2f} px)")

    # Une position tenue longtemps ne donne qu'UNE vue (pas 20 copies)
    rng = np.random.default_rng(0)
    h, gard = deque(maxlen=10), []
    for t in range(300):
        c = GRID + 150 + rng.normal(0, 0.1, GRID.shape)
        h.append(c)
        m = board_motion_px(h, CFG.still_frames, CFG.still_max_missing)
        if m is not None and m <= CFG.still_max_px and is_new_view(cle(c), [cle(g) for g in gard],
                                                                    CFG.auto_min_angle_deg, CFG.auto_min_shift_px):
            gard.append(c)
    print(f"Damier posé 10 s au même endroit : {len(gard)} vue gardée")

    # Maximum possible : positions de la simulation assez différentes (centre ≥ 40 px) des précédentes
    maxi = []
    for s in range(20):
        pos, phase = trajectoire(np.random.default_rng(s), 0.0)
        centres, n = [], 0
        for k in range(N_POS):
            c = pos[phase == k][0]
            if all(np.linalg.norm(c - q) >= CFG.auto_min_shift_px for q in centres):
                n += 1
            centres.append(c)
        maxi.append(n)
    print(f"Maximum possible (positions distinctes de la simulation) : {np.mean(maxi):.1f} vues")
    n_norm_av, n_norm_ap = resultats[("main normale", False)][0], resultats[("main normale", True)][0]
    assert n_norm_ap >= 0.9 * np.mean(maxi) and n_norm_ap > 2 * n_norm_av
    assert all(resultats[(nom, True)][1] < 1.0 and resultats[(nom, True)][2] < 1.5
               for nom in ("main calme", "main normale", "main qui tremble"))
    assert len(gard) == 1
    print("OK")
