"""Contour vert mesuré sur des images bruitées, à l'arrêt et en mouvement."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g3d.hand import HandSegmenter, extract_hand
from test_iter2_doigts import main_synthetique


def sequence(process):
    rng = np.random.default_rng(12)
    fond = np.full((480, 640, 3), 85, np.uint8)
    for _ in range(30):
        process(fond)
    doigts = {"index", "majeur"}
    positions = [220] * 12 + list(range(220, 437, 18)) + list(range(436, 219, -18))
    ious, erreurs = [], []
    for i, x in enumerate(positions):
        cible = main_synthetique(doigts, centre=(x, 270))
        frame = fond.copy()
        # Le poignet et les doigts traversent le seuil Cr à des images
        # différentes. La première image sert à acquérir la main.
        y, _ = np.nonzero(cible)
        cr = 167 + (i > 0) * (6 + 3 * np.sin(y / 30 + i))
        peau = np.column_stack((np.full_like(y, 158), cr + rng.normal(0, 2, len(y)),
                                np.full_like(y, 105))).astype(np.uint8)
        frame[cible > 0] = cv2.cvtColor(peau[:, None, :], cv2.COLOR_YCrCb2BGR)[:, 0]
        _, obs = process(frame)
        contour = np.zeros_like(cible)
        if obs is not None:
            cv2.drawContours(contour, [obs.contour], -1, 255, cv2.FILLED)
            erreurs.append(abs(obs.point[0] - x))
        ious.append(np.count_nonzero(contour & cible) / np.count_nonzero(contour | cible))
    assert process(fond)[1] is None
    return len(erreurs), len(positions), np.mean(ious), max(erreurs, default=float("inf"))


def test_contour():
    detectees, total, iou, erreur_x = sequence(HandSegmenter().process)
    print(f"{detectees}/{total} mains, IoU moyenne {iou:.3f}, erreur x max {erreur_x:.1f} px")
    assert detectees == total and iou > 0.96 and erreur_x < 8


def test_perte_et_reprise():
    seg = HandSegmenter()
    fond = np.full((480, 640, 3), 85, np.uint8)
    for _ in range(seg.cfg.bg_warmup_frames):
        seg.process(fond)
    frames = []
    for x in (125, 505):
        frame = fond.copy()
        cible = main_synthetique({"index"}, centre=(x, 270))
        frame[cible > 0] = (120, 145, 195)
        frames.append(frame)
    assert seg.process(frames[0])[1] is not None
    assert seg.process(fond)[1] is None
    assert seg.process(frames[1])[1] is None   # objet éloigné pendant la courte perte
    assert seg.process(frames[0])[1] is not None
    for _ in range(seg.cfg.track_missing_frames + 1):
        assert seg.process(fond)[1] is None
    assert seg.process(frames[1])[1] is not None
    seg.reset_background()
    for _ in range(seg.cfg.bg_warmup_frames):
        assert seg.process(fond)[1] is None
    assert seg.process(frames[0])[1] is not None


def test_faible_contraste():
    seg = HandSegmenter()
    # Fond et main ont tous deux une teinte admise comme peau.
    fond = np.full((480, 640, 3), (110, 140, 175), np.uint8)
    for _ in range(seg.cfg.bg_warmup_frames):
        seg.process(fond)
    for i, contraste in enumerate((34, 23, 21, 26, 22)):
        cible = main_synthetique({"index", "majeur"}, centre=(250 + i * 12, 270))
        cible[-1] = 0
        frame = fond.copy()
        frame[cible > 0] += contraste
        mask, obs = seg.process(frame)
        assert obs is not None and obs.fingers == 2
        assert np.count_nonzero(mask & cible) / np.count_nonzero(mask | cible) > 0.90
    assert seg.process(fond)[1] is None


def mesure_eclairage(exposition, ombre):
    seg = HandSegmenter()
    # Mur beige avec deux zones de luminosité différente, toutes de couleur peau.
    fond = np.full((480, 640, 3), (94, 116, 145), np.uint8)
    if not exposition:
        fond[:] = 115
    fond[:, 320:] += 48
    for _ in range(seg.cfg.bg_warmup_frames):
        seg.process(fond)
    correctes = 0
    gains = (1., 1.35, 1.35, .7, .7, 1.2, 1., .8) if exposition else (1.,) * 8
    for i, gain in enumerate(gains):
        x = 230 + 12 * i
        cible = main_synthetique({"index", "majeur"}, centre=(x, 260))
        frame = fond.copy()
        frame[cible > 0] = (82, 126, 183)
        if ombre and i:
            # Une bande à très faible chrominance interrompt la peau au poignet.
            frame[326:336][cible[326:336] > 0] = (46, 49, 51)
        frame = cv2.convertScaleAbs(frame, alpha=gain)
        _, obs = seg.process(frame)
        if obs is not None:
            silhouette = np.zeros_like(cible)
            cv2.drawContours(silhouette, [obs.contour], -1, 255, cv2.FILLED)
            iou = np.count_nonzero(silhouette & cible) / np.count_nonzero(silhouette | cible)
            correctes += iou > .90 and obs.fingers == 2 and abs(obs.point[0] - x) < 8
    _, retrait = seg.process(cv2.convertScaleAbs(fond, alpha=gains[-1]))
    return correctes, retrait is None


def test_eclairage_et_ombre():
    for exposition, ombre in ((True, False), (False, True), (True, True)):
        resultat = mesure_eclairage(exposition, ombre)
        print(f"Exposition={exposition}, ombre={ombre} : {resultat[0]}/8, retrait={resultat[1]}")
        assert resultat == (8, True)


def test_poing_eloigne():
    seg = HandSegmenter()
    fond = np.full((480, 640, 3), 145, np.uint8)
    for _ in range(seg.cfg.bg_warmup_frames):
        seg.process(fond)
    # Le poing occupe moins de 1 % de l'image et aucun canal BGR ne
    # dépasse l'ancien seuil de 25, mais le contraste en Cr est visible.
    cible = main_synthetique(set(), R=16, centre=(300, 435))
    frame = fond.copy()
    frame[cible > 0] = (132, 129, 167)
    for _ in range(5):
        _, obs = seg.process(frame)
        assert obs is not None and obs.fingers == 0
        assert 13 <= obs.palm_radius <= 18
    assert seg.process(fond)[1] is None
    print("Petit poing peu contrasté : 5/5, retrait confirmé")


def test_branche_sur_avant_bras():
    cible = main_synthetique(set(), R=29, centre=(350, 282))
    fusion = cible.copy()
    cv2.ellipse(fusion, (248, 333), (60, 29), 35, 0, 360, 255, -1)
    cv2.line(fusion, (279, 351), (345, 399), 255, 7)
    reference = extract_hand(cible)
    obs = extract_hand(fusion)
    assert obs is not None and obs.fingers == 0
    assert np.linalg.norm(np.subtract(obs.point, reference.point)) <= 2
    assert abs(obs.palm_radius - reference.palm_radius) <= 1
    assert cv2.pointPolygonTest(obs.contour, (248, 333), False) == -1
    print("Poing et avant-bras isolés de la branche latérale")


def test_chandail_pres_de_la_main_suivie():
    seg = HandSegmenter()
    fond = np.full((480, 640, 3), 145, np.uint8)
    for _ in range(seg.cfg.bg_warmup_frames):
        seg.process(fond)
    poing = main_synthetique(set(), R=32, centre=(320, 295)) > 0
    frame = fond.copy()
    frame[poing] = (116, 145, 196)
    _, reference = seg.process(frame)
    assert reference is not None
    chandail = np.zeros_like(fond[:, :, 0])
    cv2.fillPoly(chandail, [np.int32([[175, 365], [235, 358], [323, 401],
                                    [323, 475], [262, 475], [180, 414]])], 255)
    tissu = (chandail > 0) & ~poing
    for cb in (117, 123):
        frame[tissu] = cv2.cvtColor(np.uint8([[[91, 130, cb]]]), cv2.COLOR_YCrCb2BGR)[0, 0]
        _, obs = seg.process(frame)
        assert obs is not None and obs.fingers == 0
        assert obs.point == reference.point
        contour = np.zeros_like(chandail)
        cv2.drawContours(contour, [obs.contour], -1, 255, cv2.FILLED)
        assert np.count_nonzero(contour[tissu]) < 150  # pixels de bord après filtrage
    print("Deux teintes de chandail rejetées à côté du poing suivi")


if __name__ == "__main__":
    test_contour()
    test_perte_et_reprise()
    test_faible_contraste()
    test_eclairage_et_ombre()
    test_poing_eloigne()
    test_branche_sur_avant_bras()
    test_chandail_pres_de_la_main_suivie()
