"""Revue : scènes synthétiques qui reproduisent les problèmes vus à la webcam.

Chaque scène passe par la chaîne complète (HandSegmenter → extract_hand → Z mono), image
par image, avec un fond texturé, du bruit de caméra et une main couleur peau.

  A. Main perdue quelques secondes (manche, bras qui ne touche plus le bord) puis
     retrouvée au MÊME endroit : était-elle « absorbée » dans le fond ?
  B. Poing très proche de la caméra (~25 cm) qui touche largement le bord du HAUT :
     le rayon de paume r (et donc Z = f·R/r) est-il correct ?
  C. Poing loin (~60 cm), avant-bras qui s'arrête quelques pixels avant le bord du bas.
  D. Visage + cou + épaules (grande tache de peau reliée au bas) et une main par le côté :
     quelle tache est choisie ?
  F. Exposition automatique de la webcam : toute l'image s'éclaircit d'un coup, avec le
     visage et le haut du corps dans l'image.
  E. Comptage des doigts sur les poings des scènes B et C (POING = 0).

Lancer : python3 tests/test_revue_webcam.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from g3d.config import DepthConfig, SegmentationConfig  # noqa: E402
from g3d.depth import mono_depth_cm  # noqa: E402
from g3d.hand import HandSegmenter, extract_hand, hand_protect_mask  # noqa: E402
from test_iter2_doigts import main_synthetique  # noqa: E402

H, W = 480, 640
SKIN = cv2.cvtColor(np.uint8([[[165, 152, 108]]]), cv2.COLOR_YCrCb2BGR)[0, 0].astype(np.float32)
DCFG = DepthConfig(focal_px=488.8, palm_radius_cm=5.46)       # valeurs de l'étalonnage réel


def fond(rng):
    base = np.full((H, W, 3), (118, 124, 130), np.float32)
    base += cv2.GaussianBlur(rng.normal(0, 18, (H, W, 1)).astype(np.float32), (0, 0), 9)[..., None]
    return base


class Scene:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.bg = fond(self.rng)

    def image(self, masque=None, sombre=None, autre=None):
        img = self.bg.copy()
        for m, col in ((autre, SKIN * 0.97), (masque, SKIN)):
            if m is not None:
                img[m > 0] = col
        if sombre is not None:                                   # manche sombre
            img[sombre > 0] = (45, 45, 50)
        img += self.rng.normal(0, 3, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def chaine(images):
    seg, prev, out = HandSegmenter(SegmentationConfig()), None, []
    for img in images:
        m = seg.segment(img)
        obs = extract_hand(m, seg.cfg, prev)
        prev = obs.point if obs is not None else None
        seg.update_background(hand_protect_mask(m.shape, obs))
        out.append(obs)
    return out


def poing(R, centre):
    return main_synthetique(set(), R=R, centre=centre, rng=np.random.default_rng(0))


# ---------------------------------------------------------------- A. absorption
def scene_a(seed):
    sc = Scene(seed)
    m = poing(42, (320, 250))
    manche = np.zeros_like(m)
    manche[400:, :] = m[400:, :]                                 # la manche couvre le bas du bras
    imgs = [sc.image() for _ in range(30)]                       # apprentissage du fond
    imgs += [sc.image(m) for _ in range(30)]                     # main détectée 1 s
    imgs += [sc.image(m, sombre=manche) for _ in range(90)]      # 3 s : bras coupé, main immobile
    imgs += [sc.image(m) for _ in range(60)]                     # bras de nouveau visible, même endroit
    obs = chaine(imgs)
    r_ref = np.median([o.palm_radius for o in obs[30:60] if o is not None])
    return np.mean([bon(o, (320, 250), r_ref) for o in obs[-60:]])


def bon(o, centre, r_ref):
    """La paume est sur le poing (à moins de 0,5 r) et son rayon est juste à 25 % près."""
    return (o is not None and np.hypot(o.palm_center[0] - centre[0], o.palm_center[1] - centre[1]) < 0.5 * r_ref
            and abs(o.palm_radius - r_ref) < 0.25 * r_ref)


def scene_a2(seed):
    """Comme A, mais la main n'a JAMAIS été détectée : bras coupé dès son arrivée (3 s)."""
    sc = Scene(seed)
    m = poing(42, (320, 250))
    manche = np.zeros_like(m)
    manche[400:, :] = m[400:, :]
    imgs = [sc.image() for _ in range(30)]
    imgs += [sc.image(m, sombre=manche) for _ in range(90)]
    imgs += [sc.image(m) for _ in range(60)]
    obs = chaine(imgs)
    r_ref = poing_seul_r(seed)
    return np.mean([bon(o, (320, 250), r_ref) for o in obs[-60:]])


def poing_seul_r(seed):
    sc = Scene(seed)
    obs = chaine([sc.image() for _ in range(30)] + [sc.image(poing(42, (320, 250))) for _ in range(10)])
    return np.median([o.palm_radius for o in obs[30:] if o is not None])


# ---------------------------------------------------------------- B. poing proche, bord du haut
def rayon(R, centre, seed):
    sc = Scene(seed)
    m = poing(R, centre)
    obs = chaine([sc.image() for _ in range(30)] + [sc.image(m) for _ in range(10)])
    obs = [o if o is None or np.hypot(o.palm_center[0] - centre[0], o.palm_center[1] - centre[1]) < 0.6 * R
           else None for o in obs]
    rs = [o.palm_radius for o in obs[30:] if o is not None]
    return (float(np.median(rs)) if rs else None), obs[-1]


# ---------------------------------------------------------------- C. avant-bras arrêté avant le bord
def scene_c(seed, ecart_px=10):
    sc = Scene(seed)
    m = poing(40, (320, 230))
    m[H - ecart_px:, :] = 0
    obs = chaine([sc.image() for _ in range(30)] + [sc.image(m) for _ in range(30)])
    return np.mean([o is not None for o in obs[30:]]), obs[-1]


# ---------------------------------------------------------------- D. visage + torse
def torse():
    t = np.zeros((H, W), np.uint8)
    cv2.ellipse(t, (300, 140), (62, 82), 0, 0, 360, 255, -1)            # visage
    cv2.rectangle(t, (270, 200), (330, 330), 255, -1)                    # cou
    cv2.fillPoly(t, [np.array([[150, 330], [450, 330], [560, 479], [40, 479]])], 255)   # épaules / décolleté
    return t


def scene_d(seed):
    sc = Scene(seed)
    main = np.zeros((H, W), np.uint8)
    cv2.line(main, (639, 260), (520, 260), 255, 50)                     # avant-bras par la droite
    cv2.circle(main, (505, 260), 42, 255, -1)                           # poing
    imgs = [sc.image() for _ in range(30)]
    for k in range(30):                                                 # le haut du corps bouge un peu
        dx = int(6 * np.sin(k / 3))
        t = np.roll(torse(), dx, axis=1)
        imgs.append(sc.image(main, autre=t))
    obs = chaine(imgs)
    bonne = [o is not None and o.palm_center[0] > 430 for o in obs[30:]]
    return np.mean(bonne)


# ---------------------------------------------------------------- F. exposition automatique
def scene_f(seed, saut=30):
    """Le haut du corps est là dès l'apprentissage (donc dans le fond). Une main entre par la
    droite, puis la webcam change son exposition : toute l'image s'éclaircit de `saut`."""
    sc = Scene(seed)
    t = torse()
    main = np.zeros((H, W), np.uint8)
    cv2.line(main, (639, 260), (520, 260), 255, 50)
    cv2.circle(main, (505, 260), 42, 255, -1)
    imgs = [sc.image(autre=t) for _ in range(30)]
    imgs += [sc.image(main, autre=t) for _ in range(15)]
    for _ in range(45):
        img = sc.image(main, autre=t).astype(np.float32) + saut
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    obs = chaine(imgs)
    return np.mean([o is not None and o.palm_center[0] > 430 for o in obs[45:]])


if __name__ == "__main__":
    graines = range(5)
    a = np.mean([scene_a(s) for s in graines])
    print(f"A. Main perdue 3 s puis retrouvée au même endroit : détectée {100 * a:.0f} % des images")

    a2 = np.mean([scene_a2(s) for s in graines])
    print(f"A2. Main jamais détectée (bras coupé 3 s) puis bras visible, même endroit : correcte {100 * a2:.0f} % des images")

    r_ref, _ = rayon(95, (320, 250), 0)
    r_haut, o_haut = rayon(110, (320, 70), 0)
    r_ref = r_ref * 110 / 95
    z_ref = mono_depth_cm(r_ref, DCFG)
    z_haut = mono_depth_cm(r_haut, DCFG) if r_haut else float("nan")
    print(f"B. Poing proche (r ≈ {r_ref:.0f} px, Z ≈ {z_ref:.0f} cm) qui touche le bord du haut : "
          f"r = {r_haut if r_haut is None else round(r_haut)} px, Z = {z_haut:.0f} cm")

    c, o_c = scene_c(0)
    print(f"C. Poing loin, avant-bras arrêté 10 px avant le bas : détecté {100 * c:.0f} % des images")

    d = np.mean([scene_d(s) for s in graines])
    print(f"D. Visage + cou + épaules reliés au bas, main par la droite : bonne tache {100 * d:.0f} % des images")

    f = np.mean([scene_f(s) for s in graines])
    print(f"F. Exposition qui change (+30 niveaux) avec le visage dans l'image : bonne tache {100 * f:.0f} % des images")

    doigts = [o.fingers for o in (o_haut, o_c) if o is not None]
    print(f"E. Doigts lus sur les poings de B et C (0 attendu) : {doigts}")

    import time
    sc = Scene(9)
    imgs = [sc.image() for _ in range(30)] + [sc.image(poing(42, (320 + k % 40, 250))) for k in range(270)]
    t0 = time.perf_counter()
    chaine(imgs)
    ms = 1000 * (time.perf_counter() - t0) / len(imgs)
    print(f"Temps de calcul : {ms:.1f} ms par image (≈ {1000 / ms:.0f} images/s possibles, hors caméra)")

    assert a == 1 and c == 1 and d == 1 and f == 1, "scène non résolue"
    assert a2 >= 0.9
    assert abs(r_haut - r_ref) < 0.1 * r_ref and doigts == [0, 0]
    assert ms < 33, "trop lent pour 30 images/s"
    print("OK")
