"""Capture d'images de damier et étalonnage (itérations 7 et 8)"""
import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g3d.calibration import (board_motion_px, board_pose_key, calibrate_mono_robust, is_new_view,  # noqa: E402
                             calibrate_stereo_robust, corners_from_folder, find_corners, load_mono,
                             resize_to_width, save_mono, save_stereo, suspicious_intrinsics)
from g3d.config import CalibrationConfig  # noqa: E402


def _retirees(res):
    if res["removed"]:
        vues = ", ".join(f"{i + 1} ({e:.2f} px)" for i, e in res["removed"])
        print(f"       vues retirées (floues ou damier qui bouge) : {vues}")


def etalonner(pts1, pts2, size, cfg, out_dir, size2=None):
    if len(pts1) < cfg.min_views:
        print(f"Seulement {len(pts1)} vues : il en faut au moins {cfg.min_views}.")
        return
    mono = calibrate_mono_robust(pts1, size, cfg.pattern, cfg.square_cm,
                                 cfg.max_view_error_px, cfg.min_views)
    K = mono["K"]
    ok = mono["rms"] < cfg.max_rms_px
    verdict = "OK" if ok else "TROP ÉLEVÉ (refaire des vues plus nettes)"
    print(f"Mono : {len(mono['kept'])}/{len(pts1)} vues, RMS = {mono['rms']:.3f} px ({verdict})")
    print(f"       fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} px")
    print(f"       pire vue : {max(mono['per_view']):.3f} px")
    _retirees(mono)
    suspect = suspicious_intrinsics(K, size)
    if suspect:
        print(f"       ATTENTION valeurs suspectes : {suspect}")
    # Ne jamais remplacer un bon étalonnage mono par un moins bon (ex. pendant la stéréo)
    path = out_dir / "mono.npz"
    ancien = load_mono(str(path))
    if ancien is not None and ancien["size"] == tuple(size) and ancien["rms"] <= mono["rms"]:
        print(f"       {path.name} conservé : l'ancien étalonnage est meilleur "
              f"(RMS {ancien['rms']:.3f} ≤ {mono['rms']:.3f} px)")
    elif not ok or suspect:
        print(f"       {path.name} NON enregistré (étalonnage refusé)")
    else:
        save_mono(str(path), mono)
        print(f"       → {path}")
    if pts2:
        st = calibrate_stereo_robust(pts1, pts2, size, cfg.pattern, cfg.square_cm, size2,
                                     cfg.max_view_error_px, cfg.min_views)
        base = float((st['T'] ** 2).sum() ** 0.5)
        ok2 = st["rms"] < cfg.max_rms_px
        print(f"Stéréo : {len(st['kept'])}/{len(pts1)} paires, RMS = {st['rms']:.3f} px "
              f"({'OK' if ok2 else 'TROP ÉLEVÉ'}; {st['rms_initial']:.3f} px avec toutes les paires), "
              f"cam1 {st['rms1']:.3f} px ({size[0]}×{size[1]}), "
              f"cam2 {st['rms2']:.3f} px ({st['size2'][0]}×{st['size2'][1]})")
        _retirees(st)
        if not ok2:
            mm = 10 * 50.0 ** 2 * st["rms"] / (st["K1"][0, 0] * base)
            print(f"       (ordre de grandeur : erreur de Z ≈ {mm:.0f} mm à 50 cm; pour descendre sous "
                  f"{cfg.max_rms_px} px, refaire des vues avec le damier posé, immobile)")
        print(f"       base = {base:.2f} cm : comparer avec la distance entre les deux objectifs à la règle")
        suspect2 = suspicious_intrinsics(st["K2"], st["size2"])
        if suspect2:
            print(f"       ATTENTION caméra 2 : {suspect2}")
        save_stereo(str(out_dir / "stereo.npz"), st)
        print(f"       → {out_dir / 'stereo.npz'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--cam2", type=int, default=None)
    ap.add_argument("--cols", type=int, default=CalibrationConfig().pattern[0], help="coins intérieurs")
    ap.add_argument("--rows", type=int, default=CalibrationConfig().pattern[1])
    ap.add_argument("--square", type=float, default=CalibrationConfig().square_cm, help="côté d'une case (cm)")
    ap.add_argument("--from-images", action="store_true", help="étalonner avec data/calib_images sans caméra")
    args = ap.parse_args()
    cfg = CalibrationConfig(pattern=(args.cols, args.rows), square_cm=args.square)
    out_dir = ROOT / "data"
    img_dir = out_dir / "calib_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if args.from_images:
        n1, p1, size = corners_from_folder(str(img_dir), cfg.pattern, "cam1_")
        n2, p2, size2 = corners_from_folder(str(img_dir), cfg.pattern, "cam2_")
        if n2:                                             # garder les paires complètes
            common = sorted(set(f[5:] for f in n1) & set(f[5:] for f in n2))
            p1 = [p1[n1.index("cam1_" + c)] for c in common]
            p2 = [p2[n2.index("cam2_" + c)] for c in common]
        etalonner(p1, p2 if n2 else [], size, cfg, out_dir, size2=size2)
        return

    # Les images d'une ancienne session sont rangées à part : sinon --from-images
    # mélangerait des vues prises avec une autre position des caméras.
    anciennes = sorted(img_dir.glob("cam*_*.png"))
    if anciennes:
        archive = img_dir / time.strftime("ancien_%Y%m%d_%H%M%S")
        archive.mkdir()
        for f in anciennes:
            f.rename(archive / f.name)
        print(f"{len(anciennes)} images d'une session précédente déplacées dans {archive.name}/")

    caps = [cv2.VideoCapture(args.cam)] + ([cv2.VideoCapture(args.cam2)] if args.cam2 is not None else [])
    for c in caps:
        c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not c.isOpened():
            raise SystemExit("Caméra introuvable")
    pts = [[] for _ in caps]
    keys = []                                  # orientation et centre des vues gardées
    hist = [deque(maxlen=cfg.still_frames) for _ in caps]
    size = size2 = None
    auto, t_last, flash_until = cfg.auto_capture, 0.0, 0.0
    print("CAPTURE AUTOMATIQUE : placez le damier (incliné ~30°), tenez-le sans bouger ~0,2 s :")
    print("la vue est gardée toute seule (cadre vert), puis changez de position. 15-20 vues, puis c.")
    print("a = automatique oui/non, espace = garder à la main, c = étalonner, q = quitter")
    while True:
        frames = []
        for c in caps:
            ok, f = c.read()
            if not ok:
                raise SystemExit("Lecture caméra impossible")
            frames.append(f)
        if len(frames) > 1:
            if size2 is None:
                print(f"Résolutions reçues : cam1 {frames[0].shape[1]}×{frames[0].shape[0]}, "
                      f"cam2 {frames[1].shape[1]}×{frames[1].shape[0]}")
            # 2e caméra (ex. iPhone) ramenée à la largeur de la 1re, sans déformation
            frames[1] = resize_to_width(frames[1], frames[0].shape[1])
            size2 = (frames[1].shape[1], frames[1].shape[0])
        size = (frames[0].shape[1], frames[0].shape[0])
        corners = [find_corners(f, cfg.pattern) for f in frames]
        motion = []
        for h, cr in zip(hist, corners):
            h.append(cr)
            motion.append(board_motion_px(h, cfg.still_frames, cfg.still_max_missing))
        still = all(m is not None and m <= cfg.still_max_px for m in motion)
        now = time.monotonic()
        key0 = board_pose_key(corners[0], size, cfg.pattern, cfg.square_cm) if corners[0] is not None else None
        nouvelle = key0 is not None and is_new_view(key0, keys, cfg.auto_min_angle_deg, cfg.auto_min_shift_px)

        def garder():
            n = len(pts[0])
            for i, (f, cr) in enumerate(zip(frames, corners)):
                cv2.imwrite(str(img_dir / f"cam{i + 1}_{n:03d}.png"), f)
                pts[i].append(cr)
            keys.append(key0)
            print(f"Vue {n + 1} gardée")
            return now, now + 0.6

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("a"):
            auto = not auto
            print(f"Capture automatique : {'oui' if auto else 'non'}")
        if key == ord(" ") and not still:
            print("Vue refusée : damier absent ou en mouvement dans une caméra.")
        elif key == ord(" ") or (auto and still and nouvelle and now - t_last >= cfg.auto_interval_s):
            t_last, flash_until = garder()

        for i, (f, cr, mv) in enumerate(zip(frames, corners, motion)):
            v = f.copy()
            if cr is not None:
                cv2.drawChessboardCorners(v, cfg.pattern, cr, True)
            if now < flash_until:
                etat, col = f"VUE {len(pts[0])} GARDEE : changez de position", (0, 255, 0)
                cv2.rectangle(v, (0, 0), (v.shape[1] - 1, v.shape[0] - 1), col, 12)
            elif cr is None:
                etat, col = "damier absent", (0, 0, 255)
            elif mv is None or mv > cfg.still_max_px:
                etat, col = (f"BOUGE ({mv:.1f} px)" if mv is not None else "BOUGE"), (0, 165, 255)
            elif auto and not nouvelle:
                etat, col = "deja gardee : inclinez ou deplacez le damier", (0, 200, 255)
            else:
                etat, col = "IMMOBILE", (0, 255, 0)
            cv2.putText(v, f"vues : {len(pts[0])}  {etat}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
            cv2.putText(v, f"auto : {'oui' if auto else 'non'} (a)   c = etalonner   q = quitter",
                        (10, v.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(f"Etalonnage cam{i + 1}", v)
        if key == ord("c"):
            etalonner(pts[0], pts[1] if len(caps) > 1 else [], size, cfg, out_dir, size2=size2)
    for c in caps:
        c.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
