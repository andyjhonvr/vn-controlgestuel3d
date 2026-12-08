"""Étalonnage des caméras par damier (itérations 7 et 8; cours, sem. 3-5 et 11-13).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def board_points(pattern: Tuple[int, int], square_cm: float) -> np.ndarray:
    """Coins du damier dans son repère (plan Z = 0), en cm : (N, 3) float32."""
    cols, rows = pattern
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_cm
    return g


def find_corners(img: np.ndarray, pattern: Tuple[int, int]) -> Optional[np.ndarray]:
    """Coins intérieurs (N, 1, 2) float32 raffinés au sous-pixel, ou None."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, tuple(pattern), flags)
    if not ok:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _SUBPIX)
    return corners.reshape(-1, 1, 2).astype(np.float32)


def calibrate_mono(image_points: Sequence[np.ndarray], image_size: Tuple[int, int],
                   pattern: Tuple[int, int], square_cm: float) -> Dict:
    """K, dist, rms (px) et erreur par vue. image_size = (largeur, hauteur)."""
    obj = board_points(pattern, square_cm)
    objs = [obj] * len(image_points)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, list(image_points), tuple(image_size), None, None)
    per_view = []
    for o, ip, rv, tv in zip(objs, image_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
    return {"K": K, "dist": dist, "rms": float(rms), "size": tuple(image_size),
            "per_view": per_view, "rvecs": rvecs, "tvecs": tvecs}


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    """Réduit (ou agrandit) l'image à la largeur demandée sans la déformer.

    Sert pour la 2e caméra (ex. iPhone en 1920 × 1080) : un changement d'échelle uniforme
    garde le modèle sténopé, seule la matrice K change d'échelle. On étalonne et on
    utilise toujours l'image réduite, donc K reste cohérente."""
    h, w = frame.shape[:2]
    if w == width:
        return frame
    interp = cv2.INTER_AREA if w > width else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, int(round(h * width / w))), interpolation=interp)


def board_motion_px(history: Sequence[Optional[np.ndarray]], n: int, max_missing: int = 0) -> Optional[float]:
    """Déplacement typique (px) du damier sur les n dernières images : pour chaque coin, son
    écart max. à sa position la plus récente, puis la médiane sur les coins (un coin mal
    détecté ne bloque pas la capture). None si le damier manque dans l'image la plus récente
    ou dans plus de max_missing des n images."""
    last = list(history)[-n:]
    if len(last) < n or last[-1] is None:
        return None
    vues = [c for c in last if c is not None]
    if len(vues) < n - max_missing:
        return None
    ref = last[-1].reshape(-1, 2)
    ecarts = np.max([np.linalg.norm(c.reshape(-1, 2) - ref, axis=1) for c in vues], axis=0)
    return float(np.median(ecarts))


def board_pose_key(corners: np.ndarray, size: Tuple[int, int], pattern: Tuple[int, int],
                   square_cm: float) -> Tuple[np.ndarray, np.ndarray]:
    """Orientation (matrice R du damier, par solvePnP avec une focale approximative f = largeur)
    et centre des coins dans l'image. Sert seulement à comparer deux vues entre elles."""
    w, h = size
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    _, rv, _ = cv2.solvePnP(board_points(pattern, square_cm), corners.reshape(-1, 1, 2).astype(np.float64), K, None)
    return cv2.Rodrigues(rv)[0], corners.reshape(-1, 2).mean(axis=0)


def is_new_view(key: Tuple[np.ndarray, np.ndarray], kept: Sequence[Tuple[np.ndarray, np.ndarray]],
                min_angle_deg: float, min_shift_px: float) -> bool:
    """Vraie si, pour CHAQUE vue gardée, l'inclinaison diffère d'au moins min_angle_deg ou le
    centre s'est déplacé d'au moins min_shift_px (évite de garder 20 fois la même vue)."""
    R, c = key
    for Rk, ck in kept:
        angle = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rk) - 1) / 2, -1.0, 1.0)))
        if angle < min_angle_deg and np.linalg.norm(c - ck) < min_shift_px:
            return False
    return True


def suspicious_intrinsics(K: np.ndarray, size: Tuple[int, int]) -> str:
    """Raison si K est invraisemblable (centre loin du milieu, fx et fy très différents), sinon ""."""
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if abs(cx - w / 2) > 0.2 * w or abs(cy - h / 2) > 0.2 * h:
        return f"centre ({cx:.0f}, {cy:.0f}) loin du milieu de l'image ({w / 2:.0f}, {h / 2:.0f})"
    if max(fx, fy) / max(min(fx, fy), 1e-6) > 1.1:
        return f"fx = {fx:.0f} et fy = {fy:.0f} trop différents"
    if fx < 0.4 * w or fx > 3 * w:
        return f"focale fx = {fx:.0f} px invraisemblable pour une image de {w} px de large"
    return ""


def calibrate_mono_robust(image_points: Sequence[np.ndarray], image_size: Tuple[int, int],
                          pattern: Tuple[int, int], square_cm: float,
                          max_view_error_px: float = 1.0, min_views: int = 10) -> Dict:
    """calibrate_mono, puis retrait de la pire vue tant qu'elle dépasse
    max(max_view_error_px, 2 × médiane) et qu'il reste plus de min_views vues.
    Résultat : celui de calibrate_mono + "kept" (indices gardés) et "removed" [(indice, erreur)]."""
    keep, removed = list(range(len(image_points))), []
    while True:
        m = calibrate_mono([image_points[i] for i in keep], image_size, pattern, square_cm)
        errs = m["per_view"]
        k = int(np.argmax(errs))
        if errs[k] <= max(max_view_error_px, 2 * float(np.median(errs))) or len(keep) <= min_views:
            break
        removed.append((keep.pop(k), errs[k]))
    m["kept"], m["removed"] = keep, removed
    return m


def stereo_pair_errors(pts1: Sequence[np.ndarray], pts2: Sequence[np.ndarray], st: Dict,
                       pattern: Tuple[int, int], square_cm: float) -> List[float]:
    """Erreur RMS (px) de chaque paire : pose du damier estimée dans la caméra 1, transportée
    dans la caméra 2 par (R, T), reprojetée dans les deux images. Une paire où le damier a
    bougé entre les deux prises de vue a une grande erreur."""
    obj = board_points(pattern, square_cm)
    out = []
    for c1, c2 in zip(pts1, pts2):
        _, rv, tv = cv2.solvePnP(obj, c1, st["K1"], st["d1"])
        p1, _ = cv2.projectPoints(obj, rv, tv, st["K1"], st["d1"])
        R2 = st["R"] @ cv2.Rodrigues(rv)[0]
        t2 = st["R"] @ tv.reshape(3) + np.asarray(st["T"]).reshape(3)
        p2, _ = cv2.projectPoints(obj, cv2.Rodrigues(R2)[0], t2, st["K2"], st["d2"])
        e = np.r_[np.sum((p1.reshape(-1, 2) - c1.reshape(-1, 2)) ** 2, axis=1),
                  np.sum((p2.reshape(-1, 2) - c2.reshape(-1, 2)) ** 2, axis=1)]
        out.append(float(np.sqrt(e.mean())))
    return out


def calibrate_stereo(pts1: Sequence[np.ndarray], pts2: Sequence[np.ndarray], image_size: Tuple[int, int],
                     pattern: Tuple[int, int], square_cm: float,
                     image_size2: Optional[Tuple[int, int]] = None, refine: bool = False) -> Dict:
    """Étalonne les deux caméras (chacune avec SA taille d'image) puis leur position
    relative (x2 = R·x1 + T).

    refine=True : ajustement final conjoint (intrinsèques partant des valeurs mono, k3 fixé),
    gardé seulement s'il réduit le RMS et donne des intrinsèques vraisemblables."""
    size2 = tuple(image_size2 or image_size)
    m1 = calibrate_mono(pts1, image_size, pattern, square_cm)
    m2 = calibrate_mono(pts2, size2, pattern, square_cm)
    obj = board_points(pattern, square_cm)
    rms, K1, d1, K2, d2, R, T, _, _ = cv2.stereoCalibrate(
        [obj] * len(pts1), list(pts1), list(pts2), m1["K"], m1["dist"], m2["K"], m2["dist"],
        tuple(image_size), flags=cv2.CALIB_FIX_INTRINSIC, criteria=_SUBPIX)
    if refine:
        r = cv2.stereoCalibrate(
            [obj] * len(pts1), list(pts1), list(pts2), K1.copy(), d1.copy(), K2.copy(), d2.copy(),
            tuple(image_size), flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3, criteria=_SUBPIX)
        if (r[0] < rms and not suspicious_intrinsics(r[1], tuple(image_size))
                and not suspicious_intrinsics(r[3], size2)):
            rms, K1, d1, K2, d2, R, T = r[:7]
    return {"K1": K1, "d1": d1, "K2": K2, "d2": d2, "R": R, "T": T.reshape(3), "rms": float(rms),
            "rms1": m1["rms"], "rms2": m2["rms"], "size": tuple(image_size), "size2": size2}


def calibrate_stereo_robust(pts1: Sequence[np.ndarray], pts2: Sequence[np.ndarray], image_size: Tuple[int, int],
                            pattern: Tuple[int, int], square_cm: float,
                            image_size2: Optional[Tuple[int, int]] = None,
                            max_view_error_px: float = 1.0, min_views: int = 10) -> Dict:
    """calibrate_stereo avec retrait des paires aberrantes (damier qui a bougé entre les deux
    caméras, vue floue) : la pire paire est retirée tant que son erreur dépasse
    max(max_view_error_px, 2 × médiane) et qu'il reste plus de min_views paires.
    Ajustement final conjoint. Ajoute "kept", "removed" [(indice, erreur)] et "rms_initial"."""
    keep, removed, rms0 = list(range(len(pts1))), [], None
    while True:
        a, b = [pts1[i] for i in keep], [pts2[i] for i in keep]
        st = calibrate_stereo(a, b, image_size, pattern, square_cm, image_size2)
        rms0 = st["rms"] if rms0 is None else rms0
        errs = stereo_pair_errors(a, b, st, pattern, square_cm)
        k = int(np.argmax(errs))
        if errs[k] <= max(max_view_error_px, 2 * float(np.median(errs))) or len(keep) <= min_views:
            break
        removed.append((keep.pop(k), errs[k]))
    st = calibrate_stereo([pts1[i] for i in keep], [pts2[i] for i in keep], image_size, pattern,
                          square_cm, image_size2, refine=True)
    st["kept"], st["removed"], st["rms_initial"] = keep, removed, rms0
    return st


# ------------------------------------------------------------------ fichiers
def save_mono(path: str, calib: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, K=calib["K"], dist=calib["dist"], size=np.array(calib["size"]), rms=calib["rms"])


def load_mono(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {"K": d["K"], "dist": d["dist"], "size": tuple(int(v) for v in d["size"]), "rms": float(d["rms"])}


def save_stereo(path: str, calib: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = {k: np.asarray(calib[k]) for k in ("K1", "d1", "K2", "d2", "R", "T", "rms", "size")}
    fields["size2"] = np.asarray(calib.get("size2", calib["size"]))
    np.savez(path, **fields)


def load_stereo(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    d = np.load(path)
    out = {k: d[k] for k in ("K1", "d1", "K2", "d2", "R", "T")}
    out["rms"] = float(d["rms"])
    out["size"] = tuple(int(v) for v in d["size"])
    out["size2"] = tuple(int(v) for v in d["size2"]) if "size2" in d else out["size"]
    return out


def focal_for_frame(K: np.ndarray, calib_size: Tuple[int, int], frame_width: int) -> float:
    """fx (px) mise à l'échelle si l'image courante n'a pas la largeur de l'étalonnage."""
    return float(K[0, 0]) * frame_width / float(calib_size[0])


def corners_from_folder(folder: str, pattern: Tuple[int, int], prefix: str = "") -> Tuple[List[str], List[np.ndarray], Optional[Tuple[int, int]]]:
    """Coins trouvés dans les images d'un dossier (triées par nom)."""
    names, pts, size = [], [], None
    if not os.path.isdir(folder):
        return names, pts, size
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".png", ".jpg")) or not f.startswith(prefix):
            continue
        img = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        c = find_corners(img, pattern)
        if c is not None:
            names.append(f)
            pts.append(c)
            size = (img.shape[1], img.shape[0])
    return names, pts, size
