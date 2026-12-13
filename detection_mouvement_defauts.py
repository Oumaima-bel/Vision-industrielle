#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 DÉTECTION DE MOUVEMENTS ET DE DÉFAUTS INDUSTRIELS
 PAR OPÉRATIONS SUR LES IMAGES  (OpenCV / NumPy, sans deep learning)
===============================================================================

Contenu du fichier
------------------
 1. Utilitaires et prétraitement (gris, CLAHE, flou gaussien, morphologie)
 2. Métriques d'évaluation (pixel : précision, rappel, F1, IoU ; objet)
 3. MODULE A : détection de mouvement
      - différence d'images, fond moyen glissant, MOG2, KNN, flux optique
      - boîtes englobantes + suivi par centroïdes (comptage, trajectoires)
 4. MODULE B : détection de défauts
      - méthode avec image de référence (soustraction + seuillage robuste)
      - méthode sans référence (fond local par filtre médian)
      - détection de lignes (Canny + Hough) pour rayures / fissures
      - caractérisation des défauts (aire, circularité, allongement) + règles
 5. Générateurs de données synthétiques (vidéo + pièces avec défauts connus)
 6. Évaluation : comparaison, étude d'ablation, robustesse au bruit
 7. Interface en ligne de commande

Utilisation rapide
------------------
  python detection_mouvement_defauts.py demo                 # tout en synthétique
  python detection_mouvement_defauts.py evaluate             # tableaux + courbes
  python detection_mouvement_defauts.py motion --video ligne.mp4 --method mog2
  python detection_mouvement_defauts.py motion --video 0 --show      # webcam
  python detection_mouvement_defauts.py defects --image test.png --reference ok.png
  python detection_mouvement_defauts.py defects --image dossier_images/

Dépendances : pip install opencv-python numpy matplotlib
===============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre les figures
import matplotlib.pyplot as plt

FONT = cv2.FONT_HERSHEY_SIMPLEX


# =============================================================================
# 1. UTILITAIRES ET PRÉTRAITEMENT
# =============================================================================
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convertit en niveaux de gris (si besoin)."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess(img: np.ndarray, blur: int = 5, clahe: bool = False) -> np.ndarray:
    """Gris -> (CLAHE optionnel) -> flou gaussien.
    Analogie : on essuie la lentille avant de regarder."""
    g = to_gray(img)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    if blur and blur > 1:
        k = blur if blur % 2 == 1 else blur + 1
        g = cv2.GaussianBlur(g, (k, k), 0)
    return g


def clean_mask(mask: np.ndarray, open_k: int = 3, close_k: int = 7,
               min_area: int = 0) -> np.ndarray:
    """Nettoyage morphologique d'un masque binaire.
    ouverture  = gomme les petites taches isolées (bruit)
    fermeture  = bouche les petits trous dans les objets
    min_area   = supprime les composantes trop petites."""
    m = ((mask > 0).astype(np.uint8)) * 255
    if open_k and open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    if close_k and close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    if min_area and min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = (keep[lab].astype(np.uint8)) * 255
    return m


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha=0.55) -> np.ndarray:
    """Superpose un masque coloré sur l'image."""
    base = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colored = base.copy()
    colored[mask > 0] = color
    return cv2.addWeighted(colored, alpha, base, 1 - alpha, 0)


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def print_table(headers, rows, title: str = "") -> None:
    """Affichage console propre d'un tableau."""
    rows = [[f"{c:.3f}" if isinstance(c, float) else str(c) for c in r] for r in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    if title:
        print("\n" + title)
    print(line)
    print("| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |")
    print(line)
    for r in rows:
        print("| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |")
    print(line)


def save_csv(path: str, headers, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


# =============================================================================
# 2. MÉTRIQUES D'ÉVALUATION
# =============================================================================
def pixel_scores(preds, gts) -> dict:
    """Précision, rappel, F1 et IoU cumulés sur une liste de masques."""
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        p = p > 0
        g = g > 0
        tp += int(np.sum(p & g))
        fp += int(np.sum(p & ~g))
        fn += int(np.sum(~p & g))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}


def object_counts(pred: np.ndarray, gt: np.ndarray):
    """Métriques au niveau objet : un défaut est 'trouvé' si le masque prédit
    le touche (>= 1 pixel). Renvoie (gt_trouvés, gt_total, pred_utiles, pred_total)."""
    p = pred > 0
    g = gt > 0
    n_g, lab_g = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
    n_p, lab_p = cv2.connectedComponents(p.astype(np.uint8), connectivity=8)
    hit_g = len(set(np.unique(lab_g[p]).tolist()) - {0})
    hit_p = len(set(np.unique(lab_p[g]).tolist()) - {0})
    return hit_g, n_g - 1, hit_p, n_p - 1


# =============================================================================
# 3. MODULE A : DÉTECTION DE MOUVEMENT
# =============================================================================
class FrameDifference:
    """Différence entre deux images successives : |I(t) - I(t-1)|.
    Analogie : le jeu des 7 erreurs entre deux photos prises à la suite."""
    name = "Différence d'images"

    def __init__(self, thresh: int = 20, blur: int = 5):
        self.thresh, self.blur, self.prev = thresh, blur, None

    def apply(self, frame):
        g = preprocess(frame, self.blur)
        if self.prev is None:
            self.prev = g
            return np.zeros_like(g)
        d = cv2.absdiff(g, self.prev)
        self.prev = g
        return cv2.threshold(d, self.thresh, 255, cv2.THRESH_BINARY)[1]


class RunningAverage:
    """Fond moyen glissant. Le fond est initialisé par la MÉDIANE des premières images
    (les objets mobiles disparaissent de la médiane), puis mis à jour lentement, et
    encore plus lentement là où un mouvement est détecté (évite d'« avaler » les objets).
    Analogie : mémoriser la scène « vide » et repérer ce qui s'y ajoute."""
    name = "Fond moyen glissant"

    def __init__(self, alpha: float = 0.03, thresh: int = 20, blur: int = 5, warm: int = 12):
        self.alpha, self.thresh, self.blur, self.warm = alpha, thresh, blur, warm
        self.buf, self.bg = [], None

    def apply(self, frame):
        g = preprocess(frame, self.blur)
        if self.bg is None:
            self.buf.append(g)
            if len(self.buf) < self.warm:
                return np.zeros_like(g)
            self.bg = np.median(np.stack(self.buf), axis=0).astype(np.float32)
            self.buf = []
        d = cv2.absdiff(g, cv2.convertScaleAbs(self.bg))
        mask = cv2.threshold(d, self.thresh, 255, cv2.THRESH_BINARY)[1]
        still = cv2.bitwise_not(mask)
        cv2.accumulateWeighted(g, self.bg, self.alpha, mask=still)
        cv2.accumulateWeighted(g, self.bg, self.alpha * 0.05, mask=mask)
        return mask


class MOG2Detector:
    """Mélange de gaussiennes par pixel (Zivkovic). Robuste au bruit et aux
    changements lents d'éclairage."""
    name = "MOG2"

    def __init__(self, history: int = 150, var_threshold: float = 25, blur: int = 5):
        self.blur = blur
        self.bs = cv2.createBackgroundSubtractorMOG2(history=history,
                                                     varThreshold=var_threshold,
                                                     detectShadows=False)

    def apply(self, frame):
        return self.bs.apply(preprocess(frame, self.blur))


class KNNDetector:
    """Soustraction de fond par k plus proches voisins."""
    name = "KNN"

    def __init__(self, history: int = 150, dist2: float = 600, blur: int = 5):
        self.blur = blur
        self.bs = cv2.createBackgroundSubtractorKNN(history=history,
                                                    dist2Threshold=dist2,
                                                    detectShadows=False)

    def apply(self, frame):
        return self.bs.apply(preprocess(frame, self.blur))


class OpticalFlowDetector:
    """Flux optique dense de Farnebäck : vecteur de déplacement par pixel.
    Analogie : dessiner une flèche de vitesse sur chaque point de l'image."""
    name = "Flux optique"

    def __init__(self, mag_thresh: float = 0.5, blur: int = 5):
        self.mag_thresh, self.blur = mag_thresh, blur
        self.prev, self.flow = None, None

    def apply(self, frame):
        g = preprocess(frame, self.blur)
        if self.prev is None:
            self.prev = g
            return np.zeros_like(g)
        self.flow = cv2.calcOpticalFlowFarneback(self.prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        self.prev = g
        mag = cv2.magnitude(self.flow[..., 0], self.flow[..., 1])
        return ((mag > self.mag_thresh).astype(np.uint8)) * 255


def make_detectors() -> dict:
    return {
        "diff": FrameDifference(),
        "avg": RunningAverage(),
        "mog2": MOG2Detector(),
        "knn": KNNDetector(),
        "flow": OpticalFlowDetector(),
    }


def find_boxes(mask: np.ndarray, min_area: int = 150):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]


class CentroidTracker:
    """Suivi simple par plus proche centroïde : identifiant, trajectoire, comptage."""

    def __init__(self, max_dist: float = 70, max_missing: int = 8):
        self.max_dist, self.max_missing = max_dist, max_missing
        self.objects, self.missing, self.paths = {}, {}, {}
        self.next_id = 0

    def update(self, boxes):
        cents = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
        free = set(range(len(cents)))
        for oid, (ox, oy) in list(self.objects.items()):
            best, bd = None, self.max_dist
            for j in free:
                d = float(np.hypot(cents[j][0] - ox, cents[j][1] - oy))
                if d < bd:
                    best, bd = j, d
            if best is None:
                self.missing[oid] += 1
                if self.missing[oid] > self.max_missing:
                    del self.objects[oid], self.missing[oid]
            else:
                self.objects[oid] = cents[best]
                self.missing[oid] = 0
                self.paths[oid].append(cents[best])
                free.discard(best)
        for j in free:
            self.objects[self.next_id] = cents[j]
            self.missing[self.next_id] = 0
            self.paths[self.next_id] = [cents[j]]
            self.next_id += 1
        return self.objects

    @property
    def total_count(self) -> int:
        return self.next_id


def annotate_motion(frame, mask, boxes, tracker: CentroidTracker | None = None):
    out = overlay_mask(frame, mask, color=(0, 0, 255), alpha=0.35)
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if tracker is not None:
        for oid, (cx, cy) in tracker.objects.items():
            pts = np.array(tracker.paths[oid][-40:], np.int32).reshape(-1, 1, 2)
            if len(pts) > 1:
                cv2.polylines(out, [pts], False, (255, 200, 0), 2)
            cv2.putText(out, f"ID {oid}", (int(cx) - 15, int(cy) - 12), FONT, 0.5, (255, 255, 255), 2)
        cv2.putText(out, f"objets suivis: {len(tracker.objects)}  total: {tracker.total_count}",
                    (8, 18), FONT, 0.5, (0, 255, 255), 1)
    return out


def run_motion(frames, detector, post: bool = True, open_k=3, close_k=9, min_area=80):
    """Applique un détecteur sur une liste d'images. Renvoie (masques, fps)."""
    masks = []
    t0 = time.perf_counter()
    for f in frames:
        m = detector.apply(f)
        if post:
            m = clean_mask(m, open_k, close_k, min_area)
        masks.append(m)
    fps = len(frames) / max(time.perf_counter() - t0, 1e-9)
    return masks, fps


# =============================================================================
# 4. MODULE B : DÉTECTION DE DÉFAUTS
# =============================================================================
def _robust_sigma(x: np.ndarray) -> float:
    """Écart-type robuste (MAD) : insensible aux défauts, qui sont des valeurs extrêmes."""
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)) + 1e-6)


def detect_with_reference(test, ref, *, blur=3, clahe=False, illum_correction=True,
                          thr_mode="mad", k=5.0, open_k=0, close_k=3, min_area=15,
                          return_steps=False):
    """Défauts par comparaison à une pièce de référence (« pièce parfaite »).
    1) prétraitement  2) différence  3) correction d'éclairage (basse fréquence)
    4) seuillage robuste (k * sigma MAD) ou Otsu  5) nettoyage morphologique."""
    t = preprocess(test, blur, clahe).astype(np.float32)
    r = preprocess(ref, blur, clahe).astype(np.float32)
    diff = t - r
    if illum_correction:
        # retire l'écart lent (gain, dégradé de lumière) : les défauts sont locaux
        diff = diff - cv2.GaussianBlur(diff, (0, 0), 25)
    d = np.abs(diff)
    if thr_mode == "otsu":
        scale = 255.0 / max(float(d.max()), 1e-6)
        t8, _ = cv2.threshold((d * scale).astype(np.uint8), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = t8 / scale
    else:
        thr = k * _robust_sigma(diff)
    mask = clean_mask(d > thr, open_k, close_k, min_area)
    if return_steps:
        return mask, {"diff": d, "thr": thr}
    return mask


def detect_without_reference(img, *, blur=3, bg_ksize=41, k=5.0, open_k=0, close_k=3,
                             min_area=15, return_steps=False):
    """Défauts sans référence : le « fond » local est estimé par un filtre médian
    large ; ce qui s'en écarte fortement est suspect."""
    g = preprocess(img, blur)
    bg = cv2.medianBlur(g, bg_ksize | 1)
    diff = g.astype(np.float32) - bg.astype(np.float32)
    thr = k * _robust_sigma(diff)
    mask = clean_mask(np.abs(diff) > thr, open_k, close_k, min_area)
    if return_steps:
        return mask, {"diff": np.abs(diff), "thr": thr}
    return mask


def detect_lines_hough(img, canny_lo=50, canny_hi=150, min_len=40, max_gap=8):
    """Détection de rayures / fissures rectilignes : Canny + Hough probabiliste."""
    g = preprocess(img, 5)
    edges = cv2.Canny(g, canny_lo, canny_hi)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                            minLineLength=min_len, maxLineGap=max_gap)
    if lines is None:
        return edges, []
    # OpenCV 4 renvoie (N,1,4), OpenCV 5 renvoie (N,4) : on normalise en (N,4)
    return edges, [tuple(int(v) for v in seg) for seg in np.asarray(lines).reshape(-1, 4)]

def characterize(mask: np.ndarray, img: np.ndarray, min_area: int = 15):
    """Extrait les descripteurs de chaque défaut et lui attribue un type par règles.
    - aspect >= 3.5          -> rayure / fissure (forme allongée)
    - circularité >= 0.55    -> tache / impact (forme compacte)
    - sinon                  -> défaut irrégulier"""
    g = to_gray(img)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    med = float(np.median(g))
    feats = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * area / (per * per + 1e-9)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        aspect = max(w, h) / max(min(w, h), 1.0)
        m = np.zeros(g.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        contrast = float(cv2.mean(g, mask=m)[0] - med)
        if aspect >= 3.5:
            label = "rayure/fissure"
        elif circ >= 0.55:
            label = "tache/impact"
        else:
            label = "irregulier"
        feats.append({"bbox": cv2.boundingRect(c), "area": float(area), "perimeter": float(per),
                      "circularity": float(circ), "aspect": float(aspect),
                      "contrast": contrast, "label": label})
    return feats


def annotate_defects(img, mask, feats):
    out = overlay_mask(img, mask, color=(0, 0, 255), alpha=0.5)
    for f in feats:
        x, y, w, h = f["bbox"]
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 255, 0), 1)
        cv2.putText(out, f["label"], (x, max(y - 6, 10)), FONT, 0.4, (0, 255, 255), 1)
    verdict = "NOK" if feats else "OK"
    cv2.putText(out, f"Verdict: {verdict}  ({len(feats)} defaut(s))", (8, 18), FONT, 0.55,
                (0, 0, 255) if feats else (0, 200, 0), 2)
    return out


# =============================================================================
# 5. DONNÉES SYNTHÉTIQUES (vérité terrain connue => évaluation chiffrée)
# =============================================================================
def make_synthetic_video(n=120, size=(320, 240), noise=4.0, flicker=0.0, seed=0):
    """Vidéo de convoyeur : fond texturé (vide pendant ~12 images) puis 3 objets qui
    défilent de gauche à droite : 2 pièces rectangulaires et 1 pièce ronde.
    Renvoie (frames BGR, masques de vérité terrain)."""
    rng = np.random.default_rng(seed)
    W, H = size
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    tex = tex / tex.std() * 8
    bg = np.clip(np.linspace(90, 140, W)[None, :] + tex, 0, 255).astype(np.uint8)
    bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    frames, gts = [], []
    for t in range(n):
        f = bg.copy()
        gt = np.zeros((H, W), np.uint8)
        # pièces rectangulaires (voies différentes), vitesse 4 px/image
        for t0, (y0, y1), col in [(0, (50, 95), (40, 210, 235)), (50, (110, 150), (60, 220, 90))]:
            x = int(-50 + 4 * (t - t0))
            if x < W and x + 50 > 0:
                cv2.rectangle(f, (x, y0), (x + 50, y1), col, -1)
                cv2.rectangle(gt, (x, y0), (x + 50, y1), 255, -1)
        # pièce ronde, trajectoire ondulée, vitesse 3 px/image
        cx, cy = int(-16 + 3 * (t - 20)), int(185 + 20 * np.sin(t / 9))
        if -16 < cx < W + 16:
            cv2.circle(f, (cx, cy), 16, (90, 30, 20), -1)
            cv2.circle(gt, (cx, cy), 16, 255, -1)
        ff = f.astype(np.float32) * (1 + flicker * rng.uniform(-1, 1)) + rng.normal(0, noise, f.shape)
        frames.append(np.clip(ff, 0, 255).astype(np.uint8))
        gts.append(gt)
    return frames, gts


def make_synthetic_part(seed=0, size=(400, 400), noise=3.0, with_defects=True):
    """Surface métallique brossée + défauts (rayure, taches, fissure) + changement
    d'éclairage. Renvoie (référence, test, masque_vérité) en niveaux de gris."""
    rng = np.random.default_rng(seed)
    W, H = size
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=10, sigmaY=0.8)
    base = 150 + tex / tex.std() * 7
    ref = base + rng.normal(0, noise * 0.7, (H, W))
    test = base.copy()
    gt = np.zeros((H, W), np.uint8)

    def paint(shape, value, alpha=0.85):
        a = cv2.GaussianBlur(shape, (0, 0), 0.8).astype(np.float32) / 255 * alpha
        test[:] = test * (1 - a) + value * a
        gt[shape > 0] = 255

    if with_defects:
        # 1) rayure : segment fin
        p1 = (int(rng.integers(30, W - 30)), int(rng.integers(30, H - 30)))
        ang, L = rng.uniform(0, np.pi), rng.integers(60, 140)
        p2 = (int(np.clip(p1[0] + L * np.cos(ang), 5, W - 5)), int(np.clip(p1[1] + L * np.sin(ang), 5, H - 5)))
        s = np.zeros((H, W), np.uint8)
        cv2.line(s, p1, p2, 255, 2)
        paint(s, 70)
        # 2) taches / impacts : disques sombres ou clairs
        for _ in range(int(rng.integers(1, 3))):
            c = (int(rng.integers(30, W - 30)), int(rng.integers(30, H - 30)))
            s = np.zeros((H, W), np.uint8)
            cv2.circle(s, c, int(rng.integers(6, 14)), 255, -1)
            paint(s, float(rng.choice([80, 235])))
        # 3) fissure : marche aléatoire orientée
        pt = np.array([rng.integers(30, W - 30), rng.integers(30, H - 30)], float)
        a = rng.uniform(0, 2 * np.pi)
        pts = [pt.copy()]
        for _ in range(35):
            pt = np.clip(pt + 3 * np.array([np.cos(a), np.sin(a)]) + rng.normal(0, 1.5, 2), 5, [W - 5, H - 5])
            pts.append(pt.copy())
        s = np.zeros((H, W), np.uint8)
        cv2.polylines(s, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, 255, 1)
        paint(s, 50)

    # conditions d'acquisition différentes de la référence : gain, dégradé, bruit capteur
    gain = rng.uniform(0.95, 1.08)
    grad = np.linspace(-8, 8, W)[None, :] * rng.choice([-1, 1])
    test = test * gain + grad + rng.normal(0, noise, (H, W))
    return (np.clip(ref, 0, 255).astype(np.uint8),
            np.clip(test, 0, 255).astype(np.uint8), gt)


def write_video(frames, path, fps=20):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        print(f"[!] Impossible d'écrire la vidéo {path} (codec indisponible).")
        return False
    for f in frames:
        vw.write(f if f.ndim == 3 else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()
    return True


# =============================================================================
# 6. ÉVALUATION : COMPARAISON, ABLATION, ROBUSTESSE
# =============================================================================
MOTION_LABELS = {"diff": "Différence d'images", "avg": "Fond moyen glissant",
                 "mog2": "MOG2", "knn": "KNN", "flow": "Flux optique"}


def evaluate_motion(out_dir: str, n_frames=120, warmup=15):
    frames, gts = make_synthetic_video(n_frames, seed=0)
    rows, store = [], {}
    for key, det in make_detectors().items():
        masks, fps = run_motion(frames, det)
        sc = pixel_scores(masks[warmup:], gts[warmup:])
        rows.append([MOTION_LABELS[key], sc["precision"], sc["recall"], sc["f1"], sc["iou"], round(fps, 1)])
        store[key] = masks
    headers = ["Méthode", "Précision", "Rappel", "F1", "IoU", "FPS"]
    print_table(headers, rows, "MODULE A - Comparaison des méthodes de détection de mouvement")
    save_csv(os.path.join(out_dir, "motion_comparison.csv"), headers, rows)

    # figure : une image, la vérité terrain et le masque de chaque méthode
    idx = 70
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
    panels = [("Image brute", bgr2rgb(frames[idx])), ("Vérité terrain", gts[idx])]
    panels += [(MOTION_LABELS[k], store[k][idx]) for k in store]
    for ax, (title, im) in zip(axs.ravel(), panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle("Détection de mouvement : masques obtenus (image n°70)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_motion_comparison.png"), dpi=130)
    plt.close(fig)
    return rows


def evaluate_motion_robustness(out_dir: str, levels=(2, 6, 12, 20), n_frames=90, warmup=15):
    res = {k: [] for k in MOTION_LABELS}
    for sigma in levels:
        frames, gts = make_synthetic_video(n_frames, noise=float(sigma), seed=1)
        for key, det in make_detectors().items():
            masks, _ = run_motion(frames, det)
            res[key].append(pixel_scores(masks[warmup:], gts[warmup:])["f1"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for key, vals in res.items():
        ax.plot(levels, vals, marker="o", label=MOTION_LABELS[key])
    ax.set_xlabel("Écart-type du bruit gaussien (niveaux de gris)")
    ax.set_ylabel("F1 (pixel)")
    ax.set_title("Mouvement : robustesse au bruit")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_motion_robustness.png"), dpi=130)
    plt.close(fig)
    return res


def _defect_configs():
    return {
        "Pipeline complet (avec réf.)": lambda r, t: detect_with_reference(t, r),
        "Sans flou gaussien": lambda r, t: detect_with_reference(t, r, blur=0),
        "Sans correction d'éclairage": lambda r, t: detect_with_reference(t, r, illum_correction=False),
        "Sans morphologie": lambda r, t: detect_with_reference(t, r, open_k=0, close_k=0, min_area=0),
        "Seuil d'Otsu": lambda r, t: detect_with_reference(t, r, thr_mode="otsu"),
        "Avec CLAHE": lambda r, t: detect_with_reference(t, r, clahe=True),
        "Sans référence (filtre médian)": lambda r, t: detect_without_reference(t),
    }


def evaluate_defects(out_dir: str, n_def=16, n_clean=10):
    data_def = [make_synthetic_part(seed=s) for s in range(n_def)]
    data_clean = [make_synthetic_part(seed=1000 + s, with_defects=False) for s in range(n_clean)]
    rows = []
    for name, fn in _defect_configs().items():
        preds, gts = [], []
        hg = tg = hp = tp_ = 0
        for ref, test, gt in data_def:
            m = fn(ref, test)
            preds.append(m)
            gts.append(gt)
            a, b, c, d = object_counts(m, gt)
            hg, tg, hp, tp_ = hg + a, tg + b, hp + c, tp_ + d
        ps = pixel_scores(preds, gts)
        flagged = sum(int(fn(r, t).any()) for r, t, _ in data_clean)
        rows.append([name, hg / max(tg, 1), hp / max(tp_, 1), ps["f1"], ps["iou"],
                     sum(int(p.any()) for p in preds) / n_def, flagged / n_clean])
    headers = ["Configuration", "Rappel objet", "Précision objet", "F1 pixel", "IoU pixel",
               "Détection image", "Fausses alarmes"]
    print_table(headers, rows, "MODULE B - Étude d'ablation (défauts synthétiques)")
    save_csv(os.path.join(out_dir, "defects_ablation.csv"), headers, rows)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(rows))
    wd = 0.27
    ax.bar(x - wd, [r[1] for r in rows], wd, label="Rappel objet")
    ax.bar(x, [r[2] for r in rows], wd, label="Précision objet")
    ax.bar(x + wd, [r[3] for r in rows], wd, label="F1 pixel")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0].replace(" (", "\n(") for r in rows], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Défauts : contribution de chaque opération (ablation)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_defects_ablation.png"), dpi=130)
    plt.close(fig)
    return rows


def evaluate_defects_robustness(out_dir: str, levels=(2, 4, 8, 12), n=6):
    f1_ref, f1_noref = [], []
    for sigma in levels:
        data = [make_synthetic_part(seed=50 + s, noise=float(sigma)) for s in range(n)]
        f1_ref.append(pixel_scores([detect_with_reference(t, r) for r, t, _ in data],
                                   [g for _, _, g in data])["f1"])
        f1_noref.append(pixel_scores([detect_without_reference(t) for _, t, _ in data],
                                     [g for _, _, g in data])["f1"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(levels, f1_ref, marker="o", label="Avec référence")
    ax.plot(levels, f1_noref, marker="s", label="Sans référence")
    ax.set_xlabel("Écart-type du bruit capteur")
    ax.set_ylabel("F1 (pixel)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Défauts : robustesse au bruit")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_defects_robustness.png"), dpi=130)
    plt.close(fig)
    return f1_ref, f1_noref


# ------------------------------- Démonstrations ------------------------------
def demo_motion(out_dir: str, n_frames=120):
    """Applique MOG2 + morphologie + boîtes + suivi, enregistre une vidéo annotée."""
    frames, _ = make_synthetic_video(n_frames, seed=0)
    det, tracker, annotated = MOG2Detector(), CentroidTracker(), []
    for i, f in enumerate(frames):
        m = clean_mask(det.apply(f), 3, 9, 80)
        if i < 10:                      # phase d'apprentissage du fond : on ignore les détections
            m[:] = 0
        boxes = find_boxes(m, 150)
        tracker.update(boxes)
        annotated.append(annotate_motion(f, m, boxes, tracker))
    ok = write_video(annotated, os.path.join(out_dir, "demo_mouvement.mp4"), fps=20)
    sel = [annotated[i] for i in (40, 65, 90, 110)]
    cv2.imwrite(os.path.join(out_dir, "demo_mouvement_apercu.png"), np.hstack(sel))
    print(f"[Mouvement] objets distincts suivis : {tracker.total_count}"
          f"{'  | vidéo : demo_mouvement.mp4' if ok else ''}")


def demo_defects(out_dir: str):
    """Figure pas à pas du pipeline de détection de défauts."""
    ref, test, gt = make_synthetic_part(seed=3)
    mask, steps = detect_with_reference(test, ref, return_steps=True)
    feats = characterize(mask, test)
    ann = annotate_defects(test, mask, feats)
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    items = [("1. Référence (pièce saine)", ref, "gray"), ("2. Pièce testée", test, "gray"),
             ("3. Vérité terrain", gt, "gray"),
             ("4. |Différence| corrigée (éclairage)", steps["diff"], "magma"),
             (f"5. Masque (seuil={steps['thr']:.1f}) + morphologie", mask, "gray"),
             ("6. Résultat annoté", bgr2rgb(ann), None)]
    for ax, (title, im, cmap) in zip(axs.ravel(), items):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_defects_pipeline.png"), dpi=130)
    plt.close(fig)
    cv2.imwrite(os.path.join(out_dir, "demo_defauts_annote.png"), ann)

    # méthode complémentaire : Canny + Hough
    edges, lines = detect_lines_hough(test)
    hough = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
    for (x1, y1, x2, y2) in lines:
        cv2.line(hough, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out_dir, "demo_hough.png"), np.hstack([cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), hough]))
    print_table(["Type", "Aire", "Circularité", "Allongement", "Contraste"],
                [[f["label"], round(f["area"]), f["circularity"], f["aspect"], round(f["contrast"], 1)] for f in feats],
                "MODULE B - Défauts détectés sur la pièce de démonstration")


# =============================================================================
# 7. INTERFACE EN LIGNE DE COMMANDE
# =============================================================================
def cmd_demo(args):
    out = ensure_dir(args.out)
    demo_motion(out)
    demo_defects(out)
    print(f"\nRésultats enregistrés dans : {os.path.abspath(out)}")


def cmd_evaluate(args):
    out = ensure_dir(args.out)
    report = {}
    report["motion"] = evaluate_motion(out)
    evaluate_motion_robustness(out)
    report["defects"] = evaluate_defects(out)
    evaluate_defects_robustness(out)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nTableaux (.csv), figures (.png) et report.json enregistrés dans : {os.path.abspath(out)}")


def cmd_motion(args):
    src = int(args.video) if str(args.video).isdigit() else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la source vidéo : {args.video}")
    det = make_detectors()[args.method]
    tracker = CentroidTracker()
    writer, n, t0 = None, 0, time.perf_counter()
    ensure_dir(os.path.dirname(os.path.abspath(args.out)))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.resize and frame.shape[1] > args.resize:
            s = args.resize / frame.shape[1]
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        m = clean_mask(det.apply(frame), 3, 9, args.min_area // 2)
        if n < args.warmup:             # phase d'apprentissage du fond : on ignore les détections
            m[:] = 0
        boxes = find_boxes(m, args.min_area)
        tracker.update(boxes)
        out = annotate_motion(frame, m, boxes, tracker)
        if writer is None:
            h, w = out.shape[:2]
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        writer.write(out)
        n += 1
        if args.show:
            cv2.imshow("Mouvement (q pour quitter)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    dt = max(time.perf_counter() - t0, 1e-9)
    print(f"{n} images traitées en {dt:.1f}s ({n / dt:.1f} FPS) | objets distincts : {tracker.total_count}"
          f" | vidéo : {args.out}")


def cmd_defects(args):
    ensure_dir(args.out)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    if os.path.isdir(args.image):
        paths = sorted(os.path.join(args.image, f) for f in os.listdir(args.image) if f.lower().endswith(exts))
    else:
        paths = [args.image]
    ref = cv2.imread(args.reference, cv2.IMREAD_UNCHANGED) if args.reference else None
    rows = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[!] Lecture impossible : {p}")
            continue
        if ref is not None:
            r = cv2.resize(ref, (img.shape[1], img.shape[0])) if ref.shape[:2] != img.shape[:2] else ref
            mask = detect_with_reference(img, r, k=args.k)
        else:
            mask = detect_without_reference(img, k=args.k)
        feats = characterize(mask, img)
        name = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(args.out, f"{name}_resultat.png"), annotate_defects(img, mask, feats))
        verdict = "NOK" if feats else "OK"
        rows.append([os.path.basename(p), verdict, len(feats), sum(f["area"] for f in feats)])
        print(f"{os.path.basename(p):30s} -> {verdict:3s} ({len(feats)} défaut(s))")
    if rows:
        save_csv(os.path.join(args.out, "resume_defauts.csv"), ["image", "verdict", "n_defauts", "aire_totale"], rows)
        print(f"Résultats dans : {os.path.abspath(args.out)}")


def build_parser():
    ap = argparse.ArgumentParser(description="Détection de mouvements et de défauts industriels par traitement d'images.")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("demo", help="Démonstration complète sur données synthétiques")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("evaluate", help="Comparaison, ablation, robustesse (tableaux + figures)")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("motion", help="Détection de mouvement sur une vidéo ou la webcam")
    p.add_argument("--video", required=True, help="chemin de la vidéo ou index webcam (0)")
    p.add_argument("--method", default="mog2", choices=list(MOTION_LABELS))
    p.add_argument("--min-area", type=int, default=300)
    p.add_argument("--resize", type=int, default=640, help="largeur max (0 = pas de redimensionnement)")
    p.add_argument("--warmup", type=int, default=10, help="images d'apprentissage du fond ignorées")
    p.add_argument("--out", default="results/mouvement.mp4")
    p.add_argument("--show", action="store_true")
    p.set_defaults(func=cmd_motion)

    p = sub.add_parser("defects", help="Détection de défauts sur une image ou un dossier")
    p.add_argument("--image", required=True, help="image ou dossier d'images")
    p.add_argument("--reference", default=None, help="image de la pièce saine (optionnel)")
    p.add_argument("--k", type=float, default=5.0, help="sensibilité du seuil (plus petit = plus sensible)")
    p.add_argument("--out", default="results/defauts")
    p.set_defaults(func=cmd_defects)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.cmd is None:
        args = ap.parse_args(["demo"])
    args.func(args)


if __name__ == "__main__":
    main()
