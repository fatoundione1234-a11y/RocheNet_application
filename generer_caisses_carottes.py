"""
Générateur de photos de caisses de carottes de sondage (DD) pour tester RocheNet-Carottes.

Produit, dans le dossier de sortie (par défaut donnees_carottes/) :
  photos_caisses/DD001_C01.jpg ...   photos de caisses (vue de dessus, carottes mouillées ou sèches)
  caisses.csv                         photo, hole_id, caisse, de, a, n_rangees, x0, y0, x1, y1 (recadrage)
  logs.csv                            log géologique "vrai" de chaque sondage (étiquettes)
  fractures_vraies.csv                position réelle de chaque cassure (pour évaluer la détection et le RQD)

Géologie simulée (type ceinture de roches vertes aurifère) :
  - profil d'altération supergène : saprolite oxydée en tête, zone de transition, roche fraîche ;
  - encaissant : basalte, gabbro, schiste, granodiorite ;
  - zones minéralisées : quartz filonien ou brèche hydrothermale (silicification + séricite,
    sulfures 2-8 %, veines nombreuses) avec un halo séricite-carbonate ; rarement des sulfures massifs.

Usage :
  python generer_caisses_carottes.py                       # 4 sondages de 50 m, NQ, carottes mouillées
  python generer_caisses_carottes.py --sondages 6 --profondeur 80 --diametre HQ --sec
  python generer_caisses_carottes.py --ecraser             # remplace un dossier existant
  python generer_caisses_carottes.py --orientee --ecraser  # + fractures orientees (alpha/beta)

Option --orientee (carotte orientee, ligne BOH tournee vers l'appareil photo) :
  - chaque fracture naturelle est un plan reel (familles --familles + part aleatoire) ;
    sa trace sur la photo est la vraie sinusoide donnee par alpha et beta ;
  - ligne d'orientation BOH rouge (fleches vers le fond du trou) sur la roche competente ;
  - fractures_vraies.csv recoit : type, famille, pendage_vrai, dir_pendage_vraie, alpha_vrai,
    beta_vrai, mesurable ;  deviation.csv : deviation de chaque sondage ;
  - donnees_structurales/<site>/ recoit mesures_structurales.csv (alpha/beta "mesures" avec bruit)
    et deviation.csv, et le site est enregistre : sites.traiter_site("SYNTH").
  Sans --orientee, le comportement est strictement identique a la version precedente.

Option --souterrain (avec --orientee) : programme souterrain en eventail depuis une chambre.
  Sondages UG001..., inclinaisons reparties de --inc_haut (remontant) a --inc_bas (descendant),
  convention "negatif_vers_bas" (-40 = descend, +60 = remonte), roche fraiche des la tete
  (pas de saprolite). Site par defaut : SYNTH_UG.
  python generer_caisses_carottes.py --orientee --souterrain --sortie donnees_carottes_ug

Ces images restent synthétiques : elles servent à tester la chaîne de traitement,
pas à entraîner un modèle destiné à de vraies carottes.
"""
import argparse
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PX_PAR_MM = 1.4                     # résolution de la photo (≈ 0,71 mm/pixel)
DIAMETRES_MM = {"NQ": 47.6, "HQ": 63.5, "PQ": 85.0}
M_PAR_RANGEE = 1.0                  # longueur de carotte par rangée de caisse
RUN_M = 1.5                         # longueur d'une passe de forage (une cale tous les 1,5 m)

LITHOS = {
    "granodiorite": dict(type="grenu", grain=6, mineraux=[((215, 205, 195), .38), ((236, 226, 214), .20),
                                                          ((186, 180, 175), .20), ((42, 42, 40), .22)]),
    "gabbro": dict(type="grenu", grain=5, mineraux=[((150, 150, 145), .45), ((38, 43, 38), .40), ((70, 82, 64), .15)]),
    "basalte": dict(type="fin", base=(62, 68, 64), var=14, vesicules=0.35),
    "schiste": dict(type="folie", couleurs=[(118, 128, 112), (152, 160, 142), (90, 98, 88)], periode=5.0),
    "quartz_filonien": dict(type="quartz"),
    "breche_hydrothermale": dict(type="breche"),
    "saprolite": dict(type="saprolite"),
    "minerai_sulfure": dict(type="sulfure"),
}
FRACTURES_PAR_M = {"saprolite": 7, "schiste": 4, "breche_hydrothermale": 3, "quartz_filonien": 3,
                   "basalte": 2, "gabbro": 1.5, "granodiorite": 1, "minerai_sulfure": 2}
TEINTES_ALT = {"chlorite": (0.93, 1.03, 0.94), "sericite": (1.08, 1.06, 0.92), "carbonate": (1.06, 1.0, 0.90),
               "hematite": (1.18, 0.82, 0.78), "argileuse": (1.05, 1.03, 1.0), "potassique": (1.15, 0.95, 0.92),
               "epidote": (0.95, 1.10, 0.80)}


def ecrire_texte(img, texte, org, police, echelle, couleur, epaisseur, ligne=cv2.LINE_8):
    """cv2.putText compatible OpenCV 4 et 5 (OpenCV 5 refuse les images float32)."""
    try:
        cv2.putText(img, texte, org, police, echelle, couleur, epaisseur, ligne)
    except cv2.error:
        masque = np.zeros(img.shape[:2], np.uint8)
        cv2.putText(masque, texte, org, police, echelle, 255, epaisseur, ligne)
        a = (masque.astype(np.float32) / 255)[..., None]
        img[:] = img * (1 - a) + np.array(couleur, np.float32) * a


# ------------------------------------------------------------------ outils
def bruit(rng, h, w, sigma):
    n = rng.standard_normal((h, w)).astype(np.float32)
    if sigma > 0:
        n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6)


def grain_photo(rng, h, w, amp):
    return (rng.standard_normal((h, w, 1)) * amp).astype(np.float32)


# ------------------------------------------------------------------ textures de roches
def tex_grenu(rng, h, w, p):
    n = max(4, int(h * w / p["grain"] ** 2))
    pts = np.column_stack([rng.uniform(0, w, n), rng.uniform(0, h, n)])
    yy, xx = np.mgrid[0:h, 0:w]
    _, lab = cKDTree(pts).query(np.column_stack([xx.ravel(), yy.ravel()]))
    lab = lab.reshape(h, w)
    cols = np.array([c for c, _ in p["mineraux"]], np.float32)
    prob = np.array([q for _, q in p["mineraux"]]); prob /= prob.sum()
    col_grain = cols[rng.choice(len(cols), size=n, p=prob)] * rng.uniform(0.88, 1.12, (n, 1)).astype(np.float32)
    img = col_grain[lab]
    bord = np.zeros((h, w), bool)
    bord[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    bord[1:, :] |= lab[1:, :] != lab[:-1, :]
    img[bord] *= 0.82
    return img + grain_photo(rng, h, w, 4)


def tex_fin(rng, h, w, p):
    img = np.array(p["base"], np.float32) + (bruit(rng, h, w, 0.8) * p["var"] * 0.6
                                             + bruit(rng, h, w, 6) * p["var"] * 0.5)[..., None]
    img = np.ascontiguousarray(img, np.float32)
    for _ in range(int(h * w / 3000)):                       # lattes de plagioclase
        x, y, L, a = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(3, 9)), rng.uniform(0, np.pi)
        cv2.line(img, (x, y), (int(x + L * np.cos(a)), int(y + L * np.sin(a))), (150, 152, 148), 1)
    if rng.random() < p["vesicules"]:                         # vésicules / amygdales
        for _ in range(int(h * w / 2500)):
            x, y, r = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(2, 6))
            plein = (210, 212, 205) if rng.random() < 0.5 else (25, 27, 26)
            cv2.circle(img, (x, y), r, plein, -1)
            cv2.circle(img, (x, y), r, (110, 118, 108), 1)
    return img


def tex_folie(rng, h, w, p):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.deg2rad(rng.uniform(30, 70)) * rng.choice([-1, 1])   # angle foliation / axe de carotte
    u = xx * np.cos(ang) + yy * np.sin(ang) + bruit(rng, h, w, 10) * 6
    t = np.sin(u / p["periode"]) + 0.5 * np.sin(u / (p["periode"] * 0.37) + 1.3)
    t = ((t - t.min()) / (t.max() - t.min() + 1e-6))[..., None]
    c = np.array(p["couleurs"], np.float32)
    img = c[0] * (1 - t) + c[1] * t
    img[bruit(rng, h, w, 1.5) > 1.6] = c[2]
    mica = bruit(rng, h, w, 0.7) > 2.2
    img[mica] = img[mica] * 0.6 + np.array([235, 235, 225], np.float32) * 0.4
    img = np.ascontiguousarray(img, np.float32)
    if rng.random() < 0.3:                                    # grenats
        for _ in range(int(h * w / 4000)):
            cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(2, 4)), (125, 42, 40), -1)
    return img + grain_photo(rng, h, w, 4)


def tex_quartz(rng, h, w, p):
    img = np.array([228, 226, 220], np.float32) + (bruit(rng, h, w, 5) * 10)[..., None]
    gris = bruit(rng, h, w, 8) > 0.8
    img[gris] = img[gris] * 0.72 + np.array([150, 152, 156], np.float32) * 0.28   # quartz translucide
    septa = bruit(rng, h, w, 3) > 2.0
    img[septa] = np.array([80, 88, 80], np.float32)                                # lambeaux d'encaissant
    return img + grain_photo(rng, h, w, 3)


def tex_breche(rng, h, w, p):
    img = np.ascontiguousarray(np.array([200, 195, 185], np.float32) + (bruit(rng, h, w, 1) * 8)[..., None])
    clastes = [(60, 66, 60), (92, 96, 88), (140, 130, 115), (45, 45, 45)]
    for _ in range(int(h * w / 900)):
        cx, cy, r, k = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(4, 18), int(rng.integers(4, 7))
        angs = np.sort(rng.uniform(0, 2 * np.pi, k))
        rr = r * rng.uniform(0.6, 1.0, k)
        pts = np.stack([cx + rr * np.cos(angs), cy + rr * np.sin(angs)], 1).astype(np.int32)
        col = (np.array(clastes[rng.integers(len(clastes))], np.float32) * rng.uniform(0.85, 1.15)).tolist()
        cv2.fillPoly(img, [pts], col)
    return img + grain_photo(rng, h, w, 4)


def tex_saprolite(rng, h, w, p):
    c1, c2, c3 = (np.array(c, np.float32) for c in [(196, 140, 85), (226, 202, 162), (150, 85, 50)])
    img = c1 + (c2 - c1) * np.clip(0.5 + 0.35 * bruit(rng, h, w, 12), 0, 1)[..., None]
    tache = bruit(rng, h, w, 4) > 1.0
    img[tache] = img[tache] * 0.5 + c3 * 0.5
    return img + grain_photo(rng, h, w, 5)


def tex_sulfure(rng, h, w, p):
    img = np.array([190, 165, 85], np.float32) + (bruit(rng, h, w, 1) * 12)[..., None]
    img[bruit(rng, h, w, 6) > 0.6] = np.array([110, 108, 105], np.float32)    # galène / sphalérite
    img[bruit(rng, h, w, 6) < -1.0] = np.array([200, 198, 190], np.float32)   # gangue de quartz
    img[bruit(rng, h, w, 0.7) > 2.0] = np.array([250, 236, 170], np.float32)  # reflets métalliques
    return img + grain_photo(rng, h, w, 3)


TEXTURES = {"grenu": tex_grenu, "fin": tex_fin, "folie": tex_folie, "quartz": tex_quartz,
            "breche": tex_breche, "saprolite": tex_saprolite, "sulfure": tex_sulfure}


# ------------------------------------------------------------------ altération, oxydation, veines, sulfures
def appliquer_alteration(img, alts, rng):
    h, w = img.shape[:2]
    for a in alts:
        if a == "silicification":
            img = img * 0.7 + np.array([225, 223, 218], np.float32) * 0.3
        elif a == "albite":
            img = img * 0.8 + 240 * 0.2
        elif a in TEINTES_ALT:
            img = img * np.array(TEINTES_ALT[a], np.float32)
        if a == "carbonate":
            m = bruit(rng, h, w, 2) > 1.4
            img[m] = img[m] * 0.4 + np.array([215, 195, 160], np.float32) * 0.6
        if a == "sericite":
            m = bruit(rng, h, w, 0.8) > 1.8
            img[m] = img[m] * 0.6 + np.array([230, 225, 180], np.float32) * 0.4
    return img


def appliquer_oxydation(img, ox, rng):
    h, w = img.shape[:2]
    rouille = np.array([175, 108, 55], np.float32)
    if ox == "oxyde":
        t = np.clip(0.55 + 0.25 * bruit(rng, h, w, 8), 0, 1)[..., None]
        img = img * (1 - t) + rouille * t
    elif ox == "transition":
        m = bruit(rng, h, w, 6) > 0.9
        img[m] = img[m] * 0.5 + rouille * 0.5
    return img


def dessiner_veines(img, n, rng, avec_sulfures):
    h, w = img.shape[:2]
    for _ in range(n):
        x = rng.uniform(0, w)
        a = np.deg2rad(rng.uniform(20, 80)) * rng.choice([-1, 1])
        p1, p2 = (int(x), 0), (int(x + h / np.tan(a)), h - 1)
        ep = int(rng.integers(2, 8))
        cv2.line(img, p1, p2, (170, 168, 160), ep + 2)
        cv2.line(img, p1, p2, (236, 234, 228), ep)
        if avec_sulfures:
            for t in rng.uniform(0, 1, int(rng.integers(1, 5))):
                px, py = int(p1[0] + t * (p2[0] - p1[0])), int(t * (h - 1))
                cv2.rectangle(img, (px, py), (px + 3, py + 3), (205, 175, 80), -1)


def dessiner_sulfures(img, pct, rng):
    h, w = img.shape[:2]
    cible, s = pct / 100 * h * w, 0.0
    while s < cible:
        x, y, t = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(2, 6))
        cv2.rectangle(img, (x, y), (x + t, y + t), (200, 172, 78), -1)                       # pyrite
        cv2.rectangle(img, (x, y), (x + max(1, t // 3), y + max(1, t // 3)), (250, 236, 165), -1)
        s += (t + 1) ** 2


def ombrage_cylindre(h, humide):
    n = np.linspace(-1, 1, h)
    z = np.sqrt(np.clip(1 - n ** 2, 0, 1))
    diff = 0.30 + 0.70 * z ** 0.7
    spec = np.exp(-((n + 0.35) / 0.10) ** 2) * (0.45 if humide else 0.10)
    return diff.astype(np.float32), spec.astype(np.float32)


# ------------------------------------------------------------------ rangée et caisse
def dessiner_ligne_boh(band, xa, xb, h):
    """Ligne d'orientation BOH (rouge, au sommet visible de la carotte) avec fleches vers le fond."""
    yc = (h - 1) // 2
    cv2.line(band, (int(xa), yc), (int(xb) - 1, yc), (190, 25, 25), 2, cv2.LINE_AA)
    for x in range(int(xa) + 60, int(xb) - 10, 250):
        cv2.line(band, (x - 9, yc - 6), (x, yc), (190, 25, 25), 2, cv2.LINE_AA)
        cv2.line(band, (x - 9, yc + 6), (x, yc), (190, 25, 25), 2, cv2.LINE_AA)


def dessiner_trace_plan(band, x, alpha, beta, ep):
    """Trace d'un plan sur la moitie visible de la carotte (ligne BOH face a l'appareil).
    psi : angle horaire (vu vers le fond du trou) depuis la ligne BOH ; colonne = axe de carotte."""
    h = band.shape[0]
    R = (h - 1) / 2
    psi = np.radians(np.linspace(-88, 88, 60))
    cot = 1 / np.tan(np.radians(max(alpha, 4.0)))
    cols = x + R * cot * np.cos(psi - np.radians(beta))
    rows = R + R * np.sin(psi)
    pts = np.stack([cols, rows], 1).round().astype(np.int32)
    cv2.polylines(band, [pts], False, (22, 20, 17), ep, cv2.LINE_AA)


def rendre_rangee(rng, log, d0, d1, L_px, h, humide, fond, orienteur=None):
    band = np.zeros((h, L_px, 3), np.float32)
    prof = d0 + (np.arange(L_px) + 0.5) / L_px * (d1 - d0)
    fractures, vides, segs, details = [], [], [], []
    for _, iv in log[(log.a > d0) & (log.de < d1)].iterrows():
        idx = np.where((prof >= iv.de) & (prof < iv.a))[0]
        if len(idx) == 0:
            continue
        xa, xb = idx[0], idx[-1] + 1
        w = xb - xa
        seg = TEXTURES[LITHOS[iv.litho]["type"]](rng, h, w, LITHOS[iv.litho]).astype(np.float32)
        seg = appliquer_alteration(seg, [] if iv.alteration == "aucune" else iv.alteration.split(";"), rng)
        seg = np.ascontiguousarray(appliquer_oxydation(seg, iv.oxydation, rng), np.float32)
        Lm = w / L_px * (d1 - d0)
        dessiner_veines(seg, int(rng.poisson(iv.veines_m * Lm)), rng, iv.sulf_pct > 1.5)
        if iv.litho != "minerai_sulfure":
            dessiner_sulfures(seg, iv.sulf_pct, rng)
        band[:, xa:xb] = seg
        segs.append((xa, xb, iv.litho))
        fractures += list(rng.uniform(xa, xb, int(rng.poisson(FRACTURES_PAR_M[iv.litho] * Lm))))
        if iv.litho == "saprolite":                                   # carotte en morceaux
            for _ in range(int(rng.poisson(1.5 * Lm))):
                x = int(rng.uniform(xa, xb)); vides.append((x, x + int(rng.integers(6, 20))))
    diff, spec = ombrage_cylindre(h, humide)
    band *= diff[:, None, None]
    if humide:                                                        # carotte mouillée : couleurs saturées
        g = band.mean(-1, keepdims=True)
        band = (g + (band - g) * 1.25) * 0.88
    band += spec[:, None, None] * 255
    if orienteur is None:
        for x in fractures:
            dx = int(rng.uniform(-0.6, 0.6) * h)
            cv2.line(band, (int(x), 0), (int(x) + dx, h - 1), (22, 20, 17), int(rng.integers(2, 4)))
    else:
        for xa, xb, lit in segs:
            if lit != "saprolite":                                    # carotte non orientable en saprolite
                dessiner_ligne_boh(band, xa, xb, h)
        for x in fractures:
            lit = next((l for xa, xb, l in segs if xa <= x < xb), segs[-1][2])
            p = d0 + float(x) / L_px * (d1 - d0)
            f = orienteur(p)
            dessiner_trace_plan(band, x, f["alpha_vrai"], f["beta_vrai"], int(rng.integers(2, 4)))
            details.append(dict(profondeur=round(p, 3), type="fracture_naturelle", litho=lit,
                                mesurable=lit != "saprolite", **f))
    for xa, xb in vides:
        band[:, max(0, xa):min(L_px, xb)] = fond
    cassures = [d0 + float(x) / L_px * (d1 - d0) for x in fractures]
    cassures += [d0 + (xa + xb) / 2 / L_px * (d1 - d0) for xa, xb in vides]
    if orienteur is not None:
        details += [dict(profondeur=round(d0 + (xa + xb) / 2 / L_px * (d1 - d0), 3), type="rupture_saprolite",
                         litho="saprolite", mesurable=False) for xa, xb in vides]
    return band, cassures, details


def bois(rng, H, W):
    yy = np.arange(H, dtype=np.float32)[:, None]
    veine = np.sin(yy / 3.0 + bruit(rng, H, W, 25) * 2.5) * 0.5 + bruit(rng, H, W, 2) * 0.3
    return np.array([168, 128, 84], np.float32) * (1 + 0.06 * veine[..., None])


def effets_photo(rng, img):
    H, W = img.shape[:2]
    gx, gy = np.linspace(-1, 1, W)[None, :], np.linspace(-1, 1, H)[:, None]
    eclairage = 1 + 0.08 * rng.uniform(-1, 1) * gx + 0.06 * rng.uniform(-1, 1) * gy - 0.06 * (gx ** 2 + gy ** 2)
    img = img * eclairage[..., None] * np.array([rng.uniform(.95, 1.05), 1, rng.uniform(.93, 1.06)], np.float32)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.6) + rng.standard_normal(img.shape).astype(np.float32) * 2.5
    d = 0.006 * W
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(src, src + rng.uniform(-d, d, (4, 2)).astype(np.float32))
    img = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(img, 0, 255).astype(np.uint8)


def rendre_caisse(rng, log, hole, num, de, a, n_rangees, diam_px, humide, orienteur=None):
    L_px = int(M_PAR_RANGEE * 1000 * PX_PAR_MM)
    canal, sep, marge, etiq = diam_px + 14, 14, 40, 90
    W = L_px + 2 * marge
    H = etiq + 2 * marge + n_rangees * canal + (n_rangees - 1) * sep
    img = bois(rng, H, W)
    cassures, details = [], []
    for r in range(n_rangees):
        d0, d1 = de + r * M_PAR_RANGEE, min(a, de + (r + 1) * M_PAR_RANGEE)
        y = etiq + marge + r * (canal + sep)
        img[y:y + canal, marge:marge + L_px] *= 0.55                      # fond du canal
        img[y - 2:y, marge:marge + L_px] *= 1.15                          # arête éclairée du séparateur
        fond = img[y + 2, marge + 5].copy()
        if d0 >= a:
            continue
        Lr = int(round((d1 - d0) / M_PAR_RANGEE * L_px))
        band, cr, det = rendre_rangee(rng, log, d0, d1, Lr, diam_px, humide, fond, orienteur)
        img[y + 7:y + 7 + diam_px, marge:marge + Lr] = band
        cassures += cr
        details += det
        for k in range(int(math.ceil(d0 / RUN_M)), int(d1 // RUN_M) + 1):  # cales de profondeur
            dk = k * RUN_M
            if d0 < dk < d1:
                x = marge + int((dk - d0) / M_PAR_RANGEE * L_px)
                cv2.rectangle(img, (x - 16, y + 7), (x + 16, y + 7 + diam_px), (235, 190, 40), -1)   # cale jaune
                ecrire_texte(img, f"{dk:.1f}", (x - 15, y + 7 + diam_px // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.33, (10, 10, 10), 1, cv2.LINE_AA)
    cv2.rectangle(img, (marge, 15), (marge + 560, 75), (245, 245, 240), -1)       # étiquette
    ecrire_texte(img, f"{hole}   BOX {num:02d}   {de:.2f} - {a:.2f} m", (marge + 14, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    x0 = W - marge - 5 * 140                                                       # règle de 50 cm
    for i in range(5):
        cv2.rectangle(img, (x0 + i * 140, 35), (x0 + (i + 1) * 140, 55), (20, 20, 20) if i % 2 == 0 else (240, 240, 240), -1)
    ecrire_texte(img, "0        10        20        30        40        50 cm", (x0 - 4, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    recadrage = (marge // 2, etiq + marge // 2, W - marge // 2, H - marge // 2)
    return effets_photo(rng, img), recadrage, cassures, details


# ------------------------------------------------------------------ log géologique
def generer_log(rng, hole, prof, souterrain=False):
    pas = 0.1
    n = int(round(prof / pas))
    z = np.arange(n) * pas
    litho, alt, ox = np.empty(n, object), np.empty(n, object), np.empty(n, object)
    sulf, vein = np.zeros(n), np.zeros(n)
    hotes, i, prec = ["basalte", "gabbro", "schiste", "granodiorite"], 0, None
    while i < n:
        L = int(rng.uniform(3, 15) / pas)
        lit = str(rng.choice([h for h in hotes if h != prec])); prec = lit
        a_ = []
        if lit in ("basalte", "gabbro") and rng.random() < 0.7:
            a_.append("chlorite")
        if lit == "granodiorite" and rng.random() < 0.3:
            a_.append("potassique")
        litho[i:i + L], alt[i:i + L] = lit, ";".join(a_)
        sulf[i:i + L], vein[i:i + L] = round(rng.uniform(0, 0.5), 1), round(rng.uniform(0, 1.5), 1)
        i += L
    sap = rng.uniform(5, 12); trans = sap + rng.uniform(2, 5)
    if souterrain:                                         # sous terre : roche fraiche des la tete
        sap, trans = -1.0, -1.0
    zones = []                                                                    # zones minéralisées
    bas, haut = min(trans + 2, prof - 3), prof - 2          # sondages courts : on reste dans le trou
    for _ in range(int(rng.integers(1, 4)) if haut > bas else 0):
        c, L, Hh = rng.uniform(bas, haut), rng.uniform(0.5, 3.0), rng.uniform(1, 3)
        lit_c = "minerai_sulfure" if rng.random() < 0.12 else str(rng.choice(["quartz_filonien", "breche_hydrothermale"]))
        zones.append((c, L, Hh, lit_c))
    for c, L, Hh, _ in zones:                                                     # halos d'abord...
        halo = np.abs(z - c) < L / 2 + Hh
        alt[halo], sulf[halo], vein[halo] = "sericite;carbonate", round(rng.uniform(0.5, 2), 1), round(rng.uniform(2, 5), 1)
    for c, L, Hh, lit_c in zones:                                                 # ...puis cœurs minéralisés
        coeur = np.abs(z - c) < L / 2
        litho[coeur] = lit_c
        alt[coeur] = "silicification;sericite" + (";carbonate" if rng.random() < 0.5 else "")
        sulf[coeur] = round(rng.uniform(40, 70) if lit_c == "minerai_sulfure" else rng.uniform(2, 8), 1)
        vein[coeur] = 0 if lit_c == "minerai_sulfure" else round(rng.uniform(6, 15), 1)
    s = z < sap
    litho[s], alt[s], sulf[s], vein[s] = "saprolite", "argileuse", 0, round(rng.uniform(0, 1), 1)
    ox[:] = "frais"; ox[z < trans] = "transition"; ox[s] = "oxyde"
    sulf[ox == "transition"] = np.round(sulf[ox == "transition"] * 0.5, 1)
    cle = lambda k: (litho[k], alt[k], ox[k], sulf[k], vein[k])
    lignes, s0 = [], 0
    for k in range(1, n + 1):
        if k == n or cle(k) != cle(s0):
            lignes.append(dict(hole_id=hole, de=round(s0 * pas, 2), a=round(min(prof, k * pas), 2), litho=litho[s0],
                               alteration=alt[s0] or "aucune", sulf_pct=float(sulf[s0]), veines_m=float(vein[s0]),
                               oxydation=ox[s0]))
            s0 = k
    return pd.DataFrame(lignes)


# ------------------------------------------------------------------ fractures orientees (--orientee)
def lire_familles(texte):
    """'80/280/40/0.5,25/150/40/0.27' -> [(pendage, direction, K_Fisher, poids), ...]"""
    fam = []
    for bloc in texte.split(","):
        p, d, k, w = (float(v) for v in bloc.split("/"))
        fam.append((p, d, k, w))
    return fam


def generer_deviation(rng, hole, prof, azimut, inclinaison, signe=False):
    """Deviation reguliere : l'azimut tourne et le trou s'aplatit un peu avec la profondeur.
    signe=False : surface, tous les trous descendent (le signe de inclinaison est ignore).
    signe=True  : souterrain, inclinaison en convention negatif_vers_bas (+ = remontant).
    Sortie toujours en convention negatif_vers_bas."""
    az0 = azimut + rng.uniform(-8, 8)
    pl0 = (abs(inclinaison) if not signe else -inclinaison) + rng.uniform(-3, 3)   # plongement signe
    da, di = rng.uniform(0.02, 0.08), rng.uniform(0.01, 0.05)
    p = np.unique(np.append(np.arange(0, prof, 25.0), prof))
    pl = pl0 - np.sign(pl0) * di * p
    return pd.DataFrame({"HoleID": hole, "Profondeur": p, "Azimut": ((az0 + da * p) % 360).round(1),
                         "Inclinaison": (-pl).round(1), "Type_azimut": "VRAI", "Annee": 2026})


class Orienteur:
    """Tire l'orientation d'une fracture et calcule alpha/beta dans le sondage.
    L'echantillonnage par le sondage (biais de Terzaghi) est simule : un plan est
    retenu avec une probabilite proportionnelle a sin(alpha)."""

    def __init__(self, rng, familles, part_aleatoire, dev):
        import orientation_structurale as os_
        self.os_, self.rng, self.dev = os_, rng, dev
        self.familles, self.part = familles, part_aleatoire
        w = np.array([f[3] for f in familles], float)
        self.poids = w / w.sum()

    def _tirer_plan(self):
        if self.rng.random() < self.part:
            pend = np.degrees(np.arccos(self.rng.random()))          # orientation uniforme
            return 0, pend, self.rng.uniform(0, 360)
        j = int(self.rng.choice(len(self.familles), p=self.poids))
        p, d, k, _ = self.familles[j]
        pe, di = self.os_._tirage_fisher(p, d, k, 1, self.rng)
        return j + 1, float(pe[0]), float(di[0])

    def __call__(self, prof):
        az, inc = self.os_.interpoler_deviation(self.dev, [prof], "negatif_vers_bas")   # -> plongement
        for _ in range(50):
            fam, pend, dirp = self._tirer_plan()
            al, be = self.os_.plan_vers_alpha_beta(pend, dirp, az, inc, convention="positif_vers_bas")
            if self.rng.random() < np.sin(np.radians(al[0])):
                break
        return dict(famille=fam, pendage_vrai=round(pend, 1), dir_pendage_vraie=round(dirp, 1),
                    alpha_vrai=round(float(al[0]), 1), beta_vrai=round(float(be[0]), 1))


def exporter_structural(fract, devs, site, bruit_mesure, rng):
    """Mesures 'geologue' (alpha/beta + bruit) au format du module sites.py."""
    import sites
    sites.initialiser()
    sites.ajouter_site(site, reference="BOH", beta_vers="bas", beta_sens="horaire",
                       declinaison_defaut=0.0, inclinaison="negatif_vers_bas",
                       commentaire="Caisses synthetiques (generer_caisses_carottes.py)")
    m = fract[fract["mesurable"].fillna(False).astype(bool)].copy()
    mes = pd.DataFrame({"HoleID": m["hole_id"], "Profondeur": m["profondeur"],
                        "Alpha": np.clip(m["alpha_vrai"] + rng.normal(0, bruit_mesure, len(m)), 0.5, 90).round(0),
                        "Beta": ((m["beta_vrai"] + rng.normal(0, bruit_mesure, len(m))) % 360).round(0),
                        "Type": "Joint", "Famille_vraie": m["famille"], "Photo": m["photo"]})
    dossier = sites.DOSSIER_DONNEES / site.upper()
    mes.to_csv(dossier / "mesures_structurales.csv", sep=";", decimal=",", index=False)
    pd.concat(devs).to_csv(dossier / "deviation.csv", sep=";", decimal=",", index=False)
    print(f"{len(mes)} mesures alpha/beta ecrites dans {dossier} -> sites.traiter_site('{site.upper()}')")


# ------------------------------------------------------------------ programme principal
def main():
    ap = argparse.ArgumentParser(description="Génère des photos de caisses de carottes synthétiques.")
    ap.add_argument("--sortie", default="donnees_carottes")
    ap.add_argument("--sondages", type=int, default=4)
    ap.add_argument("--profondeur", type=float, default=50.0, help="profondeur de chaque sondage (m)")
    ap.add_argument("--diametre", default="NQ", choices=list(DIAMETRES_MM))
    ap.add_argument("--rangees", type=int, default=5, help="rangées par caisse")
    ap.add_argument("--sec", action="store_true", help="carottes sèches (par défaut : mouillées)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ecraser", action="store_true", help="supprime le dossier de sortie s'il existe")
    ap.add_argument("--orientee", action="store_true", help="fractures orientees (alpha/beta) + ligne BOH")
    ap.add_argument("--familles", default="80/280/40/0.5,25/150/40/0.27,60/330/40/0.23",
                    help="familles : pendage/direction/K_Fisher/poids, separees par des virgules")
    ap.add_argument("--part_aleatoire", type=float, default=0.10, help="part de fractures sans famille")
    ap.add_argument("--azimut", type=float, default=100.0, help="azimut moyen des sondages (deg)")
    ap.add_argument("--inclinaison", type=float, default=-55.0, help="inclinaison moyenne (deg, negatif = vers le bas)")
    ap.add_argument("--bruit_mesure", type=float, default=2.0, help="erreur de mesure alpha/beta (deg)")
    ap.add_argument("--site", default=None, help="site pour donnees_structurales/ (defaut SYNTH ou SYNTH_UG)")
    ap.add_argument("--souterrain", action="store_true", help="eventail souterrain avec sondages remontants")
    ap.add_argument("--inc_haut", type=float, default=60.0, help="inclinaison du trou le plus remontant (+)")
    ap.add_argument("--inc_bas", type=float, default=-40.0, help="inclinaison du trou le plus descendant (-)")
    args = ap.parse_args()
    if args.souterrain and not args.orientee:
        raise SystemExit("--souterrain s'utilise avec --orientee")
    if args.site is None:
        args.site = "SYNTH_UG" if args.souterrain else "SYNTH"

    out = Path(args.sortie)
    if out.exists():
        if not args.ecraser:
            raise SystemExit(f"Le dossier {out} existe déjà (anciennes données / tuiles). "
                             f"Relancez avec --ecraser pour le remplacer.")
        shutil.rmtree(out)
    photos = out / "photos_caisses"
    photos.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    diam_px = int(round(DIAMETRES_MM[args.diametre] * PX_PAR_MM))
    m_caisse = args.rangees * M_PAR_RANGEE
    prof = math.ceil(args.profondeur / m_caisse) * m_caisse          # caisses toujours pleines

    logs, caisses, fractures, devs = [], [], [], []
    rng_o = np.random.default_rng(args.seed + 1000) if args.orientee else None   # tirages d'orientation
    familles = lire_familles(args.familles) if args.orientee else None
    for h in range(1, args.sondages + 1):
        trou = f"UG{h:03d}" if args.souterrain else f"DD{h:03d}"
        log = generer_log(rng, trou, prof, args.souterrain)
        logs.append(log)
        orienteur = None
        if args.orientee:
            if args.souterrain:                       # eventail : du plus remontant au plus descendant
                incs = np.linspace(args.inc_haut, args.inc_bas, args.sondages)
                dev = generer_deviation(rng_o, trou, prof, args.azimut, incs[h - 1], signe=True)
            else:
                dev = generer_deviation(rng_o, trou, prof, args.azimut, args.inclinaison)
            devs.append(dev)
            orienteur = Orienteur(rng_o, familles, args.part_aleatoire, dev)
        for b, de in enumerate(np.arange(0, prof, m_caisse)):
            a = de + m_caisse
            img, (x0, y0, x1, y1), cassures, details = rendre_caisse(rng, log, trou, b + 1, de, a, args.rangees,
                                                                     diam_px, not args.sec, orienteur)
            if orienteur is None:
                fractures += [dict(hole_id=trou, photo=f"{trou}_C{b + 1:02d}.jpg", profondeur=round(p, 3))
                              for p in sorted(cassures)]
            else:
                fractures += [dict(hole_id=trou, photo=f"{trou}_C{b + 1:02d}.jpg", **d)
                              for d in sorted(details, key=lambda d: d["profondeur"])]
            nom = f"{trou}_C{b + 1:02d}.jpg"
            cv2.imwrite(str(photos / nom), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            caisses.append(dict(photo=nom, hole_id=trou, caisse=b + 1, de=round(de, 2), a=round(a, 2),
                                n_rangees=args.rangees, x0=x0, y0=y0, x1=x1, y1=y1))
        print(f"{trou} : {prof:.0f} m, {int(prof / m_caisse)} caisses, {len(log)} intervalles loggés")
    pd.concat(logs).to_csv(out / "logs.csv", index=False)
    pd.DataFrame(caisses).to_csv(out / "caisses.csv", index=False)
    pd.DataFrame(fractures).to_csv(out / "fractures_vraies.csv", index=False)   # vérité terrain pour évaluer le RQD
    if args.orientee:
        pd.concat(devs).to_csv(out / "deviation.csv", index=False)
        exporter_structural(pd.DataFrame(fractures), devs, args.site, args.bruit_mesure, rng_o)
    print(f"\n{len(caisses)} photos dans {photos}\nFichiers : {out / 'caisses.csv'}, {out / 'logs.csv'}")
    print("Ouvrez maintenant RocheNet_Carottes_sondages.ipynb : il utilisera ces données (mode démo désactivé).")


if __name__ == "__main__":
    main()
