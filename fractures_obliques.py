"""
Détection des fractures (y compris obliques) sur les photos de caisses de carottes,
et évaluation de la détection et du RQD quand la vérité terrain est connue.

Utilisation dans RocheNet_Carottes_sondages.ipynb, après la cellule de la section 4 :
    from fractures_obliques import detecter_fractures, evaluer_fractures
La nouvelle fonction remplace l'ancienne (même nom, mêmes arguments, même résultat :
liste triée des profondeurs des fractures, en mètres).
"""
import numpy as np
import cv2


def _masque_sombre(band, contraste_abs=25.0, contraste_rel=0.35):
    """Pixels nettement plus sombres que leur voisinage (fractures, joints ouverts, vides)."""
    g = band.astype(np.float32)
    fond = cv2.medianBlur(band, 31).astype(np.float32)      # médiane : le trait sombre n'abaisse pas le fond
    return ((fond - g) > np.maximum(contraste_abs, contraste_rel * fond)).astype(np.uint8)


def detecter_fractures(img, rangees, de, m_par_px, marge_rel=0.25, continuite_min=0.7,
                       angle_max_deg=45, fusion_px=10, contraste_abs=25.0, contraste_rel=0.35):
    """
    Cherche, dans chaque rangée, des traits sombres rectilignes qui traversent toute la
    carotte, quel que soit leur angle par rapport à l'axe (jusqu'à angle_max_deg de la normale).

    img       : photo RVB de la caisse (déjà recadrée)
    rangees   : liste (y0, y1, x0, x1) renvoyée par detecter_rangees
    de        : profondeur de début de la caisse (m)
    m_par_px  : mètres par pixel le long de la carotte
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    tan_max = np.tan(np.deg2rad(angle_max_deg))
    fractures, cum = [], 0
    for (y0, y1, x0, x1) in rangees:
        m = int((y1 - y0) * marge_rel)               # on évite les bords sombres du cylindre
        band = gray[y0 + m:y1 - m, x0:x1]
        hc, w = band.shape
        if hc < 8 or w < 8:
            cum += x1 - x0
            continue
        mask = _masque_sombre(band, contraste_abs, contraste_rel)
        lignes = cv2.HoughLinesP(mask * 255, 1, np.pi / 180, threshold=max(8, int(0.4 * hc)),
                                 minLineLength=int(0.6 * hc), maxLineGap=4)
        xs = []
        if lignes is not None:
            yy = np.arange(hc)
            for xa, ya, xb, yb in lignes.reshape(-1, 4):   # (N, 1, 4) sous OpenCV 4, (N, 4) sous OpenCV 5
                if yb == ya:
                    continue
                pente = (xb - xa) / (yb - ya)        # dx/dy : 0 = fracture perpendiculaire à l'axe
                if abs(pente) > tan_max:
                    continue                         # trop proche de l'axe : veine ou litage
                xx = np.round(xa + (yy - ya) * pente).astype(int)
                ok = (xx >= 0) & (xx < w)
                if ok.mean() < 0.8:
                    continue
                if mask[yy[ok], xx[ok]].mean() >= continuite_min:   # continu sur toute la hauteur
                    xs.append(xa + (hc / 2 - ya) * pente)
        groupes = []
        for x in sorted(xs):                          # une fracture = plusieurs segments proches
            if groupes and x - groupes[-1][-1] < fusion_px:
                groupes[-1].append(x)
            else:
                groupes.append([x])
        fractures += [de + (cum + float(np.mean(g))) * m_par_px for g in groupes]
        cum += x1 - x0
    return sorted(fractures)


def rqd_fenetre(fractures, d0, d1, bornes=()):
    """RQD (%) sur [d0, d1] : somme des morceaux >= 10 cm / longueur. bornes = limites de caisses."""
    coupes = sorted({d0, d1, *[f for f in list(fractures) + list(bornes) if d0 < f < d1]})
    morceaux = np.diff(coupes)
    return 100.0 * morceaux[morceaux >= 0.10].sum() / max(d1 - d0, 1e-6)


def evaluer_fractures(detectees, vraies, de, a, tol_m=0.03, pas_rqd=1.5, bornes=()):
    """
    Compare les fractures détectées à la vérité terrain sur [de, a].
    Renvoie (scores, tableau RQD par fenêtre).
    """
    d, v = np.array(sorted(detectees)), np.array(sorted(vraies))
    libres, vp = np.ones(len(v), bool), 0
    for x in d:
        if len(v) == 0:
            break
        ecart = np.where(libres, np.abs(v - x), np.inf)
        j = int(np.argmin(ecart))
        if ecart[j] <= tol_m:
            libres[j] = False
            vp += 1
    precision = vp / len(d) if len(d) else float("nan")
    rappel = vp / len(v) if len(v) else float("nan")
    lignes = []
    for f0 in np.arange(de, a, pas_rqd):
        f1 = min(a, f0 + pas_rqd)
        lignes.append({"de": round(f0, 2), "a": round(f1, 2),
                       "RQD_vrai": round(rqd_fenetre(v, f0, f1, bornes)),
                       "RQD_estime": round(rqd_fenetre(d, f0, f1, bornes))})
    import pandas as pd
    tab = pd.DataFrame(lignes)
    scores = {"fractures_vraies": len(v), "fractures_detectees": len(d), "precision": precision,
              "rappel": rappel, "erreur_RQD_moyenne": float((tab.RQD_estime - tab.RQD_vrai).abs().mean())}
    return scores, tab
