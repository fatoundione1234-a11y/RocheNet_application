"""
alpha_photo.py - RocheNet : estimation automatique d'alpha (et de beta) sur photos de caisses
=============================================================================================
Principe (photo prise du dessus, carotte cylindrique de rayon R en pixels) :
  un plan qui coupe la carotte laisse sur la moitie visible une trace
      x(s) = x0 + A * sqrt(1 - s^2) + B * s ,    s = (ligne - centre) / R
  (x = position le long de l'axe, s = sin(psi), psi = angle autour de la carotte).
  Un simple ajustement par moindres carres donne x0, A, B, puis :
      alpha = atan( R / hypot(A, B) )              -> independant de la rotation de la carotte
      phi   = atan2(B, A) ; beta = phi - psi_ligne -> exige la position de la ligne d'orientation
  La ligne d'orientation rouge est reperee automatiquement (sa ligne de pixels donne psi_ligne).

Fonctions principales :
  mesurer_caisse(img, rangees, de, m_par_px, R_px)  -> DataFrame des fractures mesurees
  rangees_synthetiques(n_rangees, diametre)         -> geometrie des caisses de generer_caisses_carottes.py
  evaluer_dossier(dossier, site="SYNTH_PHOTO")      -> mesure toutes les photos, compare a la verite,
                                                        exporte les mesures au format de sites.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

from fractures_obliques import _masque_sombre

# ----------------------------------------------------------------------------
# 1. Pretraitement
# ----------------------------------------------------------------------------

def masque_rouge(img):
    """Pixels de la ligne d'orientation rouge."""
    r, g, b = (img[..., k].astype(np.int16) for k in range(3))
    return ((r - g > 50) & (r - b > 50)).astype(np.uint8)


def gris_sans_rouge(img):
    """Niveaux de gris ou la ligne rouge est effacee (sinon elle relie toutes les fractures)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m = cv2.dilate(masque_rouge(img), np.ones((5, 5), np.uint8))
    if m.any():
        gray = cv2.inpaint(gray, m, 3, cv2.INPAINT_TELEA)
    return gray

# ----------------------------------------------------------------------------
# 2. Ajustement d'une trace
# ----------------------------------------------------------------------------

def _moindres_carres(rows, xs, rc, R):
    s = (rows - rc) / R
    ok = np.abs(s) < 0.95
    if ok.sum() < 6:
        return None
    X = np.column_stack([np.ones(ok.sum()), np.sqrt(1 - s[ok] ** 2), s[ok]])
    coef, *_ = np.linalg.lstsq(X, xs[ok], rcond=None)
    res = xs[ok] - X @ coef
    return coef, float(np.sqrt(np.mean(res ** 2))), ok, res


def ajuster_trace(rows, xs, rc0, R, recherche_px=6):
    """Ajuste x = x0 + A sqrt(1-s^2) + B s ; cherche aussi le centre exact de la carotte."""
    meilleur = None
    for d in range(-recherche_px, recherche_px + 1):
        r = _moindres_carres(rows, xs, rc0 + d, R)
        if r is not None and (meilleur is None or r[1] < meilleur[1][1]):
            meilleur = (rc0 + d, r)
    if meilleur is None:
        return None
    rc, (coef, rms, ok, res) = meilleur
    garde = np.zeros(len(rows), bool)
    garde[np.where(ok)[0][np.abs(res) < 2.5]] = True          # une passe robuste
    r = _moindres_carres(rows[garde], xs[garde], rc, R)
    if r is None:
        return None
    (x0, A, B), rms, _, _ = r
    return dict(x0=x0, A=A, B=B, rc=rc, rms=rms, n_points=int(garde.sum()))

# ----------------------------------------------------------------------------
# 3. Mesure d'une rangee et d'une caisse
# ----------------------------------------------------------------------------

def mesurer_rangee(gray, rouge, y0, y1, x0, x1, R, couverture_min=0.6, rms_max=1.0,
                   epaisseur_max=8.0, marge_px=8):
    """Traces de fractures d'une rangee -> liste de dict (x en pixels de la rangee).
    Filtres : rms de l'ajustement (px) et epaisseur moyenne de la trace (px) ; ils ecartent
    surtout les chaines de mineraux sombres des roches grenues (gabbro, granodiorite)."""
    ya, yb = max(0, y0 - marge_px), min(gray.shape[0], y1 + marge_px)
    band = gray[ya:yb, x0:x1]
    rc0 = (y0 + y1 - 1) / 2 - ya
    lignes_utiles = np.abs(np.arange(band.shape[0]) - rc0) < 0.9 * R
    mask = _masque_sombre(band) * lignes_utiles[:, None].astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # position de la ligne d'orientation -> rotation de la carotte
    rb = rouge[ya:yb, x0:x1]
    lignes_r = np.where(rb.sum(1) > 0.2 * rb.shape[1])[0]
    psi_ligne = None
    if len(lignes_r):
        s_l = np.clip((np.median(lignes_r) - rc0) / R, -1, 1)
        psi_ligne = float(np.degrees(np.arcsin(s_l)))
    out = []
    n_utiles = lignes_utiles.sum()
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_HEIGHT] < couverture_min * n_utiles:
            continue
        yy, xx = np.where(lab == k)
        rows = np.unique(yy)
        if len(rows) < couverture_min * n_utiles:
            continue
        xs = np.array([np.median(xx[yy == r]) for r in rows], float)
        f = ajuster_trace(rows.astype(float), xs, rc0, R)
        if f is None or f["rms"] > rms_max:
            continue
        ss = (rows - f["rc"]) / R
        ss = ss[np.abs(ss) < 0.95]
        xc = f["x0"] + f["A"] * np.sqrt(1 - ss ** 2) + f["B"] * ss
        f["epaisseur"] = len(yy) / (np.sum(np.hypot(np.diff(xc), np.diff(ss * R))) + 1)
        if f["epaisseur"] > epaisseur_max:
            continue
        C = np.hypot(f["A"], f["B"])
        f["alpha"] = float(np.degrees(np.arctan2(R, C)))
        phi = float(np.degrees(np.arctan2(f["B"], f["A"])))
        f["beta"] = (phi - psi_ligne) % 360 if psi_ligne is not None else np.nan
        f["ligne_orientation"] = psi_ligne is not None
        f["y_bande"], f["x_bande"], f["R"] = ya, x0, R      # pour redessiner la trace (controle visuel)
        out.append(f)
    return out


def mesurer_caisse(img, rangees, de, m_par_px, R_px, **kw):
    """
    img      : photo RVB (uint8)
    rangees  : liste (y0, y1, x0, x1) des carottes (y0/y1 = bords haut/bas de la carotte)
    de       : profondeur de debut de la caisse (m) ; m_par_px : metres par pixel le long de l'axe
    R_px     : rayon de la carotte en pixels
    """
    gray, rouge = gris_sans_rouge(img), masque_rouge(img)
    res, cum = [], 0
    for i, (y0, y1, x0, x1) in enumerate(rangees):
        for f in sorted(mesurer_rangee(gray, rouge, y0, y1, x0, x1, R_px, **kw), key=lambda f: f["x0"]):
            f["profondeur"] = de + (cum + f["x0"]) * m_par_px
            f["rangee"] = i + 1
            res.append(f)
        cum += x1 - x0
    return pd.DataFrame(res)

# ----------------------------------------------------------------------------
# 4. Photos synthetiques : geometrie connue + evaluation
# ----------------------------------------------------------------------------

def rangees_synthetiques(n_rangees=5, diametre="NQ"):
    """Geometrie des caisses de generer_caisses_carottes.py (photo entiere, non recadree)."""
    import generer_caisses_carottes as g
    diam = int(round(g.DIAMETRES_MM[diametre] * g.PX_PAR_MM))
    L = int(g.M_PAR_RANGEE * 1000 * g.PX_PAR_MM)
    canal, sep, marge, etiq = diam + 14, 14, 40, 90
    rangees = []
    for r in range(n_rangees):
        y = etiq + marge + r * (canal + sep) + 7
        rangees.append((y, y + diam, marge, marge + L))
    return rangees, g.M_PAR_RANGEE / L, (diam - 1) / 2


def _apparier(mes, vraies, tol_m=0.03):
    """Associe chaque mesure a la fracture vraie la plus proche (une seule fois)."""
    v = vraies.reset_index(drop=True)
    libres = np.ones(len(v), bool)
    paires = []
    for i, p in mes["profondeur"].items():
        ecart = np.where(libres, np.abs(v["profondeur"].values - p), np.inf)
        if len(ecart) == 0:
            break
        j = int(np.argmin(ecart))
        if ecart[j] <= tol_m:
            libres[j] = False
            paires.append((i, j))
    return paires, v


def evaluer_dossier(dossier="donnees_carottes_orientees", site="SYNTH_PHOTO", diametre="NQ",
                    tol_m=0.03, alpha_min=10.0):
    """Mesure toutes les photos du dossier, compare a fractures_vraies.csv,
    et ecrit les mesures dans donnees_structurales/<site>/ (format sites.py)."""
    dossier = Path(dossier)
    caisses = pd.read_csv(dossier / "caisses.csv")
    vraies = pd.read_csv(dossier / "fractures_vraies.csv")
    if "alpha_vrai" not in vraies:
        raise ValueError("fractures_vraies.csv sans alpha : relancer le generateur avec --orientee")
    vraies = vraies[vraies["type"] == "fracture_naturelle"]
    n_r = int(caisses["n_rangees"].iloc[0])
    rangees, m_par_px, R = rangees_synthetiques(n_r, diametre)

    lignes = []
    for _, c in caisses.iterrows():
        img = cv2.cvtColor(cv2.imread(str(dossier / "photos_caisses" / c["photo"])), cv2.COLOR_BGR2RGB)
        m = mesurer_caisse(img, rangees, c["de"], m_par_px, R)
        if m.empty:
            continue
        m["hole_id"], m["photo"] = c["hole_id"], c["photo"]
        v = vraies[vraies["photo"] == c["photo"]]
        paires, v = _apparier(m, v, tol_m)
        m["alpha_vrai"] = np.nan; m["beta_vrai"] = np.nan; m["famille_vraie"] = np.nan
        for i, j in paires:
            m.loc[i, ["alpha_vrai", "beta_vrai", "famille_vraie"]] = v.loc[j, ["alpha_vrai", "beta_vrai", "famille"]].values
        lignes.append(m)
    res = pd.concat(lignes, ignore_index=True)

    ok = res["alpha_vrai"].notna()
    e_a = (res.loc[ok, "alpha"] - res.loc[ok, "alpha_vrai"]).abs()
    e_b = ((res.loc[ok, "beta"] - res.loc[ok, "beta_vrai"] + 180) % 360 - 180).abs()
    fiable = ok & (res["alpha_vrai"] < 80)          # beta indefini quand alpha -> 90
    e_b_f = ((res.loc[fiable, "beta"] - res.loc[fiable, "beta_vrai"] + 180) % 360 - 180).abs()
    n_vraies = len(vraies[vraies["mesurable"].astype(bool)]) if "mesurable" in vraies else len(vraies)
    scores = {
        "fractures_vraies_mesurables": n_vraies,
        "traces_mesurees": len(res),
        "traces_appariees": int(ok.sum()),
        "fausses_detections": int((~ok).sum()),
        "erreur_alpha_mediane": round(float(e_a.median()), 1),
        "erreur_alpha_90pct": round(float(e_a.quantile(0.9)), 1),
        "erreur_beta_mediane (alpha<80)": round(float(e_b_f.median()), 1),
        "erreur_beta_90pct (alpha<80)": round(float(e_b_f.quantile(0.9)), 1),
    }
    res.to_csv(dossier / "alpha_photo.csv", index=False)

    # export au format sites.py (seulement les traces avec ligne d'orientation)
    import sites
    sites.initialiser()
    sites.ajouter_site(site, reference="BOH", beta_vers="bas", beta_sens="horaire", declinaison_defaut=0.0,
                       commentaire=f"Alpha/beta mesures automatiquement sur les photos de {dossier}")
    exp = res[res["ligne_orientation"] & (res["alpha"] >= alpha_min)]
    mes = pd.DataFrame({"HoleID": exp["hole_id"], "Profondeur": exp["profondeur"].round(3),
                        "Alpha": exp["alpha"].round(0), "Beta": exp["beta"].round(0),
                        "Type": "Fracture (photo)", "Famille_vraie": exp["famille_vraie"],
                        "Photo": exp["photo"]})
    dest = sites.DOSSIER_DONNEES / site.upper()
    mes.to_csv(dest / "mesures_structurales.csv", sep=";", decimal=",", index=False)
    dev = pd.read_csv(dossier / "deviation.csv")
    dev.to_csv(dest / "deviation.csv", sep=";", decimal=",", index=False)
    print(f"{len(mes)} mesures photo exportees -> sites.traiter_site('{site.upper()}')")
    return scores, res
