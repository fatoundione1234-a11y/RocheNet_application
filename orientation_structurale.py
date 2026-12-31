"""
orientation_structurale.py - RocheNet
=====================================
Orientation structurale sur carotte orientee :
  alpha, beta + deviation du sondage -> pendage / direction de pendage,
  stereogramme de Schmidt (hemisphere inferieur), familles de fractures.

CONVENTIONS (a verifier avec le protocole de votre site) :
- Azimut du sondage : degres depuis le nord, sens horaire (0-360).
- Inclinaison : angle avec l'horizontale. Parametre `convention` :
    "absolu"           (defaut) tous les trous descendent, le signe est ignore (-60 = 60) ;
    "negatif_vers_bas" -60 = descend a 60 deg, +30 = REMONTE a 30 deg (souterrain) ;
    "positif_vers_bas" +60 = descend a 60 deg, -30 = REMONTE a 30 deg.
  Les sondages remontants (up-holes) sont geres avec les deux dernieres conventions.
- Alpha : angle aigu entre l'axe de la carotte et le plan (0-90).
- Beta : mesure dans le sens horaire EN REGARDANT VERS LE FOND DU TROU,
  depuis la ligne de reference jusqu'au point le plus profond de l'ellipse.
    reference="BOH" (bas du trou, defaut) ou "TOH" (haut du trou)
    beta_vers="bas" (point aval de l'ellipse, defaut) ou "haut"
- declinaison : correction magnetique ajoutee a l'azimut du sondage (Est positif).

Repere interne : x = Est, y = Nord, z = Haut.
Seules dependances : numpy, pandas, matplotlib.
"""
import warnings
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Outils vectoriels
# ----------------------------------------------------------------------------

def vecteur_ligne(direction, plongement):
    """Vecteur unitaire d'une ligne (direction, plongement vers le bas)."""
    d, p = np.radians(direction), np.radians(plongement)
    return np.stack([np.cos(p) * np.sin(d), np.cos(p) * np.cos(d), -np.sin(p)], axis=-1)


def normale_plan(pendage, dir_pendage):
    """Normale unitaire (vers le haut) d'un plan."""
    d, dd = np.radians(pendage), np.radians(dir_pendage)
    return np.stack([np.sin(d) * np.sin(dd), np.sin(d) * np.cos(dd), np.cos(d)], axis=-1)


def normale_vers_plan(n):
    """Normale(s) -> (pendage, direction de pendage) en degres."""
    n = np.atleast_2d(np.asarray(n, float))
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(n[:, 2:3] < 0, -n, n)               # normale vers le haut
    pendage = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1)))
    dirp = np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360
    return pendage, dirp


CONVENTIONS_INCLINAISON = ("absolu", "negatif_vers_bas", "positif_vers_bas")


def plongement(inclinaison, convention="absolu"):
    """Inclinaison du fichier -> plongement signe (positif = descend, negatif = remonte)."""
    i = np.asarray(inclinaison, float)
    if convention == "absolu":
        return np.abs(i)
    if convention == "negatif_vers_bas":
        return -i
    if convention == "positif_vers_bas":
        return i
    raise ValueError(f"convention doit etre parmi {CONVENTIONS_INCLINAISON}")


def _repere_carotte(azimut, plong):
    """a = axe vers le fond du trou, b = ligne BOH (genetratrice la plus basse), c = a x b.
    plong : plongement signe (negatif pour un sondage remontant)."""
    azimut = np.asarray(azimut, float)
    inc = np.asarray(plong, float)
    if np.any(np.abs(inc) > 88):
        warnings.warn("Sondage quasi vertical (> 88 deg) : la ligne BOH est mal definie, "
                      "les directions de pendage sont peu fiables.")
    a = vecteur_ligne(azimut, inc)            # remonte si inc < 0
    az, i = np.radians(azimut), np.radians(inc)
    b = -np.stack([np.sin(i) * np.sin(az), np.sin(i) * np.cos(az), np.cos(i)], axis=-1)
    c = np.cross(a, b)  # sens horaire vu vers le fond du trou
    return a, b, c


def _decalage_beta(reference, beta_vers):
    dec = 0.0
    if reference.upper() == "TOH":
        dec += 180.0
    if beta_vers.lower() == "haut":
        dec += 180.0
    return dec

# ----------------------------------------------------------------------------
# 2. Conversions alpha/beta <-> pendage/direction
# ----------------------------------------------------------------------------

def alpha_beta_vers_plan(alpha, beta, azimut, inclinaison,
                         reference="BOH", beta_vers="bas", declinaison=0.0, convention="absolu"):
    """Retourne (pendage, direction_de_pendage) en degres."""
    alpha = np.radians(np.asarray(alpha, float))
    beta = np.radians(np.asarray(beta, float) + _decalage_beta(reference, beta_vers))
    a, b, c = _repere_carotte(np.asarray(azimut, float) + declinaison, plongement(inclinaison, convention))
    r = np.cos(beta)[..., None] * b + np.sin(beta)[..., None] * c   # vers le point aval
    n = np.sin(alpha)[..., None] * a - np.cos(alpha)[..., None] * r
    return normale_vers_plan(n.reshape(-1, 3))


def plan_vers_alpha_beta(pendage, dir_pendage, azimut, inclinaison,
                         reference="BOH", beta_vers="bas", declinaison=0.0, convention="absolu"):
    """Operation inverse (utile pour tests et donnees synthetiques)."""
    n = normale_plan(pendage, dir_pendage).reshape(-1, 3)
    a, b, c = _repere_carotte(np.asarray(azimut, float) + declinaison, plongement(inclinaison, convention))
    a, b, c = (np.broadcast_to(v, n.shape) for v in (a, b, c))
    s = np.sum(n * a, axis=1)
    n = np.where(s[:, None] < 0, -n, n)
    sin_a = np.clip(np.abs(s), 0, 1)
    alpha = np.degrees(np.arcsin(sin_a))
    cos_a = np.sqrt(1 - sin_a ** 2)
    r = (sin_a[:, None] * a - n) / np.where(cos_a < 1e-9, 1, cos_a)[:, None]
    beta = np.degrees(np.arctan2(np.sum(r * c, 1), np.sum(r * b, 1)))
    beta = (beta - _decalage_beta(reference, beta_vers)) % 360
    beta = np.where(cos_a < 1e-9, 0.0, beta)   # alpha = 90 : beta indefini
    return alpha, beta

# ----------------------------------------------------------------------------
# 3. Deviation du sondage et traitement d'un tableau de mesures
# ----------------------------------------------------------------------------

def interpoler_deviation(dev_trou, profondeurs, convention="absolu"):
    """Azimut et inclinaison a chaque profondeur (interpolation des vecteurs).
    dev_trou : DataFrame d'UN sondage avec Profondeur, Azimut, Inclinaison.
    Retourne (azimut, plongement signe positif vers le bas) : a utiliser ensuite
    avec convention="positif_vers_bas"."""
    dev = dev_trou.sort_values("Profondeur")
    v = vecteur_ligne(dev["Azimut"].values, plongement(dev["Inclinaison"].values, convention))
    p = np.asarray(profondeurs, float)
    vi = np.stack([np.interp(p, dev["Profondeur"].values, v[:, k]) for k in range(3)], 1)
    vi /= np.linalg.norm(vi, axis=1, keepdims=True)
    inc = np.degrees(np.arcsin(-vi[:, 2]))
    az = np.degrees(np.arctan2(vi[:, 0], vi[:, 1])) % 360
    return az, inc


def calculer_orientations(mesures, deviation, reference="BOH", beta_vers="bas",
                          declinaison=0.0, poids_max=10.0, convention="absolu"):
    """
    mesures   : HoleID, Profondeur, Alpha, Beta (+ autres colonnes conservees)
    deviation : HoleID, Profondeur, Azimut, Inclinaison
    Ajoute : Azimut_sondage, Inclinaison_sondage (plongement : + descend, - remonte),
             Pendage, DirPendage, Pole_Direction, Pole_Plongement, Poids_Terzaghi.
    """
    res = []
    for trou, m in mesures.groupby("HoleID", sort=False):
        dev = deviation[deviation["HoleID"] == trou]
        if dev.empty:
            warnings.warn(f"{trou} : pas de deviation, sondage ignore.")
            continue
        m = m.copy()
        az, inc = interpoler_deviation(dev, m["Profondeur"].values, convention)
        pend, dirp = alpha_beta_vers_plan(m["Alpha"].values, m["Beta"].values, az, inc,
                                          reference, beta_vers, declinaison, "positif_vers_bas")
        m["Azimut_sondage"], m["Inclinaison_sondage"] = az.round(1), inc.round(1)
        m["Pendage"], m["DirPendage"] = pend.round(1), dirp.round(1)
        m["Pole_Direction"] = ((dirp + 180) % 360).round(1)
        m["Pole_Plongement"] = (90 - pend).round(1)
        # correction de biais de Terzaghi : 1/sin(alpha), plafonnee
        sa = np.sin(np.radians(m["Alpha"].clip(lower=0.1)))
        m["Poids_Terzaghi"] = np.minimum(1 / sa, poids_max).round(2)
        res.append(m)
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()

# ----------------------------------------------------------------------------
# 4. Familles de fractures (k-moyennes spheriques axiales)
# ----------------------------------------------------------------------------

def _poles(pendage, dir_pendage):
    return normale_plan(pendage, dir_pendage).reshape(-1, 3)


def familles(pendage, dir_pendage, k, poids=None, angle_max=30.0, n_essais=20, graine=0):
    """
    Regroupe les plans en k familles. Les poles a plus de angle_max degres de
    toute famille sont classes -1 (aleatoires).
    Retourne (etiquettes, tableau_familles).
    """
    v = _poles(pendage, dir_pendage)
    w = np.ones(len(v)) if poids is None else np.asarray(poids, float)
    rng = np.random.default_rng(graine)
    meilleur = (-np.inf, None, None)
    for _ in range(n_essais):
        # initialisation type k-means++
        centres = [v[rng.integers(len(v))]]
        for _ in range(1, k):
            d = 1 - np.max(np.abs(v @ np.array(centres).T), axis=1)
            p = np.clip(d, 0, None) * w
            centres.append(v[rng.choice(len(v), p=p / p.sum())] if p.sum() > 0 else v[0])
        centres = np.array(centres)
        for _ in range(100):
            lab = np.argmax(np.abs(v @ centres.T), axis=1)
            nouveaux = centres.copy()
            for j in range(k):
                sel = lab == j
                if sel.any():
                    T = (v[sel] * w[sel, None]).T @ v[sel]       # tenseur d'orientation
                    nouveaux[j] = np.linalg.eigh(T)[1][:, -1]
            if np.allclose(np.abs(np.sum(nouveaux * centres, 1)), 1, atol=1e-10):
                break
            centres = nouveaux
        score = np.sum(w * np.max(np.abs(v @ centres.T), axis=1))
        if score > meilleur[0]:
            meilleur = (score, lab, centres)
    _, lab, centres = meilleur

    angle = np.degrees(np.arccos(np.clip(np.abs(np.sum(v * centres[lab], 1)), -1, 1)))
    lab = np.where(angle > angle_max, -1, lab)

    lignes = []
    for j in range(k):
        sel = lab == j
        n = int(sel.sum())
        c = centres[j]
        pend, dirp = normale_vers_plan(c)
        if n >= 2:
            vs = v[sel] * np.sign(v[sel] @ c)[:, None]
            R = np.linalg.norm(vs.sum(0))
            K = (n - 1) / max(n - R, 1e-9)
            dispersion = 81 / np.sqrt(K)
        else:
            K, dispersion = np.nan, np.nan
        lignes.append({"Famille": j + 1, "N": n, "Pendage": round(pend[0], 1),
                       "DirPendage": round(dirp[0], 1), "Fisher_K": round(K, 1),
                       "Dispersion_63pct": round(dispersion, 1)})
    tab = pd.DataFrame(lignes).sort_values("N", ascending=False).reset_index(drop=True)
    # renumerotation : famille 1 = la plus nombreuse
    corr = {int(f): i + 1 for i, f in enumerate(tab["Famille"])}
    tab["Famille"] = range(1, k + 1)
    lab = np.array([corr[l + 1] if l >= 0 else -1 for l in lab])
    return lab, tab


def tester_k(pendage, dir_pendage, k_max=6, poids=None):
    """Ecart angulaire moyen selon k : choisir le 'coude' de la courbe."""
    v = _poles(pendage, dir_pendage)
    out = []
    for k in range(1, k_max + 1):
        lab, tab = familles(pendage, dir_pendage, k, poids, angle_max=90)
        c = normale_plan(tab["Pendage"].values, tab["DirPendage"].values).reshape(-1, 3)
        ecart = np.degrees(np.arccos(np.clip(np.abs(np.sum(v * c[lab - 1], 1)), 0, 1)))
        out.append({"k": k, "ecart_moyen_deg": round(ecart.mean(), 1)})
    return pd.DataFrame(out)

# ----------------------------------------------------------------------------
# 5. Stereogramme de Schmidt (equi-aire, hemisphere inferieur)
# ----------------------------------------------------------------------------

def projeter(v):
    """Vecteurs -> coordonnees Schmidt (cercle de rayon 1)."""
    v = np.atleast_2d(v)
    v = np.where(v[:, 2:3] > 0, -v, v)                 # hemisphere inferieur
    f = 1 / np.sqrt(1 - v[:, 2])
    return v[:, 0] * f, v[:, 1] * f


def _grand_cercle(pendage, dir_pendage, n=181):
    t = np.linspace(0, np.pi, n)
    s = vecteur_ligne((dir_pendage - 90) % 360, 0)
    d = vecteur_ligne(dir_pendage, pendage)
    return projeter(np.cos(t)[:, None] * s + np.sin(t)[:, None] * d)


def _canevas(ax, grille=True):
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.2, color="k"))
    if grille:
        for d in range(10, 90, 10):                      # grands cercles N-S
            for dd in (90, 270):
                x, y = _grand_cercle(d, dd)
                ax.plot(x, y, color="0.85", lw=0.5, zorder=0)
        t = np.linspace(0, np.pi, 91)
        for phi in range(10, 90, 10):                    # petits cercles axe N-S
            for axe in (1, -1):
                ph = np.radians(phi)
                v = np.stack([np.sin(ph) * np.cos(t), axe * np.cos(ph) * np.ones_like(t),
                              -np.sin(ph) * np.sin(t)], 1)
                x, y = projeter(v)
                ax.plot(x, y, color="0.85", lw=0.5, zorder=0)
    for lab, (x, y) in {"N": (0, 1.07), "E": (1.07, 0), "S": (0, -1.1), "O": (-1.1, 0)}.items():
        ax.text(x, y, lab, ha="center", va="center", fontsize=11, weight="bold")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal"); ax.axis("off")


def densite_poles(pendage, dir_pendage, poids=None, K=100.0, n=121):
    """Densite (multiples de la distribution uniforme) sur une grille Schmidt."""
    v = _poles(pendage, dir_pendage)
    w = np.ones(len(v)) if poids is None else np.asarray(poids, float)
    X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    rho2 = X ** 2 + Y ** 2
    dedans = rho2 <= 1
    z = rho2 - 1
    g = np.stack([X * np.sqrt(1 - z), Y * np.sqrt(1 - z), z], -1)[dedans]
    dens = (w * np.exp(K * (np.abs(g @ v.T) - 1))).sum(1)
    D = np.full(X.shape, np.nan)
    D[dedans] = dens / dens.mean()
    return X, Y, D


def tracer_stereogramme(df, familles_tab=None, colonne_famille="Famille",
                        densite=True, poids="Poids_Terzaghi", titre="", fichier=None):
    """Poles colores par famille + densite + plans moyens des familles."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    _canevas(ax)
    w = df[poids].values if (poids and poids in df) else None
    if densite and len(df) >= 5:
        X, Y, D = densite_poles(df["Pendage"].values, df["DirPendage"].values, w)
        cs = ax.contourf(X, Y, D, levels=np.linspace(1, np.nanmax(D), 8),
                         cmap="Greys", alpha=0.45, zorder=1)
        fig.colorbar(cs, ax=ax, shrink=0.6, label="Densite (x uniforme)")
    x, y = projeter(_poles(df["Pendage"].values, df["DirPendage"].values))
    cmap = plt.get_cmap("tab10")
    if colonne_famille in df:
        for f in sorted(df[colonne_famille].unique()):
            sel = (df[colonne_famille] == f).values
            ax.scatter(x[sel], y[sel], s=14, zorder=3,
                       color="0.4" if f == -1 else cmap((f - 1) % 10),
                       label="Aleatoires" if f == -1 else f"Famille {f}")
    else:
        ax.scatter(x, y, s=14, color="k", zorder=3, label="Poles")
    if familles_tab is not None:
        for _, r in familles_tab.iterrows():
            gx, gy = _grand_cercle(r["Pendage"], r["DirPendage"])
            ax.plot(gx, gy, lw=2, color=cmap((int(r["Famille"]) - 1) % 10), zorder=4)
            ax.plot([], [], lw=2, color=cmap((int(r["Famille"]) - 1) % 10),
                    label=f"F{int(r['Famille'])} : {r['Pendage']:.0f} / {r['DirPendage']:03.0f}"
                          f" (n={int(r['N'])})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8, ncol=2, frameon=False)
    ax.set_title(titre or f"Schmidt, hemisphere inferieur - {len(df)} poles")
    if fichier:
        fig.savefig(fichier, dpi=150, bbox_inches="tight")
    return fig, ax

# ----------------------------------------------------------------------------
# 6. Validation : cas connus + donnees synthetiques
# ----------------------------------------------------------------------------

def _tirage_fisher(pendage, dir_pendage, K, n, rng):
    mu = normale_plan(pendage, dir_pendage)
    u = rng.random(n)
    cos_t = 1 + np.log(u + (1 - u) * np.exp(-2 * K)) / K
    sin_t = np.sqrt(1 - cos_t ** 2)
    phi = rng.random(n) * 2 * np.pi
    e1 = np.cross(mu, [0, 0, 1] if abs(mu[2]) < 0.9 else [1, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(mu, e1)
    v = cos_t[:, None] * mu + sin_t[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    return normale_vers_plan(v)


def auto_test():
    print("1) Cas connus")
    cas = [  # (alpha, beta, az, inc, pendage attendu, direction attendue ou None)
        (90, 0, 0, 90, 0, None),      # trou vertical, plan perpendiculaire -> horizontal
        (60, 180, 0, 60, 0, None),    # trou N/60, plan horizontal
        (90, 0, 0, 0, 90, 0),         # trou horizontal N, plan vertical E-O
        (30, 0, 0, 60, 90, 0),        # trou N/60, plan vertical E-O
    ]
    for al, be, az, inc, p_att, d_att in cas:
        p, d = alpha_beta_vers_plan(al, be, az, inc)
        ok = abs(p[0] - p_att) < 0.01 and (d_att is None or min(abs(d[0] - d_att) % 180,
                                                                 180 - abs(d[0] - d_att) % 180) < 0.01)
        print(f"   alpha={al} beta={be} trou {az}/{inc} -> {p[0]:.1f}/{d[0]:05.1f}  "
              f"{'OK' if ok else 'ERREUR'}")

    print("1b) Cas souterrains (sondages remontants, convention negatif_vers_bas)")
    cas_ug = [  # (alpha, beta, az, inclinaison, pendage attendu, direction attendue ou None)
        (90, 0, 0, 90, 0, None),      # up-hole vertical, plan perpendiculaire -> horizontal
        (45, 0, 0, 45, 0, None),      # up-hole N/+45, plan horizontal : point aval de l'ellipse cote BOH
        (45, 180, 0, -45, 0, None),   # meme geometrie en trou descendant (controle)
        (90, 0, 90, 30, 60, 90),      # up-hole E/+30, plan perpendiculaire au trou -> 60/090
    ]
    for al, be, az, inc, p_att, d_att in cas_ug:
        p, d = alpha_beta_vers_plan(al, be, az, inc, convention="negatif_vers_bas")
        ok = abs(p[0] - p_att) < 0.01 and (d_att is None or abs(((d[0] - d_att) + 180) % 360 - 180) < 0.01)
        print(f"   alpha={al} beta={be} trou {az}/{inc:+} -> {p[0]:.1f}/{d[0]:05.1f}  "
              f"{'OK' if ok else 'ERREUR'}")

    print("2) Aller-retour sur 5000 plans aleatoires (trous descendants ET remontants)")
    rng = np.random.default_rng(1)
    pe, di = rng.uniform(0, 89, 5000), rng.uniform(0, 360, 5000)
    az, inc = rng.uniform(0, 360, 5000), rng.uniform(-85, 85, 5000)
    al, be = plan_vers_alpha_beta(pe, di, az, inc, convention="negatif_vers_bas")
    p2, d2 = alpha_beta_vers_plan(al, be, az, inc, convention="negatif_vers_bas")
    ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(
        normale_plan(pe, di) * normale_plan(p2, d2), -1)), 0, 1)))
    print(f"   ecart angulaire max = {ang.max():.2e} deg")

    print("3) Sondage devie synthetique, 3 familles, bruit de mesure 2 deg")
    vraies = [(70, 45, 40), (30, 200, 30), (85, 300, 50)]   # pendage, direction, K
    plans = [np.column_stack(_tirage_fisher(p, d, 40, n, rng) + (np.full(n, i + 1),))
             for i, (p, d, n) in enumerate([(70, 45, 120), (30, 200, 90), (85, 300, 150)])]
    plans = np.vstack(plans)
    prof = np.sort(rng.uniform(5, 300, len(plans)))
    dev = pd.DataFrame({"HoleID": "SYN01", "Profondeur": [0, 100, 200, 300],
                        "Azimut": [90, 95, 102, 110], "Inclinaison": [-60, -57, -54, -50]})
    az, inc = interpoler_deviation(dev, prof)
    al, be = plan_vers_alpha_beta(plans[:, 0], plans[:, 1], az, inc)
    mes = pd.DataFrame({"HoleID": "SYN01", "Profondeur": prof,
                        "Alpha": np.clip(al + rng.normal(0, 2, len(al)), 0.5, 90),
                        "Beta": (be + rng.normal(0, 2, len(be))) % 360,
                        "Famille_vraie": plans[:, 2].astype(int)})
    df = calculer_orientations(mes, dev)
    print(tester_k(df["Pendage"], df["DirPendage"], 5).to_string(index=False))
    lab, tab = familles(df["Pendage"], df["DirPendage"], 3, df["Poids_Terzaghi"])
    df["Famille"] = lab
    print(tab.to_string(index=False))
    print("   Attendu : 70/045, 30/200, 85/300")
    return df, tab


if __name__ == "__main__":
    df, tab = auto_test()
    df.to_csv("orientations_synthetiques.csv", index=False, sep=";", decimal=",")
    tracer_stereogramme(df, tab, titre="Test synthetique SYN01",
                        fichier="stereogramme_test.png")
    print("Fichiers : orientations_synthetiques.csv, stereogramme_test.png")
