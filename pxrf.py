"""
pxrf.py - RocheNet : donnees pXRF (fluorescence X portable) des caisses de carottes
==================================================================================
- lire_brut(fichier)                  lit un CSV / Excel (export d'appareil ou tableau)
- detecter_format(df)                 'points', 'intervalles' ou 'brut' + correspondance des colonnes
- normaliser(df, correspondance, ...) table standard : HoleID, From, To, Profondeur, <elements en ppm>
- classer(df, seuils)                 groupe geochimique, alterations, sulfures estimes, anomalies
- par_intervalle(pxrf, log)           moyennes pXRF sur les intervalles d'un log
- etiquettes_entrainement(pxrf)       logs.csv construit a partir du pXRF (sans geologue)
- synthetique_depuis_logs(logs)       donnees pXRF d'exemple a partir des logs des caisses synthetiques

Unites : toutes les concentrations sont converties en ppm (1 % = 10 000 ppm).
Les regles geochimiques sont des indices a calibrer sur chaque site : la mesure pXRF sur carotte
est semi-quantitative (surface non preparee, humidite, elements legers sous-estimes).
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENTS = ["Si", "Al", "K", "Ca", "Ti", "Mn", "Fe", "S", "P", "Cu", "Zn", "Pb", "As", "Ni", "Cr", "Co",
            "Mo", "Sb", "Ag", "Sr", "Rb", "Zr", "Ba", "Bi", "W", "Sn", "V", "Y", "Nb", "Mg", "Cl", "Au"]
TOUS = ELEMENTS + ["Th", "U", "Hg", "Se", "Cd", "Ga", "Ge", "Te", "Ta", "Hf", "La", "Ce", "Nd", "Sc"]

# ---------------------------------------------------------------------------------------- seuils
SEUILS_DEFAUT = {
    # anomalies (ppm) -> zones d'interet et plan d'echantillonnage
    "As": 150, "Cu": 500, "Zn": 800, "Pb": 400, "S": 10000, "Sb": 50, "Mo": 50, "Bi": 30, "Ag": 10,
    # groupes geochimiques (ppm)
    "sulfure_massif_S": 100000, "quartz_Si": 380000, "mafique_Fe": 60000, "mafique_Ca": 40000,
    "felsique_K": 20000, "felsique_Fe_max": 40000, "laterite_Fe": 100000, "laterite_Ca_max": 10000,
    # alterations (ppm)
    "sericite_K": 25000, "carbonate_Ca": 60000, "silicification_Si": 340000, "hematite_Fe": 90000,
}
GROUPES = ["sulfure massif", "quartz / silicifié", "latéritique / oxydé", "mafique", "felsique",
           "intermédiaire / sédimentaire"]

# correspondance indicative lithologie -> groupe geochimique (pour comparer RocheNet et le pXRF)
LITHO_VERS_GROUPE = {
    "minerai_sulfure": "sulfure massif", "quartz_filonien": "quartz / silicifié",
    "breche_hydrothermale": "quartz / silicifié", "quartzite": "quartz / silicifié",
    "saprolite": "latéritique / oxydé", "laterite": "latéritique / oxydé",
    "basalte": "mafique", "gabbro": "mafique", "dolerite": "mafique", "andesite": "mafique",
    "granodiorite": "felsique", "granite": "felsique", "rhyolite": "felsique", "diorite": "intermédiaire / sédimentaire",
    "schiste": "intermédiaire / sédimentaire", "metasediment": "intermédiaire / sédimentaire",
    "conglomerat": "intermédiaire / sédimentaire",
}

ALIAS = {
    "HoleID": ["holeid", "hole_id", "hole", "bhid", "sondage", "trou", "forage", "drillhole", "hole id"],
    "Profondeur": ["profondeur", "depth", "prof", "at", "depth_m", "depth (m)", "mid", "milieu", "position"],
    "From": ["from", "de", "depth_from", "from_m", "from (m)", "debut"],
    "To": ["to", "a", "à", "depth_to", "to_m", "to (m)", "fin"],
    "Echantillon": ["sample", "sample id", "sample_id", "sampleid", "info", "name", "nom", "id", "reading",
                    "reading no", "reading #", "echantillon", "label", "sample name"],
    "Photo": ["photo", "caisse", "box", "image"],
}


def _norm(c):
    return re.sub(r"\s+", " ", str(c).strip().lower().replace("_", " "))


# ---------------------------------------------------------------------------------------- lecture
def lire_brut(fichier, nom=None):
    """Lit un CSV (separateur ; , ou tabulation) ou un Excel. fichier : chemin ou objet televerse."""
    nom = (nom or getattr(fichier, "name", str(fichier))).lower()
    if nom.endswith((".xlsx", ".xls")):
        df = pd.read_excel(fichier)
    else:
        brut = fichier.getvalue() if hasattr(fichier, "getvalue") else Path(fichier).read_bytes()
        texte = brut.decode("utf-8-sig", errors="replace")
        lignes = [l for l in texte.splitlines() if l.strip()]
        sep = max([";", "\t", ","], key=lambda s: lignes[0].count(s)) if lignes else ","
        df = pd.read_csv(io.StringIO(texte), sep=sep, decimal="," if sep != "," else ".")
    df.columns = [str(c).strip() for c in df.columns]
    return df.dropna(how="all")


def colonne_element(col):
    """'Fe', 'Fe (ppm)', 'Fe_ppm', 'Fe Concentration', 'Fe %', 'Fe2O3 (%)', 'SiO2' -> (element, unite, oxyde).
    Les colonnes d'erreur (+/-, Error, Err, SD, LOD) sont ignorees ; renvoie None si ce n'est pas un element."""
    c = str(col).strip()
    if re.search(r"(\+/-|±|err|error|\bsd\b|sigma|lod|<)", c, re.I):
        return None
    if c.isupper() and len(c) <= 2:
        c = c.capitalize()
    m = re.match(r"^(?P<el>[A-Z][a-z]?)(?P<ox>\d?O\d?)?[\s_\-]*(?:concentration|conc)?[\s_\-]*"
                 r"[\(\[]?\s*(?P<u>ppm|%|wt%|wt ?%|pct|mg/kg)?\s*[\)\]]?$", c, re.I)
    if not m or m.group("el") not in TOUS:
        return None
    u = (m.group("u") or "").lower().replace(" ", "")
    return m.group("el"), ("%" if u in ("%", "wt%", "pct") else "ppm" if u in ("ppm", "mg/kg") else ""), bool(m.group("ox"))


def detecter_format(df):
    """Retourne (format, correspondance) ; correspondance : champ -> nom de colonne (ou None)."""
    n = {_norm(c): c for c in df.columns}
    corr = {}
    for champ, alias in ALIAS.items():
        corr[champ] = next((n[a] for a in alias if a in n), None)
    corr["elements"] = {c: colonne_element(c) for c in df.columns if colonne_element(c)}
    if corr["HoleID"] and corr["From"] and corr["To"]:
        fmt = "intervalles"
    elif corr["HoleID"] and corr["Profondeur"]:
        fmt = "points"
    else:
        fmt = "brut"
    return fmt, corr


_FACTEUR_OXYDE = {"Si": 0.4674, "Al": 0.5293, "K": 0.8301, "Ca": 0.7147, "Ti": 0.5995, "Mn": 0.7745,
                  "Fe": 0.6994, "P": 0.4364, "Mg": 0.6030, "Cr": 0.6842, "S": 0.4005}


def _vers_ppm(serie, unite, el, oxyde, df_valeurs_ref=None):
    v = pd.to_numeric(serie.astype(str).str.replace(",", ".").str.replace("<", "").str.strip()
                      .replace({"ND": np.nan, "nd": np.nan, "": np.nan, "nan": np.nan}), errors="coerce")
    if unite == "%" or (unite == "" and oxyde):          # les oxydes sont toujours donnes en %
        v = v * 10000
    elif unite == "" and el in ("Si", "Al", "Fe", "Ca", "K", "Mg") and v.notna().any() and v.dropna().quantile(0.9) < 60:
        v = v * 10000                                       # element majeur sans unite, valeurs petites : en %
    if oxyde and el in _FACTEUR_OXYDE:
        v = v * _FACTEUR_OXYDE[el]
    return v.clip(lower=0)


def decoder_echantillon(ids, motif=r"^(?P<hole>.+?)[\s_\-/@]+(?P<prof>\d+(?:[.,]\d+)?)\s*m?$"):
    """Export brut : 'DD003_12.5', 'DD003-12,50m' -> (HoleID, profondeur)."""
    holes, profs = [], []
    for x in pd.Series(ids).astype(str):
        m = re.match(motif, x.strip())
        holes.append(m.group("hole") if m else None)
        profs.append(float(m.group("prof").replace(",", ".")) if m else np.nan)
    return pd.Series(holes), pd.Series(profs)


def normaliser(df, fmt, corr, demi_pas=None):
    """Table standard : HoleID, From, To, Profondeur, elements en ppm (une ligne par mesure)."""
    out = pd.DataFrame(index=df.index)
    if fmt == "brut":
        holes, profs = decoder_echantillon(df[corr["Echantillon"]]) if corr.get("Echantillon") else (None, None)
        if holes is None or holes.isna().all():
            raise ValueError("Export brut : impossible de retrouver le sondage et la profondeur. Nommez les mesures "
                             "« SONDAGE_PROFONDEUR » (ex. DD003_12.5) ou indiquez les colonnes HoleID et Profondeur.")
        out["HoleID"], out["Profondeur"] = holes.values, profs.values
    else:
        out["HoleID"] = df[corr["HoleID"]].astype(str).str.strip()
    if fmt == "intervalles":
        out["From"] = pd.to_numeric(df[corr["From"]], errors="coerce")
        out["To"] = pd.to_numeric(df[corr["To"]], errors="coerce")
        out["Profondeur"] = (out["From"] + out["To"]) / 2
    else:
        if fmt == "points":
            out["Profondeur"] = pd.to_numeric(df[corr["Profondeur"]].astype(str).str.replace(",", "."), errors="coerce")
        out = out.sort_values(["HoleID", "Profondeur"])
        # chaque point represente la moitie de l'espace jusqu'a ses voisins
        def bornes(g):
            p = g["Profondeur"].values
            if len(p) == 1:
                d = demi_pas or 0.25
                return pd.DataFrame({"From": p - d, "To": p + d}, index=g.index)
            mil = (p[1:] + p[:-1]) / 2
            dd = demi_pas if demi_pas else np.median(np.diff(p)) / 2
            de = np.r_[p[0] - dd, mil]
            a = np.r_[mil, p[-1] + dd]
            if demi_pas:
                de, a = np.maximum(de, p - demi_pas), np.minimum(a, p + demi_pas)
            return pd.DataFrame({"From": np.maximum(de, 0), "To": a}, index=g.index)
        b = pd.concat([bornes(g) for _, g in out.groupby("HoleID")])
        out = out.join(b)
    if corr.get("Photo"):
        out["Photo"] = df[corr["Photo"]]
    vus = set()
    for col, (el, unite, oxyde) in corr["elements"].items():
        if el in vus:
            continue
        vus.add(el)
        out[el] = _vers_ppm(df[col], unite, el, oxyde)
    out = out.dropna(subset=["HoleID", "From", "To"])
    out = out[out["HoleID"].astype(str).str.len() > 0]
    els = [e for e in TOUS if e in out]
    return out[["HoleID", "From", "To", "Profondeur"] + (["Photo"] if "Photo" in out else []) + els].round(
        {"From": 3, "To": 3, "Profondeur": 3}).reset_index(drop=True)


# ---------------------------------------------------------------------------------------- classification
def _g(df, el):
    return df[el] if el in df else pd.Series(np.nan, index=df.index)


def classer(df, seuils=None):
    """Ajoute : Groupe_geochimique, Alteration_pxrf, Sulfures_pct_est, Anomalies, Score_mineralisation."""
    s = {**SEUILS_DEFAUT, **(seuils or {})}
    df = df.copy()
    Si, Fe, Ca, K, S = (_g(df, e) for e in ("Si", "Fe", "Ca", "K", "S"))
    grp = pd.Series("intermédiaire / sédimentaire", index=df.index, dtype=object)
    grp[(K >= s["felsique_K"]) & (Fe < s["felsique_Fe_max"])] = "felsique"
    grp[(Fe >= s["mafique_Fe"]) & (Ca >= s["mafique_Ca"])] = "mafique"
    grp[(Fe >= s["laterite_Fe"]) & (Ca.fillna(0) < s["laterite_Ca_max"]) & (S.fillna(0) < 5000)] = "latéritique / oxydé"
    grp[Si >= s["quartz_Si"]] = "quartz / silicifié"
    grp[S >= s["sulfure_massif_S"]] = "sulfure massif"
    df["Groupe_geochimique"] = grp
    alt = []
    for i in df.index:
        a = []
        if Si.get(i, np.nan) >= s["silicification_Si"] and grp[i] != "quartz / silicifié":
            a.append("silicification")
        if K.get(i, np.nan) >= s["sericite_K"]:
            a.append("sericite")
        if Ca.get(i, np.nan) >= s["carbonate_Ca"]:
            a.append("carbonate")
        if Fe.get(i, np.nan) >= s["hematite_Fe"] and S.get(i, 0) < 5000 and grp[i] != "latéritique / oxydé":
            a.append("hematite")
        alt.append(";".join(a) or "aucune")
    df["Alteration_pxrf"] = alt
    # sulfures estimes en supposant de la pyrite (53,4 % de S)
    df["Sulfures_pct_est"] = (S.fillna(0) / 10000 / 0.534).clip(upper=100).round(2)
    anom, score = [], []
    for i in df.index:
        a = [e for e in ("As", "Cu", "Zn", "Pb", "S", "Sb", "Mo", "Bi", "Ag") if e in df and df.at[i, e] >= s[e]]
        anom.append(", ".join(a))
        score.append(sum(min(3.0, df.at[i, e] / s[e]) for e in a))
    df["Anomalies"] = anom
    df["Score_mineralisation"] = np.round(score, 2)
    return df


def zones_anomales(df_classe, hole=None, ecart_max=1.0):
    """Regroupe les mesures anomales contigues en zones (From, To, elements, score max)."""
    d = df_classe[df_classe["Anomalies"] != ""]
    if hole is not None:
        d = d[d["HoleID"] == hole]
    out = []
    for h, g in d.sort_values(["HoleID", "From"]).groupby("HoleID"):
        cur = None
        for _, r in g.iterrows():
            if cur and r["From"] <= cur["To"] + ecart_max:
                cur["To"] = max(cur["To"], r["To"]); cur["els"] |= set(r["Anomalies"].split(", "))
                cur["score"] = max(cur["score"], r["Score_mineralisation"]); cur["n"] += 1
            else:
                if cur:
                    out.append(cur)
                cur = {"HoleID": h, "From": r["From"], "To": r["To"], "els": set(r["Anomalies"].split(", ")),
                       "score": r["Score_mineralisation"], "n": 1}
        if cur:
            out.append(cur)
    return pd.DataFrame([{"HoleID": z["HoleID"], "From": round(z["From"], 2), "To": round(z["To"], 2),
                          "Elements_anomaux": ", ".join(sorted(z["els"])), "Score_max": z["score"],
                          "Mesures": z["n"]} for z in out],
                        columns=["HoleID", "From", "To", "Elements_anomaux", "Score_max", "Mesures"])


# ---------------------------------------------------------------------------------------- jonction avec les logs
def _meme_trou(pxrf, r):
    for c in ("HoleID", "hole_id"):
        if c in r.index and pd.notna(r[c]):
            return pxrf[pxrf["HoleID"].astype(str) == str(r[c])]
    return pxrf


def par_intervalle(pxrf, log, de="From", a="To", elements=None):
    """Moyenne ponderee (en metres de recouvrement) des mesures pXRF sur chaque intervalle du log."""
    elements = elements or [e for e in ELEMENTS if e in pxrf]
    lignes = []
    for _, r in log.iterrows():
        p = _meme_trou(pxrf, r)
        p = p[(p["To"] > r[de]) & (p["From"] < r[a])]
        if p.empty:
            lignes.append({e: np.nan for e in elements} | {"Mesures_pxrf": 0})
            continue
        w = (np.minimum(p["To"], r[a]) - np.maximum(p["From"], r[de])).clip(lower=1e-6)
        lignes.append({e: float(np.average(p[e].fillna(0), weights=w)) if p[e].notna().any() else np.nan
                       for e in elements} | {"Mesures_pxrf": len(p)})
    return pd.DataFrame(lignes, index=log.index)


def concordance_groupe(log_pred, pxrf_classe, de="From", a="To", col_litho="Litho_pred"):
    """Part (en metres) des intervalles dont la lithologie predite tombe dans le groupe geochimique mesure."""
    ok = tot = 0.0
    det = []
    for _, r in log_pred.iterrows():
        code = str(r[col_litho]).strip().lower()
        attendu = code if code in GROUPES else LITHO_VERS_GROUPE.get(code)   # modele entraine sur le pXRF
        p = _meme_trou(pxrf_classe, r)
        p = p[(p["To"] > r[de]) & (p["From"] < r[a])]
        if attendu is None or p.empty:
            continue
        w = (np.minimum(p["To"], r[a]) - np.maximum(p["From"], r[de])).clip(lower=0)
        mesure = w.groupby(p["Groupe_geochimique"]).sum().idxmax()
        L = r[a] - r[de]
        tot += L
        ok += L * (mesure == attendu)
        det.append({"From": r[de], "To": r[a], "Litho_RocheNet": r[col_litho], "Groupe_attendu": attendu,
                    "Groupe_pXRF": mesure, "Accord": "oui" if mesure == attendu else "non"})
    return (ok / tot if tot else np.nan), pd.DataFrame(det)


# ---------------------------------------------------------------------------------------- etiquettes
def etiquettes_entrainement(pxrf_classe, part_min=0.5):
    """logs.csv (hole_id, de, a, litho, alteration, sulf_pct, veines_m, oxydation) construit a partir du pXRF.
    Les mesures contigues du meme groupe geochimique forment un intervalle ; litho = groupe geochimique ;
    alteration = alterations presentes sur au moins `part_min` des mesures de l'intervalle ;
    sulf_pct = moyenne des sulfures estimes (equivalent pyrite)."""
    lignes = []
    for h, g in pxrf_classe.sort_values(["HoleID", "From"]).groupby("HoleID"):
        blocs, cur = [], None
        for _, r in g.iterrows():
            if cur is not None and r["Groupe_geochimique"] == cur[0]["Groupe_geochimique"] and r["From"] <= cur[-1]["To"] + 1e-6:
                cur.append(r)
            else:
                if cur is not None:
                    blocs.append(cur)
                cur = [r]
        if cur is not None:
            blocs.append(cur)
        for b in blocs:
            alts = pd.Series([x for r in b for x in str(r["Alteration_pxrf"]).split(";") if x and x != "aucune"])
            garde = [a for a, n in alts.value_counts().items() if n / len(b) >= part_min]
            grp = b[0]["Groupe_geochimique"]
            lignes.append({"hole_id": h, "de": round(float(b[0]["From"]), 3), "a": round(float(b[-1]["To"]), 3),
                           "litho": grp, "alteration": ";".join(sorted(garde)) or "aucune",
                           "sulf_pct": round(float(np.mean([r["Sulfures_pct_est"] for r in b])), 2), "veines_m": np.nan,
                           "oxydation": "oxyde" if grp == "latéritique / oxydé" else np.nan})
    return pd.DataFrame(lignes, columns=["hole_id", "de", "a", "litho", "alteration", "sulf_pct", "veines_m", "oxydation"])


# ---------------------------------------------------------------------------------------- donnees d'exemple
_BASE = {  # ppm
    "basalte": dict(Si=230000, Al=75000, Fe=85000, Ca=70000, K=4000, Ti=8000, Mn=1300, S=500, Cu=110, Zn=100, Pb=5, As=3, Zr=90, Sr=200, Rb=10, Cr=250, Ni=120),
    "gabbro": dict(Si=225000, Al=80000, Fe=80000, Ca=80000, K=3000, Ti=6000, Mn=1200, S=600, Cu=90, Zn=80, Pb=4, As=2, Zr=60, Sr=250, Rb=8, Cr=300, Ni=150),
    "schiste": dict(Si=280000, Al=80000, Fe=50000, Ca=20000, K=20000, Ti=4000, Mn=800, S=1500, Cu=60, Zn=90, Pb=15, As=10, Zr=150, Sr=150, Rb=80, Cr=120, Ni=60),
    "granodiorite": dict(Si=320000, Al=80000, Fe=25000, Ca=25000, K=25000, Ti=2500, Mn=500, S=300, Cu=20, Zn=50, Pb=20, As=2, Zr=160, Sr=400, Rb=100, Cr=30, Ni=15),
    "saprolite": dict(Si=220000, Al=110000, Fe=120000, Ca=3000, K=6000, Ti=6000, Mn=900, S=200, Cu=80, Zn=60, Pb=10, As=15, Zr=180, Sr=40, Rb=30, Cr=300, Ni=100),
    "quartz_filonien": dict(Si=420000, Al=8000, Fe=10000, Ca=3000, K=3000, Ti=300, Mn=100, S=1000, Cu=30, Zn=20, Pb=10, As=40, Zr=10, Sr=20, Rb=10, Cr=10, Ni=5),
    "breche_hydrothermale": dict(Si=370000, Al=40000, Fe=30000, Ca=10000, K=15000, Ti=1500, Mn=400, S=3000, Cu=80, Zn=60, Pb=30, As=60, Zr=60, Sr=80, Rb=60, Cr=50, Ni=20),
    "minerai_sulfure": dict(Si=60000, Al=10000, Fe=300000, Ca=5000, K=1000, Ti=300, Mn=300, S=300000, Cu=20000, Zn=30000, Pb=15000, As=800, Zr=10, Sr=10, Rb=5, Cr=10, Ni=50),
}


def synthetique_depuis_logs(logs, pas=0.5, graine=7):
    """Mesures pXRF d'exemple (une tous les `pas` m) coherentes avec logs.csv des caisses synthetiques."""
    rng = np.random.default_rng(graine)
    lignes = []
    for h, g in logs.groupby("hole_id"):
        g = g.sort_values("de")
        for p in np.arange(g["de"].min() + pas / 2, g["a"].max(), pas):
            r = g[(g["de"] <= p) & (g["a"] > p)]
            if r.empty:
                continue
            r = r.iloc[0]
            c = dict(_BASE.get(str(r["litho"]), _BASE["schiste"]))
            sp = float(r["sulf_pct"]) if pd.notna(r["sulf_pct"]) else 0.0
            if str(r["litho"]) != "minerai_sulfure":
                c["S"] += 5340 * sp; c["Fe"] += 4660 * sp; c["As"] += 25 * sp ** 1.5; c["Cu"] += 40 * sp
            alt = str(r.get("alteration", ""))
            if "sericite" in alt: c["K"] *= 1.6
            if "carbonate" in alt: c["Ca"] += 45000
            if "silicification" in alt: c["Si"] += 60000
            if "hematite" in alt: c["Fe"] += 35000
            if str(r.get("oxydation", "")) == "oxyde": c["S"] *= 0.05
            v = float(r["veines_m"]) if pd.notna(r["veines_m"]) else 0.0
            c["Si"] += 1500 * v
            mes = {e: max(0.0, x * rng.lognormal(0, 0.12)) for e, x in c.items()}
            lignes.append({"HoleID": h, "Profondeur": round(float(p), 2), **{e: round(x, 1) for e, x in mes.items()}})
    return pd.DataFrame(lignes)
