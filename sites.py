"""
sites.py - RocheNet : gestion multi-sites de l'orientation structurale
======================================================================
Chaque site a ses propres conventions, rangees dans des fichiers CSV :

RocheNet_notebook/
  sites/sites.csv            un site par ligne (BOH/TOH, sens de beta, declinaison...)
  sites/declinaisons.csv     Site;Annee;Declinaison   (une ligne par annee de survey)
  sites/colonnes.csv         Site;Table;Nom_RocheNet;Nom_fichier   (facultatif)
  donnees_structurales/<SITE>/mesures_structurales.csv
  donnees_structurales/<SITE>/deviation.csv
  sorties_structurales/<SITE>/  (resultats)

Utilisation dans le notebook :
    import sites
    sites.initialiser()                 # cree les dossiers et fichiers la 1re fois
    sites.lister_sites()
    sites.ajouter_site("MON_SITE", reference="BOH", ...)
    df, tab = sites.traiter_site("MON_SITE")

Noms de colonnes attendus (sinon, les declarer dans sites/colonnes.csv) :
  mesures  : HoleID, Profondeur, Alpha, Beta  (+ Type, ou toute autre colonne)
  deviation: HoleID, Profondeur, Azimut, Inclinaison  (+ Type_azimut, Annee)
  Type_azimut : MAG (compas, corrige de la declinaison), VRAI (gyro nord vrai),
                GRILLE (grille UTM ou grille de la mine, corrigee de Rotation_grille).
Souterrain : sondages remontants (up-holes) geres via la colonne Inclinaison de sites.csv :
  "negatif_vers_bas" (-60 descend, +30 remonte), "positif_vers_bas" (+60 descend, -30 remonte)
  ou "absolu" (tous les trous descendent : surface uniquement).
  Rotation_grille : angle (deg) a ajouter a un azimut GRILLE pour obtenir le nord vrai.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import orientation_structurale as os_

DOSSIER_SITES = Path("sites")
DOSSIER_DONNEES = Path("donnees_structurales")
DOSSIER_SORTIES = Path("sorties_structurales")

F_SITES = DOSSIER_SITES / "sites.csv"
F_DECL = DOSSIER_SITES / "declinaisons.csv"
F_COLS = DOSSIER_SITES / "colonnes.csv"

COLONNES_SITES = ["Site", "Reference", "Beta_vers", "Beta_sens", "Declinaison_defaut",
                  "K_familles", "Separateur", "Decimal", "Latitude", "Longitude", "Commentaire",
                  "Inclinaison", "Rotation_grille"]
DEFAUTS_SITES = {"Inclinaison": "negatif_vers_bas", "Rotation_grille": 0.0}
OBLIGATOIRES = {
    "mesures": ["HoleID", "Profondeur", "Alpha", "Beta"],
    "deviation": ["HoleID", "Profondeur", "Azimut", "Inclinaison"],
}
FICHIERS = {"mesures": "mesures_structurales.csv", "deviation": "deviation.csv"}


SEPARATEURS = {"point-virgule": ";", "virgule": ",", "tabulation": "\t"}
DECIMALES = {"virgule": ",", "point": "."}


def _lire_cfg(chemin):
    return pd.read_csv(chemin, sep=";", decimal=",", dtype={"Site": str})


def _ecrire_cfg(df, chemin):
    df.to_csv(chemin, sep=";", decimal=",", index=False)

# ----------------------------------------------------------------------------
# 1. Creation et gestion des sites
# ----------------------------------------------------------------------------

def initialiser():
    """Cree l'arborescence et les fichiers de configuration (vides : les sites se creent ensuite)."""
    for d in (DOSSIER_SITES, DOSSIER_DONNEES, DOSSIER_SORTIES):
        d.mkdir(exist_ok=True)
    if not F_SITES.exists():
        _ecrire_cfg(pd.DataFrame(columns=COLONNES_SITES), F_SITES)
    if not F_DECL.exists():
        _ecrire_cfg(pd.DataFrame(columns=["Site", "Annee", "Declinaison"]), F_DECL)
    if not F_COLS.exists():
        _ecrire_cfg(pd.DataFrame(columns=["Site", "Table", "Nom_RocheNet", "Nom_fichier"]), F_COLS)
    print("Configuration prete dans :", DOSSIER_SITES.resolve())
    return lister_sites()


def lister_sites():
    df = _lire_cfg(F_SITES)
    for c, v in DEFAUTS_SITES.items():          # anciens fichiers sites.csv : colonnes ajoutees
        if c not in df:
            df[c] = v
        df[c] = df[c].fillna(v)
    return df


def ajouter_site(nom, reference="BOH", beta_vers="bas", beta_sens="horaire",
                 declinaison_defaut=0.0, k_familles=None, separateur="point-virgule", decimal="virgule",
                 latitude=None, longitude=None, commentaire="",
                 inclinaison="negatif_vers_bas", rotation_grille=0.0):
    """Ajoute (ou remplace) un site et cree son dossier de donnees."""
    nom = nom.upper().strip()
    if reference.upper() not in ("BOH", "TOH"):
        raise ValueError("reference doit etre 'BOH' ou 'TOH'")
    if beta_vers.lower() not in ("bas", "haut"):
        raise ValueError("beta_vers doit etre 'bas' ou 'haut'")
    if beta_sens.lower() not in ("horaire", "antihoraire"):
        raise ValueError("beta_sens doit etre 'horaire' ou 'antihoraire'")
    if separateur not in SEPARATEURS:
        raise ValueError(f"separateur doit etre parmi {list(SEPARATEURS)}")
    if decimal not in DECIMALES:
        raise ValueError(f"decimal doit etre parmi {list(DECIMALES)}")
    if inclinaison not in os_.CONVENTIONS_INCLINAISON:
        raise ValueError(f"inclinaison doit etre parmi {list(os_.CONVENTIONS_INCLINAISON)}")
    df = lister_sites() if F_SITES.exists() else pd.DataFrame(columns=COLONNES_SITES)
    df = df[df["Site"] != nom]
    ligne = pd.DataFrame([{"Site": nom, "Reference": reference.upper(), "Beta_vers": beta_vers.lower(),
                           "Beta_sens": beta_sens.lower(), "Declinaison_defaut": declinaison_defaut,
                           "K_familles": k_familles, "Separateur": separateur, "Decimal": decimal,
                           "Latitude": latitude, "Longitude": longitude, "Commentaire": commentaire,
                           "Inclinaison": inclinaison, "Rotation_grille": rotation_grille}])
    df = pd.concat([df, ligne], ignore_index=True) if len(df) else ligne
    _ecrire_cfg(df[COLONNES_SITES], F_SITES)
    (DOSSIER_DONNEES / nom).mkdir(parents=True, exist_ok=True)
    print(f"Site {nom} enregistre. Deposez ses fichiers dans : {(DOSSIER_DONNEES / nom).resolve()}")


def supprimer_site(nom, supprimer_donnees=False):
    """Retire un site de la configuration ; supprimer_donnees efface aussi ses mesures et ses resultats."""
    import shutil
    nom = nom.upper().strip()
    for f in (F_SITES, F_DECL, F_COLS):
        if f.exists():
            df = _lire_cfg(f)
            _ecrire_cfg(df[df["Site"] != nom], f)
    if supprimer_donnees:
        for d in (DOSSIER_DONNEES / nom, DOSSIER_SORTIES / nom):
            if d.exists():
                shutil.rmtree(d)


def remplacer_declinaisons(site, annees_valeurs):
    """Remplace toutes les declinaisons d'un site par {annee: valeur}."""
    site = site.upper().strip()
    df = _lire_cfg(F_DECL) if F_DECL.exists() else pd.DataFrame(columns=["Site", "Annee", "Declinaison"])
    df = df[df["Site"] != site]
    neuf = pd.DataFrame([{"Site": site, "Annee": int(a), "Declinaison": float(v)} for a, v in annees_valeurs.items()])
    df = pd.concat([df, neuf], ignore_index=True) if len(neuf) else df
    _ecrire_cfg(df.sort_values(["Site", "Annee"]) if len(df) else df, F_DECL)


def ajouter_declinaison(site, annee, valeur):
    """Declinaison magnetique (degres, Est positif) d'une annee de survey."""
    site = site.upper().strip()
    df = _lire_cfg(F_DECL) if F_DECL.exists() else pd.DataFrame(columns=["Site", "Annee", "Declinaison"])
    df = df[~((df["Site"] == site) & (df["Annee"].astype(int) == int(annee)))]
    ligne = pd.DataFrame([{"Site": site, "Annee": int(annee), "Declinaison": float(valeur)}])
    df = pd.concat([df, ligne], ignore_index=True) if len(df) else ligne
    _ecrire_cfg(df.sort_values(["Site", "Annee"]), F_DECL)


def ajouter_colonne(site, table, nom_rochenet, nom_fichier):
    """Ex. : ajouter_colonne('SITE_B', 'deviation', 'Azimut', 'AZI')."""
    site = site.upper().strip()
    if table not in OBLIGATOIRES:
        raise ValueError("table doit etre 'mesures' ou 'deviation'")
    df = _lire_cfg(F_COLS) if F_COLS.exists() else pd.DataFrame(
        columns=["Site", "Table", "Nom_RocheNet", "Nom_fichier"])
    df = df[~((df["Site"] == site) & (df["Table"] == table) & (df["Nom_RocheNet"] == nom_rochenet))]
    ligne = pd.DataFrame([{"Site": site, "Table": table, "Nom_RocheNet": nom_rochenet,
                           "Nom_fichier": nom_fichier}])
    df = pd.concat([df, ligne], ignore_index=True) if len(df) else ligne
    _ecrire_cfg(df, F_COLS)


def charger_site(nom):
    """Toute la configuration d'un site sous forme de dictionnaire."""
    nom = nom.upper().strip()
    s = lister_sites()
    s = s[s["Site"] == nom]
    if s.empty:
        raise ValueError(f"Site {nom} inconnu. Sites disponibles : {list(lister_sites()['Site'])}")
    cfg = s.iloc[0].to_dict()
    d = _lire_cfg(F_DECL)
    d = d[d["Site"] == nom]
    cfg["declinaisons"] = {int(a): float(v) for a, v in zip(d["Annee"], d["Declinaison"])}
    c = _lire_cfg(F_COLS) if F_COLS.exists() else pd.DataFrame(columns=["Site", "Table"])
    c = c[c["Site"] == nom]
    cfg["colonnes"] = {t: dict(zip(g["Nom_fichier"], g["Nom_RocheNet"])) for t, g in c.groupby("Table")}
    cfg["Separateur"] = SEPARATEURS.get(str(cfg.get("Separateur")).strip().lower(), ";")
    cfg["Decimal"] = DECIMALES.get(str(cfg.get("Decimal")).strip().lower(), ",")
    return cfg

# ----------------------------------------------------------------------------
# 2. Lecture et preparation des donnees d'un site
# ----------------------------------------------------------------------------

def _lire_table(cfg, table):
    chemin = DOSSIER_DONNEES / cfg["Site"] / FICHIERS[table]
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier manquant : {chemin.resolve()}")
    df = pd.read_csv(chemin, sep=cfg["Separateur"], decimal=cfg["Decimal"])
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=cfg["colonnes"].get(table, {}))
    manquantes = [c for c in OBLIGATOIRES[table] if c not in df]
    if manquantes:
        raise ValueError(f"{chemin.name} : colonnes manquantes {manquantes}. Colonnes trouvees : "
                         f"{list(df.columns)}. Declarez la correspondance avec ajouter_colonne().")
    df["HoleID"] = df["HoleID"].astype(str).str.strip()
    return df


def corriger_azimuts(dev, cfg):
    """Azimuts magnetiques -> nord vrai, selon l'annee du survey."""
    dev = dev.copy()
    defaut = float(cfg["Declinaison_defaut"])
    if "Type_azimut" not in dev:
        dev["Type_azimut"] = "MAG"
        print("Pas de colonne Type_azimut : tous les azimuts sont traites comme magnetiques.")
    dev["Type_azimut"] = dev["Type_azimut"].astype(str).str.upper().str.strip()
    inconnus = set(dev["Type_azimut"]) - {"MAG", "VRAI", "GRILLE"}
    if inconnus:
        print(f"Type_azimut inconnus {sorted(inconnus)} : traites comme non magnetiques (pas de correction).")
    mag = dev["Type_azimut"].eq("MAG")
    if "Annee" in dev:
        decl = dev["Annee"].map(lambda a: cfg["declinaisons"].get(int(a)) if pd.notna(a) else None)
        manq = sorted({int(a) for a in dev.loc[mag & decl.isna(), "Annee"].dropna()})
        if manq:
            print(f"Annees sans declinaison (defaut {defaut} utilise) : {manq} "
                  f"-> ajouter_declinaison('{cfg['Site']}', annee, valeur)")
        decl = decl.astype(float).fillna(defaut)
    else:
        decl = pd.Series(defaut, index=dev.index)
    grille = dev["Type_azimut"].eq("GRILLE")
    rot = float(cfg.get("Rotation_grille", 0.0) or 0.0)
    dev["Declinaison_appliquee"] = np.where(mag, decl, np.where(grille, rot, 0.0))
    dev["Azimut_brut"] = dev["Azimut"]
    dev["Azimut"] = (dev["Azimut"] + dev["Declinaison_appliquee"]) % 360
    return dev


def preparer(nom):
    """Lit les donnees d'un site et applique toutes ses conventions."""
    cfg = charger_site(nom)
    mes = _lire_table(cfg, "mesures")
    dev = _lire_table(cfg, "deviation")
    if cfg["Beta_sens"] == "antihoraire":
        mes["Beta"] = (360 - mes["Beta"]) % 360
    dev = corriger_azimuts(dev, cfg)
    conv = cfg["Inclinaison"]
    pl = os_.plongement(dev["Inclinaison"], conv)
    remontants = sorted(dev.loc[pl < 0, "HoleID"].unique())
    if remontants:
        print(f"Sondages remontants (convention {conv}) : {remontants}")
    if conv == "absolu" and (dev["Inclinaison"] > 0).any() and (dev["Inclinaison"] < 0).any():
        print("Attention : inclinaisons positives ET negatives avec la convention 'absolu'. "
              "S'il y a des up-holes, choisir 'negatif_vers_bas' ou 'positif_vers_bas'.")
    sans_dev = sorted(set(mes["HoleID"]) - set(dev["HoleID"]))
    if sans_dev:
        print(f"Sondages sans deviation (ignores) : {sans_dev}")
    return mes, dev, cfg

# ----------------------------------------------------------------------------
# 3. Traitement complet d'un site
# ----------------------------------------------------------------------------

def choisir_k_auto(table_k, seuil=3.0):
    """Plus petit k a partir duquel ajouter une famille gagne moins de `seuil` degres."""
    e = table_k["ecart_moyen_deg"].values
    for i in range(len(e) - 1):
        if e[i] - e[i + 1] < seuil:
            return int(table_k["k"].iloc[i])
    return int(table_k["k"].iloc[-1])


def traiter_site(nom, k=None, angle_max=30.0, sondages=None, k_max=6):
    """Calcul complet : orientations, familles, stereogramme, exports."""
    mes, dev, cfg = preparer(nom)
    if sondages is not None:
        mes = mes[mes["HoleID"].isin(sondages)]
    df = os_.calculer_orientations(mes, dev, reference=cfg["Reference"],
                                   beta_vers=cfg["Beta_vers"], declinaison=0.0,
                                   convention=cfg["Inclinaison"])
    if df.empty:
        raise ValueError("Aucune mesure calculee (verifier HoleID entre les deux fichiers).")
    tk = os_.tester_k(df["Pendage"], df["DirPendage"], k_max=min(k_max, max(1, len(df) // 5)))
    if k is None and pd.notna(cfg.get("K_familles")):
        k = int(cfg["K_familles"])
    k = k or choisir_k_auto(tk)
    lab, tab = os_.familles(df["Pendage"], df["DirPendage"], k, poids=df["Poids_Terzaghi"],
                            angle_max=angle_max)
    df["Famille"] = lab
    df.insert(0, "Site", cfg["Site"])
    tab.insert(0, "Site", cfg["Site"])

    sortie = DOSSIER_SORTIES / cfg["Site"]
    sortie.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie / "orientations.csv", sep=";", decimal=",", index=False)
    tab.to_csv(sortie / "familles.csv", sep=";", decimal=",", index=False)
    tk.to_csv(sortie / "choix_k.csv", sep=";", decimal=",", index=False)
    os_.tracer_stereogramme(df, tab, titre=f"{cfg['Site']} - {len(df)} poles, {k} familles",
                            fichier=sortie / "stereogramme.png")

    print(f"Site {cfg['Site']} | {df['HoleID'].nunique()} sondage(s) | {len(df)} mesures | "
          f"BOH/TOH={cfg['Reference']} | beta {cfg['Beta_sens']} vers le {cfg['Beta_vers']} | "
          f"inclinaison {cfg['Inclinaison']}")
    print(tk.to_string(index=False))
    print(f"k retenu = {k}")
    print(tab.to_string(index=False))
    print("Resultats dans :", sortie.resolve())
    return df, tab

# ----------------------------------------------------------------------------
# 4. Site de demonstration
# ----------------------------------------------------------------------------

def creer_demo():
    """Site DEMO (exemple : BOH, beta horaire vers le bas) avec 300 mesures synthetiques."""
    ajouter_site("DEMO", reference="BOH", beta_vers="bas", beta_sens="horaire",
                 declinaison_defaut=-4.8, commentaire="Donnees synthetiques de test")
    ajouter_declinaison("DEMO", 2026, -4.8)
    rng = np.random.default_rng(42)
    morceaux = []
    for i, (p, d, n) in enumerate([(80, 280, 150), (25, 150, 80), (60, 330, 70)]):
        pe, di = os_._tirage_fisher(p, d, 40, n, rng)
        morceaux.append(pd.DataFrame({"Pendage_vrai": pe, "Dir_vraie": di, "Famille_vraie": i + 1}))
    plans = pd.concat(morceaux, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    plans["HoleID"] = "DEMO01"
    plans["Profondeur"] = np.sort(rng.uniform(10, 250, len(plans))).round(2)
    dev = pd.DataFrame({"HoleID": "DEMO01", "Profondeur": [0, 100, 200, 250],
                        "Azimut": [100, 103, 107, 110], "Inclinaison": [-55, -53, -51, -50],
                        "Type_azimut": "MAG", "Annee": 2026})
    az, inc = os_.interpoler_deviation(dev, plans["Profondeur"].values)
    al, be = os_.plan_vers_alpha_beta(plans["Pendage_vrai"].values, plans["Dir_vraie"].values,
                                      az, inc, reference="BOH", beta_vers="bas", declinaison=-4.8)
    mes = plans[["HoleID", "Profondeur", "Famille_vraie"]].copy()
    mes["Alpha"] = np.clip(al + rng.normal(0, 2, len(al)), 0.5, 90).round(0)
    mes["Beta"] = ((be + rng.normal(0, 2, len(be))) % 360).round(0)
    dossier = DOSSIER_DONNEES / "DEMO"
    mes.to_csv(dossier / FICHIERS["mesures"], sep=";", decimal=",", index=False)
    dev.to_csv(dossier / FICHIERS["deviation"], sep=";", decimal=",", index=False)
    print("Site DEMO cree. Familles attendues : 80/280, 25/150, 60/330")
