"""
dashboard_rochenet.py - Tableau de bord du projet RocheNet
==========================================================
Analyse d'echantillons, logging de caisses de carottes, resultats, structural et projet,
a partir des fonctions de vos notebooks (rochenet_moteur.py).

Lancement (terminal, dans RocheNet_notebook, .venv actif) :
    streamlit run dashboard_rochenet.py
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).resolve().parent
os.chdir(DOSSIER)
sys.path.insert(0, str(DOSSIER))

st.set_page_config(page_title="RocheNet", page_icon="🪨", layout="wide")

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TABLES = {".csv", ".xlsx", ".xls"}
IGNORER = {".venv", "__pycache__", ".git", ".ipynb_checkpoints", "node_modules", "tuiles"}
F_JOURNAL = DOSSIER / "dashboard_resultats.json"

JOURNAL_DEFAUT = {
    "Classification des échantillons (synthétique)": [
        {"indicateur": "Exactitude sur le test (RocheNet_demo_execute)", "valeur": "98 à 100 %", "note": "42 images de test, données de démonstration"},
    ],
    "Carottes de sondage (synthétique)": [
        {"indicateur": "Concordance lithologique DD003 (RocheNet_Carottes_DD_execute)", "valeur": "98,3 %", "note": "pondérée en mètres"},
        {"indicateur": "Concordance lithologique annoncée", "valeur": "99,7 %", "note": "chaîne validée, filon retrouvé exactement"},
        {"indicateur": "Oxydation (précision par tuile)", "valeur": "94,7 %", "note": ""},
        {"indicateur": "Erreur RQD (fenêtres de 1,5 m)", "valeur": "1,6 pt", "note": ""},
    ],
    "Carottes NVCL réelles (12 sondages SA/WA)": [
        {"indicateur": "Exactitude par tuile (test)", "valeur": "48 %", "note": "étiquettes spectrales HyLogger, peu visibles sur photo"},
        {"indicateur": "Référence « toujours chlorite »", "valeur": "57,7 %", "note": "le modèle ne bat pas la référence"},
        {"indicateur": "Concordance 05KCD001 / BIRRIBIANA_1", "valeur": "50,3 % / 25,9 %", "note": "pondérée en mètres"},
    ],
    "Structural (photos synthétiques)": [
        {"indicateur": "Erreur alpha médiane", "valeur": "1,0°", "note": "164 traces, 91 % correctes"},
        {"indicateur": "Erreur bêta médiane", "valeur": "4,4°", "note": ""},
        {"indicateur": "Familles (photos seules)", "valeur": "81/280, 60/331, 22/142", "note": "vraies : 80/280, 60/330, 25/150"},
    ],
}


# =========================================================================== outils
def capturer(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


@st.cache_data(ttl=30, show_spinner=False)
def inventaire():
    lignes = []
    for racine, dossiers, fichiers in os.walk(DOSSIER):
        dossiers[:] = [d for d in dossiers if d not in IGNORER and not d.startswith(".")]
        for f in fichiers:
            p = Path(racine) / f
            try:
                s = p.stat()
            except OSError:
                continue
            lignes.append({"chemin": str(p.relative_to(DOSSIER)), "dossier": str(p.parent.relative_to(DOSSIER)),
                           "nom": f, "type": p.suffix.lower(), "taille_ko": round(s.st_size / 1024, 1),
                           "modifie": pd.Timestamp(s.st_mtime, unit="s").floor("min")})
    return pd.DataFrame(lignes, columns=["chemin", "dossier", "nom", "type", "taille_ko", "modifie"])


def lire_table(p):
    p = Path(p)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    brut = p.read_text(encoding="utf-8-sig", errors="replace")
    premiere = next((l for l in brut.splitlines() if l.strip()), "")
    sep = max([";", "\t", ","], key=premiere.count)
    return pd.read_csv(io.StringIO(brut), sep=sep, decimal="," if sep != "," else ".")


def lire_rgb(source):
    import cv2
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source))
    else:
        img = cv2.imdecode(np.frombuffer(source.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def moteur():
    import rochenet_moteur as rm
    return rm


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger(chemin_modele, chemin_meta):
    return moteur().charger_modele(chemin_modele, chemin_meta)


@st.cache_data(ttl=60, show_spinner=False)
def modeles_disponibles():
    """Associe chaque .keras a son meta JSON et a son type (roches / carottes)."""
    out = []
    for p in sorted(DOSSIER.rglob("*.keras")):
        if any(x in p.parts for x in IGNORER):
            continue
        metas = sorted(p.parent.glob("*meta*.json"))
        meta_p, meta = None, {}
        for m in metas:
            try:
                d = json.loads(m.read_text(encoding="utf-8"))
            except Exception:
                continue
            if ("carott" in p.stem) == ("lithos" in d):
                meta_p, meta = m, d
                break
        if meta_p is None and metas:
            meta_p = metas[0]
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        typ = "roches" if "classes" in meta else "carottes" if "lithos" in meta else "inconnu"
        spectral = typ == "carottes" and any(x in meta.get("lithos", []) for x in ["white-mica", "kaolin", "smectite"])
        out.append({"modele": str(p.relative_to(DOSSIER)), "meta": str(meta_p.relative_to(DOSSIER)) if meta_p else None,
                    "type": typ, "spectral": spectral, "classes": len(meta.get("classes", meta.get("lithos", []))),
                    "taille_mo": round(p.stat().st_size / 1e6, 1)})
    return pd.DataFrame(out, columns=["modele", "meta", "type", "spectral", "classes", "taille_mo"])


def journal():
    if F_JOURNAL.exists():
        try:
            return json.loads(F_JOURNAL.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return JOURNAL_DEFAUT


def plan_notebook(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    titres, erreurs, executees = [], 0, 0
    for c in cells:
        src = "".join(c.get("source", []))
        if c.get("cell_type") == "markdown":
            for l in src.splitlines():
                if l.lstrip().startswith("#"):
                    niv = len(l.lstrip()) - len(l.lstrip().lstrip("#"))
                    titres.append(("  " * (niv - 1)) + l.lstrip("# ").strip())
        elif c.get("cell_type") == "code":
            executees += bool(c.get("execution_count"))
            erreurs += sum(o.get("output_type") == "error" for o in c.get("outputs", []))
    return {"cellules": len(cells), "code": sum(c.get("cell_type") == "code" for c in cells),
            "executees": executees, "erreurs": erreurs, "titres": titres}


def strip_log(lith, hole, log_geol=None, couleurs=None, echantillons=None):
    fig, ax = plt.subplots(1, 5, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.3, 1.3, 1.3]})
    coul = lambda l: tuple(v / 255 for v in couleurs.get(l, (200, 200, 200))) if couleurs else "lightgrey"
    for _, r in lith.iterrows():
        ax[0].axhspan(r.From, r.To, color=coul(r.Litho_pred))
    ax[0].set_title("Litho prédite"); ax[0].set_xticks([])
    if log_geol is not None and len(log_geol):
        for _, r in log_geol.iterrows():
            ax[1].axhspan(r.de, r.a, color=coul(str(r.litho).strip().lower()))
    ax[1].set_title("Litho loggée"); ax[1].set_xticks([])
    mid = (lith.From + lith.To) / 2
    ax[2].plot(lith.Sulf_pct_pred, mid, "o-", c="goldenrod", label="modèle")
    ax[2].plot(lith.Sulf_pct_image, mid, ".--", c="grey", label="indice couleur")
    ax[3].plot(lith.Veines_m_pred, mid, "o-", c="steelblue")
    ax[4].plot(lith.RQD_est_pct, mid, "o-", c="firebrick")
    for a_, t in zip(ax[2:], ["Sulfures (%)", "Veines de quartz (/m)", "RQD estimé (%)"]):
        a_.set_title(t); a_.grid(alpha=0.3)
    ax[2].legend(fontsize=8)
    if echantillons is not None and len(echantillons):
        e = echantillons.dropna(subset=["From"])
        for _, r in e.iterrows():
            for a_ in ax:
                a_.axhline(r.From, color="black", lw=0.5, alpha=0.35)
            if r.Type.startswith("minéralisé"):
                ax[0].axhspan(r.From, r.To, xmin=0.82, xmax=1, color="crimson")
    ax[0].set_ylabel("Profondeur (m)"); ax[0].set_ylim(lith.To.max(), lith.From.min())
    if couleurs:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=coul(l), label=l) for l in couleurs], loc="lower center",
                   ncol=min(6, len(couleurs)), fontsize=8)
    fig.suptitle(f"Sondage {hole}"); fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    return fig


def fr(x, d=1):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


# =========================================================================== types de mine
PROFILS = {
    "Exploration": dict(
        code="explo", famille="ciel", court="exploration", saisie="exploration",
        desc="Sondages de reconnaissance (carottés, RC, aircore, RAB) depuis la surface, sur permis et prospects. "
             "Profil d'altération épais en tête (cuirasse, latérite, saprolite). Levés d'affleurements, de sols, de "
             "termitières, de tranchées et de sites d'orpaillage.",
        ech=(1.0, 2.0)),
    "Mine à ciel ouvert": dict(
        code="ciel", famille="ciel", court="ciel ouvert", saisie="surface",
        desc="Sondages forés depuis la surface, descendants. Profil d'altération supergène attendu en tête "
             "(saprolite, zone oxydée, zone de transition), puis roche fraîche.",
        ech=(0.5, 1.5)),
    "Mine souterraine": dict(
        code="ug", famille="ug", court="souterrain", saisie="souterrain",
        desc="Sondages forés depuis les galeries, souvent en éventail, montants et descendants. Roche fraîche ; "
             "azimuts parfois en grille de mine.",
        ech=(0.5, 1.0)),
}


def _remontants(dev):
    """Vrai si la table de deviation contient des sondages remontants (convention -60 = descend)."""
    try:
        d = lire_table(dev)
        col = next(c for c in d.columns if c.lower() in ("inclinaison", "dip", "inc"))
        return bool((pd.to_numeric(d[col], errors="coerce") > 0).any())
    except Exception:
        return False


@st.cache_data(ttl=60, show_spinner=False)
def type_jeu(dossier):
    """'ug' pour un jeu souterrain (sondages remontants ou nom en _ug), sinon 'ciel'."""
    d = DOSSIER / dossier
    if "_ug" in str(dossier).lower() or "souterr" in str(dossier).lower():
        return "ug"
    return "ug" if (d / "deviation.csv").exists() and _remontants(d / "deviation.csv") else "ciel"


@st.cache_data(ttl=60, show_spinner=False)
def type_site(nom):
    if "UG" in str(nom).upper().split("_") or "SOUTERR" in str(nom).upper():
        return "ug"
    dev = DOSSIER / "donnees_structurales" / str(nom) / "deviation.csv"
    return "ug" if dev.exists() and _remontants(dev) else "ciel"


# =========================================================================== sites
ETIQ_INCL = {"negatif_vers_bas": "−60 descend, +30 remonte (souterrain possible)",
             "positif_vers_bas": "+60 descend, −30 remonte (souterrain possible)",
             "absolu": "Tous les trous descendent (surface seulement)"}


def module_sites():
    import sites
    if not sites.F_SITES.exists():          # premiere ouverture : configuration + site d'exemple DEMO
        capturer(sites.initialiser)
        capturer(sites.creer_demo)
    return sites


def sites_configures():
    try:
        lst, _ = capturer(module_sites().lister_sites)
        return [str(x) for x in lst["Site"]]
    except Exception:
        return []


def choisir_site(label, key):
    """Liste des sites crees dans « Sites et conventions » ; saisie libre s'il n'y en a aucun."""
    noms = [n for n in sites_configures() if n != "DEMO"] or sites_configures()
    if noms:
        return st.selectbox(label, noms, key=key)
    return st.text_input(label, "", key=key, placeholder="Créez d'abord un site dans « Sites et conventions »").strip().upper()


# =========================================================================== pXRF
DOSSIER_PXRF = DOSSIER / "donnees_pxrf"
F_SEUILS = DOSSIER_PXRF / "seuils.json"
ELEMENTS_PROFIL = ["Si", "Fe", "Ca", "K", "S", "As", "Cu", "Zn", "Pb"]


def seuils_pxrf():
    import pxrf
    try:
        return {**pxrf.SEUILS_DEFAUT, **json.loads(F_SEUILS.read_text(encoding="utf-8"))}
    except Exception:
        return dict(pxrf.SEUILS_DEFAUT)


@st.cache_data(ttl=30, show_spinner=False)
def jeux_pxrf():
    """Jeux pXRF enregistres (donnees_pxrf/*.csv) et fichiers pxrf.csv places dans un dossier de caisses."""
    out = {}
    if DOSSIER_PXRF.exists():
        for f in sorted(DOSSIER_PXRF.glob("*.csv")):
            out[f.stem] = str(f)
    for f in sorted(DOSSIER.glob("*/pxrf.csv")):
        out[f"{f.parent.name} (pxrf.csv)"] = str(f)
    return out


def charger_pxrf(chemin):
    import pxrf
    d = pd.read_csv(chemin)
    d["HoleID"] = d["HoleID"].astype(str)
    if "From" not in d:                                   # fichier pxrf.csv brut dans un dossier de caisses
        fmt, corr = pxrf.detecter_format(d)
        d = pxrf.normaliser(d, fmt, corr)
    return pxrf.classer(d, seuils_pxrf())


def pxrf_du_sondage(hole, de=None, a=None):
    """Mesures pXRF classees d'un sondage, cherchees dans tous les jeux enregistres."""
    morceaux = []
    for chemin in jeux_pxrf().values():
        try:
            d = charger_pxrf(chemin)
        except Exception:
            continue
        d = d[d["HoleID"] == str(hole)]
        if de is not None:
            d = d[(d["To"] > de) & (d["From"] < a)]
        if len(d):
            morceaux.append(d)
    return pd.concat(morceaux, ignore_index=True).drop_duplicates(["From", "To"]) if morceaux else None


def figure_profils(pc, lith=None, couleurs=None, elements=None, titre=""):
    elements = [e for e in (elements or ELEMENTS_PROFIL) if e in pc and pc[e].notna().any()]
    n = len(elements) + (1 if lith is not None else 0)
    fig, ax = plt.subplots(1, max(n, 1), figsize=(1.7 * n + 1.5, 7), sharey=True)
    ax = np.atleast_1d(ax)
    k = 0
    if lith is not None:
        coul = lambda l: tuple(v / 255 for v in couleurs.get(l, (200, 200, 200))) if couleurs else "lightgrey"
        for _, r in lith.iterrows():
            ax[0].axhspan(r.From, r.To, color=coul(r.Litho_pred))
        ax[0].set_title("Litho\nRocheNet", fontsize=9); ax[0].set_xticks([]); k = 1
    seuils = seuils_pxrf()
    for i, e in enumerate(elements):
        a_ = ax[k + i]
        v = pc[e] / (10000 if e in ("Si", "Fe", "Ca", "K", "S") else 1)
        a_.plot(v, pc["Profondeur"], "-", lw=1, color="0.35")
        a_.scatter(v, pc["Profondeur"], s=6, color="0.2")
        if e in seuils and e in ("As", "Cu", "Zn", "Pb", "S"):
            a_.axvline(seuils[e] / (10000 if e == "S" else 1), color="firebrick", lw=0.8, ls="--")
        a_.set_title(f"{e} ({'%' if e in ('Si', 'Fe', 'Ca', 'K', 'S') else 'ppm'})", fontsize=9)
        if e in ("As", "Cu", "Zn", "Pb"):
            a_.set_xscale("symlog", linthresh=10)
        a_.grid(alpha=0.3); a_.tick_params(labelsize=8)
    ax[0].set_ylabel("Profondeur (m)")
    ymax = pc["To"].max() if lith is None else max(pc["To"].max(), lith["To"].max())
    ymin = pc["From"].min() if lith is None else min(pc["From"].min(), lith["From"].min())
    ax[0].set_ylim(ymax, ymin)
    fig.suptitle(titre, fontsize=11); fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def phrase_pxrf(pc, de, a):
    """Phrase pXRF d'un intervalle (moyennes ponderees)."""
    import pxrf
    p = pc[(pc["To"] > de) & (pc["From"] < a)]
    if p.empty:
        return ""
    w = (np.minimum(p["To"], a) - np.maximum(p["From"], de)).clip(lower=1e-6)
    moy = lambda e: float(np.average(p[e].fillna(0), weights=w)) if e in p and p[e].notna().any() else np.nan
    grp = w.groupby(p["Groupe_geochimique"]).sum().idxmax()
    t = [f"pXRF ({len(p)} mesure(s)) : groupe {grp}"]
    maj = [f"{e} {fr(moy(e) / 10000, 1)} %" for e in ("Si", "Fe", "Ca", "K", "S") if not np.isnan(moy(e))]
    tr = [f"{e} {moy(e):.0f} ppm" for e in ("As", "Cu", "Zn", "Pb") if not np.isnan(moy(e))]
    t.append(", ".join(maj + tr))
    anom = sorted({x for v in p["Anomalies"] if v for x in v.split(", ")})
    if anom:
        t.append("anomalies : " + ", ".join(anom))
    return " ; ".join(t) + "."


# =========================================================================== navigation
inv = inventaire()
st.sidebar.title("RocheNet")
EXPLOIT = st.sidebar.radio("Type de projet", list(PROFILS), index=1, key="exploitation")
PROFIL = PROFILS[EXPLOIT]
st.sidebar.caption(PROFIL["desc"])
st.sidebar.divider()
# Mode developpeur : page « Projet et fichiers » visible seulement avec ?dev=1 a la fin de l'adresse
MODE_DEV = str(st.query_params.get("dev", "")).lower() in ("1", "oui", "true")
PAGES = ["Vue d'ensemble", "Sites et conventions", "Saisie de terrain", "Données pXRF", "Analyser un échantillon", "Analyser des caisses de carottes",
         "Résultats enregistrés", "Structural"] + (["Projet et fichiers"] if MODE_DEV else [])
page = st.sidebar.radio("Tableau de bord", PAGES)
if st.sidebar.button("Actualiser"):
    inventaire.clear(); modeles_disponibles.clear(); st.rerun()
if MODE_DEV:
    st.sidebar.caption(f"Mode développeur · {len(inv)} fichiers suivis\n\n{DOSSIER}")
MODELES = modeles_disponibles()

# =========================================================================== vue d'ensemble
if page == "Vue d'ensemble":
    st.title("RocheNet : logging de roches et de carottes")
    st.info(f"**{EXPLOIT}** — {PROFIL['desc']} Changez le type de projet en haut du menu.")
    jeux_all = sorted({str(Path(p).parent) for p in inv[inv["nom"] == "caisses.csv"]["chemin"]})
    try:
        import sites as _s
        _sites, _ = capturer(_s.lister_sites)
        _sites = list(_sites["Site"])
    except Exception:
        _sites = []
    k = st.columns(2)
    k[0].metric(f"Jeux de caisses ({PROFIL['court']})", sum(type_jeu(j) == PROFIL["famille"] for j in jeux_all))
    k[1].metric(f"Sites structuraux ({PROFIL['court']})", sum(type_site(x) == PROFIL["famille"] for x in _sites))
    st.write("Classification et description d'échantillons, logging automatique des caisses de carottes "
             "(lithologie, altération, sulfures, veines, oxydation, RQD), évaluation sur données réelles NVCL "
             "et orientation structurale.")
    c = st.columns(5)
    c[0].metric("Notebooks", int((inv["type"] == ".ipynb").sum()))
    c[1].metric("Scripts Python", int((inv["type"] == ".py").sum()))
    c[2].metric("Modèles entraînés", len(MODELES))
    c[3].metric("Images", int(inv["type"].isin(IMAGES).sum()))
    c[4].metric("Tables", int(inv["type"].isin(TABLES).sum()))
    st.subheader("Modèles trouvés")
    if MODELES.empty:
        st.info("Aucun fichier .keras trouvé.")
    else:
        st.dataframe(MODELES.assign(usage=MODELES.apply(
            lambda r: "échantillons de roche" if r.type == "roches" else
            ("caisses, groupes minéraux spectraux (NVCL)" if r.spectral else "caisses de carottes") if r.type == "carottes" else "?", axis=1)),
            hide_index=True, width="stretch")
    st.subheader("Résultats clés")
    st.caption("Repris de vos notebooks exécutés. Modifiez ou complétez, puis enregistrez (dashboard_resultats.json).")
    nouveau = {}
    for bloc, lignes in journal().items():
        st.markdown(f"**{bloc}**")
        nouveau[bloc] = st.data_editor(pd.DataFrame(lignes), num_rows="dynamic", width="stretch", hide_index=True,
                                       key="j_" + bloc).fillna("").to_dict("records")
    if st.button("Enregistrer le journal"):
        F_JOURNAL.write_text(json.dumps(nouveau, ensure_ascii=False, indent=2), encoding="utf-8")
        st.success("Journal enregistré.")

# =========================================================================== sites et conventions
elif page == "Sites et conventions":
    st.title("Sites et conventions")
    st.write("Chaque site (mine, permis, projet) a ses propres conventions de mesure sur carotte orientée. "
             "Elles servent au calcul des orientations structurales (page Structural).")
    sites = module_sites()
    lst, _ = capturer(sites.lister_sites)
    if len(lst):
        st.dataframe(lst[["Site", "Reference", "Beta_vers", "Beta_sens", "Inclinaison", "Declinaison_defaut",
                          "Rotation_grille", "Commentaire"]], hide_index=True, width="stretch")
    else:
        st.info("Aucun site pour l'instant : créez le premier ci-dessous.")
    NOUVEAU = "➕ Nouveau site"
    choix = st.selectbox("Créer ou modifier", [NOUVEAU] + list(lst["Site"]))
    if choix == NOUVEAU:
        base = dict(Site="", Reference="BOH", Beta_vers="bas", Beta_sens="horaire",
                    Inclinaison="negatif_vers_bas", Declinaison_defaut=0.0,
                    Rotation_grille=0.0, Commentaire="")
        decl0 = pd.DataFrame(columns=["Annee", "Declinaison"])
    else:
        base = lst[lst["Site"] == choix].iloc[0].to_dict()
        d = sites._lire_cfg(sites.F_DECL)
        decl0 = d[d["Site"] == choix][["Annee", "Declinaison"]].reset_index(drop=True)
    txt = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    with st.form(f"form_site_{choix}"):
        nom = st.text_input("Nom du site", txt(base["Site"]), disabled=choix != NOUVEAU,
                            placeholder="ex. nom de la mine ou du permis")
        c1, c2, c3 = st.columns(3)
        ref = c1.radio("Ligne d'orientation", ["BOH", "TOH"], index=["BOH", "TOH"].index(base["Reference"]),
                       horizontal=True, help="BOH : bas du trou ; TOH : haut du trou")
        bv = c2.radio("Bêta mesuré vers", ["bas", "haut"], index=["bas", "haut"].index(base["Beta_vers"]),
                      horizontal=True, help="Point de l'ellipse visé par bêta")
        bs = c3.radio("Sens de bêta", ["horaire", "antihoraire"],
                      index=["horaire", "antihoraire"].index(base["Beta_sens"]), horizontal=True,
                      help="En regardant vers le fond du trou")
        incl = st.selectbox("Signe de l'inclinaison des sondages", list(ETIQ_INCL),
                            index=list(ETIQ_INCL).index(base["Inclinaison"]), format_func=ETIQ_INCL.get)
        c4, c5 = st.columns(2)
        decl = c4.number_input("Déclinaison magnétique par défaut (°, Est positif)",
                               value=float(base["Declinaison_defaut"] or 0), step=0.1,
                               help="Corrige les azimuts de type MAG sans année connue")
        rot = c5.number_input("Rotation de la grille de mine (°)", value=float(base["Rotation_grille"] or 0), step=0.1,
                              help="À ajouter aux azimuts de type GRILLE pour obtenir le nord vrai")
        com = st.text_input("Commentaire", txt(base.get("Commentaire")), placeholder="Pays, région, remarques…")
        st.caption("Déclinaison par année de survey (azimuts MAG ; valeurs du calculateur NOAA) :")
        decls = st.data_editor(decl0, num_rows="dynamic", width="stretch", hide_index=True,
                               column_config={"Annee": st.column_config.NumberColumn("Année", format="%d", min_value=1950,
                                                                                      max_value=2100),
                                              "Declinaison": st.column_config.NumberColumn("Déclinaison (°)", step=0.1)})
        ok = st.form_submit_button("Enregistrer le site", type="primary")
    if ok:
        nom = "_".join(nom.strip().upper().split())
        if not nom:
            st.error("Donnez un nom au site.")
        elif choix == NOUVEAU and nom in set(lst["Site"]):
            st.error(f"Le site {nom} existe déjà : choisissez-le dans la liste pour le modifier.")
        else:
            capturer(sites.ajouter_site, nom, reference=ref, beta_vers=bv, beta_sens=bs, declinaison_defaut=decl,
                     inclinaison=incl, rotation_grille=rot, commentaire=com)
            sites.remplacer_declinaisons(nom, {int(r["Annee"]): float(r["Declinaison"])
                                               for _, r in decls.dropna().iterrows()})
            type_site.clear()
            st.success(f"Site {nom} enregistré.")
            st.rerun()
    if choix != NOUVEAU:
        with st.expander(f"Supprimer le site {choix}"):
            donnees = st.checkbox("Supprimer aussi ses mesures structurales et ses résultats")
            conf = st.checkbox(f"Je confirme la suppression de {choix}")
            if st.button("Supprimer", disabled=not conf):
                sites.supprimer_site(choix, donnees)
                type_site.clear()
                st.success(f"Site {choix} supprimé.")
                st.rerun()
    st.caption("Le site DEMO est un exemple (300 mesures synthétiques) : vous pouvez le supprimer.")

# =========================================================================== saisie de terrain
elif page == "Saisie de terrain":
    import modeles_terrain as mt
    st.title("Saisie de terrain")
    st.write("Fiches de saisie pour les géologues : collars, déviation, log géologique, structures, géotechnique, "
             "échantillons et photos de caisses. Une fois remplies, elles alimentent RocheNet, et le log géologique "
             "sert d'étiquettes pour réentraîner le modèle sur de vraies carottes.")
    type_mine = PROFIL["saisie"]
    FS = mt.feuilles(type_mine)
    if type_mine == "exploration":
        st.info("**Mode exploration** (choisi en haut du menu). Collars : permis, prospect, **type de forage** (DD, RC, "
                "aircore, RAB), **cible testée**, implantation ; sondages descendants. Log : profil d'altération "
                "(cuirasse, latérite, saprolite…). Géotechnique : degré d'altération W1–W6. Cartographie : **levés "
                "d'exploration** (affleurements, sols, termitières, sédiments de ruisseau, tranchées, puits, sites "
                "d'orpaillage), avec coordonnées et échantillons.")
    elif type_mine == "surface":
        st.info("**Mode mine à ciel ouvert** (choisi en haut du menu). Collars : fosse ou prospect, méthode "
                "d'implantation, altitude ; sondages descendants uniquement (inclinaison négative). Log : profil "
                "d'altération (cuirasse, latérite, saprolite…). Géotechnique : degré d'altération W1–W6 pour les "
                "talus. Cartographie : **levés de bancs** (fosse, banc, X Y Z).")
    else:
        st.info("**Mode mine souterraine** (choisi en haut du menu). Collars : niveau, galerie, chambre de forage, "
                "paroi du collet, sondage descendant / horizontal / remontant. Géotechnique : **Q de Barton** (Jn, Jr, "
                "Ja, Jw, SRF → Q et sa classe calculés). Cartographie : **levés de galerie** (niveau, galerie, "
                "chaînage, front / toit / parements).")
    t0, te, t1, t2, t3 = st.tabs(["Saisir ici", "Évaluer RocheNet", "Modèle Excel (terrain)", "Importer un classeur Excel",
                                  "Codes et feuilles"])
    with t0:
        c1, c2 = st.columns(2)
        with c1:
            site_s = choisir_site("Site", "site_saisie") or "SITE"
        geol_s = c2.text_input("Géologue (initiales)", "", key="geol_saisie")
        feuille = st.radio("Feuille", list(FS), horizontal=True,
                           format_func=lambda f: mt.nom_feuille(f, type_mine))
        cle_tab = f"saisie_{site_s}"
        if cle_tab not in st.session_state:
            st.session_state[cle_tab] = mt.charger_saisie(site_s, DOSSIER)
        tables_s = st.session_state[cle_tab]
        conf, dis = {}, []
        for col, _, regle, aide in FS[feuille]:
            if isinstance(regle, str):
                conf[col] = st.column_config.SelectboxColumn(col, options=mt.CODES[regle], help=aide or None)
            elif isinstance(regle, tuple) and regle[0] == "num":
                conf[col] = st.column_config.NumberColumn(col, min_value=regle[1], max_value=regle[2], help=aide or None)
            elif isinstance(regle, tuple) and regle[0] == "formule":
                conf[col] = (st.column_config.TextColumn if col == "Classe_Q" else st.column_config.NumberColumn)(
                    col, help="Calculée automatiquement", disabled=True)
                dis.append(col)
            else:
                conf[col] = st.column_config.TextColumn(col, help=aide or None)
        df_aff = mt.calculer_colonnes(feuille, tables_s[feuille])[[c[0] for c in FS[feuille]]]
        for col, _, regle, _ in FS[feuille]:
            if isinstance(regle, tuple) and col != "Classe_Q":
                df_aff[col] = pd.to_numeric(df_aff[col], errors="coerce")
            else:
                df_aff[col] = df_aff[col].astype("object").where(df_aff[col].notna(), None)
        st.caption("Ajoutez une ligne avec le « + » en bas du tableau. Les colonnes grisées sont calculées. "
                   "Pensez à enregistrer avant de changer de feuille.")
        if feuille == "Log_geologique":
            st.info("La lithologie est **reconnue par RocheNet** : analysez les caisses (page Analyser des caisses), puis "
                    "« Envoyer vers la saisie de terrain ». Ici, le géologue met seulement **Validation** à « validé » "
                    "si le modèle a raison, ou corrige la lithologie et met « corrigé ». Les lignes « à vérifier » ne "
                    "servent jamais à l'entraînement.")
        edite = st.data_editor(df_aff, num_rows="dynamic", width="stretch", hide_index=True, column_config=conf,
                               key=f"ed_{site_s}_{feuille}")
        b1, b2, b3 = st.columns(3)
        if b1.button("Enregistrer cette feuille", type="primary", width="stretch"):
            if feuille == "Collars" and len(edite):
                edite["Site"] = edite["Site"].fillna(site_s)
                edite["Type_sondage"] = edite["Type_sondage"].fillna("souterrain" if type_mine == "souterrain" else "surface")
                if geol_s:
                    edite["Geologue"] = edite["Geologue"].fillna(geol_s)
            chemin = mt.enregistrer_feuille(site_s, feuille, edite, DOSSIER)
            tables_s[feuille] = pd.read_csv(chemin, dtype=str)
            st.success(f"{mt.nom_feuille(feuille, type_mine)} enregistrée ({len(tables_s[feuille])} ligne(s)) dans "
                       f"{chemin.relative_to(DOSSIER)}.")
        prets = mt.tables_pour_controle({f: (edite.reindex(columns=mt.colonnes(f)) if f == feuille else tables_s[f])
                                         for f in mt.FEUILLES})
        if b2.button("Contrôler toutes les feuilles", width="stretch"):
            st.session_state[f"ctrl_{site_s}"] = mt.controler(prets, type_mine)
        b3.download_button("Télécharger la saisie (Excel)", mt.tables_vers_classeur(prets, site_s, geol_s, type_mine),
                           file_name=f"saisie_{site_s}.xlsx", width="stretch",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        r = mt.resume(prets)
        k = st.columns(len(r))
        for i, (lab, v) in enumerate(r.items()):
            k[i].metric(lab, fr(v, 1) if isinstance(v, float) else v)
        anom = st.session_state.get(f"ctrl_{site_s}")
        if anom is not None:
            n_err = int((anom["Niveau"] == "erreur").sum()) if len(anom) else 0
            if anom.empty:
                st.success("Contrôle réussi : aucune anomalie.")
            else:
                (st.error if n_err else st.warning)(
                    f"{n_err} erreur(s) et {len(anom) - n_err} avertissement(s). La colonne Ligne donne la position "
                    "dans le tableau (1re ligne = 2).")
                st.dataframe(anom, hide_index=True, width="stretch")
            if st.button("Envoyer vers RocheNet", disabled=n_err > 0,
                         help="Bloqué tant qu'il reste des erreurs." if n_err else None):
                try:
                    ecrits, _ = capturer(mt.exporter_rochenet, prets, site_s, f"donnees_terrain/{site_s}", type_mine, DOSSIER)
                    st.success(f"{len(ecrits)} fichier(s) écrit(s) : logs.csv (étiquettes d'entraînement), caisses, "
                               "collars, géotechnique, échantillons et mesures structurales.")
                    inventaire.clear()
                except Exception as e:
                    st.error(f"L'export a échoué : {e}")
    with te:
        st.write("Comparaison des lithologies prédites par RocheNet aux vérifications du géologue "
                 "(lignes « validé » et « corrigé » du log géologique).")
        site_e = choisir_site("Site", "site_eval") or "SITE"
        ev = mt.evaluer_rochenet(mt.charger_saisie(site_e, DOSSIER)["Log_geologique"])
        if ev is None:
            st.info("Aucune ligne vérifiée pour ce site. Envoyez un log prédit depuis « Analyser des caisses de carottes », "
                    "puis faites valider ou corriger la lithologie dans « Saisir ici ».")
        else:
            ind, conf, par_conf, par_trou = ev
            k = st.columns(len(ind))
            for i, (lab, v) in enumerate(ind.items()):
                k[i].metric(lab, f"{fr(100 * v, 1)} %" if "Exactitude" in lab else (fr(v, 1) if isinstance(v, float) else v))
            st.markdown("**Matrice de confusion (mètres)** : en ligne la lithologie du géologue, en colonne celle de "
                        "RocheNet. La diagonale correspond aux bonnes réponses.")
            st.dataframe(conf, width="stretch")
            g, d = st.columns(2)
            g.markdown("**Exactitude selon la confiance du modèle**")
            g.dataframe(par_conf.assign(exactitude=lambda x: (100 * x["exactitude"]).round(1)), hide_index=True,
                        width="stretch", column_config={"exactitude": st.column_config.NumberColumn(format="%.1f %%")})
            g.caption("Si l'exactitude monte avec la confiance, le géologue peut se concentrer sur les intervalles "
                      "à faible confiance.")
            d.markdown("**Par sondage**")
            d.dataframe(par_trou.assign(exactitude=lambda x: (100 * x["exactitude"]).round(1)), hide_index=True,
                        width="stretch", column_config={"exactitude": st.column_config.NumberColumn(format="%.1f %%")})
            st.caption("Ces lignes vérifiées sont exportées dans logs.csv (Envoyer vers RocheNet) : elles servent "
                       "d'étiquettes pour réentraîner le modèle sur vos vraies carottes.")
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            site_m = choisir_site("Site", "site_modele")
        geol = c2.text_input("Géologue (initiales)", "")
        st.caption(f"Type de projet : {EXPLOIT.lower()} (choisi dans le menu). Les colonnes, l'exemple, les calculs "
                   "et la feuille de cartographie du classeur sont adaptés en conséquence.")
        st.download_button("Télécharger le classeur de saisie (Excel)", mt.creer_classeur(site_m, geol, type_mine),
                           file_name=f"fiches_terrain_{site_m or 'site'}.xlsx", type="primary",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.markdown("- **Cellules jaunes** : à remplir. **Cellules bleu-gris** : calculées (longueur, récupération, "
                    "RQD, fractures par mètre).\n"
                    "- **Listes déroulantes** pour tous les codes ; les valeurs hors limites (alpha 0–90°, bêta 0–360°…) "
                    "sont refusées à la saisie.\n"
                    "- **Ligne 2 = exemple** : tout HoleID commençant par EXEMPLE est ignoré à l'import.")
    with t2:
        f = st.file_uploader("Classeur rempli (.xlsx)", type=["xlsx"])
        if f is not None:
            try:
                tables = mt.lire_classeur(f)
            except Exception as e:
                st.error(f"Le classeur n'a pas pu être lu : {e}")
                st.stop()
            r = mt.resume(tables)
            k = st.columns(len(r))
            for i, (lab, v) in enumerate(r.items()):
                k[i].metric(lab, fr(v, 1) if isinstance(v, float) else v)
            anom = mt.controler(tables, type_mine)
            n_err = int((anom["Niveau"] == "erreur").sum()) if len(anom) else 0
            n_av = int((anom["Niveau"] == "avertissement").sum()) if len(anom) else 0
            if anom.empty:
                st.success("Contrôle réussi : aucune anomalie.")
            else:
                (st.error if n_err else st.warning)(f"{n_err} erreur(s) et {n_av} avertissement(s). "
                                                    "La colonne Ligne donne le numéro de ligne dans Excel.")
                st.dataframe(anom, hide_index=True, width="stretch")
                st.download_button("Télécharger le rapport de contrôle (CSV)", anom.to_csv(index=False),
                                   file_name="controle_fiches.csv")
            with st.expander("Aperçu des feuilles importées"):
                for nom, df in tables.items():
                    if len(df):
                        st.markdown(f"**{nom}** ({len(df)} ligne(s))")
                        st.dataframe(df, hide_index=True, width="stretch", height=200)
            st.subheader("Envoyer vers RocheNet")
            c1, c2 = st.columns(2)
            with c1:
                site_x = choisir_site("Site", "site_export") or "SITE"
            dossier_x = c2.text_input("Dossier du jeu de données", f"donnees_terrain/{site_x}")
            forcer = st.checkbox("Exporter malgré les erreurs", value=False, disabled=n_err == 0)
            if st.button("Exporter", type="primary", disabled=n_err > 0 and not forcer):
                try:
                    ecrits, journal_x = capturer(mt.exporter_rochenet, tables, site_x, dossier_x, type_mine, DOSSIER)
                    st.success(f"{len(ecrits)} fichier(s) écrit(s).")
                    st.code("\n".join(str(Path(e).relative_to(DOSSIER)) if Path(e).is_absolute() else str(e) for e in ecrits))
                    st.caption("Déposez les photos des caisses dans le dossier photos_caisses du jeu de données. "
                               "Le site structural se calcule ensuite dans la page Structural.")
                    inventaire.clear()
                except Exception as e:
                    st.error(f"L'export a échoué : {e}")
    with t3:
        st.markdown("**Feuilles du classeur**")
        st.caption(f"Colonnes du mode {EXPLOIT.lower()}.")
        st.table(pd.DataFrame([(mt.nom_feuille(n, type_mine), ", ".join(c[0] for c in cols)) for n, cols in FS.items()],
                              columns=["Feuille", "Colonnes"]))
        st.markdown("**Listes de codes** (modifiables dans la feuille Codes du classeur)")
        st.table(pd.DataFrame([(n, ", ".join(v)) for n, v in mt.CODES.items()], columns=["Liste", "Valeurs"]))

# =========================================================================== donnees pXRF
elif page == "Données pXRF":
    import pxrf
    st.title("Données pXRF")
    st.write("Mesures de fluorescence X portable sur les carottes : chimie objective de chaque passe (Si, Fe, Ca, K, "
             "S, As, Cu, Zn, Pb…). Elles complètent la photo dans l'analyse des caisses, signalent les anomalies et "
             "peuvent servir d'étiquettes pour entraîner RocheNet. Avec la saisie de terrain, la photo, la chimie et "
             "le géologue se contrôlent mutuellement.")
    t1, t2, t3, t4 = st.tabs(["Importer", "Visualiser", "Étiquettes d'entraînement", "Seuils"])
    with t1:
        st.markdown("**Formats acceptés** : une mesure par point (HoleID, Profondeur, éléments) ; une mesure par "
                    "intervalle (HoleID, From, To, éléments) ; export brut de l'appareil (Olympus Vanta, Niton…), "
                    "si chaque mesure est nommée « SONDAGE_PROFONDEUR » (ex. DD003_12.5). Concentrations en ppm, en % "
                    "ou en oxydes (SiO2, Fe2O3 %) : tout est converti en ppm. Les colonnes d'erreur sont ignorées.")
        f = st.file_uploader("Fichier pXRF (CSV ou Excel)", type=["csv", "txt", "xlsx", "xls"], key="up_pxrf")
        if f is not None:
            try:
                brut = pxrf.lire_brut(f)
            except Exception as e:
                st.error(f"Le fichier n'a pas pu être lu : {e}")
                st.stop()
            fmt, corr = pxrf.detecter_format(brut)
            st.caption(f"{len(brut)} ligne(s), {len(corr['elements'])} élément(s) reconnu(s) : "
                       + ", ".join(sorted({v[0] for v in corr['elements'].values()})))
            noms_fmt = {"points": "Une mesure par point", "intervalles": "Une mesure par intervalle",
                        "brut": "Export brut de l'appareil"}
            fmt = st.radio("Format détecté", list(noms_fmt), index=list(noms_fmt).index(fmt),
                           format_func=noms_fmt.get, horizontal=True)
            with st.expander("Correspondance des colonnes", expanded=False):
                opts = ["—"] + list(brut.columns)
                champs = {"points": ["HoleID", "Profondeur"], "intervalles": ["HoleID", "From", "To"],
                          "brut": ["Echantillon"]}[fmt] + ["Photo"]
                for ch in champs:
                    v = st.selectbox(ch + (" (facultatif)" if ch == "Photo" else ""), opts,
                                     index=opts.index(corr[ch]) if corr.get(ch) in opts else 0, key=f"px_{ch}")
                    corr[ch] = None if v == "—" else v
            demi = st.number_input("Longueur représentée par une mesure ponctuelle (m, 0 = jusqu'aux mesures voisines)",
                                   0.0, 5.0, 0.0, 0.1) if fmt != "intervalles" else 0.0
            try:
                d = pxrf.normaliser(brut, fmt, corr, demi_pas=(demi / 2) or None)
                st.success(f"{len(d)} mesure(s) sur {d['HoleID'].nunique()} sondage(s) : "
                           + ", ".join(sorted(d['HoleID'].unique())[:12]))
                st.dataframe(d.head(50), hide_index=True, width="stretch", height=260)
                nom_jeu = st.text_input("Nom du jeu pXRF", Path(f.name).stem.replace(" ", "_"))
                if st.button("Enregistrer le jeu pXRF", type="primary"):
                    DOSSIER_PXRF.mkdir(exist_ok=True)
                    d.to_csv(DOSSIER_PXRF / f"{nom_jeu}.csv", index=False)
                    jeux_pxrf.clear()
                    st.success(f"Enregistré dans donnees_pxrf/{nom_jeu}.csv. Les sondages correspondants afficheront "
                               "leur chimie dans « Analyser des caisses de carottes ».")
            except Exception as e:
                st.error(str(e))
        st.divider()
        st.markdown("**Pas encore de données pXRF ?** Créez un jeu d'exemple cohérent avec les caisses synthétiques "
                    "(une mesure tous les 0,5 m, chimie tirée des logs du générateur).")
        jeux_logs = sorted({str(Path(p).parent) for p in inv[inv["nom"] == "logs.csv"]["chemin"]})
        if jeux_logs:
            c1, c2 = st.columns([2, 1])
            jl = c1.selectbox("Jeu de caisses", jeux_logs, key="px_exemple")
            if c2.button("Créer le jeu d'exemple", width="stretch"):
                ex = pxrf.synthetique_depuis_logs(lire_table(DOSSIER / jl / "logs.csv"))
                fmt_e, corr_e = pxrf.detecter_format(ex)
                DOSSIER_PXRF.mkdir(exist_ok=True)
                nom_ex = f"exemple_{Path(jl).name}"
                pxrf.normaliser(ex, fmt_e, corr_e).to_csv(DOSSIER_PXRF / f"{nom_ex}.csv", index=False)
                jeux_pxrf.clear()
                st.success(f"Jeu {nom_ex} créé ({len(ex)} mesures).")
        else:
            st.caption("Générez d'abord des caisses (2_ENTRAINER_MODELES.bat ou generer_caisses_carottes.py).")
    jeux = jeux_pxrf()
    with t2:
        if not jeux:
            st.info("Aucun jeu pXRF : importez un fichier ou créez le jeu d'exemple dans l'onglet Importer.")
        else:
            c1, c2 = st.columns(2)
            jv = c1.selectbox("Jeu pXRF", list(jeux), key="px_vis")
            pc_all = charger_pxrf(jeux[jv])
            hv = c2.selectbox("Sondage", sorted(pc_all["HoleID"].unique()), key="px_hole")
            pc = pc_all[pc_all["HoleID"] == hv].sort_values("From")
            k = st.columns(4)
            k[0].metric("Mesures", len(pc))
            k[1].metric("Profondeur (m)", f"{pc['From'].min():.1f} – {pc['To'].max():.1f}")
            k[2].metric("Mesures anomales", int((pc["Anomalies"] != "").sum()))
            k[3].metric("Sulfures max (éq. pyrite)", f"{fr(pc['Sulfures_pct_est'].max(), 1)} %")
            g, d_ = st.columns([1.4, 1])
            g.pyplot(figure_profils(pc, titre=f"Sondage {hv}"))
            d_.markdown("**Groupes géochimiques (mètres)**")
            d_.bar_chart((pc["To"] - pc["From"]).groupby(pc["Groupe_geochimique"]).sum().rename("mètres"),
                         horizontal=True)
            za = pxrf.zones_anomales(pc)
            d_.markdown("**Zones anomales**")
            if za.empty:
                d_.caption("Aucune mesure au-dessus des seuils.")
            else:
                d_.dataframe(za, hide_index=True, width="stretch")
            st.dataframe(pc, hide_index=True, width="stretch", height=300)
            st.download_button("Télécharger les mesures classées (CSV)", pc_all.to_csv(index=False),
                               file_name=f"pxrf_classe_{jv}.csv")
    with t3:
        st.write("Quand il n'y a pas encore de log validé par le géologue, le pXRF fournit les étiquettes : chaque passe reçoit un **groupe géochimique** (utilisé comme "
                 "lithologie), ses **altérations** (silicification, séricite, carbonate, hématite) et ses **sulfures "
                 "estimés**. Ces étiquettes servent à entraîner RocheNet sur les photos des mêmes caisses.")
        jeux_caisses = sorted({str(Path(p).parent) for p in inv[inv["nom"] == "caisses.csv"]["chemin"]
                               if (DOSSIER / Path(p).parent / "photos_caisses").exists()})
        if not jeux or not jeux_caisses:
            st.info("Il faut un jeu pXRF et un dossier de caisses photographiées (caisses.csv + photos_caisses).")
        else:
            c1, c2 = st.columns(2)
            je = c1.selectbox("Jeu pXRF", list(jeux), key="px_et")
            jc = c2.selectbox("Dossier des caisses", jeux_caisses, key="px_jc")
            pc_all = charger_pxrf(jeux[je])
            cs = lire_table(DOSSIER / jc / "caisses.csv")
            communs = sorted(set(cs["hole_id"].astype(str)) & set(pc_all["HoleID"]))
            if not communs:
                st.warning("Aucun sondage commun entre ce jeu pXRF et ces caisses (vérifiez les noms des sondages).")
            else:
                et = pxrf.etiquettes_entrainement(pc_all[pc_all["HoleID"].isin(communs)])
                k = st.columns(3)
                k[0].metric("Sondages communs", len(communs))
                k[1].metric("Intervalles étiquetés", len(et))
                k[2].metric("Groupes", et["litho"].nunique())
                st.dataframe(et, hide_index=True, width="stretch", height=260)
                if st.button("Enregistrer les étiquettes (logs_pxrf.csv)", type="primary"):
                    et.to_csv(DOSSIER / jc / "logs_pxrf.csv", index=False)
                    st.success(f"Étiquettes enregistrées dans {jc}/logs_pxrf.csv.")
                cmd = f'python entrainer_modeles.py --seulement carottes --donnees {jc} --logs logs_pxrf.csv'
                st.markdown("**Entraîner le modèle sur ces étiquettes** (terminal, dans le dossier RocheNet) :")
                st.code(cmd, language="text")
                st.caption("Le modèle est enregistré dans sorties_carottes_pxrf\\ : il apparaît ensuite dans "
                           "« Analyser des caisses de carottes » à côté du modèle d'origine. Sans carte graphique, "
                           "comptez de 30 minutes à plusieurs heures (ajoutez --rapide pour un essai).")
    with t4:
        st.write("Seuils (en ppm) des anomalies, des groupes géochimiques et des altérations. Les valeurs par défaut "
                 "sont indicatives : calibrez-les sur votre site (fonds géochimique, type de gisement, appareil).")
        sv = seuils_pxrf()
        tab = pd.DataFrame({"Paramètre": list(sv), "Seuil (ppm)": [float(v) for v in sv.values()]})
        ed = st.data_editor(tab, hide_index=True, width="stretch", disabled=["Paramètre"], height=560)
        c1, c2 = st.columns(2)
        if c1.button("Enregistrer les seuils", type="primary"):
            DOSSIER_PXRF.mkdir(exist_ok=True)
            F_SEUILS.write_text(json.dumps(dict(zip(ed["Paramètre"], ed["Seuil (ppm)"].astype(float))), indent=2),
                                encoding="utf-8")
            st.success("Seuils enregistrés.")
        if c2.button("Revenir aux valeurs par défaut"):
            F_SEUILS.unlink(missing_ok=True)
            st.rerun()

# =========================================================================== echantillon
elif page == "Analyser un échantillon":
    st.title("Analyser un échantillon de roche")
    st.write("Nature, minéralogie typique, structures, quartz, sulfures, oxydation et zones décisives (Grad-CAM), "
             "comme `analyser_roche()` du notebook de classification.")
    t_an, t_ds = st.tabs(["Analyser", "Jeu de données de roches"])
    with t_ds:
        import roches_demo
        rm_ds = moteur()
        DS = DOSSIER / "dataset_roches"
        F_FICHES = DS / "fiches_roches.json"
        EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        st.write("Les types de roches que le modèle apprend sont les sous-dossiers de **dataset_roches**. Ajoutez vos "
                 "vraies photos à un type existant, ou créez un nouveau type avec sa fiche descriptive, puis "
                 "réentraînez le modèle (2_ENTRAINER_MODELES.bat, choix 3).")
        classes_modele = set()
        for _, m in MODELES[MODELES["type"] == "roches"].iterrows():
            try:
                classes_modele |= set(json.loads((DOSSIER / m["meta"]).read_text(encoding="utf-8")).get("classes", []))
            except Exception:
                pass
        lignes = []
        types = sorted(set(rm_ds.BASE_ROCHES) | ({d.name for d in DS.iterdir() if d.is_dir()} if DS.exists() else set()))
        for t in types:
            fs = [f for f in (DS / t).iterdir() if f.suffix.lower() in EXT] if (DS / t).exists() else []
            n_demo = sum(f.name.startswith("demo_") for f in fs)
            fiche = rm_ds.BASE_ROCHES.get(t, {})
            lignes.append({"Type": t, "Nom": fiche.get("nom", "— (pas de fiche)"), "Famille": fiche.get("famille", ""),
                           "Vraies photos": len(fs) - n_demo, "Images de démo": n_demo,
                           "Connu du modèle": "oui" if t in classes_modele else "non"})
        tab_t = pd.DataFrame(lignes)
        k = st.columns(4)
        k[0].metric("Types décrits", len(rm_ds.BASE_ROCHES))
        k[1].metric("Types dans dataset_roches", int(((tab_t["Vraies photos"] + tab_t["Images de démo"]) > 0).sum()))
        k[2].metric("Vraies photos", int(tab_t["Vraies photos"].sum()))
        k[3].metric("Types connus du modèle", len(classes_modele))
        st.dataframe(tab_t, hide_index=True, width="stretch", height=380)
        manquants = [t for t in roches_demo.PALETTES_DEMO
                     if not ((DS / t).exists() and any(f.suffix.lower() in EXT for f in (DS / t).iterdir()))]
        a_entrainer = [t for t in tab_t.loc[(tab_t["Vraies photos"] + tab_t["Images de démo"]) > 0, "Type"]
                       if t not in classes_modele]
        if a_entrainer:
            st.info(f"{len(a_entrainer)} type(s) pas encore appris par le modèle : {', '.join(a_entrainer)}. "
                    "Réentraînez : double-cliquez sur 2_ENTRAINER_MODELES.bat et choisissez 3 (roches seulement).")
        if manquants:
            c1, c2 = st.columns([3, 1])
            c1.write(f"**{len(manquants)} type(s) sans aucune image** : {', '.join(manquants)}. Vous pouvez les "
                     "compléter par des images de démonstration (textures synthétiques, pour tester seulement).")
            if c2.button("Créer les images de démo", width="stretch"):
                with st.spinner("Création des images…"):
                    fait = roches_demo.generer(DS, 40, manquants)
                inventaire.clear()
                st.success(f"{len(fait)} type(s) ajouté(s), 40 images chacun.")
                st.rerun()
        st.divider()
        st.subheader("Ajouter des photos")
        NOUVEAU = "➕ Nouveau type de roche…"
        choix_t = st.selectbox("Type de roche", [NOUVEAU] + types, index=1 if types else 0, key="ds_type",
                               format_func=lambda t: t if t == NOUVEAU else f"{t} — {rm_ds.BASE_ROCHES.get(t, {}).get('nom', 'sans fiche')}")
        fiche_nv = None
        if choix_t == NOUVEAU:
            st.caption("Le code sert de nom de dossier : minuscules, sans accent ni espace (ex. metagabbro, jaspe, tonalite).")
            c1, c2 = st.columns(2)
            code = c1.text_input("Code du type", key="ds_code").strip().lower().replace(" ", "_")
            nom_r = c2.text_input("Nom affiché", key="ds_nom")
            c1, c2 = st.columns(2)
            famille = c1.text_input("Famille (ex. Magmatique plutonique mafique)", key="ds_fam")
            origine = c2.text_input("Origine", key="ds_ori")
            minera = st.text_area("Minéralogie typique (une ligne par minéral : « Minéral : proportion »)",
                                  "Quartz : 20–30 %\nPlagioclase : 40–60 %", key="ds_min")
            c1, c2, c3 = st.columns(3)
            texture = c1.text_input("Texture", key="ds_tex")
            structs = c2.multiselect("Structures", rm_ds.STRUCTURES, key="ds_str")
            quartz_n = c3.selectbox("Quartz", rm_ds.QUARTZ_NIVEAUX, key="ds_qz")
            c1, c2, c3 = st.columns(3)
            sulfs = c1.multiselect("Sulfures typiques", ["pyrite", "chalcopyrite", "galene", "sphalerite", "arsenopyrite",
                                                         "pyrrhotite", "molybdenite"], key="ds_sulf")
            couleur = c2.text_input("Couleur", key="ds_coul")
            durete = c3.text_input("Dureté (Mohs)", key="ds_dur")
            contexte = st.text_input("Contexte géologique", key="ds_ctx")
            import re as _re
            if code and not _re.fullmatch(r"[a-z][a-z0-9_]{1,40}", code):
                st.error("Code invalide : lettres minuscules sans accent, chiffres et _ uniquement.")
                code = ""
            elif code in types:
                st.error(f"Le type « {code} » existe déjà : choisissez-le dans la liste.")
                code = ""
            if code:
                mn = {}
                for l in minera.splitlines():
                    if ":" in l:
                        k_, v_ = l.split(":", 1)
                        mn[k_.strip()] = v_.strip()
                fiche_nv = dict(nom=nom_r or code, famille=famille, origine=origine, mineralogie=mn, texture=texture,
                                structures=structs, quartz=quartz_n, quartz_desc="", sulfures_typiques=sulfs,
                                sulfures_desc="", couleur=couleur, durete=durete, contexte=contexte)
            cible = code
        else:
            cible = choix_t
        photos = st.file_uploader("Photos de cet échantillon (plusieurs à la fois possible)", type=list(e[1:] for e in EXT),
                                  accept_multiple_files=True, key="ds_photos")
        retirer_demo = st.checkbox("Retirer les images de démonstration de ce type (recommandé dès que vous avez de "
                                   "vraies photos)", value=True)
        st.caption("Conseil : au moins 50 à 100 photos par type, sous des éclairages et des angles variés, sur le même "
                   "genre de support que celui que vous analyserez (échantillon à main, carotte sèche ou mouillée).")
        if st.button("Enregistrer", type="primary", disabled=not cible or (not photos and fiche_nv is None)):
            d = DS / cible
            d.mkdir(parents=True, exist_ok=True)
            if fiche_nv is not None:
                try:
                    tout = json.loads(F_FICHES.read_text(encoding="utf-8")) if F_FICHES.exists() else {}
                except Exception:
                    tout = {}
                tout[cible] = fiche_nv
                F_FICHES.write_text(json.dumps(tout, ensure_ascii=False, indent=2), encoding="utf-8")
                rm_ds.BASE_ROCHES[cible] = fiche_nv
            n_ok = 0
            for f in photos or []:
                nomf = Path(f.name).name
                if nomf.startswith("demo_"):
                    nomf = "photo_" + nomf
                cible_f = d / nomf
                i = 1
                while cible_f.exists():
                    cible_f = d / f"{Path(nomf).stem}_{i}{Path(nomf).suffix}"; i += 1
                cible_f.write_bytes(f.getvalue()); n_ok += 1
            n_sup = 0
            if retirer_demo and n_ok:
                for f in d.glob("demo_*"):
                    f.unlink(); n_sup += 1
            inventaire.clear()
            st.success(f"Type « {cible} » : {n_ok} photo(s) ajoutée(s)" + (f", {n_sup} image(s) de démo retirée(s)" if n_sup else "")
                       + (", fiche enregistrée" if fiche_nv is not None else "") + ". Réentraînez le modèle pour qu'il l'apprenne.")
    with t_an:
        dispo = MODELES[MODELES["type"] == "roches"]
        if dispo.empty:
            st.warning("Aucun modèle d'échantillons trouvé (fichier .keras avec un meta contenant « classes »).")
            st.stop()
        c1, c2 = st.columns([1, 1])
        choix = c1.selectbox("Modèle", dispo["modele"])
        meta_p = dispo.set_index("modele").loc[choix, "meta"]
        source = c2.radio("Image", ["Déposer une photo", "Choisir dans le projet"], horizontal=True)
        img = nom = None
        if source == "Déposer une photo":
            f = st.file_uploader("Photo d'échantillon", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if f is not None:
                img, nom = lire_rgb(f), f.name
        else:
            cand = inv[inv["type"].isin(IMAGES) & inv["dossier"].str.contains("dataset_roches|echantillon", case=False)]
            if cand.empty:
                cand = inv[inv["type"].isin(IMAGES)]
            nom = st.selectbox("Image", cand["chemin"].tolist()) if len(cand) else None
            if nom:
                img = lire_rgb(DOSSIER / nom)
        if img is not None:
            try:
                rm = moteur()
                modele, meta = charger(str(DOSSIER / choix), str(DOSSIER / meta_p) if meta_p else None)
                with st.spinner("Analyse…"):
                    t0 = time.time(); r = rm.analyser_echantillon(img, modele, meta); dt = time.time() - t0
            except ImportError as e:
                st.error(f"{e} Lancez le tableau de bord depuis le .venv qui contient TensorFlow.")
                st.stop()
            except Exception as e:
                st.error(f"L'analyse a échoué : {e}")
                st.stop()
            g, d = st.columns([1, 1.2])
            g.image(img, caption=nom, width="stretch")
            if r["_cam"] is not None:
                cam_img = rm.superposer_cam(r["_x"].astype(np.uint8), r["_cam"])
                g.image(cam_img, caption="Grad-CAM : zones décisives pour le modèle", width="stretch")
            with d:
                st.subheader(f"{r['roche']} — {r['confiance']:.0%}")
                if r["confiance"] < 0.5:
                    st.warning("Confiance faible : à vérifier avec un géologue.")
                probs = pd.Series(r["probabilites"]).head(5)
                st.bar_chart(probs, horizontal=True)
                st.markdown(rm.description_echantillon(r))
                st.caption(f"Analyse en {dt:.1f} s.")
            t1, t2, t3 = st.tabs(["Minéralogie typique", "Analyse d'image", "Masques"])
            with t1:
                if r["mineralogie"]:
                    st.table(pd.DataFrame(list(r["mineralogie"].items()), columns=["Minéral", "Proportion"]))
                st.write(f"Couleur : {r['couleur']} · Dureté (Mohs) : {r['durete']}")
                if r["sulfures_contexte"]:
                    st.write(f"Sulfures en contexte : {r['sulfures_contexte']}")
            with t2:
                st.table(pd.DataFrame([(k, str(v)) for k, v in r["analyse_image"].items()], columns=["Mesure", "Valeur"]))
            with t3:
                cols = st.columns(4)
                for i, (k, m) in enumerate(r["_masques"].items()):
                    cols[i % 4].image((m.astype(np.uint8) * 255), caption=k, width="stretch", clamp=True)
            export = {k: v for k, v in r.items() if not k.startswith("_")}
            st.download_button("Télécharger le rapport (JSON)", json.dumps(export, ensure_ascii=False, indent=2, default=str),
                               file_name=f"rapport_{Path(nom).stem}.json")

    # =========================================================================== caisses
elif page == "Analyser des caisses de carottes":
    st.title("Analyser des caisses de carottes")
    st.write("Rangées, tuiles, profondeurs, prédiction par tuile, log lithologique et régulier, RQD, zones d'intérêt "
             "et description de chaque intervalle, avec les fonctions du notebook RocheNet-Carottes.")
    dispo = MODELES[MODELES["type"] == "carottes"]
    if dispo.empty:
        st.warning("Aucun modèle de carottes trouvé (fichier .keras avec un meta contenant « lithos »).")
        st.stop()
    choix = st.selectbox("Modèle", dispo["modele"], format_func=lambda m: m + (
        "  (groupes minéraux spectraux NVCL)" if dispo.set_index("modele").loc[m, "spectral"] else ""))
    ligne = dispo.set_index("modele").loc[choix]
    if ligne["spectral"]:
        st.info("Ce modèle prédit des groupes minéraux HyLogger (chlorite, white-mica…), pas des lithologies de géologue.")
    source = st.radio("Photos", ["Jeu de données du projet (caisses.csv)", "Déposer des photos"], horizontal=True)
    caisses, log_geol, hole = [], None, "NOUVEAU"
    if source.startswith("Jeu"):
        tous = sorted({str(Path(p).parent) for p in inv[inv["nom"] == "caisses.csv"]["chemin"]
                       if (DOSSIER / Path(p).parent / "photos_caisses").exists()})
        jeux = [j for j in tous if type_jeu(j) == PROFIL["famille"]]
        if not tous:
            st.info("Aucun dossier avec caisses.csv et photos_caisses/.")
            st.stop()
        if not jeux:
            st.info(f"Aucun jeu de caisses de type {PROFIL['court']} : tous les jeux sont proposés.")
            jeux = tous
        jeu = st.selectbox("Dossier", jeux)
        cs = lire_table(DOSSIER / jeu / "caisses.csv")
        cs["hole_id"] = cs["hole_id"].astype(str)
        hole = st.selectbox("Sondage", sorted(cs["hole_id"].unique()))
        sel = cs[cs["hole_id"] == hole].sort_values("de")
        n_max = st.slider("Nombre de caisses à analyser", 1, len(sel), min(4, len(sel)))
        sel = sel.head(n_max)
        for r in sel.itertuples():
            p = DOSSIER / jeu / "photos_caisses" / r.photo
            if p.exists():
                rec = tuple(getattr(r, k, None) for k in ["x0", "y0", "x1", "y1"])
                caisses.append(dict(chemin=p, de=float(r.de), a=float(r.a), photo=r.photo,
                                    n_rangees=int(getattr(r, "n_rangees", 5) or 5),
                                    recadrage=rec if all(v is not None for v in rec) else None))
        lp = DOSSIER / jeu / "logs.csv"
        if lp.exists():
            lg = lire_table(lp)
            lg["hole_id"] = lg["hole_id"].astype(str)
            log_geol = lg[lg["hole_id"] == hole]
    else:
        hole = st.text_input("Nom du sondage (HoleID)", "NOUVEAU")
        fs = st.file_uploader("Photos de caisses (une ou plusieurs)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if fs:
            base = pd.DataFrame({"photo": [f.name for f in fs], "de": [5.0 * i for i in range(len(fs))],
                                 "a": [5.0 * (i + 1) for i in range(len(fs))], "n_rangees": 5})
            st.caption("Indiquez la profondeur de début et de fin de chaque caisse et son nombre de rangées.")
            tab = st.data_editor(base, hide_index=True, width="stretch", disabled=["photo"])
            par_nom = {f.name: f for f in fs}
            for r in tab.itertuples():
                caisses.append(dict(fichier=par_nom[r.photo], de=float(r.de), a=float(r.a), n_rangees=int(r.n_rangees),
                                    photo=r.photo, recadrage=None))
    f_px = st.file_uploader("Données pXRF de ce sondage (facultatif : sinon recherchées dans « Données pXRF »)",
                            type=["csv", "txt", "xlsx", "xls"], key="px_caisses")
    if caisses and st.button("Analyser", type="primary"):
        try:
            rm = moteur()
            modele, meta = charger(str(DOSSIER / choix), str(DOSSIER / ligne["meta"]) if ligne["meta"] else None)
            rm.configurer_carottes(meta)
            for c in caisses:
                c["img"] = lire_rgb(c.pop("chemin")) if "chemin" in c else lire_rgb(c.pop("fichier"))
            with st.spinner(f"Analyse de {len(caisses)} caisse(s)…"):
                t0 = time.time(); res = rm.analyser_sondage_images(caisses, modele, hole); res["duree"] = time.time() - t0
            res["couleurs"] = rm.couleurs_lithos()
            res["log_geol"] = log_geol
            res["hole"] = hole
            res["pxrf"] = None
            try:
                import pxrf
                if f_px is not None:
                    b_ = pxrf.lire_brut(f_px)
                    fm_, co_ = pxrf.detecter_format(b_)
                    pc_ = pxrf.classer(pxrf.normaliser(b_, fm_, co_), seuils_pxrf())
                    pc_ = pc_[(pc_["HoleID"] == str(hole)) & (pc_["To"] > res["de"]) & (pc_["From"] < res["a"])]
                    res["pxrf"] = pc_ if len(pc_) else None
                    if res["pxrf"] is None:
                        st.warning(f"Le fichier pXRF ne contient pas de mesure pour {hole} entre {res['de']:.1f} et "
                                   f"{res['a']:.1f} m.")
                else:
                    res["pxrf"] = pxrf_du_sondage(hole, res["de"], res["a"])
            except Exception as e:
                st.warning(f"Données pXRF non utilisées : {e}")
            st.session_state["caisses_res"] = res
        except ImportError as e:
            st.error(f"{e} Lancez le tableau de bord depuis le .venv qui contient TensorFlow.")
        except Exception as e:
            st.error(f"L'analyse a échoué : {e}")
    res = st.session_state.get("caisses_res")
    if res:
        rm = moteur()
        lith, reg, zi = res["lith"], res["reg"], res["zones"]
        m = st.columns(5)
        m[0].metric("Profondeur (m)", f"{res['de']:.0f} – {res['a']:.0f}")
        m[1].metric("Tuiles analysées", len(res["tuiles"]))
        m[2].metric("Intervalles lithologiques", len(lith))
        m[3].metric("RQD global (indicatif)", f"{res['rqd_global']:.0f} %")
        m[4].metric("Zones d'intérêt", len(zi))
        superg = lith[lith["Oxydation_pred"].isin(["oxyde", "transition"]) | (lith["Litho_pred"] == "saprolite")]
        if PROFIL["famille"] == "ciel":
            k = st.columns(3)
            sap = lith[lith["Litho_pred"] == "saprolite"]
            ox = lith[lith["Oxydation_pred"] == "oxyde"]
            tr = lith[lith["Oxydation_pred"].isin(["oxyde", "transition"])]
            k[0].metric("Base de la saprolite", f"{fr(sap['To'].max(), 2)} m" if len(sap) else "absente")
            k[1].metric("Base de la zone oxydée", f"{fr(ox['To'].max(), 2)} m" if len(ox) else "absente")
            k[2].metric("Début de la roche fraîche", f"{fr(tr['To'].max(), 2)} m" if len(tr) else f"{fr(res['de'], 2)} m")
            st.caption("Profil d'altération supergène prédit, utile pour le découpage oxydé / transition / frais de la fosse.")
        elif len(superg):
            st.warning(f"{len(superg)} intervalle(s) prédit(s) oxydé(s), en transition ou en saprolite : inhabituel en "
                       "souterrain. À vérifier (zone faillée, karst, erreur du modèle).")
        import pxrf
        modele_pxrf = set(lith["Litho_pred"].astype(str).str.lower()) <= set(pxrf.GROUPES)
        if res["log_geol"] is not None and len(res["log_geol"]) and not modele_pxrf:
            try:
                cc = rm.concordance(lith, res["log_geol"])
                (st.success if cc >= 0.8 else st.info)(
                    f"Concordance lithologique avec le log de référence : {fr(100 * cc, 1)} % (pondérée en mètres).")
            except Exception:
                pass
        pc = res.get("pxrf")
        if pc is not None:
            ccg, det_g = pxrf.concordance_groupe(lith, pc)
            za = pxrf.zones_anomales(pc)
            msg = f"pXRF : {len(pc)} mesure(s) sur ce sondage, {len(za)} zone(s) anomale(s)"
            if not np.isnan(ccg):
                msg += f" ; accord RocheNet / chimie : {fr(100 * ccg, 1)} % (groupes géochimiques, pondéré en mètres)"
            st.info(msg + ".")
            if len(za):                       # les anomalies pXRF deviennent des zones d'interet
                zi = pd.concat([zi.assign(Source="RocheNet (photo)"),
                                za.assign(Source="pXRF : " + za["Elements_anomaux"])], ignore_index=True)
                zi = zi.sort_values("From").reset_index(drop=True)
        else:
            det_g = None
            st.caption("Pas de données pXRF pour ce sondage : ajoutez-les dans « Données pXRF » ou avec le champ "
                       "ci-dessus pour vérifier la chimie et repérer les anomalies.")
        t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Description", "Caisses", "Strip log", "pXRF", "Logs", "Zones d'intérêt",
                                              "Plan d'échantillonnage"])
        with t1:
            st.markdown(f"**Sondage {res['hole']}**, {fr(res['de'], 2)} – {fr(res['a'], 2)} m, analysé en {res['duree']:.0f} s.")
            desc = [rm.decrire_intervalle(r) + ((" " + phrase_pxrf(pc, r.From, r.To)) if pc is not None else "")
                    for _, r in lith.iterrows()]
            for d_ in desc:
                st.markdown("- " + d_)
            texte = "\n\n".join(d_.replace("**", "") for d_ in desc)
            st.download_button("Télécharger la description (texte)", texte, file_name=f"description_{res['hole']}.txt")
            st.markdown("**Pré-logging** : envoyez ce log prédit dans la saisie de terrain. Le géologue n'aura plus "
                        "qu'à valider ou corriger la lithologie ; seules les lignes vérifiées serviront à réentraîner le modèle.")
            cpl1, cpl2 = st.columns([2, 1])
            with cpl1:
                site_pl = choisir_site("Site de la saisie", "site_prelog") or "SITE"
            if cpl2.button("Envoyer vers la saisie de terrain", width="stretch"):
                import modeles_terrain as mt
                n_pl = mt.prelog_depuis_rochenet(lith, site_pl, DOSSIER)
                st.session_state.pop(f"saisie_{site_pl}", None)
                st.success(f"{n_pl} intervalle(s) envoyé(s) dans Saisie de terrain → {site_pl} → Log géologique, "
                           "avec la validation « à vérifier ».")
            st.caption("Prédictions d'aide au logging, complétées par le pXRF quand il est disponible. "
                       "Le pXRF ne remplace pas les analyses de laboratoire certifiées.")
        with t2:
            for photo, img, tdf, rangees in res["apercus"]:
                st.image(rm.superposer_lithologies(img, tdf, res["couleurs"]),
                         caption=f"{photo} : {len(rangees)} rangées, {len(tdf)} tuiles colorées par lithologie prédite",
                         width="stretch")
            st.caption("Légende : " + ", ".join(res["couleurs"]))
        with t3:
            st.pyplot(strip_log(lith, res["hole"], res["log_geol"], res["couleurs"], st.session_state.get("plan")))
            if st.session_state.get("plan") is not None:
                st.caption("Traits fins : limites des échantillons ; bande rouge : échantillons minéralisés ou d'intérêt.")
        with t4:
            if pc is None:
                st.info("Pas de données pXRF pour ce sondage.")
            else:
                st.pyplot(figure_profils(pc, lith, res["couleurs"], titre=f"Sondage {res['hole']} : RocheNet et pXRF"))
                st.caption("Trait rouge pointillé : seuil d'anomalie. Fe, Si, Ca, K, S en % ; As, Cu, Zn, Pb en ppm.")
                if det_g is not None and len(det_g):
                    st.markdown("**Accord entre la lithologie RocheNet et le groupe géochimique pXRF**")
                    st.dataframe(det_g, hide_index=True, width="stretch")
                st.markdown("**Chimie moyenne par intervalle du log**")
                ch = pxrf.par_intervalle(pc, lith).round(0)
                st.dataframe(pd.concat([lith[["From", "To", "Litho_pred"]], ch], axis=1), hide_index=True, width="stretch")
        with t5:
            st.markdown("**Log lithologique**")
            st.dataframe(lith, hide_index=True, width="stretch")
            st.download_button("Télécharger le log lithologique (CSV)", lith.to_csv(index=False),
                               file_name=f"log_lithologique_{res['hole']}.csv")
            st.markdown("**Log régulier**")
            st.dataframe(reg, hide_index=True, width="stretch")
            st.download_button("Télécharger le log régulier (CSV)", reg.to_csv(index=False),
                               file_name=f"log_regulier_{res['hole']}.csv")
        with t6:
            if zi.empty:
                st.info("Aucune zone d'intérêt (seuils : sulfures ≥ 2 %, veines ≥ 5/m, ou silicification + séricite).")
            else:
                st.dataframe(zi, hide_index=True, width="stretch")
                st.download_button("Télécharger les zones (CSV)", zi.to_csv(index=False), file_name=f"zones_{res['hole']}.csv")
        with t7:
            st.write("Les limites respectent toujours les contacts lithologiques et les limites des zones d'intérêt.")
            mode = st.radio("Méthode", ["Longueurs fixes", "Longueurs variables (entre un minimum et un maximum)"],
                            horizontal=True)
            fixe = mode == "Longueurs fixes"
            c1, c2, c3 = st.columns(3)
            if fixe:
                l_min = c1.number_input("Zones minéralisées et d'intérêt (m)", 0.1, 5.0, PROFIL["ech"][0], 0.1,
                                        key="lmin_" + PROFIL["code"])
                l_max = c2.number_input("Roche stérile (m)", 0.2, 10.0, PROFIL["ech"][1], 0.1, key="lmax_" + PROFIL["code"])
                st.caption("Le reliquat en fin d'unité est rattaché au dernier échantillon s'il fait moins de la moitié "
                           "de la longueur fixe ; sinon il forme un échantillon plus court, signalé dans les remarques.")
            else:
                l_min = c1.number_input("Longueur minimale (m)", 0.1, 10.0, 0.5, 0.1)
                l_max = c2.number_input("Longueur maximale (m)", 0.2, 20.0, 1.5, 0.1)
            prefixe = c3.text_input("Préfixe des numéros", f"{res['hole']}_")
            c4, c5 = st.columns(2)
            garder = c4.checkbox("Garder un échantillon propre pour une zone minéralisée isolée plus courte que la longueur prévue",
                                 value=True)
            qa = c5.checkbox("Insérer des contrôles QA/QC (standard, blanc, duplicata)")
            n_qa = c5.number_input("Un contrôle tous les … échantillons", 5, 50, 20, 1, disabled=not qa)
            if l_max <= l_min:
                st.error("La longueur dans le stérile doit être supérieure à celle des zones minéralisées."
                         if fixe else "La longueur maximale doit être supérieure à la longueur minimale.")
            else:
                plan = rm.plan_echantillonnage(lith, zi, res["de"], res["a"], l_min, l_max, garder, prefixe,
                                               int(n_qa) if qa else None, mode="fixe" if fixe else "variable")
                st.session_state["plan"] = plan
                e = plan[plan["Type"] != "contrôle QA/QC"]
                k = st.columns(4)
                k[0].metric("Échantillons", len(e))
                k[1].metric("Dont minéralisés ou d'intérêt", int((e["Type"] != "stérile").sum()))
                k[2].metric("Contrôles QA/QC", int((plan["Type"] == "contrôle QA/QC").sum()))
                k[3].metric("Longueur moyenne", f"{fr(e['Longueur'].mean(), 2)} m")
                hors = e[e["Longueur"] < l_min - 1e-9]
                if len(hors) and not fixe:
                    st.info(f"{len(hors)} échantillon(s) plus court(s) que {fr(l_min, 1)} m : zones minéralisées isolées, "
                            "conservées pour ne pas les diluer.")
                st.dataframe(plan, hide_index=True, width="stretch",
                             column_config={"Longueur": st.column_config.NumberColumn(format="%.2f m")})
                st.download_button("Télécharger le plan d'échantillonnage (CSV)", plan.to_csv(index=False),
                                   file_name=f"plan_echantillonnage_{res['hole']}.csv", type="primary")
                st.caption("Le CSV (Echantillon, HoleID, From, To…) peut servir de bordereau d'envoi au laboratoire "
                           "et s'importe dans Leapfrog, Micromine, Datamine ou Surpac. À valider par le géologue.")

# =========================================================================== resultats enregistres
elif page == "Résultats enregistrés":
    st.title("Résultats enregistrés")
    t1, t2, t3 = st.tabs(["Classification des échantillons", "Logs de carottes prédits", "NVCL"])
    with t1:
        p = DOSSIER / "resultats_roches.csv"
        if p.exists():
            df = lire_table(p)
            c = st.columns(3)
            c[0].metric("Échantillons analysés", len(df))
            if "confiance" in df:
                c[1].metric("Confiance moyenne", f"{df['confiance'].mean():.0%}")
                c[2].metric("Confiance < 50 %", int((df["confiance"] < 0.5).sum()))
            if "roche" in df:
                st.bar_chart(df["roche"].value_counts())
            st.dataframe(df, hide_index=True, width="stretch", height=320)
        else:
            st.info("resultats_roches.csv introuvable.")
    with t2:
        logs = inv[inv["nom"].str.startswith("log_lithologique_")]
        if logs.empty:
            st.info("Aucun log prédit enregistré.")
        else:
            f = st.selectbox("Log lithologique", logs["chemin"].tolist())
            df = lire_table(DOSSIER / f)
            st.dataframe(df, hide_index=True, width="stretch")
            if {"From", "To", "Litho_pred"} <= set(df.columns):
                st.bar_chart((df["To"] - df["From"]).groupby(df["Litho_pred"]).sum().rename("mètres"))
            strip = DOSSIER / Path(f).parent / f"strip_log_{Path(f).stem.replace('log_lithologique_', '')}.png"
            if strip.exists():
                st.image(str(strip), width="stretch")
    with t3:
        st.warning("Étiquettes NVCL spectrales (HyLogger), peu visibles sur photo : 48 % par tuile contre 57,7 % "
                   "pour la référence « toujours chlorite ». Il faut des photos avec des étiquettes fiables "
                   "(log de géologue ou mesures pXRF).")
        p = DOSSIER / "sorties_nvcl" / "tableau_sondages.csv"
        if p.exists():
            st.markdown("**Tableau des sondages** (mètres photographiés, tuiles, mètres par groupe minéral)")
            st.dataframe(lire_table(p), hide_index=True, width="stretch")
        for jeu in ["donnees_nvcl", "donnees_nvcl_wa"]:
            q = DOSSIER / jeu / "source_nvcl.json"
            if q.exists():
                with st.expander(f"Source {jeu}"):
                    st.json(json.loads(q.read_text(encoding="utf-8")))
        q = DOSSIER / "exclusions_manuelles.csv"
        if q.exists():
            st.markdown("**Exclusions manuelles**")
            st.dataframe(lire_table(q), hide_index=True, width="stretch")

# =========================================================================== structural
elif page == "Structural":
    st.title("Orientation structurale")
    try:
        sites = module_sites()
        lst, _ = capturer(sites.lister_sites)
    except Exception as e:
        st.error(f"Le module structural n'a pas pu démarrer : {e}")
        st.stop()
    if lst.empty:
        st.info("Aucun site : créez-en un dans la page « Sites et conventions ».")
        st.stop()
    t1, t0, t2 = st.tabs(["Stéréogrammes", "Importer des mesures", "Photos annotées"])
    with t0:
        st.write("Déposez les mesures alpha / bêta sur carotte orientée et la déviation des sondages d'un site. "
                 "Les noms de colonnes courants sont reconnus (HoleID ou BHID, Profondeur ou Depth, Azimut ou AZI, "
                 "Inclinaison ou DIP…).")
        site_i = st.selectbox("Site", list(lst["Site"]), key="site_import")
        ALIAS_S = {"HoleID": ["holeid", "hole_id", "bhid", "hole", "sondage", "trou"],
                   "Profondeur": ["profondeur", "depth", "prof", "at", "md"],
                   "Alpha": ["alpha"], "Beta": ["beta"], "Type": ["type", "structure", "code", "type_structure"],
                   "Azimut": ["azimut", "azimuth", "azi", "az", "bearing"],
                   "Inclinaison": ["inclinaison", "dip", "inc", "inclination"],
                   "Type_azimut": ["type_azimut", "survey_type", "instrument"], "Annee": ["annee", "année", "year"]}

        def lire_struct(f, requis):
            d = lire_brut_struct(f)
            n = {str(c).strip().lower(): c for c in d.columns}
            ren = {}
            for ch, al in ALIAS_S.items():
                c = next((n[x] for x in al if x in n), None)
                if c is not None and c not in ren:
                    ren[c] = ch
            d = d.rename(columns=ren)
            manq = [c for c in requis if c not in d]
            return d, manq

        def lire_brut_struct(f):
            if f.name.lower().endswith((".xlsx", ".xls")):
                return pd.read_excel(f)
            t = f.getvalue().decode("utf-8-sig", errors="replace")
            sep = max([";", "\t", ","], key=t.splitlines()[0].count)
            return pd.read_csv(io.StringIO(t), sep=sep, decimal="," if sep != "," else ".")

        c1, c2 = st.columns(2)
        fm = c1.file_uploader("Mesures structurales (HoleID, Profondeur, Alpha, Beta, Type)", type=["csv", "txt", "xlsx"],
                              key="st_mes")
        fd = c2.file_uploader("Déviation (HoleID, Profondeur, Azimut, Inclinaison, Type_azimut, Annee)",
                              type=["csv", "txt", "xlsx"], key="st_dev")
        pret = {}
        for f, nom_t, req in [(fm, "mesures", ["HoleID", "Profondeur", "Alpha", "Beta"]),
                              (fd, "deviation", ["HoleID", "Profondeur", "Azimut", "Inclinaison"])]:
            if f is None:
                continue
            try:
                d, manq = lire_struct(f, req)
            except Exception as e:
                st.error(f"{f.name} : lecture impossible ({e}).")
                continue
            if manq:
                st.error(f"{f.name} : colonnes introuvables {manq}. Colonnes du fichier : {list(d.columns)}.")
            else:
                st.success(f"{f.name} : {len(d)} ligne(s), {d['HoleID'].nunique()} sondage(s).")
                pret[nom_t] = d
        if pret and st.button(f"Enregistrer dans le site {site_i}", type="primary"):
            dest = sites.DOSSIER_DONNEES / site_i
            dest.mkdir(parents=True, exist_ok=True)
            for nom_t, d in pret.items():
                d.to_csv(dest / sites.FICHIERS[nom_t], sep=";", decimal=",", index=False)
            st.success(f"Enregistré dans donnees_structurales/{site_i}. Calculez le site dans l'onglet Stéréogrammes.")
    with t1:
        sortie = DOSSIER / "sorties_structurales"
        c1, c2 = st.columns([2, 1])
        noms = [x for x in lst["Site"] if type_site(x) == PROFIL["famille"]]
        if not noms:
            st.info(f"Aucun site de type {PROFIL['court']} : tous les sites sont proposés.")
            noms = list(lst["Site"])
        nom = c1.selectbox("Site", noms)
        if PROFIL["code"] == "ug":
            st.caption("Souterrain : vérifiez la convention d'inclinaison (sondages remontants) et la rotation de la "
                       "grille de mine dans les conventions du site.")
        dossier_site = sites.DOSSIER_DONNEES / nom
        donnees_ok = all((dossier_site / f).exists() for f in sites.FICHIERS.values())
        if c2.button("Calculer ce site", type="primary", width="stretch", disabled=not donnees_ok):
            try:
                capturer(sites.traiter_site, nom)
                st.success("Calcul terminé.")
            except Exception as e:
                st.error(str(e))
        if not donnees_ok:
            st.info(f"Le site {nom} n'a pas encore de mesures structurales : saisissez-les dans « Saisie de terrain » "
                    "(feuilles Deviation et Structures) ou déposez un fichier dans l'onglet « Importer des mesures ». Le site DEMO permet d'essayer tout de suite.")
        if (sortie / nom / "stereogramme.png").exists():
            g, d = st.columns([1.2, 1])
            g.image(str(sortie / nom / "stereogramme.png"), width="stretch")
            d.markdown("**Familles**")
            d.dataframe(lire_table(sortie / nom / "familles.csv"), hide_index=True, width="stretch")
            d.markdown("**Conventions du site**")
            d.dataframe(lst[lst["Site"] == nom].T.rename(columns=lambda c: "valeur"), width="stretch")
        elif donnees_ok:
            st.info("Ce site n'a pas encore été calculé : utilisez « Calculer ce site ».")
    with t2:
        an = inv[inv["dossier"].str.contains("photos_annotees", case=False) & inv["type"].isin(IMAGES)]
        if an.empty:
            st.info("Aucune photo annotée : lancez alpha_photo puis controle_visuel.")
        else:
            src = st.selectbox("Dossier", sorted(an["dossier"].unique()))
            liste = an[an["dossier"] == src]["chemin"].tolist()
            i = st.slider("Caisse", 1, len(liste), 1)
            st.image(str(DOSSIER / liste[i - 1]), caption=Path(liste[i - 1]).name, width="stretch")

# =========================================================================== projet
elif page == "Projet et fichiers":
    st.title("Projet et fichiers")
    t1, t2 = st.tabs(["Notebooks", "Tous les fichiers"])
    with t1:
        nb = inv[inv["type"] == ".ipynb"].sort_values("chemin")
        lignes = []
        for _, r in nb.iterrows():
            try:
                pl = plan_notebook(DOSSIER / r["chemin"])
            except Exception:
                pl = {"cellules": None, "code": None, "executees": None, "erreurs": None, "titres": []}
            lignes.append({"notebook": r["chemin"], "taille_ko": r["taille_ko"], "modifie": r["modifie"],
                           **{k: v for k, v in pl.items() if k != "titres"}, "_t": pl["titres"]})
        if lignes:
            t = pd.DataFrame(lignes)
            st.dataframe(t.drop(columns="_t"), hide_index=True, width="stretch",
                         column_config={"executees": "cellules exécutées", "erreurs": "sorties en erreur"})
            ch = st.selectbox("Plan d'un notebook", t["notebook"])
            st.code("\n".join(t.set_index("notebook").loc[ch, "_t"]) or "(aucun titre)", language="text")
    with t2:
        c1, c2 = st.columns([2, 1])
        q = c1.text_input("Rechercher un nom")
        ty = c2.multiselect("Types", sorted(inv["type"].unique()))
        v = inv
        if q:
            v = v[v["nom"].str.contains(q, case=False, regex=False)]
        if ty:
            v = v[v["type"].isin(ty)]
        st.caption(f"{len(v)} fichier(s), {v['taille_ko'].sum() / 1024:.1f} Mo")
        st.dataframe(v.sort_values("chemin"), hide_index=True, width="stretch", height=340)
        ch = st.selectbox("Aperçu", ["—"] + v["chemin"].head(500).tolist())
        if ch != "—":
            p = DOSSIER / ch
            if p.suffix.lower() in IMAGES:
                st.image(str(p), width="stretch")
            elif p.suffix.lower() in TABLES:
                st.dataframe(lire_table(p), hide_index=True, width="stretch")
            elif p.suffix.lower() in {".py", ".json", ".md", ".txt"}:
                st.code(p.read_text(encoding="utf-8", errors="replace")[:20000],
                        language={".py": "python", ".json": "json"}.get(p.suffix.lower(), "text"))
            if p.stat().st_size < 200e6:
                st.download_button("Télécharger", p.read_bytes(), file_name=p.name)
