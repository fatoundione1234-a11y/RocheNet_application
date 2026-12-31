"""
Télécharge de VRAIES photos de caisses de carottes depuis l'AuScope National Virtual Core Library
(NVCL, Australie) et les convertit au format de RocheNet_Carottes_sondages.ipynb.

Produit, dans le dossier de sortie (par défaut donnees_nvcl/) :
  photos_caisses/<sondage>_T001.jpg ...  photos de caisses (tray images HyLogger)
  caisses.csv                             photo, hole_id, caisse, de, a, n_rangees
  logs.csv                                minéralogie par intervalle (groupe minéral dominant, HyLogger)
  source_nvcl.json                        provenance des données (à citer)

Étiquettes : la NVCL fournit une minéralogie SPECTRALE (HyLogger, groupe minéral dominant
« Grp1 sTSAS ») et non un log lithologique de géologue. Le script place donc :
  - litho      = groupe minéral dominant (ex. white-mica, chlorite, carbonate, kaolin...)
  - alteration = altération correspondante quand elle est évidente (white-mica -> sericite...)
  - sulf_pct, veines_m, oxydation = vides (ignorés à l'entraînement grâce aux pertes masquées)

Installation (dans le .venv) :  pip install nvcl_kit truststore
Usage :
  python telecharger_nvcl.py                          # 8 sondages d'Australie-Méridionale
  python telecharger_nvcl.py --etat wa --sondages 5   # Australie-Occidentale
  python telecharger_nvcl.py --nom ML006              # un sondage précis (nom NVCL)
États disponibles : sa, wa, nsw, qld, vic, nt, tas, csiro

Licence : les données appartiennent aux services géologiques des États australiens ;
citez la source (voir source_nvcl.json) dans tout travail publié.
"""
import argparse
import json
import math
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GROUPES_VERS_ALTERATION = {
    "white-mica": "sericite", "white mica": "sericite", "muscovite": "sericite", "illite": "sericite",
    "paragonite": "sericite", "phengite": "sericite",
    "chlorite": "chlorite", "epidote": "epidote",
    "carbonate": "carbonate", "calcite": "carbonate", "dolomite": "carbonate", "ankerite": "carbonate",
    "siderite": "carbonate",
    "kaolin": "argileuse", "kaolinite": "argileuse", "smectite": "argileuse", "montmorillonite": "argileuse",
    "halloysite": "argileuse",
    "hematite": "hematite", "goethite": "hematite", "iron oxide": "hematite",
    "k-feldspar": "potassique", "orthoclase": "potassique", "microcline": "potassique",
    "albite": "albite",
}


def normaliser(nom):
    return str(nom).strip().lower().replace("_", "-")


# ------------------------------------------------------------------ analyse d'image
def recadrer_planche(img, marge=3):
    """Les images NVCL sont des graphiques HyLogger : titre, profondeurs à gauche, axe
    « Distance along section (mm) » en bas et logos, sur fond blanc. On recadre sur le cadre intérieur :
      - gauche / droite : les deux traits verticaux du cadre (lignes sombres fines et continues sur
        plus de la moitié de la hauteur) ;
      - bas : la ligne de l'axe des x (dernière ligne entièrement sombre entre ces deux traits) ;
      - haut : il n'y a pas de trait ; la photo commence juste sous le titre, à la première ligne
        majoritairement non blanche entre les deux traits (le texte du titre est clairsemé).
    Renvoie (image recadrée, (x0, y0, x1, y1)) ou (None, None) si le cadre est introuvable."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    bord = np.concatenate([gray[:H // 50].ravel(), gray[-H // 50:].ravel(), gray[:, :W // 100].ravel()])
    if np.median(bord) < 60:                                   # planche « sombre » (ex. Australie-Occidentale)
        return _recadrer_fond_noir(img, gray, marge)
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 2))
    traits = cv2.morphologyEx((gray < 110).astype(np.uint8), cv2.MORPH_OPEN, noyau).any(axis=0)
    xs = np.where(traits)[0]
    if len(xs) < 2 or xs[-1] - xs[0] < W // 2:
        return None, None
    x0, x1 = int(xs[0]), int(xs[-1])
    plein = (gray[:, x0 + 1:x1] < 200).mean(axis=1)           # fraction non blanche entre les traits
    axe = np.where(plein > 0.99)[0]
    haut = np.where(plein > 0.6)[0]
    if len(axe) == 0 or len(haut) == 0:
        return None, None
    y0, y1 = int(haut[0]), int(axe[-1])
    if y1 - y0 < H // 4:
        return None, None
    cadre = (x0 + 1 + marge, y0 + marge, x1 - marge, y1 - marge)
    return img[cadre[1]:cadre[3], cadre[0]:cadre[2]], cadre


def _recadrer_fond_noir(img, gray, marge, seuil=0.6):
    """Variante de recadrer_planche pour les planches sur fond noir (titre et étiquettes en blanc) :
    la photo est le bloc de lignes, puis de colonnes, dont plus de 60 % des pixels ne sont pas noirs ;
    le texte blanc, clairsemé, et les bandes noires (titre, étiquettes, axe) sont éliminés."""
    H, W = gray.shape
    plein = gray >= 40
    ys = np.where(plein.mean(axis=1) > seuil)[0]
    if len(ys) < H // 4:
        return None, None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.where(plein[y0:y1].mean(axis=0) > seuil)[0]
    if len(xs) < W // 2:
        return None, None
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    cadre = (x0 + marge, y0 + marge, x1 - marge, y1 - marge)
    return img[cadre[1]:cadre[3], cadre[0]:cadre[2]], cadre


def rangees_depuis_profondeurs(de, a, m_par_rangee=1.0):
    """Chaque rangée d'une caisse HyLogger contient environ 1 m de carotte (l'axe va jusqu'à ~1000 mm)."""
    return max(1, round((a - de) / m_par_rangee))


def _periode(profil, n_min=2, n_max=14):
    """Nombre de rangées le plus probable d'après l'autocorrélation d'un profil vertical.
    Renvoie (n, score) ; score = autocorrélation normalisée au décalage retenu (0 à 1)."""
    p = profil - profil.mean()
    H = len(p)
    if p.std() < 1e-6:
        return None, 0.0
    ac = np.correlate(p, p, mode="full")[H - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = max(2, H // (n_max + 1)), max(3, H // n_min)
    lag = lo + int(np.argmax(ac[lo:hi]))
    return int(round(H / lag)), float(ac[lag])


def rangees_visibles(img):
    """Compte les rangées visibles sur la photo recadrée avec deux estimateurs indépendants :
      - « separateurs » : médiane, sur toute la largeur, du gradient vertical de chaque ligne de pixels.
        Les bords de canaux et séparateurs sont continus d'un bout à l'autre de la caisse, la texture
        de la roche non : la médiane ne garde que les premiers ;
      - « luminosite » : luminosité moyenne de chaque ligne (alternance carotte / séparateur).
    Renvoie {"separateurs": (n, score), "luminosite": (n, score)}."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (1000, max(50, round(1000 * gray.shape[0] / gray.shape[1]))),
                      interpolation=cv2.INTER_AREA).astype(np.float32)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 0, 1))
    return {"separateurs": _periode(np.median(gy, axis=1)), "luminosite": _periode(gray.mean(axis=1))}


def motif_rejet(img, n_rangees, args):
    """Contrôle du nombre de rangées déduit des profondeurs : renvoie (catégorie, détail) si la caisse
    est écartée, sinon None. Deux contrôles :
      1. géométrie impossible (cales erronées, carotte en sachets ou prélevée) ;
      2. désaccord avec le nombre de rangées visibles sur la photo recadrée : la règle est confirmée si
         l'estimateur « separateurs » donne le même nombre, ou à défaut l'estimateur « luminosite »
         avec un score >= args.score_luminosite."""
    H, W = img.shape[:2]
    pas_mm = H / n_rangees / W * args.longueur_caisse_mm     # espacement des rangées sur la photo
    if pas_mm < args.pas_min_mm:
        return ("rangées trop serrées",
                f"{n_rangees} rangées -> pas {pas_mm:.0f} mm < {args.pas_min_mm:.0f} mm (diamètre minimal de carotte)")
    if pas_mm > args.pas_max_mm:
        return ("rangées trop larges",
                f"{n_rangees} rangée(s) -> pas {pas_mm:.0f} mm > {args.pas_max_mm:.0f} mm (diamètre maximal de carotte)")
    vis = rangees_visibles(img)
    (n_sep, s_sep), (n_lum, s_lum) = vis["separateurs"], vis["luminosite"]
    if n_sep == n_rangees or (n_lum == n_rangees and s_lum >= args.score_luminosite):
        return None
    return ("rangées visibles différentes",
            f"règle des profondeurs : {n_rangees} rangées ; visibles sur la photo : {n_sep} "
            f"(séparateurs, score {s_sep:.2f}) / {n_lum} (luminosité, score {s_lum:.2f})")


# ------------------------------------------------------------------ minéralogie -> intervalles
def intervalles_mineralogie(depth_dict, hole, resolution, de_min, a_max):
    """depth_dict : {profondeur: objet avec .classText} -> DataFrame d'intervalles fusionnés."""
    pts = []
    for d, v in depth_dict.items():
        v = v[0] if isinstance(v, list) and v else v
        nom = getattr(v, "classText", None)
        if nom is None:
            continue
        d = float(d)
        if de_min - resolution <= d <= a_max:
            pts.append((d, normaliser(nom)))
    pts.sort()
    lignes = []
    for d, g in pts:
        de, a = max(d, de_min), min(d + resolution, a_max)
        if a <= de:
            continue
        if lignes and lignes[-1]["litho"] == g and abs(lignes[-1]["a"] - de) < 1e-6:
            lignes[-1]["a"] = round(a, 3)
        else:
            lignes.append(dict(hole_id=hole, de=round(de, 3), a=round(a, 3), litho=g,
                               alteration=GROUPES_VERS_ALTERATION.get(g, np.nan),
                               sulf_pct=np.nan, veines_m=np.nan, oxydation=np.nan))
    return pd.DataFrame(lignes)


def trouver_log_mineral(reader, nvcl_id, preferes=("Grp1 sTSAS", "Grp1 uTSAS", "Grp1 dTSAS", "Min1 sTSAS")):
    logs = reader.get_logs_data(nvcl_id) or []
    for nom in preferes:
        for ld in logs:
            if ld.log_name == nom:
                return ld
    for ld in logs:
        if ld.log_name.startswith("Grp1"):
            return ld
    return None


def decoder_jpeg(octets):
    if not octets:
        return None
    if isinstance(octets, str):
        octets = octets.encode("latin-1")
    img = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ téléchargement d'un sondage
def telecharger_sondage(reader, bh, args, photos_dir, rejets, log=print):
    nvcl_id = bh.nvcl_id
    nom = str(getattr(bh, "name", "") or nvcl_id).replace("/", "-").replace(" ", "_")
    dsids = reader.get_datasetid_list(nvcl_id)
    if not dsids:
        log(f"  {nom} : aucun jeu de données")
        return None
    for dsid in dsids:
        logs_img = reader.get_tray_imglogs(dsid)
        miniature = False
        if not logs_img:
            logs_img = reader.get_tray_thumb_imglogs(dsid)
            miniature = True
        if not logs_img:
            continue
        ilog = logs_img[0]
        plateaux = []
        for t in reader.get_tray_depths(ilog.log_id):
            try:
                plateaux.append((int(t.sample_no), float(t.start_value), float(t.end_value)))
            except (TypeError, ValueError):
                continue
        plateaux = [p for p in sorted(plateaux, key=lambda p: p[1]) if p[2] > p[1]][:args.max_caisses]
        if not plateaux:
            continue
        ld = trouver_log_mineral(reader, nvcl_id)
        if ld is None:
            log(f"  {nom} : pas de log minéralogique Grp1")
            return None
        de_min, a_max = plateaux[0][1], plateaux[-1][2]
        reader.min_depth, reader.max_depth = de_min, a_max   # limite le téléchargement minéralogique
        mineral = reader.get_borehole_data(ld.log_id, args.resolution, ld.log_name, top_n=1)
        logs_df = intervalles_mineralogie(mineral, nom, args.resolution, de_min, a_max)
        if logs_df.empty:
            log(f"  {nom} : minéralogie vide sur {de_min:.1f}-{a_max:.1f} m")
            return None
        caisses = []
        for k, (sample_no, de, a) in enumerate(plateaux, 1):
            fichier = f"{nom}_T{k:03d}.jpg"
            n_regle = args.rangees or rangees_depuis_profondeurs(de, a, args.m_par_rangee)
            if fichier in args.exclusions:              # décision manuelle (exclusions_manuelles.csv)
                rejets.append(dict(photo=fichier, hole_id=nom, de=de, a=a, n_rangees=n_regle,
                                   categorie="écartée manuellement", detail=args.exclusions[fichier]))
                continue
            for _ in range(args.essais_image):           # le service renvoie parfois une image tronquée
                octets = (reader.get_tray_thumb_jpg(ilog.log_id, str(sample_no)) if miniature
                          else reader.get_image(ilog.log_id, str(sample_no), dataset_id=dsid))
                img = decoder_jpeg(octets)
                if img is not None:
                    break
            if img is None or min(img.shape[:2]) < 100:
                rejets.append(dict(photo=fichier, hole_id=nom, de=de, a=a, categorie="image illisible"))
                continue
            img, cadre = recadrer_planche(img)
            if img is None:
                rejets.append(dict(photo=fichier, hole_id=nom, de=de, a=a, categorie="caisse introuvable sur la planche"))
                continue
            n_rang = args.rangees or rangees_depuis_profondeurs(de, a, args.m_par_rangee)
            motif = motif_rejet(img, n_rang, args)
            if motif:
                rejets.append(dict(photo=fichier, hole_id=nom, de=de, a=a, n_rangees=n_rang,
                                   categorie=motif[0], detail=motif[1]))
                continue
            if img.shape[1] > args.largeur_max:               # les planches font ~17 000 px de large
                f = args.largeur_max / img.shape[1]
                img = cv2.resize(img, (args.largeur_max, round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(photos_dir / fichier), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            caisses.append(dict(photo=fichier, hole_id=nom, caisse=k, de=round(de, 3), a=round(a, 3),
                                n_rangees=n_rang, sample_no=sample_no, cadre_planche="%d,%d,%d,%d" % cadre))
        if not caisses:
            log(f"  {nom} : toutes les caisses écartées")
            return None
        log(f"  {nom} : {len(caisses)}/{len(plateaux)} caisses gardées ({de_min:.1f}–{a_max:.1f} m), {len(logs_df)} intervalles, "
            f"log « {ld.log_name} »{' (miniatures)' if miniature else ''}")
        return pd.DataFrame(caisses), logs_df, dict(nvcl_id=nvcl_id, nom=nom, dataset_id=dsid,
                                                    log_mineral=ld.log_name, miniatures=miniature)
    log(f"  {nom} : pas d'images de caisses")
    return None


# ------------------------------------------------------------------ tables de sortie
COLONNES_REJETS = ["photo", "hole_id", "de", "a", "n_rangees", "categorie", "detail"]


def ecrire_tables(out, toutes_caisses, tous_logs, provenance, rejets, etat):
    """Écrit caisses.csv, logs.csv, caisses_ecartees.csv et source_nvcl.json. Appelée après chaque
    sondage : si le téléchargement est interrompu, les sondages déjà traités restent exploitables
    (voir --finaliser)."""
    if toutes_caisses:
        pd.concat(toutes_caisses, ignore_index=True).to_csv(out / "caisses.csv", index=False)
        pd.concat(tous_logs, ignore_index=True).to_csv(out / "logs.csv", index=False)
    pd.DataFrame(rejets, columns=COLONNES_REJETS).to_csv(out / "caisses_ecartees.csv", index=False)
    json.dump({"source": "AuScope National Virtual Core Library (NVCL), HyLogger, services géologiques australiens",
               "etat": etat, "date_telechargement": str(date.today()), "sondages": provenance},
              open(out / "source_nvcl.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def finaliser(out, final):
    """Remplace le dossier final par le dossier de travail et affiche le bilan."""
    if not (out / "caisses.csv").exists():
        sys.exit(f"{out} ne contient aucun sondage gardé : rien à finaliser.")
    caisses = pd.read_csv(out / "caisses.csv")
    logs = pd.read_csv(out / "logs.csv")
    rejets = pd.read_csv(out / "caisses_ecartees.csv")
    gardees = set(caisses.photo)                   # photos d'un sondage interrompu en cours de route
    for f in (out / "photos_caisses").glob("*.jpg"):
        if f.name not in gardees:
            f.unlink()
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)

    print(f"\n{len(caisses)} photos de caisses, {caisses.hole_id.nunique()} sondages, {len(logs)} intervalles minéralogiques")
    print(f"Rangées par caisse : {caisses.n_rangees.value_counts().sort_index().to_dict()}")
    print(f"{len(rejets)} caisses écartées (détail dans caisses_ecartees.csv)")
    if len(rejets):
        print(rejets.categorie.value_counts().to_string())
    print("Groupes minéraux (mètres) :")
    print((logs.a - logs.de).groupby(logs.litho).sum().sort_values(ascending=False).round(1).to_string())
    print(f"\nÉtape suivante : dans RocheNet_Carottes_sondages.ipynb, mettez DOSSIER = Path(\"{final}\"),")
    print("puis vérifiez sur la figure de contrôle (section 4) que les rangées sont bien détectées.")


# ------------------------------------------------------------------ programme principal
def main():
    ap = argparse.ArgumentParser(description="Télécharge des caisses de carottes réelles depuis la NVCL.")
    ap.add_argument("--etat", default="sa", help="sa, wa, nsw, qld, vic, nt, tas, csiro")
    ap.add_argument("--sondages", type=int, default=8, help="nombre de sondages à récupérer")
    ap.add_argument("--max-caisses", type=int, default=15, help="caisses maximum par sondage")
    ap.add_argument("--nom", nargs="*", help="nom(s) de sondage NVCL à récupérer en priorité")
    ap.add_argument("--resolution", type=float, default=1.0, help="pas de la minéralogie (m)")
    ap.add_argument("--rangees", type=int, default=0, help="impose le nombre de rangées (0 = arrondi de (a - de) / --m-par-rangee)")
    ap.add_argument("--m-par-rangee", type=float, default=1.0, help="mètres de carotte par rangée")
    ap.add_argument("--longueur-caisse-mm", type=float, default=1050, help="largeur du cadre intérieur (axe en mm)")
    ap.add_argument("--pas-min-mm", type=float, default=45, help="espacement minimal des rangées (diamètre BQ + séparateur)")
    ap.add_argument("--pas-max-mm", type=float, default=150, help="espacement maximal des rangées (diamètre PQ + séparateur)")
    ap.add_argument("--score-luminosite", type=float, default=0.7,
                    help="score minimal de l'estimateur « luminosité » pour confirmer seul le nombre de rangées")
    ap.add_argument("--largeur-max", type=int, default=4000, help="largeur maximale des photos enregistrées (px)")
    ap.add_argument("--max-essais", type=int, default=150, help="sondages examinés au maximum")
    ap.add_argument("--sortie", default="donnees_nvcl")
    ap.add_argument("--ecraser", action="store_true")
    ap.add_argument("--essais-connexion", type=int, default=3, help="tentatives de connexion au service NVCL")
    ap.add_argument("--essais-image", type=int, default=3, help="tentatives de téléchargement par image")
    ap.add_argument("--finaliser", action="store_true",
                    help="après un arrêt brutal : garde les sondages déjà traités de <sortie>_en_cours")
    ap.add_argument("--exclusions", default="exclusions_manuelles.csv",
                    help="CSV photo,motif des caisses à écarter à la main (conservé d'un téléchargement à l'autre)")
    args = ap.parse_args()
    f = Path(args.exclusions)
    args.exclusions = dict(pd.read_csv(f)[["photo", "motif"]].values) if f.exists() else {}

    try:
        from nvcl_kit.param_builder import param_builder
        from nvcl_kit.reader import NVCLReader
    except ImportError:
        sys.exit("nvcl_kit n'est pas installé : lancez  .venv\\Scripts\\python -m pip install nvcl_kit")

    # Certains serveurs NVCL (ex. SA) n'envoient pas leur certificat intermédiaire : sous Windows,
    # le magasin de certificats système (via truststore) sait le compléter, pas celui de certifi.
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        print("Conseil : pip install truststore si vous obtenez CERTIFICATE_VERIFY_FAILED.")

    # On écrit dans un dossier temporaire, qui ne remplace le dossier final qu'en cas de succès :
    # une panne du service NVCL ne détruit plus les données d'un téléchargement précédent.
    final = Path(args.sortie)
    if final.exists() and not args.ecraser:
        sys.exit(f"Le dossier {final} existe déjà ; relancez avec --ecraser pour le remplacer.")
    out = final.with_name(final.name + "_en_cours")
    if args.finaliser:
        finaliser(out, final)
        return
    if out.exists():
        shutil.rmtree(out)
    photos_dir = out / "photos_caisses"
    photos_dir.mkdir(parents=True)

    sondages = None
    for essai in range(1, args.essais_connexion + 1):
        print(f"Connexion à la NVCL ({args.etat}), essai {essai}/{args.essais_connexion}… (peut prendre une minute)")
        reader = NVCLReader(param_builder(args.etat, max_boreholes=args.max_essais))
        if not getattr(reader, "wfs_error", False) and reader.get_feature_list():
            sondages = reader.get_feature_list()
            break
        if essai < args.essais_connexion:
            time.sleep(30 * essai)
    if not sondages:
        shutil.rmtree(out)
        sys.exit("Aucun sondage récupéré : service indisponible ou pare-feu. Réessayez plus tard ou changez --etat."
                 + (f" Le dossier {final} n'a pas été modifié." if final.exists() else ""))
    if args.nom:
        voulus = {n.lower() for n in args.nom}
        sondages = sorted(sondages, key=lambda b: str(getattr(b, "name", "")).lower() not in voulus)
    print(f"{len(sondages)} sondages disponibles, recherche de {args.sondages} sondages complets…")

    toutes_caisses, tous_logs, provenance, rejets = [], [], [], []
    try:
        for bh in sondages:
            if len(provenance) >= args.sondages:
                break
            n_rejets = len(rejets)
            try:
                res = telecharger_sondage(reader, bh, args, photos_dir, rejets)
            except Exception as e:                   # un sondage défectueux ne doit pas tout arrêter
                print(f"  {getattr(bh, 'name', bh.nvcl_id)} : erreur {type(e).__name__} : {e}")
                del rejets[n_rejets:]                # sondage incomplet : ses rejets partiels sont retirés
                continue
            if res:
                c, l, meta = res
                toutes_caisses.append(c); tous_logs.append(l); provenance.append(meta)
            ecrire_tables(out, toutes_caisses, tous_logs, provenance, rejets, args.etat)
    except KeyboardInterrupt:
        print("\nInterruption : on garde les sondages déjà traités.")

    if not provenance:
        shutil.rmtree(out)
        sys.exit("Aucun sondage complet (images + minéralogie) n'a pu être téléchargé.")
    ecrire_tables(out, toutes_caisses, tous_logs, provenance, rejets, args.etat)
    finaliser(out, final)

if __name__ == "__main__":
    main()
