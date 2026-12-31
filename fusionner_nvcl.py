"""
Fusionne plusieurs dossiers produits par telecharger_nvcl.py (ex. un par État australien) en un seul,
au format de RocheNet_Carottes_sondages.ipynb.

Usage :
  python fusionner_nvcl.py donnees_nvcl donnees_nvcl_wa --sortie donnees_nvcl
  (la sortie peut être l'un des dossiers d'entrée : il est alors complété sur place)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Fusionne des dossiers NVCL.")
    ap.add_argument("dossiers", nargs="+", help="dossiers produits par telecharger_nvcl.py")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--exclusions", default="exclusions_manuelles.csv", help="CSV photo,motif des caisses à écarter à la main")
    args = ap.parse_args()

    entrees = [Path(d) for d in args.dossiers]
    for d in entrees:
        if not (d / "caisses.csv").exists():
            sys.exit(f"{d} : caisses.csv introuvable")
    def lire_caisses(d):                                  # garde la colonne etat d'un dossier déjà fusionné
        c = pd.read_csv(d / "caisses.csv")
        if "etat" not in c.columns:
            c["etat"] = json.load(open(d / "source_nvcl.json", encoding="utf-8"))["etat"]
        return c
    caisses = [lire_caisses(d) for d in entrees]
    toutes = pd.concat(caisses, ignore_index=True)
    doublons = toutes[toutes.photo.duplicated(keep=False)]
    if len(doublons):
        sys.exit(f"Photos en double entre dossiers : {sorted(doublons.photo.unique())[:10]}")
    trous = [set(c.hole_id) for c in caisses]
    communs = set.intersection(*trous) if len(trous) > 1 else set()
    if communs:
        sys.exit(f"Sondages présents dans plusieurs dossiers : {sorted(communs)}")

    # exclusions manuelles (même fichier que telecharger_nvcl.py) : retirées des caisses, ajoutées aux rejets
    exclues = pd.DataFrame(columns=["photo", "motif"])
    if Path(args.exclusions).exists():
        exclues = pd.read_csv(args.exclusions)
    a_exclure = toutes[toutes.photo.isin(exclues.photo)]
    toutes = toutes[~toutes.photo.isin(exclues.photo)].reset_index(drop=True)

    sortie = Path(args.sortie)
    photos_sortie = sortie / "photos_caisses"
    photos_sortie.mkdir(parents=True, exist_ok=True)
    for d in entrees:
        if d.resolve() != sortie.resolve():
            for f in (d / "photos_caisses").glob("*.jpg"):
                shutil.copy2(f, photos_sortie / f.name)

    def lire(nom):
        return [pd.read_csv(d / nom) for d in entrees if (d / nom).exists()]
    logs = pd.concat(lire("logs.csv"), ignore_index=True)
    rejets = pd.concat(lire("caisses_ecartees.csv"), ignore_index=True)
    motifs = dict(exclues[["photo", "motif"]].values)
    rejets = pd.concat([rejets, pd.DataFrame([dict(photo=r.photo, hole_id=r.hole_id, de=r.de, a=r.a, n_rangees=r.n_rangees,
                                                   categorie="écartée manuellement", detail=motifs[r.photo])
                                              for r in a_exclure.itertuples()])], ignore_index=True)
    rejets = rejets.drop_duplicates("photo", keep="first")
    for f in photos_sortie.glob("*.jpg"):                 # photos exclues ou orphelines
        if f.name not in set(toutes.photo):
            f.unlink()
    logs = logs[logs.hole_id.isin(set(toutes.hole_id))]   # sondages sans caisse gardée : intervalles retirés
    sources = [json.load(open(d / "source_nvcl.json", encoding="utf-8")) for d in entrees]

    toutes.to_csv(sortie / "caisses.csv", index=False)
    logs.to_csv(sortie / "logs.csv", index=False)
    rejets.to_csv(sortie / "caisses_ecartees.csv", index=False)
    json.dump({"source": sources[0]["source"], "etat": "+".join(dict.fromkeys(e for s in sources for e in s["etat"].split("+"))),
               "fusion_de": [f for s in sources for f in s.get("fusion_de", [])] or [str(d) for d in entrees],
               "date_telechargement": " / ".join(dict.fromkeys(s["date_telechargement"] for s in sources)),
               "sondages": [dict(x, etat=x.get("etat", s["etat"])) for s in sources for x in s["sondages"]
                            if x["nom"] in set(toutes.hole_id)]},
              open(sortie / "source_nvcl.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{sortie} : {toutes.hole_id.nunique()} sondages, {len(toutes)} caisses, {len(rejets)} caisses écartées")
    print(toutes.groupby("etat").hole_id.nunique().to_string())


if __name__ == "__main__":
    main()
