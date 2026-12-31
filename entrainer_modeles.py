"""
entrainer_modeles.py - RocheNet : creer les modeles entraines (.keras) sur cet ordinateur
==========================================================================================
Execute vos deux notebooks d'entrainement sans ouvrir Jupyter, pour produire les modeles
utilises par le tableau de bord :

  1. caisses de carottes synthetiques (generer_caisses_carottes.py), si elles n'existent pas ;
  2. RocheNet_Carottes_sondages.ipynb  -> sorties_carottes/rochenet_carottes.keras (+ meta JSON) ;
  3. RocheNet_classification_roches.ipynb -> rochenet_final.keras (+ rochenet_meta.json).

Utilisation (terminal, .venv actif, dans le dossier RocheNet) :
    python entrainer_modeles.py              # les deux modeles, reglages des notebooks
    python entrainer_modeles.py --rapide     # test en quelques minutes (1 epoque, modeles peu precis)
    python entrainer_modeles.py --seulement carottes      (ou roches)
    python entrainer_modeles.py --seulement roches --sans-demo   (vraies photos seulement)
    python entrainer_modeles.py --seulement carottes --donnees donnees_carottes --logs logs_pxrf.csv
        -> modele entraine sur les etiquettes pXRF (page Donnees pXRF), enregistre dans sorties_carottes_pxrf/

Sans carte graphique, l'entrainement complet prend de 30 minutes a plusieurs heures.
Les poids ImageNet sont telecharges automatiquement (connexion internet necessaire la premiere fois) ;
sans internet, le reseau part de zero et le notebook le signale.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
os.chdir(DOSSIER)
sys.path.insert(0, str(DOSSIER))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")


def cellules(nb):
    d = json.loads(Path(nb).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]


def remplacer(code, nom, valeur):
    """Remplace l'affectation 'NOM = ...' (fin de ligne) dans une cellule de configuration."""
    return re.sub(rf"(?m)^({nom}\s*=\s*)[^\n#]*", lambda m: m.group(1) + valeur + "  ", code, count=1)


def executer(nb, reglages, arret_apres=None, titre=""):
    """Execute les cellules de code d'un notebook dans un meme espace de noms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: plt.close("all")
    ns = {"__name__": "__main__", "display": lambda *a, **k: [print(x) for x in a]}
    codes = cellules(nb)
    for i, code in enumerate(codes):
        config = "IMG_SIZE" in code and "EPOCHS" in code
        if config:      # chemins : remplaces avant execution (les chemins derives en dependent)
            for nom, val in reglages.items():
                if nom in ("DOSSIER", "SORTIES_DIR", "DATA_DIR", "LOGS_CSV"):
                    code = remplacer(code, nom, val)
        lignes = [l for l in code.splitlines() if not l.lstrip().startswith(("%", "!"))]
        print(f"\n[{titre}] cellule {i + 1}/{len(codes)}", flush=True)
        t0 = time.time()
        exec(compile("\n".join(lignes), f"{Path(nb).name}#{i + 1}", "exec"), ns)
        if config:      # puis imposes apres execution (ex. epoques redefinies par le mode demo)
            for nom, val in reglages.items():
                ns[nom] = eval(val, ns)
        if time.time() - t0 > 20:
            print(f"   ({time.time() - t0:.0f} s)", flush=True)
        if arret_apres and arret_apres in code:
            break
    plt.close("all")
    return ns


def main():
    ap = argparse.ArgumentParser(description="Entraine les modeles RocheNet a partir des notebooks.")
    ap.add_argument("--rapide", action="store_true", help="1 epoque par phase : verifie la chaine, modeles peu precis")
    ap.add_argument("--seulement", choices=["carottes", "roches"], help="n'entrainer qu'un modele")
    ap.add_argument("--sans-demo", action="store_true",
                    help="ne pas completer dataset_roches avec les types de demonstration manquants")
    ap.add_argument("--donnees", default="donnees_carottes", help="dossier des caisses (photos_caisses, caisses.csv, logs.csv)")
    ap.add_argument("--logs", default="logs.csv",
                    help="fichier d'etiquettes dans le dossier des caisses (ex. logs_pxrf.csv cree depuis le pXRF)")
    args = ap.parse_args()

    debut = time.time()
    faits = []
    if args.seulement in (None, "carottes"):
        donnees = Path(args.donnees)
        if not (donnees / "caisses.csv").exists() or not any((donnees / "photos_caisses").glob("*.jpg")):
            if args.donnees != "donnees_carottes":
                sys.exit(f"Dossier {donnees} incomplet : caisses.csv et photos_caisses/ sont necessaires.")
            print("Generation des caisses synthetiques (environ 1 minute)...", flush=True)
            subprocess.run([sys.executable, "generer_caisses_carottes.py", "--sortie", "donnees_carottes", "--ecraser"],
                           check=True)
        sortie = "sorties_carottes" if args.logs == "logs.csv" else "sorties_carottes_pxrf"
        if not (donnees / args.logs).exists():
            sys.exit(f"Etiquettes introuvables : {donnees / args.logs}")
        reglages = {"DOSSIER": f'Path("{args.donnees}")', "SORTIES_DIR": f'Path("{sortie}")',
                    "LOGS_CSV": f'Path("{args.donnees}") / "{args.logs}"',
                    "TROUS_TRAIN_FORCES": "[]", "REPARTITION_MANUELLE": "None"}
        if args.rapide:
            reglages.update({"EPOCHS_HEAD": "1", "EPOCHS_FT": "1"})
        print("\n=== Modele des caisses de carottes ===", flush=True)
        executer("RocheNet_Carottes_sondages.ipynb", reglages, arret_apres="rochenet_carottes_meta.json",
                 titre="carottes")
        for f in ["carottes_tete.keras", "carottes_ft.keras"]:      # points de sauvegarde intermediaires
            (Path(sortie) / f).unlink(missing_ok=True)
        faits.append(f"{sortie}/rochenet_carottes.keras")

    if args.seulement in (None, "roches"):
        reglages = {}
        ds = Path("dataset_roches")
        if ds.exists():
            import roches_demo
            ajout = roches_demo.generer(ds) if not args.sans_demo else {}
            if ajout:
                print(f"dataset_roches complete avec {len(ajout)} type(s) de demonstration : {', '.join(ajout)}")
            imgs = [f for f in ds.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
            if imgs and all(f.name.startswith("demo_") for f in imgs):
                reglages = {"EPOCHS_HEAD": "8", "EPOCHS_FT": "4", "BATCH": "16"}     # comme le mode demo du notebook
            n_types = len({f.parent.name for f in imgs})
            print(f"dataset_roches : {n_types} types de roches, {len(imgs)} images", flush=True)
        if args.rapide:
            reglages = {**reglages, "EPOCHS_HEAD": "1", "EPOCHS_FT": "1"}
        print("\n=== Modele des echantillons de roche ===", flush=True)
        executer("RocheNet_classification_roches.ipynb", reglages, arret_apres="rochenet_meta.json", titre="roches")
        for f in ["rochenet_tete.keras", "rochenet_ft.keras"]:
            Path(f).unlink(missing_ok=True)
        faits.append("rochenet_final.keras")

    print(f"\nTermine en {(time.time() - debut) / 60:.0f} min. Modeles crees :")
    for f in faits:
        print("  -", f, f"({Path(f).stat().st_size / 1e6:.1f} Mo)" if Path(f).exists() else "(ABSENT)")
    print("Lancez maintenant le tableau de bord :  streamlit run dashboard_rochenet.py")


if __name__ == "__main__":
    main()
