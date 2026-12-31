"""
controle_visuel.py - RocheNet : controle visuel et validation des fractures mesurees sur photo
=============================================================================================
A partir de alpha_photo.csv (ecrit par alpha_photo.evaluer_dossier) :

  1. preparer_controle(dossier)
       -> <dossier>/controle/photos_annotees/*.jpg   traces redessinees et numerotees
       -> <dossier>/controle/rapport_controle.html   a ouvrir dans le navigateur
       -> <dossier>/controle/validation.csv          a remplir par le geologue (Excel)
  2. Le geologue remplit validation.csv :
       Valide         : O (bonne trace) / N (fausse trace) / vide (pas vu)
       Alpha_geologue : alpha mesure sur la carotte (facultatif)
       Beta_geologue  : beta mesure sur la carotte (facultatif)
       Type           : joint, veine, foliation, faille, ... (facultatif)
       Commentaire    : texte libre
  3. lire_validation(dossier, site=None)
       -> statistiques photo / geologue ; si site est donne, exporte les mesures validees
          (valeurs du geologue quand elles existent) vers donnees_structurales/<site>/.

Couleurs sur les photos :
  vert = trace validee (O) ou appariee a une fracture vraie (donnees synthetiques)
  rouge = trace rejetee (N) ou fausse detection (donnees synthetiques)
  jaune = trace a verifier
"""
import base64
import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VERT, ROUGE, JAUNE = (40, 200, 60), (230, 40, 40), (250, 210, 0)
COLONNES_VALIDATION = ["ID", "Photo", "HoleID", "Rangee", "N", "Profondeur", "Alpha_photo", "Beta_photo",
                       "Valide", "Alpha_geologue", "Beta_geologue", "Type", "Commentaire"]


def _lire(dossier):
    dossier = Path(dossier)
    f = dossier / "alpha_photo.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} introuvable : lancer d'abord alpha_photo.evaluer_dossier('{dossier}')")
    res = pd.read_csv(f)
    res["N"] = res.groupby("photo").cumcount() + 1
    res["ID"] = res["photo"].str.replace(".jpg", "", regex=False) + "_T" + res["N"].astype(str).str.zfill(2)
    return dossier, res


def _statut(row, valid=None):
    if valid is not None and isinstance(valid.get(row["ID"]), str):
        v = valid[row["ID"]].strip().upper()
        if v == "O":
            return "validee"
        if v == "N":
            return "rejetee"
    if "alpha_vrai" in row and pd.notna(row.get("alpha_vrai")):
        return "appariee"
    if "alpha_vrai" in row.index and row.get("_synthetique", False):
        return "fausse"
    return "a_verifier"


def _couleur(statut):
    return {"validee": VERT, "appariee": VERT, "rejetee": ROUGE, "fausse": ROUGE}.get(statut, JAUNE)


def dessiner_traces(img, traces):
    """Redessine chaque trace ajustee sur la photo (RVB uint8) avec son numero et son alpha."""
    out = img.copy()
    s = np.linspace(-0.95, 0.95, 16)
    for _, t in traces.iterrows():
        col = _couleur(t["statut"])
        rows = t["y_bande"] + t["rc"] + t["R"] * s
        cols = t["x_bande"] + t["x0"] + t["A"] * np.sqrt(1 - s ** 2) + t["B"] * s
        for x, y in np.stack([cols, rows], 1).round().astype(int):   # pointilles : la vraie trace reste visible
            cv2.circle(out, (int(x), int(y)), 2, col, -1, cv2.LINE_AA)
        x_txt = int(t["x_bande"] + t["x0"]) - 12
        y_txt = int(t["y_bande"] + t["rc"] - t["R"]) - 3
        texte = f"{int(t['N'])}:{t['alpha']:.0f}"
        cv2.putText(out, texte, (x_txt, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, texte, (x_txt, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return out


def _jpeg_base64(img_rgb, largeur=1300, qualite=80):
    h, w = img_rgb.shape[:2]
    if w > largeur:
        img_rgb = cv2.resize(img_rgb, (largeur, int(h * largeur / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, qualite])
    return base64.b64encode(buf.tobytes()).decode()


def _lire_validation_csv(chemin):
    if not chemin.exists():
        return None
    v = pd.read_csv(chemin, sep=";", decimal=",", dtype={"Valide": str})
    return dict(zip(v["ID"], v["Valide"]))


def preparer_controle(dossier="donnees_carottes_orientees", photos=None):
    """Photos annotees + rapport HTML + validation.csv (ce dernier n'est jamais ecrase s'il existe)."""
    dossier, res = _lire(dossier)
    sortie = dossier / "controle"
    (sortie / "photos_annotees").mkdir(parents=True, exist_ok=True)
    f_valid = sortie / "validation.csv"
    valid = _lire_validation_csv(f_valid)
    res["_synthetique"] = "alpha_vrai" in res
    res["statut"] = [_statut(r, valid) for _, r in res.iterrows()]
    liste = photos or list(dict.fromkeys(res["photo"]))

    blocs = []
    for nom in liste:
        img = cv2.cvtColor(cv2.imread(str(dossier / "photos_caisses" / nom)), cv2.COLOR_BGR2RGB)
        tr = res[res["photo"] == nom]
        annot = dessiner_traces(img, tr)
        cv2.imwrite(str(sortie / "photos_annotees" / nom), cv2.cvtColor(annot, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        lignes = []
        for _, t in tr.iterrows():
            vrai = ""
            if pd.notna(t.get("alpha_vrai", np.nan)):
                vrai = f"{t['alpha_vrai']:.0f} / {t['beta_vrai']:.0f}"
            beta = "" if pd.isna(t["beta"]) else f"{t['beta']:.0f}"
            lignes.append(f"<tr class='{t['statut']}'><td>{int(t['N'])}</td><td>{t['profondeur']:.2f}</td>"
                          f"<td>{int(t['rangee'])}</td><td>{t['alpha']:.0f}</td><td>{beta}</td>"
                          f"<td>{vrai}</td><td>{t['statut'].replace('_', ' ')}</td></tr>")
        blocs.append(f"""<section><h2>{html.escape(nom)} &nbsp;<small>{len(tr)} trace(s)</small></h2>
<img src="data:image/jpeg;base64,{_jpeg_base64(annot)}" alt="{html.escape(nom)}">
<div class="tab"><table><tr><th>N°</th><th>Prof. (m)</th><th>Rangée</th><th>α photo</th><th>β photo</th>
<th>α / β vrais</th><th>Statut</th></tr>{''.join(lignes)}</table></div></section>""")

    n = res["statut"].value_counts().to_dict()
    resume = ", ".join(f"{k.replace('_', ' ')} : {v}" for k, v in n.items())
    page = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Contrôle des fractures - {html.escape(dossier.name)}</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;padding:16px;background:#f4f2ee;color:#222}}
h1{{font-size:1.4em}} h2{{font-size:1.05em;margin:0 0 8px}} small{{color:#666;font-weight:normal}}
section{{background:#fff;border-radius:8px;padding:12px;margin:0 0 18px;box-shadow:0 1px 3px #0002}}
img{{max-width:100%;height:auto;display:block;margin-bottom:8px}}
.tab{{overflow-x:auto}} table{{border-collapse:collapse;font-size:.9em}}
td,th{{border:1px solid #ddd;padding:3px 8px;text-align:right}} th{{background:#eee}}
tr.validee td,tr.appariee td{{background:#e6f6e8}} tr.rejetee td,tr.fausse td{{background:#fbe4e4}}
tr.a_verifier td{{background:#fff8d6}}
.legende span{{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:4px}}
</style></head><body>
<h1>Contrôle des fractures mesurées sur photo — {html.escape(dossier.name)}</h1>
<p>{len(res)} traces sur {len(liste)} photo(s) — {html.escape(resume)}</p>
<p class="legende"><span style="background:#e6f6e8">vert : bonne trace</span>
<span style="background:#fbe4e4">rouge : fausse trace</span>
<span style="background:#fff8d6">jaune : à vérifier</span>
Sur les photos, chaque trace porte « numéro : alpha ».</p>
{''.join(blocs)}
</body></html>"""
    (sortie / "rapport_controle.html").write_text(page, encoding="utf-8")

    if not f_valid.exists():
        v = pd.DataFrame({"ID": res["ID"], "Photo": res["photo"], "HoleID": res["hole_id"],
                          "Rangee": res["rangee"], "N": res["N"], "Profondeur": res["profondeur"].round(3),
                          "Alpha_photo": res["alpha"].round(0), "Beta_photo": res["beta"].round(0)})
        for c in COLONNES_VALIDATION[8:]:
            v[c] = ""
        v[COLONNES_VALIDATION].to_csv(f_valid, sep=";", decimal=",", index=False, encoding="utf-8-sig")
        print(f"Fichier a remplir : {f_valid.resolve()}")
    else:
        print(f"validation.csv existe deja (conserve) : {f_valid.resolve()}")
    print(f"Rapport : {(sortie / 'rapport_controle.html').resolve()}")
    print(f"{len(liste)} photos annotees dans : {(sortie / 'photos_annotees').resolve()}")
    return res


def lire_validation(dossier="donnees_carottes_orientees", site=None):
    """Statistiques photo / geologue et export eventuel des mesures validees."""
    dossier = Path(dossier)
    v = pd.read_csv(dossier / "controle" / "validation.csv", sep=";", decimal=",",
                    dtype={"Valide": str, "Type": str, "Commentaire": str})
    v["Valide"] = v["Valide"].fillna("").str.strip().str.upper()
    vus = v[v["Valide"].isin(["O", "N"])]
    ok = v[v["Valide"] == "O"]
    stats = {"traces": len(v), "verifiees": len(vus), "validees": len(ok),
             "rejetees": int((vus["Valide"] == "N").sum()),
             "precision_detection": round(len(ok) / len(vus), 3) if len(vus) else np.nan}
    a = ok.dropna(subset=["Alpha_geologue"])
    if len(a):
        e = (a["Alpha_photo"] - a["Alpha_geologue"]).abs()
        stats.update({"comparaisons_alpha": len(a), "erreur_alpha_mediane": round(float(e.median()), 1),
                      "erreur_alpha_90pct": round(float(e.quantile(0.9)), 1)})
    b = ok.dropna(subset=["Beta_geologue", "Beta_photo"])
    if len(b):
        e = ((b["Beta_photo"] - b["Beta_geologue"] + 180) % 360 - 180).abs()
        stats.update({"comparaisons_beta": len(b), "erreur_beta_mediane": round(float(e.median()), 1)})
    for k, val in stats.items():
        print(f"{k} : {val}")

    if site:
        import sites
        sites.initialiser()
        sites.ajouter_site(site, reference="BOH", beta_vers="bas", beta_sens="horaire",
                           declinaison_defaut=0.0, commentaire=f"Mesures photo validees ({dossier.name})")
        mes = pd.DataFrame({"HoleID": ok["HoleID"], "Profondeur": ok["Profondeur"],
                            "Alpha": ok["Alpha_geologue"].fillna(ok["Alpha_photo"]),
                            "Beta": ok["Beta_geologue"].fillna(ok["Beta_photo"]),
                            "Type": ok["Type"].fillna("non precise"), "Photo": ok["Photo"]})
        mes = mes.dropna(subset=["Beta"])
        dest = sites.DOSSIER_DONNEES / site.upper()
        mes.to_csv(dest / "mesures_structurales.csv", sep=";", decimal=",", index=False)
        dev = dossier / "deviation.csv"
        if dev.exists():
            pd.read_csv(dev).to_csv(dest / "deviation.csv", sep=";", decimal=",", index=False)
        print(f"{len(mes)} mesures validees exportees -> sites.traiter_site('{site.upper()}')")
    return stats
