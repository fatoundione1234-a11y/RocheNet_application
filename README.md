# RocheNet

Logging assisté de roches et de carottes de sondage : reconnaissance des roches sur photo, log lithologique des caisses de carottes, données pXRF, saisie de terrain et orientation structurale.

## Ce que fait l'application

| Page | Contenu |
|---|---|
| Vue d'ensemble | État du projet : modèles, jeux de données, sites |
| Sites et conventions | Création des sites et de leurs conventions (BOH/TOH, sens de bêta, inclinaison, déclinaison magnétique) |
| Saisie de terrain | Collars, déviation, log, structures, géotechnique, échantillons, cartographie. Les fiches s'adaptent au type de projet : **exploration**, **mine à ciel ouvert** ou **mine souterraine** (Q de Barton) |
| Données pXRF | Import (par point, par intervalle, export brut de l'appareil), profils chimiques, groupes géochimiques, anomalies, étiquettes d'entraînement |
| Analyser un échantillon | Roche (31 types), minéralogie, structures, quartz, sulfures, Grad-CAM ; gestion du jeu de données de roches |
| Analyser des caisses de carottes | Log prédit, strip log, RQD, pXRF, zones d'intérêt, plan d'échantillonnage |
| Résultats enregistrés | Historique des analyses |
| Structural | Alpha/bêta → pendage et direction de pendage, stéréogrammes de Schmidt, familles |

## Installation (Windows)

Python 3.12 est conseillé (TensorFlow n'existe pas encore pour les versions les plus récentes).

1. Double-cliquez sur `1_INSTALLER.bat` : crée l'environnement `.venv` et installe les bibliothèques.
2. Double-cliquez sur `2_ENTRAINER_MODELES.bat` : entraîne les modèles (choix 1 complet, 2 rapide, 3 roches seulement).
3. Double-cliquez sur `3_LANCER_ROCHENET.bat` : ouvre l'application dans le navigateur.

Sous Edge, désactivez la traduction automatique de la page (sinon erreur `removeChild`).

## Données et modèles

Les modèles (`.keras`) et les données générées ne sont pas dans ce dépôt (voir `.gitignore`) : ils sont recréés sur chaque ordinateur par `2_ENTRAINER_MODELES.bat`. Sans vraies photos, l'entraînement utilise des images de démonstration synthétiques : l'application fonctionne, mais les prédictions ne valent rien sur de vraies roches. Ajoutez vos photos (page *Analyser un échantillon > Jeu de données de roches*) puis réentraînez.

## Fichiers principaux

- `dashboard_rochenet.py` : l'application (Streamlit)
- `rochenet_moteur.py` : analyse des images, logs, RQD, zones d'intérêt, plan d'échantillonnage
- `pxrf.py` : lecture, conversion et classement des mesures pXRF
- `modeles_terrain.py` : fiches de saisie, contrôles, modèle Excel
- `sites.py`, `orientation_structurale.py`, `alpha_photo.py`, `fractures_obliques.py` : structural
- `entrainer_modeles.py`, `roches_demo.py`, `generer_caisses_carottes.py` : entraînement et données de démonstration
- `RocheNet_*.ipynb` : notebooks d'origine (classification des roches, carottes, structural)

Le guide détaillé est dans `LISEZMOI.txt`.

## Avertissement

RocheNet est une aide au logging. Il ne remplace ni le géologue ni les analyses de laboratoire certifiées.
