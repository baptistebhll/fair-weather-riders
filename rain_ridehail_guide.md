# Pluie et ride-hail : guide pour le notebook de résultats

Ce guide explique comment faire tourner la partie pluie × ride-hail (Uber, Lyft…) et la reprendre dans `results.ipynb`.

| Fichier | Rôle |
|---|---|
| `rain_ridehail_analysis.ipynb` | le notebook de la partie : texte, figures, chiffres |
| `src/models/rain_ridehail.py` | les figures et les tableaux, appelés depuis le notebook |
| `src/models/rq1_rain.py` | les calculs (étude d'événement autour du début et de la fin de la pluie) |
| `src/data/ridehail/portal_tnp.py` | le téléchargement et l'import des données ride-hail |

## 1. Avoir les données

Il faut Python 3.12 et `pip install -r pip_requirements.txt`.

### Ride-hail : le zip, à mettre en place en premier

L'API du portail de Chicago timeout en ce moment sur les requêtes d'un mois. Baptiste a téléchargé les données à la main et les envoie dans **`ridehail_portal_2023-24.zip`** (7 Mo).

1. Dézipper le fichier **dans le dossier `data/`** du repo.
2. Vérifier qu'on a bien `data/raw/portal/tnp15/` et `data/raw/portal/tnp15_dist/`, avec 14 fichiers `.parquet` chacun (avril à octobre 2023 et 2024).

Il faut le faire **avant** `run_all.sh` : quand les fichiers sont déjà là, le script ne retente pas le téléchargement.

### Le reste : Divvy, météo, pluviomètres

- Sans les données du P2 : `bash src/scripts/run_all.sh`. C'est long à cause de Divvy (~900 Mo).
- Avec les données du P2 déjà en place : `bash src/scripts/run_all.sh analyses`.

### Les tableaux de la partie pluie × ride-hail

```
python -m src.models.rq1_rain
```

Ça prend 1 à 2 minutes et écrit de petits CSV dans `data/processed/rq1_rain/`. Toutes les figures les lisent. `run_all.sh` lance aussi cette étape.

### Sans le zip

On peut retélécharger le ride-hail à la main, avec 62 liens par jeu de données. La marche à suivre est dans `data/README.md`, section *Extra data for RQ1* (commandes `links` et `import`).

## 2. Reprendre les résultats dans `results.ipynb`

Tout s'appelle depuis le module, comme dans `rain_ridehail_analysis.ipynb` :

```python
from IPython.display import display
from src.models import rain_ridehail as rr

rr.ensure()   # relance rq1_rain si un tableau manque
```

| Section du notebook | Appels |
|---|---|
| 1. Les vélos baissent, les voitures montent (+ placebo) | `rr.onset_curves()`, `display(rr.windows_table())` |
| 2. En trajets, pas en % | `rr.trips_chart()`, `display(rr.trips_table())`, `pd.read_csv(rr.OUT / "substitution.csv")` |
| 3. Selon l'intensité de la pluie | `rr.group_chart("rain in first hour", "titre")` |
| 4. Selon le moment | `rr.group_chart("time of day", "titre")`, `rr.group_chart("day type", "titre")` |
| 5. Ce que la pluie change aux courses | `rr.profile_chart()`, `rr.profile_curves()`, `display(rr.profile_table())` |
| 6. Quelles courses la pluie ajoute | `rr.distance_chart()`, `display(rr.distance_table())` |
| 7. Prix à distance égale, pourboires | `rr.tips_chart()` |
| 8. Quand la pluie s'arrête | `rr.end_curves()`, `display(rr.end_table())` |

Le texte de chaque section de `rain_ridehail_analysis.ipynb` peut être repris tel quel. La méthode est expliquée dans *How we measure it*, et les limites dans *Reading the results*.

## 3. Les chiffres clés, pour le site

| | Chiffre |
|---|---|
| Divvy, 1 à 2 h après le début de la pluie | **−46 %** [−55 ; −35] (48 orages) |
| Ride-hail, 1 à 2 h après | **+7,7 %** [+4,6 ; +10,5] (48 orages) ; le placebo sur des jours secs reste plat |
| Par orage, sur les 4 premières heures | Divvy **−1 200 trajets**, ride-hail **+2 900 trajets** |
| Part de la hausse du ride-hail que les cyclistes peuvent expliquer | **au maximum 40 %** [24 ; 72] |
| Courses ajoutées de moins de 2 miles | **~70 %**, alors qu'elles font 26 % des courses habituelles |
| Prix à distance égale | **+20 %** sous 1 mile, +15 % de 1 à 2 miles, +4,6 % au-delà de 5 miles |
| Pourboires | inchangés (+0,6 %) |
| Après la pluie | le ride-hail revient à la normale en **moins d'une heure** ; Divvy est encore à **−15 %** 2 à 4 h après |

En une phrase : *quand il pleut, Chicago prend la voiture pour ses petits trajets ; les cyclistes Divvy n'en sont qu'une partie, et ils ne reviennent pas avec le soleil.*

## 4. À savoir

- La section 7.1 de `results.ipynb` (P2) tourne toujours, mais ses chiffres ride-hail changent : on passe de 17 à **48 orages**, et de +9,4 % à **+7,7 %**.
- Le zip ne contient que les données ride-hail. Il n'est pas versionné, car `data/` est ignoré par git.
