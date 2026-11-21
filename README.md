# Plateforme intelligente de classification des CV selon les offres d'emploi

Projet de Master Big Data & IA : analyse automatique de CV (PDF, Word, texte),
extraction des compétences et classement des candidats pour chaque offre d'emploi.

## Structure

```
cv-matching/
├── data/
│   ├── cvs/              # CV à analyser (.pdf, .docx, .txt)
│   ├── offres/           # offres d'emploi (offres.json)
│   ├── processed/        # résultats générés (cvs.json, offres.json)
│   └── skills.json       # référentiel des compétences et synonymes
├── src/
│   ├── extraction/
│   │   └── extract_text.py   # lecture PDF / DOCX / TXT + nettoyage
│   ├── nlp/
│   │   ├── skills.py         # extraction des compétences (+ compétences déduites)
│   │   └── cv_parser.py      # analyse complète d'un CV
│   ├── matching/
│   │   ├── tfidf_matcher.py      # méthode 1 : TF-IDF + cosinus (baseline)
│   │   ├── embedding_matcher.py  # méthode 2 : embeddings Sentence-Transformers
│   │   ├── hybrid_scorer.py      # méthode 3 : score hybride explicable
│   │   └── ranker.py             # classement des candidats
│   └── evaluation/
│       └── metrics.py        # Precision@k, NDCG@k, MRR
│   └── storage/
│       └── db.py             # stockage MongoDB (index, agrégations) ou JSON local
├── scripts/
│   ├── jour1_demo.py         # démo : analyse des CV et offres
│   ├── jour2_demo.py         # démo : classement + évaluation des méthodes
│   └── jour3_mongo_demo.py   # démo : requêtes et agrégations MongoDB
├── app.py                    # application web Streamlit
└── requirements.txt
```

## Lancer la démo (jour 1)

Depuis le dossier du projet, avec l'environnement virtuel activé :

```bash
python -m scripts.jour1_demo
```

## Lancer le matching (jour 2)

```bash
python -m scripts.jour2_demo
python -m scripts.jour2_demo --sans-embeddings   # sans modèle de langue
```

### Score hybride

| Critère | Poids | Calcul |
|---|---|---|
| Sémantique | 45 % | similarité cosinus des embeddings (offre ↔ CV) |
| Compétences | 35 % | part des compétences requises présentes dans le CV |
| Expérience | 10 % | années d'expérience / minimum demandé (plafonné à 1) |
| Études | 10 % | 1 si niveau ≥ minimum, sinon niveau / minimum |

### Évaluation

`data/offres/verite_terrain.json` contient la pertinence attendue de chaque CV pour
chaque offre (2 = très pertinent, 1 = partiel). Les méthodes sont comparées avec
Precision@3, NDCG@3 et MRR.

## Lancer l'application (jour 3)

```bash
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). Dans la barre latérale,
**Charger les données d'exemple** importe les 10 CV et les 4 offres.

| Onglet | Fonctions |
|---|---|
| Tableau de bord | indicateurs, compétences les plus fréquentes, profils par niveau |
| Candidats | import de CV (PDF, Word, texte), recherche par nom et par compétences, détail, suppression |
| Offres | publication d'une offre (compétences détectées automatiquement), suppression |
| Classement | choix de l'offre et de la méthode, réglage des poids, classement expliqué, export CSV |

## Connexion à MongoDB Atlas

Sans configuration, l'application stocke tout dans `data/db/` (fichiers JSON).
Pour utiliser MongoDB :

1. Sur [MongoDB Atlas](https://www.mongodb.com/atlas), crée un cluster gratuit (M0),
   un utilisateur, et autorise ton adresse IP dans **Network Access**.
2. **Connect → Drivers → Python** : copie la chaîne `mongodb+srv://...`.
3. Copie `.streamlit/secrets.toml.exemple` en `.streamlit/secrets.toml` et colle ta chaîne.
4. Relance `streamlit run app.py` : la barre latérale affiche « MongoDB connectée ».

Base `cv_matching`, collections `candidats`, `offres`, `resultats`.
Index sur `competences`, `nom`, `email` et `(offre_id, methode)`.
Démonstration des requêtes et agrégations : `python -m scripts.jour3_mongo_demo`.

## Ajouter des CV ou des offres

- **CV** : déposer les fichiers dans `data/cvs/`
- **Offres** : ajouter une entrée dans `data/offres/offres.json`
- **Compétences** : ajouter une compétence et ses synonymes dans `data/skills.json`

## Avancement

- [x] Jour 1 : extraction du texte, des informations et des compétences
- [x] Jour 2 : matching (TF-IDF, embeddings, score hybride) et évaluation
- [x] Jour 3 : application Streamlit, MongoDB
- [ ] Rapport et soutenance
