# 🎯 Plateforme intelligente de classification des CV

**Classe automatiquement des candidats selon une offre d'emploi, et explique pourquoi.**

Le système lit des CV (PDF, Word, texte) en français ou en anglais, extrait les compétences, l'expérience et le niveau d'études, puis classe les candidats avec un **score hybride** : compréhension sémantique (embeddings) + compétences requises + expérience + diplôme. Pour chaque candidat, le recruteur voit **les compétences présentes, manquantes et en bonus**.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Sentence-Transformers](https://img.shields.io/badge/NLP-Sentence--Transformers-FF6F00)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.7-09A3D5?logo=spacy&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

![Classement des candidats pour une offre](docs/images/classement.png)

---

## ✨ Fonctionnalités

| | |
|---|---|
| 📄 **Analyse de CV** | Lecture PDF / Word / texte, détection du nom, email, téléphone, langue, sections, niveau d'études et années d'expérience |
| 🛠️ **Extraction de compétences** | Référentiel de ~100 compétences avec synonymes FR/EN (« apprentissage automatique » = « machine learning ») et compétences déduites (PyTorch → Deep Learning → Machine Learning) |
| 🧠 **Matching sémantique** | Embeddings multilingues : un CV en anglais est correctement rapproché d'une offre en français |
| ⚖️ **Score hybride explicable** | Sémantique + compétences + expérience + études, poids réglables en direct |
| 📊 **Évaluation** | Comparaison de 3 méthodes avec Precision@3, NDCG@3 et MRR sur une vérité terrain |
| 🗄️ **Stockage NoSQL** | MongoDB (index, pipelines d'agrégation), avec repli automatique sur des fichiers JSON |
| 🖥️ **Application web** | Tableau de bord, import de CV par glisser-déposer, recherche par compétences, fiche candidat, export CSV |

## 🖼️ Aperçu

**Fiche candidat** : compétences détectées, classées par catégorie

![Fiche candidat](docs/images/fiche_candidat.png)

**Texte extrait** : les compétences reconnues sont surlignées

![Texte extrait avec compétences surlignées](docs/images/texte_extrait.png)

**Explication du score** : ce qui correspond, ce qui manque, ce qui est en bonus

![Détail du score d'un candidat](docs/images/top_candidats.png)

**Tableau de bord**

![Tableau de bord](docs/images/tableau_de_bord.png)

## 🏗️ Architecture

```mermaid
flowchart LR
    A[CV<br/>PDF · Word · TXT] --> B[Extraction du texte<br/>pdfplumber · python-docx]
    B --> C[Analyse NLP<br/>sections · niveau · expérience]
    C --> D[Compétences<br/>référentiel + synonymes + déductions]
    O[Offre d'emploi] --> D
    D --> E{Matching}
    E --> F[TF-IDF<br/>baseline]
    E --> G[Embeddings<br/>Sentence-Transformers]
    G --> H[Score hybride<br/>explicable]
    F --> H
    H --> I[(MongoDB<br/>candidats · offres · résultats)]
    I --> J[Application<br/>Streamlit]
```

## 🧮 Le score hybride

| Critère | Poids | Calcul |
|---|---|---|
| Sémantique | 45 % | similarité cosinus des embeddings (offre ↔ CV) |
| Compétences | 35 % | part des compétences requises présentes dans le CV |
| Expérience | 10 % | années d'expérience / minimum demandé (plafonné à 1) |
| Études | 10 % | 1 si niveau ≥ minimum, sinon niveau / minimum |

Modèle d'embeddings : `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, 50+ langues). Les CV plus longs que la fenêtre du modèle (128 tokens) sont découpés en morceaux, encodés, puis moyennés ; les vecteurs sont mis en cache.

## 📈 Résultats

Évaluation sur 10 CV et 4 offres (data science, développement web, data engineering, comptabilité), comparée à une pertinence attendue définie à la main (`data/offres/verite_terrain.json`) :

| Méthode | Precision@3 | NDCG@3 | MRR |
|---|---|---|---|
| TF-IDF (baseline) | 0,83 | 0,95 | 1,00 |
| Embeddings seuls | 0,83 | 0,91 | 1,00 |
| **Hybride** | **0,83** | **0,96** | **1,00** |
| *Maximum possible* | *0,92* | *1,00* | *1,00* |

- Le bon candidat est classé **1er pour chaque offre** (MRR = 1,00).
- Les embeddings rapprochent un **CV rédigé en anglais d'une offre en français** : la candidate concernée arrive 1re, avec la meilleure similarité sémantique.
- Les similarités d'embeddings restent élevées même entre textes sans rapport (**anisotropie**) : le critère « compétences » du score hybride compense ce manque de contraste.
- **Limite** : 10 CV, c'est une validation du fonctionnement, pas une preuve statistique. Une évaluation sur un jeu de données plus large est la prochaine étape.

## 🚀 Installation

```bash
git clone https://github.com/charfadine227/plateforme-classification-cv.git
cd plateforme-classification-cv
python3.11 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
python -m spacy download en_core_web_sm
```

```bash
streamlit run app.py              # application web (http://localhost:8501)
python -m scripts.jour1_demo      # analyse des CV en ligne de commande
python -m scripts.jour2_demo      # classement + évaluation des méthodes
python -m scripts.jour3_mongo_demo  # requêtes et agrégations MongoDB
```

Dans l'application, **« Charger les données d'exemple »** importe 10 CV fictifs et 4 offres.

### MongoDB (optionnel)

Sans configuration, les données sont stockées dans `data/db/` (JSON). Pour MongoDB Atlas, copie `.streamlit/secrets.toml.exemple` en `.streamlit/secrets.toml` et renseigne `MONGODB_URI`. Base `cv_matching`, collections `candidats`, `offres`, `resultats`, avec index sur `competences`, `nom`, `email` et `(offre_id, methode)`.

## 📁 Structure

```
├── app.py                        # application Streamlit
├── src/
│   ├── extraction/               # lecture PDF/DOCX/TXT, aperçu des CV
│   ├── nlp/                      # analyse du CV, extraction des compétences
│   ├── matching/                 # TF-IDF, embeddings, score hybride, classement
│   ├── evaluation/               # Precision@k, NDCG@k, MRR
│   └── storage/                  # MongoDB + repli JSON
├── scripts/                      # démos en ligne de commande
├── data/
│   ├── cvs/                      # 10 CV fictifs (PDF, Word, texte)
│   ├── offres/                   # offres + vérité terrain
│   └── skills.json               # référentiel de compétences
└── docs/images/                  # captures d'écran
```

## 🔭 Perspectives

- Évaluation à grande échelle sur un jeu de données public de CV
- Extraction d'entités par un modèle fine-tuné (NER) en complément du référentiel
- API REST (FastAPI) pour intégrer le classement à un ATS
- Réduction des biais : anonymisation des CV avant le classement

## 👤 Auteur

**Charfadine Garba Dan Maradi**, étudiant en Master Big Data, Intelligence Artificielle et Applications Avancées
[GitHub](https://github.com/charfadine227) · garbacharfadine@gmail.com

*Les CV fournis dans `data/cvs/` sont fictifs.*
