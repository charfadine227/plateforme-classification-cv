"""
Démo MongoDB : import des données d'exemple + exemples de requêtes NoSQL.

Lancer depuis la racine du projet :
    python -m scripts.jour3_mongo_demo

La chaîne de connexion est lue dans .streamlit/secrets.toml (MONGODB_URI = "...")
ou dans la variable d'environnement MONGODB_URI.
"""
from pathlib import Path
import json
import os
import tomllib

from src.extraction.extract_text import FORMATS_SUPPORTES
from src.nlp.cv_parser import parse_cv, parse_offre
from src.storage.db import MongoStorage

RACINE = Path(__file__).resolve().parents[1]


def lire_uri():
    secrets = RACINE / ".streamlit" / "secrets.toml"
    if secrets.exists():
        with open(secrets, "rb") as f:
            uri = tomllib.load(f).get("MONGODB_URI")
            if uri:
                return uri
    return os.environ.get("MONGODB_URI")


def main():
    uri = lire_uri()
    if not uri:
        print("❌ Aucune chaîne de connexion : crée .streamlit/secrets.toml avec MONGODB_URI = \"mongodb+srv://...\"")
        return
    print("🔌 Connexion à MongoDB…")
    db = MongoStorage(uri)
    print("✅ Connecté\n")

    # 1. Import
    for p in sorted((RACINE / "data" / "cvs").iterdir()):
        if p.suffix.lower() in FORMATS_SUPPORTES:
            db.sauver_candidat(parse_cv(p))
    with open(RACINE / "data" / "offres" / "offres.json", encoding="utf-8") as f:
        for o in json.load(f):
            db.sauver_offre(parse_offre(o))
    print("📥 Import terminé :", db.compter())

    # 2. Exemple de document stocké
    doc = db.candidats.find_one({}, {"texte": 0, "sections": 0})
    print("\n📄 Exemple de document (collection candidats, sans le texte brut) :")
    print(json.dumps(doc, ensure_ascii=False, indent=2)[:900], "…")

    # 3. Requêtes
    print("\n🔎 find({competences: {$all: ['Python', 'SQL']}, annees_experience: {$gte: 2}})")
    for c in db.candidats.find({"competences": {"$all": ["Python", "SQL"]}, "annees_experience": {"$gte": 2}},
                               {"nom": 1, "annees_experience": 1, "_id": 0}):
        print("   ", c)

    print("\n🔎 find({niveau_etudes: {$gte: 5}}) trié par expérience décroissante")
    for c in db.candidats.find({"niveau_etudes": {"$gte": 5}}, {"nom": 1, "annees_experience": 1, "_id": 0}) \
                         .sort("annees_experience", -1):
        print("   ", c)

    # 4. Agrégations
    print("\n📊 Agrégation : compétences les plus fréquentes ($unwind → $group → $sort → $limit)")
    for comp, nb in db.stats_competences(8):
        print(f"    {comp:<20} {nb}")

    print("\n📊 Agrégation : candidats et expérience moyenne par niveau d'études")
    for niveau, nb, exp in db.stats_niveaux():
        print(f"    niveau {niveau}: {nb} candidat(s), {exp:.1f} an(s) d'expérience en moyenne")

    # 5. Index
    print("\n🗂️  Index de la collection candidats :", list(db.candidats.index_information()))


if __name__ == "__main__":
    main()
