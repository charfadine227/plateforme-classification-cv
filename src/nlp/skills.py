"""
Extraction des compétences à partir d'un texte (CV ou offre d'emploi).

Principe : on dispose d'un référentiel (data/skills.json) qui associe
chaque compétence « officielle » à ses synonymes. On cherche chaque
synonyme dans le texte normalisé (minuscules, sans accents) en respectant
les frontières de mots, pour éviter par exemple de trouver « r » dans « python ».
"""
from functools import lru_cache
from pathlib import Path
import json
import re
import unicodedata

SKILLS_PATH = Path(__file__).resolve().parents[2] / "data" / "skills.json"


def normalize(texte: str) -> str:
    """Minuscules + suppression des accents (é -> e, ç -> c...)."""
    texte = unicodedata.normalize("NFKD", texte.lower())
    return "".join(c for c in texte if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def load_referentiel(path: str = str(SKILLS_PATH)):
    """
    Charge le référentiel et précompile une expression régulière par compétence.
    Retourne une liste de tuples (compétence, catégorie, regex).
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    referentiel = []
    for categorie, competences in data.items():
        for competence, synonymes in competences.items():
            termes = {normalize(competence)} | {normalize(s) for s in synonymes}
            # Les plus longs d'abord : "machine learning" avant "ml"
            termes = sorted(termes, key=len, reverse=True)
            motif = "|".join(re.escape(t) for t in termes)
            # Frontières : pas de lettre/chiffre/+/# juste avant ou juste après
            regex = re.compile(rf"(?<![a-z0-9+#])(?:{motif})(?![a-z0-9+#])")
            referentiel.append((competence, categorie, regex))
    return referentiel


# Compétences déduites : connaître MongoDB implique de connaître le NoSQL, etc.
IMPLICATIONS = {
    "MongoDB": ["NoSQL"], "Cassandra": ["NoSQL"], "Redis": ["NoSQL"],
    "Scikit-learn": ["Machine Learning"], "Deep Learning": ["Machine Learning"],
    "TensorFlow": ["Deep Learning"], "PyTorch": ["Deep Learning"], "Keras": ["Deep Learning"],
    "React": ["JavaScript"], "Node.js": ["JavaScript"], "Angular": ["TypeScript"],
    "Django": ["Python"], "Flask": ["Python"], "FastAPI": ["Python"], "Pandas": ["Python"],
    "MySQL": ["SQL"], "PostgreSQL": ["SQL"], "Oracle": ["SQL"],
    "Kubernetes": ["Docker"],
}


def _categorie_de(competence):
    for comp, cat, _ in load_referentiel():
        if comp == competence:
            return cat
    return "Autres"


def extract_skills(texte: str, deduire: bool = True) -> dict:
    """
    Retourne les compétences trouvées dans le texte :
    {
        "competences": ["Python", "SQL", ...],          # liste triée
        "par_categorie": {"Big Data": ["Spark"], ...},
        "occurrences": {"Python": 3, ...}               # nb d'apparitions
    }
    """
    texte_norm = normalize(texte)
    occurrences, par_categorie = {}, {}

    for competence, categorie, regex in load_referentiel():
        n = len(regex.findall(texte_norm))
        if n > 0:
            occurrences[competence] = n
            par_categorie.setdefault(categorie, []).append(competence)

    # Ajout des compétences déduites (comptées 0 fois : elles ne sont pas écrites)
    a_traiter = list(occurrences) if deduire else []
    while a_traiter:                      # en cascade : PyTorch -> Deep Learning -> Machine Learning
        comp = a_traiter.pop()
        for deduite in IMPLICATIONS.get(comp, []):
            if deduite not in occurrences:
                occurrences[deduite] = 0
                par_categorie.setdefault(_categorie_de(deduite), []).append(deduite)
                a_traiter.append(deduite)

    return {
        "competences": sorted(occurrences),
        "par_categorie": par_categorie,
        "occurrences": occurrences,
    }
