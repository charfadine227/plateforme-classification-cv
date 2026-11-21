"""
Méthode 3 : score hybride et explicable.

Score final = somme pondérée de 4 critères, chacun entre 0 et 1 :
- semantique   : similarité des embeddings (le CV « parle » du même métier ?)
- competences  : part des compétences requises présentes dans le CV
- experience   : années d'expérience par rapport au minimum demandé
- etudes       : niveau d'études par rapport au minimum demandé

Avantage : chaque score s'explique (compétences présentes / manquantes),
ce qu'un recruteur peut vérifier, contrairement à un simple chiffre de similarité.
"""

POIDS_PAR_DEFAUT = {"semantique": 0.45, "competences": 0.35, "experience": 0.10, "etudes": 0.10}


def score_competences(offre, cv):
    requises = set(offre.get("competences_requises", []))
    if not requises:
        return 1.0, [], []
    presentes = sorted(requises & set(cv["competences"]))
    manquantes = sorted(requises - set(cv["competences"]))
    return len(presentes) / len(requises), presentes, manquantes


def score_experience(offre, cv):
    minimum = offre.get("experience_min") or 0
    if minimum == 0:
        return 1.0
    return min(1.0, (cv.get("annees_experience") or 0) / minimum)


def score_etudes(offre, cv):
    minimum = offre.get("niveau_etudes_min")
    niveau = cv.get("niveau_etudes")
    if minimum is None:
        return 1.0
    if niveau is None:
        return 0.5                       # inconnu : on ne pénalise qu'à moitié
    return 1.0 if niveau >= minimum else max(0.0, niveau / minimum)


def score_hybride(offre, cv, similarite_semantique, poids=None):
    poids = poids or POIDS_PAR_DEFAUT
    s_comp, presentes, manquantes = score_competences(offre, cv)
    details = {
        "semantique": similarite_semantique,
        "competences": s_comp,
        "experience": score_experience(offre, cv),
        "etudes": score_etudes(offre, cv),
    }
    total = sum(poids[k] * details[k] for k in poids) / sum(poids.values())
    souhaitees = set(offre.get("competences_detectees", [])) - set(offre.get("competences_requises", []))
    bonus = sorted(souhaitees & set(cv["competences"]))
    return {
        "score": round(total, 4),
        "details": {k: round(v, 4) for k, v in details.items()},
        "competences_presentes": presentes,
        "competences_manquantes": manquantes,
        "competences_bonus": bonus,
    }
