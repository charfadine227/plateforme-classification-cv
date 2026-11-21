"""
Métriques d'évaluation d'un classement (recherche d'information).

On compare le classement produit par une méthode à une « vérité terrain » :
la pertinence de chaque CV pour chaque offre, jugée à la main
(2 = très pertinent, 1 = partiellement, 0 = pas pertinent).
"""
import math


def precision_at_k(classement, pertinences, k):
    """Part des k premiers candidats qui sont pertinents (pertinence >= 1)."""
    top = classement[:k]
    return sum(1 for f in top if pertinences.get(f, 0) >= 1) / k


def dcg_at_k(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(classement, pertinences, k):
    """NDCG@k : récompense les bons candidats placés EN HAUT du classement,
    en tenant compte du degré de pertinence (2 vaut plus que 1). Vaut 1 si parfait."""
    gains = [pertinences.get(f, 0) for f in classement[:k]]
    ideal = sorted(pertinences.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal)
    return dcg_at_k(gains) / idcg if idcg > 0 else 0.0


def mrr(classement, pertinences):
    """Inverse du rang du premier candidat très pertinent (1 = trouvé en 1er)."""
    for rang, f in enumerate(classement, start=1):
        if pertinences.get(f, 0) == 2:
            return 1 / rang
    return 0.0


def evaluer(classements: dict, verite: dict, k: int = 3) -> dict:
    """
    classements : {id_offre: [fichier_cv classé 1er, 2e, ...]}
    verite      : {id_offre: {fichier_cv: pertinence}}
    Retourne la moyenne de chaque métrique sur toutes les offres.
    """
    p, n, r = [], [], []
    for id_offre, classement in classements.items():
        pert = verite.get(id_offre, {})
        p.append(precision_at_k(classement, pert, k))
        n.append(ndcg_at_k(classement, pert, k))
        r.append(mrr(classement, pert))
    moy = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {f"Precision@{k}": moy(p), f"NDCG@{k}": moy(n), "MRR": moy(r)}
