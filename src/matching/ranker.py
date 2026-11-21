"""
Classement des candidats pour une offre, avec la méthode choisie :
- "tfidf"       : baseline lexicale
- "embeddings"  : similarité sémantique seule
- "hybride"     : embeddings + compétences + expérience + études (méthode finale)
- "hybride_tfidf" : variante hybride sans modèle de langue (si les embeddings
                    ne sont pas disponibles sur la machine)
"""
from src.matching.hybrid_scorer import score_hybride
from src.matching.tfidf_matcher import TfidfMatcher

METHODES = ("tfidf", "embeddings", "hybride", "hybride_tfidf")


class Ranker:
    def __init__(self, embedding_matcher=None, poids=None):
        self.tfidf = TfidfMatcher()
        self._embedding_matcher = embedding_matcher
        self.poids = poids

    @property
    def embeddings(self):
        if self._embedding_matcher is None:
            from src.matching.embedding_matcher import EmbeddingMatcher
            self._embedding_matcher = EmbeddingMatcher()
        return self._embedding_matcher

    def classer(self, offre: dict, cvs: list, methode: str = "hybride") -> list:
        """Retourne la liste des candidats triés du plus au moins pertinent."""
        if methode not in METHODES:
            raise ValueError(f"Méthode inconnue : {methode} (choix : {METHODES})")

        if methode in ("tfidf", "hybride_tfidf"):
            similarites = self.tfidf.scores(offre, cvs)
        else:
            similarites = self.embeddings.scores(offre, cvs)

        resultats = []
        for cv, sim in zip(cvs, similarites):
            if methode in ("tfidf", "embeddings"):
                res = {"score": round(sim, 4), "details": {"semantique": round(sim, 4)}}
            else:
                res = score_hybride(offre, cv, sim, self.poids)
            resultats.append({"fichier": cv["fichier"], "nom": cv["nom"], **res})

        resultats.sort(key=lambda r: r["score"], reverse=True)
        for rang, r in enumerate(resultats, start=1):
            r["rang"] = rang
        return resultats
