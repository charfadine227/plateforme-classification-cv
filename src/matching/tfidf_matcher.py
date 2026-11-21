"""
Méthode 1 (baseline) : TF-IDF + similarité cosinus.

Chaque document (CV ou offre) devient un vecteur de mots pondérés :
un mot fréquent dans un document mais rare dans le corpus pèse lourd.
Limite : aucune compréhension du sens. « apprentissage automatique » et
« machine learning » sont des mots différents pour TF-IDF.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.matching.text_utils import preprocess, texte_cv_pour_matching


class TfidfMatcher:
    def __init__(self, ngram_range=(1, 2)):
        # Unigrammes + bigrammes : capte "machine learning", "api rest"...
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True, min_df=1)

    def scores(self, offre: dict, cvs: list) -> list:
        """Similarité cosinus (0 à 1) entre l'offre et chaque CV."""
        docs_cv = [preprocess(texte_cv_pour_matching(cv)) for cv in cvs]
        doc_offre = preprocess(offre["texte"])
        # Le vocabulaire est appris sur l'ensemble offre + CV
        matrice = self.vectorizer.fit_transform([doc_offre] + docs_cv)
        return cosine_similarity(matrice[0:1], matrice[1:])[0].tolist()
