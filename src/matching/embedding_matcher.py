"""
Méthode 2 : embeddings sémantiques (Sentence-Transformers).

Un modèle de langue pré-entraîné transforme chaque texte en un vecteur de
384 nombres qui représente son SENS. Deux textes qui disent la même chose avec
des mots différents (ou dans deux langues différentes) ont des vecteurs proches.

Point technique important : ce modèle ne lit que 128 tokens (~80-100 mots) à la
fois. Un CV étant plus long, on le découpe en morceaux, on encode chaque morceau,
puis on fait la moyenne des vecteurs.
"""
from pathlib import Path
import hashlib
import pickle

import numpy as np

from src.matching.text_utils import texte_cv_pour_matching

MODELE_PAR_DEFAUT = "paraphrase-multilingual-MiniLM-L12-v2"
CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "embeddings_cache.pkl"


def decouper(texte: str, mots_max: int = 60) -> list:
    """Regroupe les lignes du texte en morceaux d'au plus `mots_max` mots."""
    morceaux, courant = [], []
    for ligne in texte.splitlines():
        mots = ligne.split()
        if courant and len(courant) + len(mots) > mots_max:
            morceaux.append(" ".join(courant))
            courant = []
        courant.extend(mots)
    if courant:
        morceaux.append(" ".join(courant))
    return morceaux or [texte]


class EmbeddingMatcher:
    def __init__(self, nom_modele: str = MODELE_PAR_DEFAUT, encoder=None, utiliser_cache: bool = True):
        """
        encoder : fonction optionnelle list[str] -> np.ndarray (pour les tests).
        Par défaut, le modèle Sentence-Transformers est chargé au premier usage.
        """
        self.nom_modele = nom_modele
        self._encoder = encoder
        self._modele = None
        self.utiliser_cache = utiliser_cache
        self._cache = self._charger_cache() if utiliser_cache else {}

    # ------------------------------------------------------------- cache
    def _charger_cache(self):
        if CACHE_PATH.exists():
            with open(CACHE_PATH, "rb") as f:
                return pickle.load(f)
        return {}

    def sauvegarder_cache(self):
        if self.utiliser_cache:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(self._cache, f)

    def _cle(self, texte):
        return hashlib.md5(f"{self.nom_modele}|{texte}".encode()).hexdigest()

    # ----------------------------------------------------------- encodage
    def _encoder_morceaux(self, morceaux):
        if self._encoder is not None:
            return np.asarray(self._encoder(morceaux))
        if self._modele is None:
            from sentence_transformers import SentenceTransformer  # import tardif
            self._modele = SentenceTransformer(self.nom_modele)
        return self._modele.encode(morceaux, normalize_embeddings=True, show_progress_bar=False)

    def encoder(self, texte: str) -> np.ndarray:
        """Vecteur normalisé représentant tout le texte (moyenne des morceaux)."""
        cle = self._cle(texte)
        if cle in self._cache:
            return self._cache[cle]
        vecteurs = self._encoder_morceaux(decouper(texte))
        moyenne = vecteurs.mean(axis=0)
        moyenne = moyenne / (np.linalg.norm(moyenne) + 1e-12)
        self._cache[cle] = moyenne
        return moyenne

    # ------------------------------------------------------------ scoring
    def scores(self, offre: dict, cvs: list) -> list:
        """Similarité cosinus entre l'offre et chaque CV, ramenée entre 0 et 1."""
        v_offre = self.encoder(offre["texte"])
        resultats = []
        for cv in cvs:
            v_cv = self.encoder(texte_cv_pour_matching(cv))
            resultats.append(float(max(0.0, np.dot(v_offre, v_cv))))
        self.sauvegarder_cache()
        return resultats
