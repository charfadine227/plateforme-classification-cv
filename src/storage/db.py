"""
Stockage des candidats, des offres et des résultats de classement.

Deux implémentations avec exactement la même interface :
- MongoStorage : MongoDB (Atlas ou local), utilisée si une chaîne de connexion
  est fournie (variable d'environnement MONGODB_URI ou secrets Streamlit) ;
- JsonStorage  : fichiers JSON dans data/db/, utilisée sinon (mode hors ligne).

Collections MongoDB (base « cv_matching ») :
- candidats : un document par CV analysé   (_id = empreinte du texte du CV)
- offres    : un document par offre        (_id = identifiant de l'offre)
- resultats : un classement par (offre, méthode)
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import re

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_JSON = RACINE / "data" / "db"
NOM_BASE = "cv_matching"


def empreinte(texte: str) -> str:
    """Identifiant stable d'un CV : le même CV importé deux fois ne crée pas de doublon."""
    return hashlib.sha1(texte.encode("utf-8")).hexdigest()[:16]


def _maintenant():
    return datetime.now().isoformat(timespec="seconds")


# =============================================================================
# MongoDB
# =============================================================================
class MongoStorage:
    type = "MongoDB"

    def __init__(self, uri: str, nom_base: str = NOM_BASE, client=None):
        if client is None:
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=8000)
            client.admin.command("ping")          # échoue tout de suite si la connexion est mauvaise
        self.db = client[nom_base]
        self.candidats = self.db["candidats"]
        self.offres = self.db["offres"]
        self.resultats = self.db["resultats"]
        self._creer_index()

    def _creer_index(self):
        """Index : accélèrent les recherches fréquentes (par compétence, par nom, par offre)."""
        try:
            self.candidats.create_index("competences")
            self.candidats.create_index("nom")
            self.candidats.create_index("email")
            self.resultats.create_index([("offre_id", 1), ("methode", 1)], unique=True)
        except Exception:
            pass  # certains environnements de test ne gèrent pas tous les index

    # ------------------------------------------------------------ candidats
    def sauver_candidat(self, cv: dict) -> str:
        doc = {**cv, "_id": empreinte(cv["texte"]), "date_import": _maintenant()}
        self.candidats.replace_one({"_id": doc["_id"]}, doc, upsert=True)
        return doc["_id"]

    def lister_candidats(self) -> list:
        return list(self.candidats.find().sort("nom", 1))

    def supprimer_candidat(self, cid: str):
        self.candidats.delete_one({"_id": cid})

    def rechercher_candidats(self, texte: str = "", competences=None) -> list:
        """Recherche par nom / email (texte libre) ET possession de toutes les compétences."""
        filtre = {}
        if texte:
            motif = {"$regex": re.escape(texte), "$options": "i"}
            filtre["$or"] = [{"nom": motif}, {"email": motif}, {"fichier": motif}]
        if competences:
            filtre["competences"] = {"$all": list(competences)}
        return list(self.candidats.find(filtre).sort("nom", 1))

    # --------------------------------------------------------------- offres
    def sauver_offre(self, offre: dict) -> str:
        doc = {**offre, "_id": offre["id"], "date_maj": _maintenant()}
        self.offres.replace_one({"_id": doc["_id"]}, doc, upsert=True)
        return doc["_id"]

    def lister_offres(self) -> list:
        return list(self.offres.find().sort("_id", 1))

    def supprimer_offre(self, oid: str):
        self.offres.delete_one({"_id": oid})
        self.resultats.delete_many({"offre_id": oid})

    # ------------------------------------------------------------ résultats
    def sauver_resultats(self, offre_id: str, methode: str, classement: list):
        doc = {"offre_id": offre_id, "methode": methode, "classement": classement, "date": _maintenant()}
        self.resultats.replace_one({"offre_id": offre_id, "methode": methode}, doc, upsert=True)

    def lire_resultats(self, offre_id: str, methode: str):
        return self.resultats.find_one({"offre_id": offre_id, "methode": methode})

    # ---------------------------------------------------------- statistiques
    def stats_competences(self, limite: int = 15) -> list:
        """Pipeline d'agrégation : compétences les plus fréquentes chez les candidats."""
        pipeline = [
            {"$unwind": "$competences"},
            {"$group": {"_id": "$competences", "nb": {"$sum": 1}}},
            {"$sort": {"nb": -1, "_id": 1}},
            {"$limit": limite},
        ]
        return [(d["_id"], d["nb"]) for d in self.candidats.aggregate(pipeline)]

    def stats_niveaux(self) -> list:
        """Pipeline d'agrégation : nombre de candidats et expérience moyenne par niveau d'études."""
        pipeline = [
            {"$group": {"_id": "$niveau_etudes", "nb": {"$sum": 1},
                        "experience_moy": {"$avg": "$annees_experience"}}},
            {"$sort": {"_id": 1}},
        ]
        return [(d["_id"], d["nb"], d["experience_moy"]) for d in self.candidats.aggregate(pipeline)]

    def compter(self) -> dict:
        return {"candidats": self.candidats.count_documents({}),
                "offres": self.offres.count_documents({}),
                "classements": self.resultats.count_documents({})}


# =============================================================================
# JSON local (même interface)
# =============================================================================
class JsonStorage:
    type = "Fichiers JSON locaux"

    def __init__(self, dossier: Path = DOSSIER_JSON):
        self.dossier = Path(dossier)
        self.dossier.mkdir(parents=True, exist_ok=True)

    def _lire(self, nom):
        f = self.dossier / f"{nom}.json"
        if not f.exists():
            return {}
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)

    def _ecrire(self, nom, data):
        with open(self.dossier / f"{nom}.json", "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)

    # ------------------------------------------------------------ candidats
    def sauver_candidat(self, cv):
        data = self._lire("candidats")
        cid = empreinte(cv["texte"])
        data[cid] = {**cv, "_id": cid, "date_import": _maintenant()}
        self._ecrire("candidats", data)
        return cid

    def lister_candidats(self):
        return sorted(self._lire("candidats").values(), key=lambda c: c.get("nom") or "")

    def supprimer_candidat(self, cid):
        data = self._lire("candidats")
        data.pop(cid, None)
        self._ecrire("candidats", data)

    def rechercher_candidats(self, texte="", competences=None):
        t = texte.lower()
        res = []
        for c in self.lister_candidats():
            champs = " ".join(str(c.get(k) or "") for k in ("nom", "email", "fichier")).lower()
            if t and t not in champs:
                continue
            if competences and not set(competences) <= set(c["competences"]):
                continue
            res.append(c)
        return res

    # --------------------------------------------------------------- offres
    def sauver_offre(self, offre):
        data = self._lire("offres")
        data[offre["id"]] = {**offre, "_id": offre["id"], "date_maj": _maintenant()}
        self._ecrire("offres", data)
        return offre["id"]

    def lister_offres(self):
        return sorted(self._lire("offres").values(), key=lambda o: o["_id"])

    def supprimer_offre(self, oid):
        data = self._lire("offres")
        data.pop(oid, None)
        self._ecrire("offres", data)
        res = {k: v for k, v in self._lire("resultats").items() if v["offre_id"] != oid}
        self._ecrire("resultats", res)

    # ------------------------------------------------------------ résultats
    def sauver_resultats(self, offre_id, methode, classement):
        data = self._lire("resultats")
        data[f"{offre_id}|{methode}"] = {"offre_id": offre_id, "methode": methode,
                                         "classement": classement, "date": _maintenant()}
        self._ecrire("resultats", data)

    def lire_resultats(self, offre_id, methode):
        return self._lire("resultats").get(f"{offre_id}|{methode}")

    # ---------------------------------------------------------- statistiques
    def stats_competences(self, limite=15):
        c = Counter(comp for cv in self.lister_candidats() for comp in cv["competences"])
        return sorted(c.items(), key=lambda x: (-x[1], x[0]))[:limite]

    def stats_niveaux(self):
        groupes = {}
        for cv in self.lister_candidats():
            groupes.setdefault(cv.get("niveau_etudes"), []).append(cv.get("annees_experience") or 0)
        cle = lambda n: -1 if n is None else n
        return [(n, len(v), sum(v) / len(v)) for n, v in sorted(groupes.items(), key=lambda x: cle(x[0]))]

    def compter(self):
        return {"candidats": len(self._lire("candidats")), "offres": len(self._lire("offres")),
                "classements": len(self._lire("resultats"))}


# =============================================================================
# Choix automatique
# =============================================================================
def get_storage(uri: str = None):
    """MongoDB si une URI est fournie (ou MONGODB_URI définie), sinon JSON local.
    Retourne (storage, message_erreur_ou_None)."""
    uri = uri or os.environ.get("MONGODB_URI")
    if uri:
        try:
            return MongoStorage(uri), None
        except Exception as e:
            return JsonStorage(), f"Connexion MongoDB impossible ({type(e).__name__}) : stockage local utilisé."
    return JsonStorage(), None
