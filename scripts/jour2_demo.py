"""
Démo du jour 2 : classement des CV pour chaque offre + évaluation des méthodes.

Lancer depuis la racine du projet :
    python -m scripts.jour2_demo
    python -m scripts.jour2_demo --sans-embeddings   # si le modèle ne marche pas

Résultats sauvegardés dans data/processed/classements.json
"""
from pathlib import Path
import argparse
import json
import time

from src.extraction.extract_text import FORMATS_SUPPORTES
from src.nlp.cv_parser import parse_cv, parse_offre
from src.matching.ranker import Ranker
from src.evaluation.metrics import evaluer

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_CVS = RACINE / "data" / "cvs"
DOSSIER_OFFRES = RACINE / "data" / "offres"
SORTIE = RACINE / "data" / "processed"


def charger(args_sans_embeddings):
    cvs = [parse_cv(p) for p in sorted(DOSSIER_CVS.iterdir()) if p.suffix.lower() in FORMATS_SUPPORTES]
    with open(DOSSIER_OFFRES / "offres.json", encoding="utf-8") as f:
        offres = [parse_offre(o) for o in json.load(f)]
    with open(DOSSIER_OFFRES / "verite_terrain.json", encoding="utf-8") as f:
        verite = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    methodes = ["tfidf", "hybride_tfidf"] if args_sans_embeddings else ["tfidf", "embeddings", "hybride"]
    return cvs, offres, verite, methodes


def barre(score, largeur=20):
    plein = round(score * largeur)
    return "█" * plein + "░" * (largeur - plein)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-embeddings", action="store_true", help="n'utilise pas le modèle de langue")
    parser.add_argument("--top", type=int, default=5, help="nombre de candidats affichés par offre")
    args = parser.parse_args()

    cvs, offres, verite, methodes = charger(args.sans_embeddings)
    methode_finale = methodes[-1]
    print(f"\n📄 {len(cvs)} CV  |  💼 {len(offres)} offres  |  méthodes : {', '.join(methodes)}")

    ranker = Ranker()
    tous = {m: {} for m in methodes}
    durees = {}
    for m in methodes:
        t0 = time.time()
        for o in offres:
            tous[m][o["id"]] = ranker.classer(o, cvs, m)
        durees[m] = time.time() - t0

    # --------------------------------------------- classement détaillé
    for o in offres:
        print("\n" + "=" * 78)
        print(f"💼 {o['id']} - {o['titre']}  ({o['entreprise']})")
        print(f"   Requises : {', '.join(o['competences_requises'])}")
        print("-" * 78)
        for r in tous[methode_finale][o["id"]][: args.top]:
            d = r["details"]
            print(f"{r['rang']}. {r['nom']:<22} {barre(r['score'])} {r['score']:.0%}")
            print(f"   sémantique {d['semantique']:.0%} | compétences {d['competences']:.0%} | "
                  f"expérience {d['experience']:.0%} | études {d['etudes']:.0%}")
            if r["competences_manquantes"]:
                print(f"   ❌ manque : {', '.join(r['competences_manquantes'])}")
            if r["competences_bonus"]:
                print(f"   ➕ bonus  : {', '.join(r['competences_bonus'])}")

    # ------------------------------------------- comparaison des méthodes
    print("\n" + "=" * 78)
    print("📊 ÉVALUATION (moyenne sur les offres, vérité terrain = data/offres/verite_terrain.json)")
    print("-" * 78)
    print(f"{'Méthode':<16}{'Precision@3':>13}{'NDCG@3':>10}{'MRR':>8}{'Temps':>10}")
    evaluations = {}
    for m in methodes:
        classements = {oid: [r["fichier"] for r in res] for oid, res in tous[m].items()}
        ev = evaluer(classements, verite, k=3)
        evaluations[m] = ev
        print(f"{m:<16}{ev['Precision@3']:>13.2f}{ev['NDCG@3']:>10.2f}{ev['MRR']:>8.2f}{durees[m]:>9.1f}s")
    ideal = evaluer({oid: sorted(v, key=v.get, reverse=True) for oid, v in verite.items()}, verite, k=3)
    print(f"{'(max possible)':<16}{ideal['Precision@3']:>13.2f}{ideal['NDCG@3']:>10.2f}{ideal['MRR']:>8.2f}")
    print("-" * 78)
    print("Precision@3 : part de bons candidats dans le top 3  |  NDCG@3 : qualité de l'ordre")
    print("MRR : 1 = le meilleur candidat est toujours classé 1er")

    SORTIE.mkdir(parents=True, exist_ok=True)
    with open(SORTIE / "classements.json", "w", encoding="utf-8") as f:
        json.dump({"classements": tous, "evaluation": evaluations}, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Résultats sauvegardés dans {SORTIE / 'classements.json'}\n")


if __name__ == "__main__":
    main()
