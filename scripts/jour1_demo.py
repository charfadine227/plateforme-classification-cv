"""
Démo du jour 1 : analyse de tous les CV de data/cvs et des offres de data/offres.

Lancer depuis la racine du projet :
    python -m scripts.jour1_demo
Résultats sauvegardés dans data/processed/cvs.json et data/processed/offres.json
"""
from pathlib import Path
import json

from src.extraction.extract_text import FORMATS_SUPPORTES
from src.nlp.cv_parser import parse_cv, parse_offre

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_CVS = RACINE / "data" / "cvs"
FICHIER_OFFRES = RACINE / "data" / "offres" / "offres.json"
SORTIE = RACINE / "data" / "processed"

NIVEAUX = {0: "Bac", 2: "Bac+2", 3: "Bac+3", 5: "Bac+5", 8: "Doctorat", None: "?"}


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- CV
    fichiers = sorted(p for p in DOSSIER_CVS.iterdir() if p.suffix.lower() in FORMATS_SUPPORTES)
    print(f"\n📄 {len(fichiers)} CV trouvés dans {DOSSIER_CVS}\n" + "=" * 70)

    cvs = []
    for f in fichiers:
        try:
            cv = parse_cv(f)
        except Exception as e:
            print(f"❌ {f.name} : {e}")
            continue
        cvs.append(cv)
        print(f"\n👤 {cv['nom']}  ({cv['fichier']})")
        print(f"   Email : {cv['email']}   Tél : {cv['telephone']}   Langue : {cv['langue']}")
        print(f"   Niveau : {NIVEAUX.get(cv['niveau_etudes'], '?')}   Expérience : {cv['annees_experience']} an(s)")
        print(f"   Sections : {', '.join(cv['sections'])}")
        print(f"   Compétences ({len(cv['competences'])}) : {', '.join(cv['competences'])}")

    with open(SORTIE / "cvs.json", "w", encoding="utf-8") as fh:
        json.dump(cvs, fh, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------ Offres
    with open(FICHIER_OFFRES, encoding="utf-8") as fh:
        offres = [parse_offre(o) for o in json.load(fh)]

    print("\n\n💼 Offres d'emploi\n" + "=" * 70)
    for o in offres:
        print(f"\n{o['id']} - {o['titre']} ({o['entreprise']})")
        print(f"   Requises : {', '.join(o['competences_requises'])}")
        bonus = sorted(set(o["competences_detectees"]) - set(o["competences_requises"]))
        if bonus:
            print(f"   Bonus détectés dans la description : {', '.join(bonus)}")

    with open(SORTIE / "offres.json", "w", encoding="utf-8") as fh:
        json.dump(offres, fh, ensure_ascii=False, indent=2)

    # ------------------------------------- Aperçu (vrai matching : jour 2)
    print("\n\n🔎 Aperçu : taux de compétences requises présentes\n" + "=" * 70)
    for o in offres:
        requises = set(o["competences_requises"])
        classement = sorted(
            ((len(requises & set(cv["competences"])) / len(requises), cv) for cv in cvs),
            key=lambda x: x[0], reverse=True,
        )
        print(f"\n{o['titre']}")
        for taux, cv in classement[:3]:
            manquantes = sorted(requises - set(cv["competences"]))
            print(f"   {taux:5.0%}  {cv['nom']:<22} manque : {', '.join(manquantes) or '—'}")

    print(f"\n✅ Résultats sauvegardés dans {SORTIE}\n")


if __name__ == "__main__":
    main()
