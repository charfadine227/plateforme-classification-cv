"""
Analyse d'un CV : transforme un fichier en document structuré (dict),
prêt à être stocké dans MongoDB au jour 3.

Informations extraites :
- nom, email, téléphone
- langue du CV (fr / en)
- sections (profil, compétences, expérience, formation...)
- niveau d'études (Bac+2, Bac+3, Bac+5, Doctorat)
- années d'expérience (estimation)
- compétences (via le référentiel)
"""
from datetime import datetime
from pathlib import Path
import re

from src.extraction.extract_text import extract_text
from src.nlp.skills import extract_skills, normalize

# --------------------------------------------------------------------------
# Coordonnées
# --------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# +212 6 12 34 56 78 (Maroc), +227 90 12 34 56 (Niger), 06 11 22 33 44...
PHONE_RE = re.compile(r"(?:\+\d{2,3}|0)(?:[\s.-]?\d){8,10}")


def extract_email(texte):
    m = EMAIL_RE.search(texte)
    return m.group(0) if m else None


def extract_phone(texte):
    m = PHONE_RE.search(texte)
    return m.group(0).strip() if m else None


def extract_name(texte):
    """Heuristique : le nom est en général sur l'une des 3 premières lignes,
    composé de 2 à 4 mots commençant par une majuscule, sans chiffre ni @."""
    for ligne in texte.splitlines()[:3]:
        mots = ligne.split()
        if (2 <= len(mots) <= 4 and "@" not in ligne
                and not any(c.isdigit() for c in ligne)
                and all(m[0].isupper() for m in mots if m[0].isalpha())):
            return ligne.strip()
    return None


# --------------------------------------------------------------------------
# Langue
# --------------------------------------------------------------------------
MOTS_FR = {"le", "la", "les", "des", "et", "en", "du", "de", "pour", "avec", "competences", "experience"}
MOTS_EN = {"the", "and", "of", "for", "with", "in", "to", "skills", "experience", "education"}


def detect_language(texte):
    mots = re.findall(r"[a-z]+", normalize(texte))
    fr = sum(m in MOTS_FR for m in mots)
    en = sum(m in MOTS_EN for m in mots)
    return "fr" if fr >= en else "en"


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
TITRES_SECTIONS = {
    "profil": ["profil", "resume", "a propos", "objectif", "profile", "summary", "about me"],
    "competences": ["competences", "competences techniques", "skills", "technical skills", "outils"],
    "experience": ["experience", "experiences", "experience professionnelle",
                   "experiences professionnelles", "parcours professionnel", "work experience", "stages"],
    "formation": ["formation", "formations", "diplomes", "etudes", "education", "parcours academique"],
    "projets": ["projets", "projects", "projets academiques"],
    "langues": ["langues", "languages"],
    "certifications": ["certifications", "certificats"],
}


def _titre_de_section(ligne):
    l = normalize(ligne).strip(" :-")
    if len(l) > 40:                       # un titre de section est court
        return None
    for section, titres in TITRES_SECTIONS.items():
        if l in titres:
            return section
    return None


def split_sections(texte):
    """Découpe le CV en sections à partir des titres reconnus."""
    sections, courante = {"entete": []}, "entete"
    for ligne in texte.splitlines():
        section = _titre_de_section(ligne)
        if section:
            courante = section
            sections.setdefault(courante, [])
        else:
            sections.setdefault(courante, []).append(ligne)
    return {k: "\n".join(v) for k, v in sections.items() if v}


# --------------------------------------------------------------------------
# Niveau d'études
# --------------------------------------------------------------------------
NIVEAUX = [  # (niveau, motifs) du plus élevé au plus bas
    (8, ["doctorat", "phd", "ph.d", "these"]),
    (5, ["bac+5", "bac +5", "master", "ingenieur", "msc", "mba"]),
    (3, ["bac+3", "bac +3", "licence", "bachelor"]),
    (2, ["bac+2", "bac +2", "dut", "bts", "deug", "dts"]),
    (0, ["baccalaureat", "bac "]),
]


def extract_niveau_etudes(texte):
    t = normalize(texte)
    for niveau, motifs in NIVEAUX:
        if any(m in t for m in motifs):
            return niveau
    return None


# --------------------------------------------------------------------------
# Années d'expérience
# --------------------------------------------------------------------------
ANS_EXP_RE = re.compile(r"(\d{1,2})\+?\s*(?:ans|annees|years?)\s*(?:d'|de\s)?\s*(?:experience)")
PERIODE_RE = re.compile(r"((?:19|20)\d{2})\s*(?:-|–|a|au|to)\s*(?:\d{1,2}/)?((?:19|20)\d{2}|present|aujourd'hui|actuel|en cours|now)")


def extract_annees_experience(texte, sections=None):
    """
    1) Si le CV dit explicitement « 5 ans d'expérience », on le prend.
    2) Sinon on additionne les périodes (2019 - 2022) de la section expérience.
    """
    t = normalize(texte)
    m = ANS_EXP_RE.search(t)
    if m:
        return int(m.group(1))

    zone = normalize(sections.get("experience", "")) if sections else t
    annee_courante = datetime.now().year
    total = 0
    for debut, fin in PERIODE_RE.findall(zone):
        fin = annee_courante if not fin.isdigit() else int(fin)
        total += max(0, fin - int(debut))
    return total


# --------------------------------------------------------------------------
# Fonction principale
# --------------------------------------------------------------------------
def parse_cv(chemin):
    """Transforme un fichier CV en document structuré."""
    path = Path(chemin)
    texte = extract_text(path)
    sections = split_sections(texte)
    skills = extract_skills(texte)

    racine = Path(__file__).resolve().parents[2]
    try:
        chemin_rel = str(path.resolve().relative_to(racine))
    except ValueError:
        chemin_rel = str(path.resolve())
    return {
        "fichier": path.name,
        "chemin": chemin_rel,          # pour réafficher le CV original
        "nom": extract_name(texte),
        "email": extract_email(texte),
        "telephone": extract_phone(texte),
        "langue": detect_language(texte),
        "niveau_etudes": extract_niveau_etudes(sections.get("formation", texte)),
        "annees_experience": extract_annees_experience(texte, sections),
        "competences": skills["competences"],
        "competences_par_categorie": skills["par_categorie"],
        "sections": sections,
        "texte": texte,
        "date_analyse": datetime.now().isoformat(timespec="seconds"),
    }


def parse_offre(offre: dict):
    """Enrichit une offre (dict) avec les compétences détectées dans sa description."""
    texte = " ".join([offre.get("titre", ""), offre.get("description", ""),
                      " ".join(offre.get("competences_requises", []))])
    detectees = extract_skills(texte, deduire=False)["competences"]
    # On ramène les compétences saisies par le recruteur aux noms du référentiel
    saisies = offre.get("competences_requises", [])
    requises = extract_skills(" , ".join(saisies), deduire=False)["competences"] if saisies else detectees
    return {**offre, "competences_requises": requises, "competences_detectees": detectees, "texte": texte}
