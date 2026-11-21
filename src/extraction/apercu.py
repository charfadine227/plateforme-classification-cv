"""
Aperçu d'un CV dans l'application : retrouver le fichier original, afficher les
pages d'un PDF comme images, mettre en forme un document Word, surligner les
compétences détectées dans le texte extrait.
"""
from pathlib import Path
import html
import re

import docx
import pdfplumber

from src.nlp.skills import SKILLS_PATH

RACINE = Path(__file__).resolve().parents[2]


def trouver_fichier(cv: dict):
    """Chemin du fichier original d'un CV (ou None s'il a été déplacé/supprimé)."""
    candidats = []
    if cv.get("chemin"):
        p = Path(cv["chemin"])
        candidats.append(p if p.is_absolute() else RACINE / p)
    # CV importés avant l'ajout du champ "chemin"
    candidats += [RACINE / "data" / "cvs" / cv["fichier"], RACINE / "data" / "cvs" / "uploads" / cv["fichier"]]
    return next((p for p in candidats if p.exists()), None)


def pages_pdf(chemin, resolution: int = 110, max_pages: int = 5):
    """Liste d'images (PIL), une par page du PDF."""
    images = []
    with pdfplumber.open(chemin) as pdf:
        for page in pdf.pages[:max_pages]:
            images.append(page.to_image(resolution=resolution).original.convert("RGB"))
    return images


def docx_en_markdown(chemin) -> str:
    """Reconstitue la mise en forme d'un document Word : titres, gras, listes, tableaux."""
    document = docx.Document(chemin)
    lignes = []
    for p in document.paragraphs:
        texte = p.text.strip()
        if not texte:
            continue
        style = (p.style.name or "").lower()
        if style == "title":
            lignes.append(f"## {texte}")
        elif style.startswith("heading"):
            lignes.append(f"#### {texte}")
        elif "list" in style:
            lignes.append(f"- {texte}")
        elif p.runs and all(r.bold for r in p.runs if r.text.strip()):
            lignes.append(f"**{texte}**")
        else:
            lignes.append(texte)
    for table in document.tables:
        for row in table.rows:
            lignes.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n\n".join(lignes)


def _synonymes():
    import json
    with open(SKILLS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {comp: [comp] + syns for cat in data.values() for comp, syns in cat.items()}


def surligner(texte: str, competences) -> str:
    """HTML du texte avec les compétences détectées surlignées."""
    syn = _synonymes()
    termes = sorted({t for c in competences for t in syn.get(c, [c])}, key=len, reverse=True)
    echappe = html.escape(texte)
    if not termes:
        return echappe.replace("\n", "<br>")
    motif = re.compile(
        r"(?<![\w+#])(" + "|".join(re.escape(html.escape(t)) for t in termes) + r")(?![\w+#])",
        re.IGNORECASE)
    marque = motif.sub(r"<mark style='background:#ffe08a; padding:0 2px; border-radius:3px'>\1</mark>", echappe)
    return marque.replace("\n", "<br>")
