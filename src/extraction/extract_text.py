"""
Extraction du texte brut des CV (PDF, DOCX, TXT).

Usage :
    from src.extraction.extract_text import extract_text
    texte = extract_text("data/cvs/cv_amina.pdf")
"""
from pathlib import Path
import re

import pdfplumber
import docx


FORMATS_SUPPORTES = {".pdf", ".docx", ".txt"}


def _extract_pdf(path: Path) -> str:
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _extract_docx(path: Path) -> str:
    document = docx.Document(path)
    lignes = [p.text for p in document.paragraphs]
    # Les CV mettent souvent les compétences dans des tableaux
    for table in document.tables:
        for row in table.rows:
            lignes.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(lignes)


def _extract_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def clean_text(texte: str) -> str:
    """Nettoie le texte : espaces multiples, lignes vides, caractères parasites."""
    texte = texte.replace(" ", " ").replace("\t", " ")
    texte = re.sub(r"[•●▪■◆►✓✔]", "-", texte)          # puces -> tiret
    texte = re.sub(r"[ ]{2,}", " ", texte)                # espaces multiples
    lignes = [l.strip() for l in texte.splitlines()]
    lignes = [l for l in lignes if l]                     # lignes vides
    return "\n".join(lignes)


def extract_text(chemin) -> str:
    """Retourne le texte nettoyé d'un CV (PDF, DOCX ou TXT)."""
    path = Path(chemin)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        brut = _extract_pdf(path)
    elif ext == ".docx":
        brut = _extract_docx(path)
    elif ext == ".txt":
        brut = _extract_txt(path)
    else:
        raise ValueError(f"Format non supporté : {ext} (attendu : {FORMATS_SUPPORTES})")

    texte = clean_text(brut)
    if len(texte) < 50:
        print(f"⚠️  Peu de texte extrait de {path.name} : c'est peut-être un PDF scanné (image).")
    return texte
