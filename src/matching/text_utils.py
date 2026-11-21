"""Prétraitement commun aux méthodes de matching."""
import re

from src.nlp.skills import normalize

# Mots vides français + anglais (version courte, sans dépendance externe)
STOPWORDS = set("""
a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me
meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te
tes toi ton tu un une vos votre vous c d j l m n s t y ete etre avoir ai as avons avez
ont suis est sommes etes sont cette cet plus tres sans sous chez entre vers depuis afin
the of and to in for with on at by from is are was were be been an or as that this it
its into our we you your they their i my me he she his her not but also using used
""".split())


def preprocess(texte: str) -> str:
    """Minuscules, sans accents, sans ponctuation ni mots vides.
    On garde + et # pour ne pas casser C++, C#."""
    texte = normalize(texte)
    texte = re.sub(r"[^a-z0-9+#\s]", " ", texte)
    mots = [m for m in texte.split() if m not in STOPWORDS and len(m) > 1]
    return " ".join(mots)


def texte_cv_pour_matching(cv: dict) -> str:
    """Texte représentatif d'un CV : on retire l'en-tête (nom, email, téléphone),
    qui n'apporte rien au matching et ajoute du bruit."""
    sections = cv.get("sections", {})
    morceaux = [v for k, v in sections.items() if k not in ("entete", "langues")]
    return "\n".join(morceaux) if morceaux else cv.get("texte", "")
