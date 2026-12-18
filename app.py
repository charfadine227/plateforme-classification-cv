"""
Application web : plateforme intelligente de classification des CV.

Lancer depuis la racine du projet :
    streamlit run app.py
"""
from pathlib import Path
import html
import importlib.util
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

from src.extraction.extract_text import FORMATS_SUPPORTES
from src.nlp.cv_parser import parse_cv, parse_offre
from src.nlp.skills import load_referentiel
from src.matching.hybrid_scorer import POIDS_PAR_DEFAUT
from src.matching.ranker import Ranker
from src.storage.db import get_storage
from src.extraction.apercu import trouver_fichier, pages_pdf, docx_en_markdown, surligner

RACINE = Path(__file__).resolve().parent
DOSSIER_UPLOADS = RACINE / "data" / "cvs" / "uploads"
NIVEAUX = {None: "Non détecté", 0: "Bac", 2: "Bac+2", 3: "Bac+3", 5: "Bac+5", 8: "Doctorat"}
METHODES = {
    "hybride": "Hybride (embeddings + compétences + expérience + études)",
    "embeddings": "Embeddings sémantiques seuls",
    "tfidf": "TF-IDF (baseline mots-clés)",
    "hybride_tfidf": "Hybride sans modèle de langue (TF-IDF + critères)",
}

st.set_page_config(page_title="CV Matching", page_icon="🎯", layout="wide")


# =============================================================================
# Affichage : natif si pyarrow fonctionne, sinon tableaux HTML de secours
# =============================================================================
@st.cache_resource(show_spinner=False)
def pyarrow_disponible() -> bool:
    """Teste pyarrow dans un processus séparé : sur certains Mac il fait planter
    Python à l'import (segmentation fault), on ne peut donc pas l'importer ici."""
    if os.environ.get("CV_SANS_ARROW"):
        return False
    try:
        r = subprocess.run([sys.executable, "-c", "import pyarrow"], capture_output=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


ARROW = pyarrow_disponible()

STYLE_TABLE = """<style>
.cvt {width:100%; border-collapse:collapse; font-size:0.9rem; margin-bottom:1rem}
.cvt th {text-align:left; border-bottom:2px solid #ddd; padding:6px 8px}
.cvt td {border-bottom:1px solid #eee; padding:6px 8px; vertical-align:top}
.cvbar {background:#eee; border-radius:4px; height:10px; min-width:80px}
.cvbar div {background:#ff4b4b; height:10px; border-radius:4px}
</style>"""


def _cellule(valeur, pct):
    if pct and isinstance(valeur, (int, float)):
        largeur = max(0, min(100, round(valeur * 100)))
        return (f"<div class='cvbar'><div style='width:{largeur}%'></div></div>"
                f"<small>{valeur:.0%}</small>")
    return html.escape("" if valeur is None else str(valeur))


def afficher_tableau(df, colonnes_pct=()):
    if ARROW:
        config = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                  for c in colonnes_pct}
        st.dataframe(df, hide_index=True, use_container_width=True, column_config=config)
        return
    entete = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    lignes = "".join(
        "<tr>" + "".join(f"<td>{_cellule(v, c in colonnes_pct)}</td>" for c, v in row.items()) + "</tr>"
        for _, row in df.iterrows())
    st.markdown(f"{STYLE_TABLE}<table class='cvt'><tr>{entete}</tr>{lignes}</table>", unsafe_allow_html=True)


def afficher_barres(paires):
    """Graphique en barres horizontales (étiquette, valeur)."""
    if not paires:
        return
    if ARROW:
        df = pd.DataFrame(paires, columns=["Compétence", "Candidats"]).set_index("Compétence")
        st.bar_chart(df, y="Candidats")
        return
    maxi = max(v for _, v in paires)
    lignes = "".join(
        f"<tr><td style='width:35%'>{html.escape(str(e))}</td>"
        f"<td><div class='cvbar'><div style='width:{round(v / maxi * 100)}%'></div></div></td>"
        f"<td style='width:10%; text-align:right'>{v}</td></tr>" for e, v in paires)
    st.markdown(f"{STYLE_TABLE}<table class='cvt'>{lignes}</table>", unsafe_allow_html=True)


# =============================================================================
# Ressources partagées (chargées une seule fois)
# =============================================================================
def _uri_mongo():
    uri = None
    fichiers = [RACINE / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"]
    if any(f.exists() for f in fichiers):   # sinon Streamlit affiche un message d'erreur
        try:
            uri = st.secrets.get("MONGODB_URI")
        except Exception:
            uri = None
    return uri or os.environ.get("MONGODB_URI")


@st.cache_resource(show_spinner="Connexion au stockage…")
def charger_stockage():
    return get_storage(_uri_mongo())


@st.cache_resource(show_spinner=False)
def charger_ranker():
    return Ranker()


@st.cache_data
def liste_competences():
    return sorted(comp for comp, _, _ in load_referentiel())



# =============================================================================
# Fiche candidat : CV original, fiche analysée, texte extrait
# =============================================================================
COULEURS_CATEGORIES = ["#e8f0fe", "#e6f4ea", "#fef7e0", "#fce8e6", "#f3e8fd", "#e4f7fb", "#fdeee3", "#eceff1", "#f1f8e9"]
TITRES_SECTIONS = {"profil": "👤 Profil", "competences": "🛠️ Compétences", "experience": "💼 Expérience",
                   "formation": "🎓 Formation", "projets": "🚀 Projets", "langues": "🌍 Langues",
                   "certifications": "📜 Certifications"}


@st.cache_data(show_spinner="Affichage du CV…")
def _pages_pdf_cache(chemin: str, date_modif: float):
    return pages_pdf(chemin)


def _etiquettes(comps, couleur):
    return " ".join(f"<span style='background:{couleur}; padding:3px 10px; border-radius:12px; "
                    f"margin:2px; display:inline-block; font-size:0.85rem'>{html.escape(c)}</span>" for c in comps)


def afficher_fiche(cv):
    nom = cv.get("nom") or cv["fichier"]
    entete, action = st.columns([4, 1])
    entete.markdown(f"### {nom}")
    entete.caption(f"📧 {cv.get('email') or '—'}  ·  📞 {cv.get('telephone') or '—'}  ·  "
                   f"🗂️ {cv['fichier']}  ·  langue : {cv.get('langue', '?')}")
    if action.button("🗑️ Supprimer", key=f"del_{cv['_id']}", use_container_width=True):
        storage.supprimer_candidat(cv["_id"])
        st.rerun()

    vue_cv, vue_fiche, vue_texte = st.tabs(["📄 CV original", "🧾 Fiche analysée", "🔤 Texte extrait"])

    # --- CV original ---------------------------------------------------------
    with vue_cv:
        fichier = trouver_fichier(cv)
        if fichier is None:
            st.warning("Fichier original introuvable (déplacé ou supprimé). Les autres vues restent disponibles.")
        else:
            st.download_button("⬇️ Télécharger le CV original", fichier.read_bytes(), file_name=fichier.name,
                               key=f"dl_{cv['_id']}")
            ext = fichier.suffix.lower()
            try:
                if ext == ".pdf":
                    pages = _pages_pdf_cache(str(fichier), fichier.stat().st_mtime)
                    for i, page in enumerate(pages, start=1):
                        st.image(page, caption=f"Page {i}/{len(pages)}")
                elif ext == ".docx":
                    with st.container(border=True):
                        st.markdown(docx_en_markdown(fichier))
                else:
                    with st.container(border=True):
                        st.text(fichier.read_text(encoding="utf-8", errors="ignore"))
            except Exception as e:
                st.error(f"Aperçu impossible ({e}). Utilise le bouton de téléchargement.")

    # --- Fiche analysée --------------------------------------------------------
    with vue_fiche:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Niveau d'études", niveau(cv.get("niveau_etudes")))
        m2.metric("Expérience", f"{cv.get('annees_experience') or 0} an(s)")
        m3.metric("Compétences", len(cv["competences"]))
        m4.metric("Catégories", len(cv.get("competences_par_categorie", {})))

        st.markdown("##### Compétences détectées")
        for i, (cat, comps) in enumerate(cv.get("competences_par_categorie", {}).items()):
            couleur = COULEURS_CATEGORIES[i % len(COULEURS_CATEGORIES)]
            st.markdown(f"<div style='margin-bottom:6px'><b>{html.escape(cat)}</b><br>{_etiquettes(comps, couleur)}</div>",
                        unsafe_allow_html=True)

        sections = cv.get("sections", {})
        for cle in ("profil", "experience", "formation", "projets", "certifications"):
            if sections.get(cle):
                with st.container(border=True):
                    st.markdown(f"**{TITRES_SECTIONS[cle]}**")
                    st.markdown(sections[cle].replace("\n", "  \n"))

    # --- Texte extrait ---------------------------------------------------------
    with vue_texte:
        st.caption("Texte lu par le programme. Les compétences détectées sont surlignées en jaune.")
        with st.container(border=True):
            st.markdown(f"<div style='font-size:0.9rem; line-height:1.6'>{surligner(cv['texte'], cv['competences'])}</div>",
                        unsafe_allow_html=True)


storage, erreur_stockage = charger_stockage()
ranker = charger_ranker()


def importer_exemples():
    """Charge les CV de data/cvs et les offres de data/offres/offres.json."""
    n_cv = 0
    for p in sorted((RACINE / "data" / "cvs").iterdir()):
        if p.suffix.lower() in FORMATS_SUPPORTES:
            storage.sauver_candidat(parse_cv(p))
            n_cv += 1
    with open(RACINE / "data" / "offres" / "offres.json", encoding="utf-8") as f:
        offres = json.load(f)
    for o in offres:
        storage.sauver_offre(parse_offre(o))
    return n_cv, len(offres)


def niveau(n):
    return NIVEAUX.get(n, f"Bac+{n}")


# =============================================================================
# Barre latérale
# =============================================================================
with st.sidebar:
    st.title("🎯 CV Matching")
    st.caption("Classement intelligent des candidats selon les offres d'emploi")
    if storage.type == "MongoDB":
        st.success("Base de données : **MongoDB** connectée")
    else:
        st.info("Stockage : **fichiers JSON locaux**\n\nAjoute `MONGODB_URI` dans `.streamlit/secrets.toml` pour utiliser MongoDB.")
    if erreur_stockage:
        st.warning(erreur_stockage)

    comptes = storage.compter()
    c1, c2 = st.columns(2)
    c1.metric("Candidats", comptes["candidats"])
    c2.metric("Offres", comptes["offres"])

    st.divider()
    if st.button("📥 Charger les données d'exemple", use_container_width=True):
        with st.spinner("Analyse des CV d'exemple…"):
            n_cv, n_off = importer_exemples()
        st.toast(f"{n_cv} CV et {n_off} offres importés")
        st.rerun()

onglet_bord, onglet_cand, onglet_offres, onglet_class = st.tabs(
    ["📊 Tableau de bord", "👤 Candidats", "💼 Offres", "🏆 Classement"])


# =============================================================================
# 1. Tableau de bord
# =============================================================================
with onglet_bord:
    st.header("Tableau de bord")
    if comptes["candidats"] == 0:
        st.info("Aucun candidat pour l'instant. Charge les données d'exemple (barre latérale) "
                "ou importe des CV dans l'onglet **Candidats**.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Candidats analysés", comptes["candidats"])
        m2.metric("Offres d'emploi", comptes["offres"])
        m3.metric("Classements calculés", comptes["classements"])

        g1, g2 = st.columns([3, 2])
        with g1:
            st.subheader("Compétences les plus fréquentes")
            afficher_barres(storage.stats_competences(15))
        with g2:
            st.subheader("Profils par niveau d'études")
            df_niv = pd.DataFrame(
                [(niveau(n), nb, round(exp, 1)) for n, nb, exp in storage.stats_niveaux()],
                columns=["Niveau", "Candidats", "Expérience moyenne (ans)"])
            afficher_tableau(df_niv)
        if storage.type == "MongoDB":
            st.caption("Statistiques calculées par des pipelines d'agrégation MongoDB ($unwind, $group, $sort).")


# =============================================================================
# 2. Candidats
# =============================================================================
with onglet_cand:
    st.header("Candidats")

    with st.expander("➕ Importer des CV (PDF, Word ou texte)", expanded=comptes["candidats"] == 0):
        with st.form("upload", clear_on_submit=True):
            fichiers = st.file_uploader("Dépose un ou plusieurs CV", type=["pdf", "docx", "txt"],
                                        accept_multiple_files=True)
            envoyer = st.form_submit_button("Analyser et enregistrer", type="primary")
        if envoyer and fichiers:
            DOSSIER_UPLOADS.mkdir(parents=True, exist_ok=True)
            for f in fichiers:
                chemin = DOSSIER_UPLOADS / Path(f.name).name
                chemin.write_bytes(f.getbuffer())
                try:
                    cv = parse_cv(chemin)
                    storage.sauver_candidat(cv)
                    st.success(f"**{cv['nom'] or f.name}** : {len(cv['competences'])} compétences détectées "
                               f"({', '.join(cv['competences'][:8])}{'…' if len(cv['competences']) > 8 else ''})")
                except Exception as e:
                    st.error(f"{f.name} : analyse impossible ({e})")

    r1, r2 = st.columns([1, 2])
    recherche = r1.text_input("🔎 Rechercher (nom, email, fichier)")
    filtre_comp = r2.multiselect("Possède toutes ces compétences", liste_competences())
    candidats = storage.rechercher_candidats(recherche, filtre_comp)

    st.caption(f"{len(candidats)} candidat(s)")
    if candidats:
        df = pd.DataFrame([{
            "Nom": c.get("nom") or c["fichier"],
            "Email": c.get("email"),
            "Niveau": niveau(c.get("niveau_etudes")),
            "Expérience (ans)": c.get("annees_experience"),
            "Langue": c.get("langue"),
            "Nb compétences": len(c["competences"]),
            "Compétences": ", ".join(c["competences"]),
        } for c in candidats])
        afficher_tableau(df)

        choix = st.selectbox("Voir le détail d'un candidat", candidats,
                             format_func=lambda c: c.get("nom") or c["fichier"])
        if choix:
            afficher_fiche(choix)


# =============================================================================
# 3. Offres
# =============================================================================
with onglet_offres:
    st.header("Offres d'emploi")
    offres = storage.lister_offres()

    with st.expander("➕ Publier une nouvelle offre", expanded=not offres):
        with st.form("nouvelle_offre", clear_on_submit=True):
            f1, f2 = st.columns(2)
            titre = f1.text_input("Intitulé du poste *")
            entreprise = f2.text_input("Entreprise")
            description = st.text_area("Description du poste *", height=150,
                                       help="Les compétences citées dans la description sont détectées automatiquement.")
            requises = st.multiselect("Compétences requises", liste_competences(),
                                      help="Laisse vide pour utiliser les compétences détectées dans la description.")
            f3, f4 = st.columns(2)
            exp_min = f3.number_input("Expérience minimale (années)", 0, 30, 0)
            niv_min = f4.selectbox("Niveau d'études minimal", [2, 3, 5, 8], index=1, format_func=niveau)
            publier = st.form_submit_button("Publier l'offre", type="primary")
        if publier:
            if not titre or not description:
                st.error("L'intitulé et la description sont obligatoires.")
            else:
                numeros = [int(o["_id"].split("-")[1]) for o in offres if o["_id"].startswith("OFF-")
                           and o["_id"].split("-")[1].isdigit()]
                oid = f"OFF-{max(numeros, default=0) + 1:03d}"
                offre = parse_offre({"id": oid, "titre": titre, "entreprise": entreprise,
                                     "description": description, "competences_requises": requises,
                                     "experience_min": exp_min, "niveau_etudes_min": niv_min})
                storage.sauver_offre(offre)
                st.success(f"Offre {oid} publiée. Compétences retenues : {', '.join(offre['competences_requises']) or 'aucune'}")
                st.rerun()

    for o in offres:
        with st.expander(f"**{o['_id']}** · {o['titre']} — {o.get('entreprise') or ''}"):
            st.write(o["description"])
            st.markdown(f"**Compétences requises** : {', '.join(o['competences_requises']) or '—'}")
            bonus = sorted(set(o.get("competences_detectees", [])) - set(o["competences_requises"]))
            if bonus:
                st.markdown(f"**Appréciées** : {', '.join(bonus)}")
            st.caption(f"Expérience min. : {o.get('experience_min') or 0} an(s) · "
                       f"Niveau min. : {niveau(o.get('niveau_etudes_min'))}")
            if st.button("🗑️ Supprimer l'offre", key=f"del_{o['_id']}"):
                storage.supprimer_offre(o["_id"])
                st.rerun()


# =============================================================================
# 4. Classement
# =============================================================================
with onglet_class:
    st.header("Classement des candidats")
    offres = storage.lister_offres()
    tous_cv = storage.lister_candidats()

    if not offres or not tous_cv:
        st.info("Il faut au moins une offre et un candidat. Charge les données d'exemple depuis la barre latérale.")
    else:
        k1, k2 = st.columns([2, 1])
        offre = k1.selectbox("Offre", offres, format_func=lambda o: f"{o['_id']} · {o['titre']}")
        # Sans sentence-transformers (version en ligne), seules les méthodes sans modèle de langue sont proposées
        embeddings_ok = importlib.util.find_spec("sentence_transformers") is not None
        methodes_dispo = list(METHODES) if embeddings_ok else ["hybride_tfidf", "tfidf"]
        methode = k2.selectbox("Méthode", methodes_dispo, format_func=lambda m: METHODES[m])
        if not embeddings_ok:
            st.caption("Version en ligne : le modèle d'embeddings n'est pas installé, le score hybride "
                       "utilise la similarité TF-IDF. Installation complète : requirements-mac.txt.")

        poids = dict(POIDS_PAR_DEFAUT)
        if methode.startswith("hybride"):
            with st.expander("⚖️ Poids du score hybride"):
                cols = st.columns(4)
                for col, (crit, val) in zip(cols, POIDS_PAR_DEFAUT.items()):
                    poids[crit] = col.slider(crit.capitalize(), 0.0, 1.0, val, 0.05)
                if sum(poids.values()) == 0:
                    st.error("Au moins un poids doit être supérieur à 0.")
                    poids = dict(POIDS_PAR_DEFAUT)
                else:
                    st.caption("Les poids sont normalisés : seule leur proportion compte.")

        if st.button("🚀 Lancer le classement", type="primary"):
            ranker.poids = poids
            texte_attente = ("Calcul des embeddings… (plus long la première fois)"
                             if methode in ("hybride", "embeddings") else "Calcul…")
            with st.spinner(texte_attente):
                try:
                    classement = ranker.classer(offre, tous_cv, methode)
                except Exception as e:
                    st.error(f"Échec du calcul : {e}. Essaie la méthode « Hybride sans modèle de langue ».")
                    classement = None
            if classement:
                storage.sauver_resultats(offre["_id"], methode, classement)

        enregistre = storage.lire_resultats(offre["_id"], methode)
        if not enregistre:
            st.caption("Aucun classement enregistré pour cette offre et cette méthode : clique sur « Lancer le classement ».")
        else:
            classement = enregistre["classement"]
            st.caption(f"Classement du {enregistre['date'].replace('T', ' à ')} · {len(classement)} candidats · "
                       f"compétences requises : {', '.join(offre['competences_requises'])}")

            df = pd.DataFrame([{
                "Rang": r["rang"], "Candidat": r["nom"] or r["fichier"], "Score": r["score"],
                **({"Sémantique": r["details"]["semantique"]} if "semantique" in r["details"] else {}),
                **({"Compétences": r["details"]["competences"], "Expérience": r["details"]["experience"],
                    "Études": r["details"]["etudes"]} if "competences" in r["details"] else {}),
                "Manquantes": ", ".join(r.get("competences_manquantes", [])),
            } for r in classement])
            colonnes_pct = [c for c in ["Score", "Sémantique", "Compétences", "Expérience", "Études"] if c in df]
            afficher_tableau(df, colonnes_pct)
            st.download_button("⬇️ Télécharger le classement (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name=f"classement_{offre['_id']}_{methode}.csv", mime="text/csv")

            st.subheader("Top candidats")
            for r in classement[:5]:
                with st.container(border=True):
                    a, b = st.columns([3, 1])
                    a.markdown(f"#### {r['rang']}. {r['nom'] or r['fichier']}")
                    b.metric("Score", f"{r['score']:.0%}")
                    st.progress(min(1.0, r["score"]))
                    if "competences" in r["details"]:
                        d = r["details"]
                        st.caption(f"Sémantique {d['semantique']:.0%} · Compétences {d['competences']:.0%} · "
                                   f"Expérience {d['experience']:.0%} · Études {d['etudes']:.0%}")
                        if r["competences_presentes"]:
                            st.markdown("✅ " + ", ".join(r["competences_presentes"]))
                        if r["competences_manquantes"]:
                            st.markdown("❌ **Manque** : " + ", ".join(r["competences_manquantes"]))
                        if r["competences_bonus"]:
                            st.markdown("➕ **Bonus** : " + ", ".join(r["competences_bonus"]))
