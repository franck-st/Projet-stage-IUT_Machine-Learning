import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from streamlit.testing.v1 import AppTest

DOSSIER_STREAMLIT = Path(__file__).resolve().parents[1]
RACINE = Path(__file__).resolve().parents[2]
APP = DOSSIER_STREAMLIT / "app.py"

PAGES = [
    "1. Qualité des données",
    "2. Comparaison des modèles",
    "3. Profils de candidats",
    "4. Historique des entraînements",
]


def charger_env_local():
    env = RACINE / ".env"
    if not env.exists():
        return
    for ligne in env.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, _, valeur = ligne.partition("=")
            os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def url_base():
    url = os.environ.get("DATABASE_URL") or os.environ.get("PROJECT_DATABASE_URL")
    if url:
        return url
    utilisateur = os.environ.get("POSTGRES_USER")
    mot_de_passe = os.environ.get("POSTGRES_PASSWORD")
    base = os.environ.get("POSTGRES_DB")
    port = os.environ.get("POSTGRES_PORT", "5432")
    if utilisateur and mot_de_passe and base:
        return f"postgresql+psycopg2://{utilisateur}:{mot_de_passe}@127.0.0.1:{port}/{base}"
    return None


charger_env_local()
URL = url_base()
if URL:
    os.environ.setdefault("DATABASE_URL", URL)

pytestmark = pytest.mark.skipif(
    URL is None,
    reason="aucune URL de base : DATABASE_URL, PROJECT_DATABASE_URL ou .env local requis",
)


def lancer(page=None):
    at = AppTest.from_file(str(APP))
    at.run(timeout=120)
    if page is not None:
        at.sidebar.radio[0].set_value(page)
        at.run(timeout=120)
    return at


def table_existe(nom):
    schema, table = nom.split(".")
    engine = create_engine(URL)
    with engine.connect() as connexion:
        total = connexion.execute(
            text(
                "SELECT COUNT(*) FROM information_schema.tables "
                "WHERE table_schema = :schema AND table_name = :table"
            ),
            {"schema": schema, "table": table},
        ).scalar_one()
    return total == 1


def compter_controles():
    engine = create_engine(URL)
    with engine.connect() as connexion:
        return connexion.execute(text("SELECT COUNT(*) FROM qualite.controles")).scalar_one()


def compter_table(nom):
    if not table_existe(nom):
        return 0
    engine = create_engine(URL)
    with engine.connect() as connexion:
        return connexion.execute(text(f"SELECT COUNT(*) FROM {nom}")).scalar_one()


def donnees_presentes(page):
    if page == PAGES[0]:
        return compter_table("qualite.controles") > 0
    if page == PAGES[1]:
        return all(
            compter_table(table) > 0
            for table in ["ml.evaluations_modeles", "ml.calibration_modeles", "ml.evaluations_groupes"]
        )
    if page == PAGES[2]:
        return compter_table("ml.profils_candidats") > 0 and compter_table("ml.profils_clusters") > 0
    return compter_table("ml.evaluations_modeles") > 0 and compter_table("ml.evaluations_clusters") > 0


def textes_page(at):
    morceaux = [m.value for m in at.markdown]
    morceaux += [s.value for s in at.subheader]
    morceaux += [c.value for c in at.caption]
    morceaux += [m.value for m in at.sidebar.markdown]
    return " ".join(morceaux)


def test_page_defaut_sans_exception_et_premiere_metrique():
    if not table_existe("qualite.controles"):
        pytest.skip("table qualite.controles absente : démo pas encore jouée")
    at = lancer()
    assert len(at.exception) == 0
    assert at.metric[0].label == "Contrôles qualité enregistrés"
    assert str(at.metric[0].value) == str(compter_controles())
    assert any("Rapport technique local - données synthétiques" in t.value for t in at.title)
    assert "données synthétiques" in textes_page(at)


@pytest.mark.parametrize(
    "page, titre, phrases",
    [
        (
            PAGES[0],
            "1. Qualité des données",
            ["Ce graphique montre le nombre d'anomalies détectées", "Derniers contrôles enregistrés"],
        ),
        (
            PAGES[1],
            "2. Comparaison des modèles",
            [
                "Ce graphique compare les six métriques",
                "Ce graphique compare, bac par bac",
                "Métriques par genre et par région",
            ],
        ),
        (
            PAGES[2],
            "3. Profils de candidats",
            [
                "Ce graphique montre combien de profils publiés",
                "Ce graphique synthétise les conseils",
                "aucune fiche individuelle",
            ],
        ),
        (
            PAGES[3],
            "4. Historique des entraînements",
            [
                "Ce graphique suit le F1",
                "Ce graphique suit l'AUC",
                "Ce graphique compare le score de silhouette",
            ],
        ),
    ],
)
def test_chaque_page_sans_exception_avec_titres_et_phrases(page, titre, phrases):
    at = lancer(page)
    assert len(at.exception) == 0
    assert any(titre in h.value for h in at.header)
    if not donnees_presentes(page):
        assert len(at.info) > 0
        return
    textes = textes_page(at)
    for phrase in phrases:
        assert phrase in textes, f"phrase absente de la page {page} : {phrase}"


def test_filtre_partition_de_la_page_comparaison():
    at = lancer(PAGES[1])
    assert len(at.exception) == 0
    radios = [r for r in at.radio if r.label == "Partition lue"]
    assert len(radios) == 1
    radios[0].set_value("test")
    at.run(timeout=120)
    assert len(at.exception) == 0
    assert radios[0].value == "test"


def test_app_sans_code_dentrainement_ni_formulaire():
    source = APP.read_text(encoding="utf-8")
    # « entraînements » (titre de page imposé) et date_entrainement (colonne lue)
    # sont des libellés : les motifs ci-dessous visent le code, pas les libellés.
    interdits = [
        ".fit(",
        "joblib",
        "sklearn",
        "scikit",
        "st.form",
        "st.button",
        "st.text_input",
        "st.file_uploader",
        "st.camera_input",
        "st.download_button",
        "from src",
        "import src",
        "src.modeles",
        ".predict(",
        "train_test_split",
        "entrainer_evaluer",
        "entrainement_evaluation",
        "recharger_artefact",
        "probabilites_modele",
        "predire_clusters",
        "entraîner(",
        "def entrainer",
        "INSERT INTO",
        "UPDATE ",
        "DELETE FROM",
        "CREATE TABLE",
        "DROP TABLE",
        "ALTER TABLE",
    ]
    for motif in interdits:
        assert motif not in source, f"motif interdit dans app.py : {motif}"


def url_autre_base(url, base):
    if not url or "?" in url:
        return None
    racine, _, _ = url.rpartition("/")
    if not racine.startswith("postgresql"):
        return None
    return racine + "/" + base


@pytest.mark.parametrize("page", PAGES)
def test_tables_manquantes_affichent_un_message_d_attente(monkeypatch, page):
    # La base « airflow » du même PostgreSQL ne contient aucun schéma métier :
    # pointer l'application dessus vérifie l'affichage d'attente sans toucher aux données.
    url_vide = url_autre_base(URL, "airflow")
    if url_vide is None:
        pytest.skip("URL non compatible avec ce test")
    engine = create_engine(url_vide)
    try:
        with engine.connect() as connexion:
            presents = connexion.execute(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema IN ('brut', 'nettoye', 'pret_analyse', 'ml', 'qualite')"
                )
            ).scalar_one()
    except SQLAlchemyError:
        pytest.skip("base « airflow » injoignable : test non jouable ici")
    if presents:
        pytest.skip("la base « airflow » contient des tables métier : test non pertinent ici")

    monkeypatch.setenv("DATABASE_URL", url_vide)
    monkeypatch.delenv("PROJECT_DATABASE_URL", raising=False)
    at = lancer(page)
    assert len(at.exception) == 0
    messages = [i.value for i in at.info]
    assert any("n'existe pas encore" in m for m in messages)
