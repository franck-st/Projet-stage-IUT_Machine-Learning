import numpy as np
import pandas as pd
import pytest

from src.generateur_donnees import (
    COLONNES_CANDIDATURES,
    COLONNES_FORMATIONS,
    COLONNES_SESSIONS,
    DOMAINES,
    catalogue_formations,
    generer_candidatures,
    generer_donnees,
)

GRAINE = 123
ANNEES = [2021, 2022]
DOMAINES_ATTENDUS = {"GI", "GEII", "GCI", "GIM", "GMP", "GTE", "GLT", "GBM", "OGA", "GAPMO"}


def lire_dates(serie):
    return pd.to_datetime(serie, format="mixed", dayfirst=True, errors="coerce")


@pytest.fixture(scope="module")
def jeu_csv(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("jeu_csv")
    generer_donnees(ANNEES, 1500, GRAINE, dossier, "csv")
    return dossier


@pytest.fixture(scope="module")
def jeu_mixte(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("jeu_mixte")
    generer_donnees(ANNEES, 600, GRAINE, dossier, "mixte")
    return dossier


@pytest.fixture(scope="module")
def jeu_xlsx(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("jeu_xlsx")
    generer_donnees([2022], 150, 7, dossier, "xlsx")
    return dossier


def test_catalogue_40_lignes():
    catalogue = catalogue_formations(2021, 42)
    assert len(catalogue) == 40
    assert list(catalogue.columns) == COLONNES_FORMATIONS
    assert set(catalogue["domaine"]) == DOMAINES_ATTENDUS
    assert set(catalogue["niveau"]) == {1, 3, 4, 5}
    assert (catalogue.groupby("domaine").size() == 4).all()
    libelles = catalogue.drop_duplicates("niveau").set_index("niveau")["niveau_libelle"].to_dict()
    assert libelles == {1: "L1", 3: "L3", 4: "M1", 5: "M2"}
    assert catalogue["places"].between(55, 95).all()
    assert catalogue.set_index("formation_code").loc["GI-N1", "places"] == 75
    assert (catalogue[["coef_maths", "coef_francais", "coef_sciences"]] > 0).all().all()


def test_catalogue_deterministe():
    pd.testing.assert_frame_equal(catalogue_formations(2021, 42), catalogue_formations(2021, 42))
    autre_annee = catalogue_formations(2022, 42)
    assert autre_annee["places"].between(55, 95).all()
    assert autre_annee.set_index("formation_code").loc["GI-N1", "places"] == 75


def test_generation_reproductible(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    generer_donnees(ANNEES, 400, 99, a, "mixte")
    generer_donnees(ANNEES, 400, 99, b, "mixte")
    for annee in ANNEES:
        pd.testing.assert_frame_equal(pd.read_csv(a / f"formations_{annee}.csv"), pd.read_csv(b / f"formations_{annee}.csv"))
        pd.testing.assert_frame_equal(pd.read_csv(a / f"candidatures_{annee}.csv"), pd.read_csv(b / f"candidatures_{annee}.csv"))
        # on compare les DataFrames relus, pas les octets des fichiers xlsx
        pd.testing.assert_frame_equal(pd.read_excel(a / f"sessions_{annee}.xlsx"), pd.read_excel(b / f"sessions_{annee}.xlsx"))
    c = tmp_path / "c"
    generer_donnees([2021], 400, 100, c, "csv")
    assert not pd.read_csv(a / "candidatures_2021.csv").equals(pd.read_csv(c / "candidatures_2021.csv"))


def test_defauts_presentes_dans_les_exports(jeu_csv):
    chemin = jeu_csv / "candidatures_2021.csv"
    brut = pd.read_csv(chemin, dtype=str, keep_default_na=False)
    lu = pd.read_csv(chemin)
    assert lu.duplicated("candidature_id").any()
    assert lu.duplicated().any()
    assert lu[["note_maths", "note_francais", "note_sciences", "note_bac", "region", "genre"]].isna().any().any()
    dates = brut["date_candidature"]
    assert dates.str.match(r"^\d{4}-\d{2}-\d{2}$").any()
    assert dates.str.match(r"^\d{2}/\d{2}/\d{4}$").any()
    assert dates.str.match(r"^\d{4}/\d{2}/\d{2}$").any()
    notes = brut["note_maths"]
    assert notes.str.contains(",", regex=False).any()
    assert notes.str.contains(".", regex=False).any()
    bac = brut["note_bac"]
    assert bac.isin(["A", "B", "C", "D", "E"]).any()
    assert bac.str.match(r"^\d+([.,]\d+)?$").any()
    sessions = pd.read_csv(jeu_csv / "sessions_2021.csv")
    assert sessions.duplicated("session_id").any()
    assert sessions["score_sur20"].isna().any()


def test_lecture_csv_et_xlsx(jeu_mixte):
    for annee in ANNEES:
        assert (jeu_mixte / f"formations_{annee}.csv").exists()
        assert (jeu_mixte / f"candidatures_{annee}.csv").exists()
        assert (jeu_mixte / f"sessions_{annee}.xlsx").exists()
        assert not (jeu_mixte / f"candidatures_{annee}.xlsx").exists()
        assert not (jeu_mixte / f"sessions_{annee}.csv").exists()
        candidatures = pd.read_csv(jeu_mixte / f"candidatures_{annee}.csv")
        sessions = pd.read_excel(jeu_mixte / f"sessions_{annee}.xlsx")
        assert list(candidatures.columns) == COLONNES_CANDIDATURES
        assert list(sessions.columns) == COLONNES_SESSIONS
        assert len(candidatures) > 0
        assert len(sessions) > 0


def test_sessions_avant_concours(jeu_csv):
    for annee in ANNEES:
        candidatures = pd.read_csv(jeu_csv / f"candidatures_{annee}.csv").drop_duplicates("candidature_id")
        sessions = pd.read_csv(jeu_csv / f"sessions_{annee}.csv").drop_duplicates("session_id")
        assert len(sessions) > 0
        concours = candidatures[["candidat_id", "annee", "date_concours"]].copy()
        concours["date_concours"] = lire_dates(concours["date_concours"])
        assert concours["date_concours"].notna().all()
        joint = sessions.merge(concours, on=["candidat_id", "annee"], how="left")
        joint["date_session"] = lire_dates(joint["date_session"])
        assert joint["date_session"].notna().all()
        assert joint["date_concours"].notna().all()
        assert (joint["date_session"] < joint["date_concours"]).all()
        assert len(set(candidatures["candidat_id"]) - set(sessions["candidat_id"])) > 0
        date_candidature = lire_dates(candidatures["date_candidature"])
        date_concours = lire_dates(candidatures["date_concours"])
        valide = date_candidature.notna()
        assert (date_candidature[valide] <= date_concours[valide]).all()


def test_admis_respecte_les_places(jeu_csv):
    for annee in ANNEES:
        candidatures = pd.read_csv(jeu_csv / f"candidatures_{annee}.csv").drop_duplicates("candidature_id")
        catalogue = pd.read_csv(jeu_csv / f"formations_{annee}.csv")
        places = catalogue.set_index("formation_code")["places"]
        assert set(candidatures["admis"].unique()) <= {0, 1}
        comptes = candidatures.groupby("formation_code")["admis"].sum()
        effectifs = candidatures.groupby("formation_code").size()
        assert (comptes <= places.reindex(comptes.index)).all()
        attendu = np.minimum(places.reindex(effectifs.index), effectifs)
        assert (comptes == attendu).all()
        assert comptes.sum() > 0


def test_reinscriptions_d_une_annee_sur_l_autre(jeu_csv):
    vus = set()
    for annee in ANNEES:
        candidatures = pd.read_csv(jeu_csv / f"candidatures_{annee}.csv").drop_duplicates("candidature_id")
        ids = set(candidatures["candidat_id"])
        if vus:
            ratio = len(ids & vus) / len(ids)
            assert 0 < ratio < 0.10
        vus |= ids


def test_absence_de_colonnes_personnelles(jeu_csv):
    interdites = {"nom", "prenom", "email", "telephone", "adresse", "score", "rang", "ability", "latent"}
    for annee in ANNEES:
        candidatures = pd.read_csv(jeu_csv / f"candidatures_{annee}.csv", nrows=5)
        sessions = pd.read_csv(jeu_csv / f"sessions_{annee}.csv", nrows=5)
        assert list(candidatures.columns) == COLONNES_CANDIDATURES
        assert list(sessions.columns) == COLONNES_SESSIONS
        assert not (set(candidatures.columns) & interdites)
        assert not (set(sessions.columns) & interdites)


def test_mode_xlsx(jeu_xlsx):
    assert (jeu_xlsx / "formations_2022.csv").exists()
    assert (jeu_xlsx / "candidatures_2022.xlsx").exists()
    assert (jeu_xlsx / "sessions_2022.xlsx").exists()
    assert not (jeu_xlsx / "candidatures_2022.csv").exists()
    assert not (jeu_xlsx / "sessions_2022.csv").exists()
    catalogue = pd.read_csv(jeu_xlsx / "formations_2022.csv")
    candidatures = pd.read_excel(jeu_xlsx / "candidatures_2022.xlsx")
    sessions = pd.read_excel(jeu_xlsx / "sessions_2022.xlsx")
    assert len(catalogue) == 40
    assert list(candidatures.columns) == COLONNES_CANDIDATURES
    assert list(sessions.columns) == COLONNES_SESSIONS
    assert len(candidatures) > 0
    candidatures = candidatures.drop_duplicates("candidature_id")
    places = catalogue.set_index("formation_code")["places"]
    comptes = candidatures.groupby("formation_code")["admis"].sum()
    assert (comptes <= places.reindex(comptes.index)).all()


def test_demande_par_niveau_et_groupe(jeu_csv):
    for annee in ANNEES:
        candidatures = pd.read_csv(jeu_csv / f"candidatures_{annee}.csv").drop_duplicates("candidature_id")
        catalogue = pd.read_csv(jeu_csv / f"formations_{annee}.csv")
        joint = candidatures.merge(
            catalogue[["formation_code", "niveau", "domaine"]],
            on="formation_code",
        )
        par_niveau = joint.groupby("niveau").size()
        assert par_niveau.loc[1] > par_niveau.loc[3] > par_niveau.loc[4] > par_niveau.loc[5]

        groupes = joint["domaine"].map({code: groupe for code, (_, groupe) in DOMAINES.items()})
        par_groupe = groupes.value_counts()
        assert par_groupe["informatique"] > par_groupe["gestion"]
        assert par_groupe["industriel"] > par_groupe["gestion"]


def test_reinscription_conserve_le_diplome():
    graine = 123
    premier, infos, compteur = generer_candidatures(
        2021, 500, graine, catalogue_formations(2021, graine), {}, 0
    )
    second, _, _ = generer_candidatures(
        2022, 500, graine, catalogue_formations(2022, graine), infos, compteur
    )
    communs = sorted(set(premier["candidat_id"]) & set(second["candidat_id"]))
    assert communs

    avant = premier.set_index("candidat_id").loc[communs]
    apres = second.set_index("candidat_id").loc[communs]
    assert avant["diplome_type"].equals(apres["diplome_type"])
    assert avant["note_bac"].equals(apres["note_bac"])


def test_volume_invalide(tmp_path):
    with pytest.raises(ValueError):
        generer_donnees([], 10, 42, tmp_path)
    with pytest.raises(ValueError):
        generer_donnees([2024], 0, 42, tmp_path)
