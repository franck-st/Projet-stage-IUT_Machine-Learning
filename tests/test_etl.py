import pandas as pd
import pytest

from src.etl import ErreurQualiteDonnees, valeur_sql, verifier_qualite


class ConnexionFactice:
    def __init__(self):
        self.controles = []

    def execute(self, clause, parametres):
        self.controles.append(parametres)


def rapport(lignes=10, conservees=10):
    return {
        "lignes_brutes": lignes,
        "lignes_conservees": conservees,
        "doublons": 0,
        "lignes_rejetees": lignes - conservees,
        "valeurs_manquantes": 0,
        "dates_invalides": 0,
        "notes_invalides": 0,
        "formations_invalides": 0,
    }


def test_valeurs_manquantes_et_dates_sql():
    assert valeur_sql(pd.NaT) is None
    assert valeur_sql(float("nan")) is None
    assert valeur_sql(pd.Timestamp("2024-05-01 10:30:00")) == "2024-05-01"


def test_qualite_simple_en_avertissement():
    conn = ConnexionFactice()
    df = pd.DataFrame({"note_maths": [10.0] * 19 + [None]})
    donnees = rapport(lignes=20, conservees=19)
    donnees["doublons"] = 1
    verifier_qualite(conn, df, donnees, "lot", "test", "table", ["note_maths"])
    assert len(conn.controles) == 1
    assert conn.controles[0]["statut"] == "avertissement"


def test_colonne_complete_vide_bloque():
    conn = ConnexionFactice()
    df = pd.DataFrame({"note_maths": [None] * 10})
    with pytest.raises(ErreurQualiteDonnees) as erreur:
        verifier_qualite(conn, df, rapport(), "lot", "test", "table", ["note_maths"])
    assert erreur.value.controle["gravite"] == "bloquant"
    assert "note_maths" in erreur.value.controle["regle"]


def test_fichier_vide_bloque():
    conn = ConnexionFactice()
    with pytest.raises(ErreurQualiteDonnees) as erreur:
        verifier_qualite(conn, pd.DataFrame(), rapport(lignes=0, conservees=0), "lot", "test", "table", [])
    assert erreur.value.controle["regle"] == "fichier_vide"
