import json

import pytest

from src.jeu_public import evaluer_modele_uci, telecharger_uci, verifier_licence_uci

pytestmark = pytest.mark.integration


def test_jeu_public_complet(tmp_path):
    metadata = verifier_licence_uci()
    assert metadata["uci_id"] == 697
    assert metadata["year_of_dataset_creation"] == 2021
    assert metadata["dataset_doi"] == "10.24432/C5MC89"

    chemin = telecharger_uci(tmp_path)
    resultat = evaluer_modele_uci(chemin)
    print(json.dumps(resultat, indent=2))

    assert resultat["lignes"] == 4424
    assert resultat["nb_variables"] == 34
    assert 0.5 < resultat["auc"] <= 1.0
    assert 0.0 <= resultat["brier"] <= 1.0
    assert resultat["f1"] > 0.0
