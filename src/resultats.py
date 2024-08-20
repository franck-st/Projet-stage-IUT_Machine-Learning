# Publication des résultats ML dans PostgreSQL (sql/004_resultats.sql) :
# chances_admission, profils_candidats, recommandations_formations.
# Upsert sur la clé primaire uniquement, aucun DELETE. Méthode et limites :
# docs/RESULTATS.md ; contrat des colonnes : docs/CONTRATS_DONNEES.md.

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text

from src.etl import executer_values, valeur_sql
from src.modeles import (
    charger_admission,
    probabilites_modele,
    predire_clusters,
    recharger_artefact,
)
from src.preparation import lire_formations_annee

ANNE_PUBLICATION = 2024
NB_BACS_FOURCHETTE = 10
QUANTILE_FOURCHETTE = 0.8
EFFECTIF_MIN_BAC = 30
TAILLE_LOT_PROFILS = 20000
TAILLE_LOT_RECOMMANDATIONS = 500
TOP_N = 3

COLONNES_CANDIDAT = [
    "candidat_id",
    "note_maths",
    "note_francais",
    "note_sciences",
    "note_bac",
    "diplome_type",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
]
COLONNES_NUMERIQUES_CANDIDAT = [
    "note_maths",
    "note_francais",
    "note_sciences",
    "note_bac",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
]

MATIERES_NOTES = [
    ("note_maths", "mathématiques"),
    ("note_francais", "français"),
    ("note_sciences", "sciences"),
    ("note_bac", "note au bac"),
]
SEUIL_NOTE_FRAGILE = 10.0
SEUIL_SCORE_FRAGILE = 10.0

COLONNES_CHANCES = [
    "candidature_id",
    "candidat_id",
    "formation_code",
    "annee",
    "modele_id",
    "modele_version",
    "probabilite",
    "borne_basse",
    "borne_haute",
    "marge_erreur",
    "date_calcul",
]
COLONNES_PROFILS = [
    "candidat_id",
    "annee",
    "clustering_id",
    "clustering_version",
    "cluster_id",
    "profil",
    "description",
    "points_a_travailler",
    "date_calcul",
]
COLONNES_RECOMMANDATIONS = [
    "candidat_id",
    "annee",
    "formation_code",
    "modele_id",
    "modele_version",
    "rang_conseil",
    "probabilite",
    "borne_basse",
    "borne_haute",
    "marge_erreur",
    "motif",
    "est_conseille",
    "date_calcul",
]

SQL_UPSERT_CHANCES = (
    f"INSERT INTO ml.chances_admission ({', '.join(COLONNES_CHANCES)}) VALUES %s "
    "ON CONFLICT (candidature_id, modele_version) DO UPDATE SET "
    "candidat_id = EXCLUDED.candidat_id, "
    "formation_code = EXCLUDED.formation_code, "
    "annee = EXCLUDED.annee, "
    "modele_id = EXCLUDED.modele_id, "
    "probabilite = EXCLUDED.probabilite, "
    "borne_basse = EXCLUDED.borne_basse, "
    "borne_haute = EXCLUDED.borne_haute, "
    "marge_erreur = EXCLUDED.marge_erreur, "
    "date_calcul = EXCLUDED.date_calcul"
)

SQL_UPSERT_PROFILS = (
    f"INSERT INTO ml.profils_candidats ({', '.join(COLONNES_PROFILS)}) VALUES %s "
    "ON CONFLICT (candidat_id, annee, clustering_version) DO UPDATE SET "
    "clustering_id = EXCLUDED.clustering_id, "
    "cluster_id = EXCLUDED.cluster_id, "
    "profil = EXCLUDED.profil, "
    "description = EXCLUDED.description, "
    "points_a_travailler = EXCLUDED.points_a_travailler, "
    "date_calcul = EXCLUDED.date_calcul"
)

SQL_UPSERT_RECOMMANDATIONS = (
    f"INSERT INTO ml.recommandations_formations ({', '.join(COLONNES_RECOMMANDATIONS)}) "
    "VALUES %s "
    "ON CONFLICT (candidat_id, annee, formation_code, modele_version) DO UPDATE SET "
    "modele_id = EXCLUDED.modele_id, "
    "rang_conseil = EXCLUDED.rang_conseil, "
    "probabilite = EXCLUDED.probabilite, "
    "borne_basse = EXCLUDED.borne_basse, "
    "borne_haute = EXCLUDED.borne_haute, "
    "marge_erreur = EXCLUDED.marge_erreur, "
    "motif = EXCLUDED.motif, "
    "est_conseille = EXCLUDED.est_conseille, "
    "date_calcul = EXCLUDED.date_calcul"
)


def assurer_tables_resultats(engine) -> None:
    chemin = Path(__file__).resolve().parents[1] / "sql" / "004_resultats.sql"
    script = chemin.read_text(encoding="utf-8")
    # Commentaires retirés avant le découpage : un « ; » dans un commentaire
    # ne doit pas créer un faux morceau de SQL.
    sans_commentaires = "\n".join(
        ligne for ligne in script.splitlines() if not ligne.strip().startswith("--")
    )
    with engine.begin() as conn:
        for instruction in sans_commentaires.split(";"):
            if instruction.strip():
                conn.exec_driver_sql(instruction)


def charger_modele_actif(conn) -> dict | None:
    ligne = conn.execute(
        text(
            "SELECT modele_id, nom, version, famille, chemin_artefact "
            "FROM ml.modeles WHERE est_actif"
        )
    ).mappings().first()
    return dict(ligne) if ligne else None


def charger_clustering_actif(conn) -> dict | None:
    ligne = conn.execute(
        text(
            "SELECT clustering_id, version, k, silhouette, chemin_artefact "
            "FROM ml.clusterings WHERE est_actif"
        )
    ).mappings().first()
    return dict(ligne) if ligne else None


def charger_tous_profils(engine) -> pd.DataFrame:
    # Toutes les années (180 000 lignes sur le jeu actuel), traitées par lots.
    # Les numeric PostgreSQL arrivent en Decimal avec SQLAlchemy 1.4 : conversion
    # immédiate pour limiter la mémoire.
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT * FROM pret_analyse.dataset_profil ORDER BY candidat_id, annee"),
            conn,
        )
    for colonne in [
        "note_bac",
        "note_maths",
        "note_francais",
        "note_sciences",
        "nb_sessions_terminees",
        "moyenne_scores",
        "duree_totale_minutes",
    ]:
        df[colonne] = pd.to_numeric(df[colonne], errors="coerce")
    return df


def _date_calcul() -> datetime:
    return datetime.now(timezone.utc)


def _lignes(df: pd.DataFrame, colonnes: list[str], date_calcul: datetime) -> list[tuple]:
    # date_calcul ajouté en dernier, en datetime (timestamptz) sans troncature,
    # contrairement à lignes_sql de src/etl.py qui formate en date.
    return [
        tuple(valeur_sql(valeur) for valeur in ligne) + (date_calcul,)
        for ligne in df[colonnes].itertuples(index=False, name=None)
    ]


def calculer_marges_erreur(
    y_true,
    probabilites,
    nb_bacs: int = NB_BACS_FOURCHETTE,
    quantile: float = QUANTILE_FOURCHETTE,
    effectif_min: int = EFFECTIF_MIN_BAC,
) -> dict:
    # Fourchette indicative : quantile des erreurs absolues |y - p| par bac de
    # probabilité (10 bacs égaux). Bac de moins de effectif_min lignes : repli
    # sur le quantile global. Ce n'est pas un intervalle de confiance garanti.
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilites, dtype=float)
    valide = ~pd.isna(y) & ~pd.isna(p)
    y = y[valide]
    p = np.clip(p[valide], 0.0, 1.0)
    if len(p) == 0:
        raise ValueError("Aucune erreur exploitable pour calculer la fourchette.")
    erreurs = np.abs(y - p)
    marge_globale = float(np.quantile(erreurs, quantile))
    bornes = np.linspace(0.0, 1.0, nb_bacs + 1)
    bacs = np.asarray(pd.cut(p, bins=bornes, include_lowest=True, labels=False), dtype=float)
    par_bac = {}
    effectifs = {}
    for b in range(nb_bacs):
        masque = bacs == b
        effectif = int(masque.sum())
        effectifs[b] = effectif
        if effectif >= effectif_min:
            par_bac[b] = float(np.quantile(erreurs[masque], quantile))
        else:
            par_bac[b] = marge_globale
    return {
        "global": marge_globale,
        "par_bac": par_bac,
        "effectifs": effectifs,
        "quantile": quantile,
        "effectif_min": effectif_min,
        "nb_bacs": nb_bacs,
        "nb_lignes": int(len(p)),
    }


def appliquer_fourchette(probabilites, marges: dict) -> pd.DataFrame:
    # borne_basse = max(0, p - marge), borne_haute = min(1, p + marge).
    # Arrondi monotone à 6 décimales : l'ordre 0 <= bb <= p <= bh <= 1 est conservé.
    p = np.clip(np.asarray(probabilites, dtype=float), 0.0, 1.0)
    nb_bacs = marges["nb_bacs"]
    table = np.array(
        [marges["par_bac"].get(b, marges["global"]) for b in range(nb_bacs)], dtype=float
    )
    bornes = np.linspace(0.0, 1.0, nb_bacs + 1)
    bacs = np.asarray(pd.cut(p, bins=bornes, include_lowest=True, labels=False), dtype=float)
    bacs_surs = np.nan_to_num(bacs, nan=0.0).astype(int)
    marge = np.where(np.isnan(bacs), marges["global"], table[bacs_surs])
    return pd.DataFrame(
        {
            "probabilite": np.round(p, 6),
            "borne_basse": np.round(np.maximum(0.0, p - marge), 6),
            "borne_haute": np.round(np.minimum(1.0, p + marge), 6),
            "marge_erreur": np.round(marge, 6),
        }
    )


def marges_validation_modele(artefact: dict, validation: pd.DataFrame) -> dict:
    # Erreurs de la validation 2023 uniquement, jamais les résultats 2024.
    # 2023 a aussi ajusté le calibrateur : erreurs optimistes, voir docs/RESULTATS.md.
    probabilites = probabilites_modele(artefact, validation)
    y = pd.to_numeric(validation["admis"], errors="coerce").to_numpy(dtype=float)
    return calculer_marges_erreur(y, probabilites)


def _nombre_ou_none(valeur):
    if valeur is None:
        return None
    try:
        if pd.isna(valeur):
            return None
    except (TypeError, ValueError):
        pass
    return float(valeur)


def points_a_travailler(ligne) -> str:
    # Règle heuristique déterministe sur les notes et sessions, en français ;
    # ce n'est pas une décision officielle. « ligne » : mapping type dataset_profil.
    points = []
    notes = []
    for colonne, libelle in MATIERES_NOTES:
        note = _nombre_ou_none(ligne.get(colonne))
        if note is not None:
            notes.append((note, libelle))
    if notes:
        # Plus faible note ; à égalité, libellé alphabétique (déterministe).
        note_min, libelle_min = min(notes, key=lambda couple: (couple[0], couple[1]))
        if note_min < SEUIL_NOTE_FRAGILE:
            points.append(
                f"{libelle_min} fragile ({note_min:.1f}/20) : à retravailler en priorité"
            )
    nb_sessions = _nombre_ou_none(ligne.get("nb_sessions_terminees"))
    moyenne = _nombre_ou_none(ligne.get("moyenne_scores"))
    if not nb_sessions:
        points.append(
            "aucune session d'entraînement terminée : pratiquer régulièrement avant le concours"
        )
    elif moyenne is not None and moyenne < SEUIL_SCORE_FRAGILE:
        points.append(
            f"score moyen aux sessions faible ({moyenne:.1f}/20) : refaire des exercices types"
        )
    if not points:
        points.append(
            "aucun point faible détecté par cette règle simple : continuer au même rythme"
        )
    return " ; ".join(points) + "."


def preparer_candidats_recommandation(df: pd.DataFrame) -> pd.DataFrame:
    # Une ligne par candidat. Plusieurs candidatures le même année : on retient
    # la date_concours la plus tardive, puis le plus petit candidature_id.
    trie = df.sort_values(
        ["candidat_id", "date_concours", "candidature_id"],
        ascending=[True, False, True],
        kind="mergesort",
        na_position="last",
    )
    return trie.drop_duplicates("candidat_id", keep="first").reset_index(drop=True)


def top_formations_par_candidat(scores: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    # Départage déterministe : probabilité décroissante (non arrondie), puis
    # formation_code croissant.
    trie = scores.sort_values(
        ["candidat_id", "probabilite", "formation_code"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    trie = trie.copy()
    trie["rang_conseil"] = trie.groupby("candidat_id").cumcount() + 1
    return trie[trie["rang_conseil"] <= top_n].reset_index(drop=True)


def motif_recommandation(rang: int, probabilite: float, nb_formations: int) -> str:
    return (
        f"Rang {rang} : chance estimée à {probabilite:.1%} parmi les {nb_formations} "
        "formations du catalogue pour ce profil, d'après le modèle actif ; "
        "estimation indicative avec fourchette, qui ne garantit pas l'admission."
    )


def upsert_chances(conn, lignes: list[tuple]) -> None:
    executer_values(conn, SQL_UPSERT_CHANCES, lignes)


def upsert_profils(conn, lignes: list[tuple]) -> None:
    executer_values(conn, SQL_UPSERT_PROFILS, lignes)


def desactiver_recommandations(conn, annee: int, candidat_ids: list[str]) -> None:
    # Portée : le couple (annee, candidat), TOUTES versions confondues. La
    # dernière publication est la seule courante : les top 3 précédents passent
    # en historique (est_conseille = false), quelles que soient leurs versions.
    # Appelée dans la même transaction que l'upsert du lot : un candidat ne
    # présente jamais zéro ni six lignes actives pour un lecteur.
    if not candidat_ids:
        return
    conn.execute(
        text(
            "UPDATE ml.recommandations_formations SET est_conseille = false "
            "WHERE annee = :annee AND est_conseille "
            "AND candidat_id IN :candidats"
        ).bindparams(bindparam("candidats", expanding=True)),
        {"annee": annee, "candidats": list(candidat_ids)},
    )


def upsert_recommandations(conn, lignes: list[tuple]) -> None:
    executer_values(conn, SQL_UPSERT_RECOMMANDATIONS, lignes)


def _modele_actif_et_artefact(engine, data_dir=None) -> tuple[dict, dict]:
    with engine.connect() as conn:
        actif = charger_modele_actif(conn)
    if actif is None:
        raise RuntimeError("Aucun modèle actif dans ml.modeles : entraîner d'abord un modèle.")
    return actif, recharger_artefact(actif["chemin_artefact"], data_dir)


def publier_chances(engine, data_dir=None, annee: int = ANNE_PUBLICATION) -> dict:
    actif, artefact = _modele_actif_et_artefact(engine, data_dir)
    marges = marges_validation_modele(artefact, charger_admission(engine, "validation"))

    candidatures = charger_admission(engine, "test")
    candidatures = candidatures[candidatures["annee"] == annee]
    if candidatures.empty:
        raise RuntimeError(f"Aucune candidature {annee} dans pret_analyse.dataset_admission.")
    fourchette = appliquer_fourchette(probabilites_modele(artefact, candidatures), marges)

    lignes_df = pd.DataFrame(
        {
            "candidature_id": candidatures["candidature_id"].to_numpy(),
            "candidat_id": candidatures["candidat_id"].to_numpy(),
            "formation_code": candidatures["formation_code"].to_numpy(),
            "annee": candidatures["annee"].to_numpy(),
            "modele_id": np.full(len(candidatures), int(actif["modele_id"])),
            "modele_version": actif["version"],
        }
    )
    for colonne in ["probabilite", "borne_basse", "borne_haute", "marge_erreur"]:
        lignes_df[colonne] = fourchette[colonne].to_numpy()
    date_calcul = _date_calcul()
    lignes = _lignes(lignes_df, [c for c in COLONNES_CHANCES if c != "date_calcul"], date_calcul)
    with engine.begin() as conn:
        upsert_chances(conn, lignes)
    return {
        "table": "ml.chances_admission",
        "annee": annee,
        "modele_id": int(actif["modele_id"]),
        "modele_version": actif["version"],
        "lignes_ecrites": len(lignes),
        "marge_globale": marges["global"],
        "effectifs_par_bac": marges["effectifs"],
        "marges_par_bac": marges["par_bac"],
    }


def publier_profils(engine, data_dir=None, taille_lot: int = TAILLE_LOT_PROFILS) -> dict:
    with engine.connect() as conn:
        actif = charger_clustering_actif(conn)
        descriptions = {}
        if actif is not None:
            for ligne in conn.execute(
                text(
                    "SELECT cluster_id, nom, description FROM ml.profils_clusters "
                    "WHERE clustering_id = :id"
                ),
                {"id": actif["clustering_id"]},
            ).mappings():
                descriptions[int(ligne["cluster_id"])] = (ligne["nom"], ligne["description"])
    if actif is None:
        raise RuntimeError(
            "Aucun clustering actif dans ml.clusterings : entraîner d'abord un clustering."
        )
    artefact = recharger_artefact(actif["chemin_artefact"], data_dir)
    if not descriptions:
        # Repli sur les descriptions embarquées dans l'artefact.
        descriptions = {
            int(c["cluster_id"]): (c["nom"], c["description"])
            for c in artefact.get("clusters", [])
        }

    profils = charger_tous_profils(engine)
    if profils.empty:
        raise RuntimeError("pret_analyse.dataset_profil est vide.")
    date_calcul = _date_calcul()
    total = 0
    annees = sorted(int(a) for a in profils["annee"].unique())
    for debut in range(0, len(profils), taille_lot):
        lot = profils.iloc[debut : debut + taille_lot]
        clusters = np.asarray(predire_clusters(artefact, lot), dtype=int)
        enregistrements = lot.to_dict("records")
        noms_descriptions = [
            descriptions.get(
                int(cluster), (f"Cluster {int(cluster)}", "Description indisponible.")
            )
            for cluster in clusters
        ]
        lignes_df = pd.DataFrame(
            {
                "candidat_id": [e["candidat_id"] for e in enregistrements],
                "annee": [int(e["annee"]) for e in enregistrements],
                "clustering_id": np.full(len(lot), int(actif["clustering_id"])),
                "clustering_version": actif["version"],
                "cluster_id": clusters,
                "profil": [couple[0] for couple in noms_descriptions],
                "description": [couple[1] for couple in noms_descriptions],
                "points_a_travailler": [
                    points_a_travailler(e) for e in enregistrements
                ],
            }
        )
        with engine.begin() as conn:
            upsert_profils(
                conn,
                _lignes(lignes_df, [c for c in COLONNES_PROFILS if c != "date_calcul"], date_calcul),
            )
        total += len(lignes_df)
    return {
        "table": "ml.profils_candidats",
        "clustering_id": int(actif["clustering_id"]),
        "clustering_version": actif["version"],
        "k": int(actif["k"]),
        "annees": annees,
        "lignes_ecrites": total,
        "lots": (len(profils) + taille_lot - 1) // taille_lot,
    }


def publier_recommandations(
    engine, data_dir=None, annee: int = ANNE_PUBLICATION, taille_lot: int = TAILLE_LOT_RECOMMANDATIONS
) -> dict:
    actif, artefact = _modele_actif_et_artefact(engine, data_dir)
    marges = marges_validation_modele(artefact, charger_admission(engine, "validation"))

    with engine.connect() as conn:
        formations = lire_formations_annee(conn, annee)
    if formations.empty:
        raise RuntimeError(f"Aucune formation {annee} dans nettoye.formations.")
    candidatures = charger_admission(engine, "test")
    candidatures = candidatures[candidatures["annee"] == annee]
    candidats = preparer_candidats_recommandation(candidatures)
    base = candidats[COLONNES_CANDIDAT].copy()
    for colonne in COLONNES_NUMERIQUES_CANDIDAT:
        base[colonne] = pd.to_numeric(base[colonne], errors="coerce")

    nb_formations = len(formations)
    date_calcul = _date_calcul()
    total = 0
    nb_lots = 0
    for debut in range(0, len(base), taille_lot):
        lot_candidats = base.iloc[debut : debut + taille_lot]
        # Produit cartésien candidats x formations : seuls les attributs de
        # formation (domaine, niveau, places, coefficients) changent d'une ligne
        # à l'autre ; les features candidat sont celles déjà préparées.
        croise = lot_candidats.merge(formations, how="cross")
        # Probabilités brutes (non arrondies) : elles servent au classement.
        probas = np.clip(probabilites_modele(artefact, croise), 0.0, 1.0)
        scores = pd.DataFrame(
            {
                "candidat_id": croise["candidat_id"].to_numpy(),
                "formation_code": croise["formation_code"].to_numpy(),
                "probabilite": probas,
            }
        )
        top = top_formations_par_candidat(scores, TOP_N)
        fourchette_top = appliquer_fourchette(top["probabilite"].to_numpy(), marges)
        lignes_df = pd.DataFrame(
            {
                "candidat_id": top["candidat_id"].to_numpy(),
                "annee": np.full(len(top), int(annee)),
                "formation_code": top["formation_code"].to_numpy(),
                "modele_id": np.full(len(top), int(actif["modele_id"])),
                "modele_version": actif["version"],
                "rang_conseil": top["rang_conseil"].to_numpy(),
                "probabilite": fourchette_top["probabilite"].to_numpy(),
                "borne_basse": fourchette_top["borne_basse"].to_numpy(),
                "borne_haute": fourchette_top["borne_haute"].to_numpy(),
                "marge_erreur": fourchette_top["marge_erreur"].to_numpy(),
                "motif": [
                    motif_recommandation(int(rang), float(p), nb_formations)
                    for rang, p in zip(top["rang_conseil"], top["probabilite"])
                ],
                "est_conseille": np.full(len(top), True),
            }
        )
        lignes = _lignes(
            lignes_df, [c for c in COLONNES_RECOMMANDATIONS if c != "date_calcul"], date_calcul
        )
        # Remise à false puis upsert du top 3 dans la MÊME transaction du lot.
        with engine.begin() as conn:
            desactiver_recommandations(conn, annee, lot_candidats["candidat_id"].tolist())
            upsert_recommandations(conn, lignes)
        total += len(lignes)
        nb_lots += 1
    return {
        "table": "ml.recommandations_formations",
        "annee": annee,
        "modele_id": int(actif["modele_id"]),
        "modele_version": actif["version"],
        "candidats": int(len(base)),
        "formations": int(nb_formations),
        "lignes_ecrites": total,
        "lots": nb_lots,
        "taille_lot": taille_lot,
    }


def publier_resultats(engine, data_dir=None) -> dict:
    assurer_tables_resultats(engine)
    resume = {
        "chances": publier_chances(engine, data_dir),
        "profils": publier_profils(engine, data_dir),
        "recommandations": publier_recommandations(engine, data_dir),
    }
    print(json.dumps(resume, ensure_ascii=False, default=str, indent=2))
    return resume
