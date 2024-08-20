import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Catalogue synthétique : 10 domaines attestés ou proches des sources, déclinés sur 4 niveaux.
DOMAINES = {
    "GI": ("Génie informatique", "informatique"),
    "GEII": ("Génie électrique et informatique industrielle", "industriel"),
    "GCI": ("Génie civil", "industriel"),
    "GIM": ("Génie industriel et maintenance", "industriel"),
    "GMP": ("Génie mécanique et productique", "industriel"),
    "GTE": ("Génie thermique et énergie", "industriel"),
    "GLT": ("Génie logistique et transport", "industriel"),
    "GBM": ("Génie biomédical", "industriel"),
    "OGA": ("Organisation et gestion administrative", "gestion"),
    "GAPMO": ("Gestion appliquée aux petites et moyennes entreprises", "gestion"),
}
NIVEAUX = {1: "L1", 3: "L3", 4: "M1", 5: "M2"}
COEFFICIENTS = {
    "informatique": (3, 1, 2),
    "industriel": (2, 1, 3),
    "gestion": (2, 3, 1),
}
POIDS_NIVEAU = {1: 1.0, 3: 0.55, 4: 0.30, 5: 0.18}
POIDS_GROUPE = {"informatique": 1.6, "industriel": 1.3, "gestion": 0.7}
# Conversion explicite des lettres du GCE A-Level vers une note sur 20.
GCE_VERS_NOTE = {"A": 17.0, "B": 15.0, "C": 13.0, "D": 11.0, "E": 9.0}
SEUILS_GCE = [(16.0, "A"), (14.0, "B"), (12.0, "C"), (10.0, "D"), (0.0, "E")]
REGIONS = ["Adamaoua", "Centre", "Est", "Extrême-Nord", "Littoral", "Nord", "Nord-Ouest", "Ouest", "Sud", "Sud-Ouest"]
POIDS_REGIONS = [0.08, 0.15, 0.06, 0.07, 0.26, 0.08, 0.07, 0.12, 0.05, 0.06]
MATIERES = ["maths", "francais", "sciences"]
FORMATS_DATE = ["%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"]
POIDS_FORMATS_DATE = [0.60, 0.25, 0.15]
TAUX_DOUBLONS = 0.01
TAUX_VIRGULE = 0.03
TAUX_REINSCRIPTION = 0.05

COLONNES_FORMATIONS = ["formation_code", "nom", "domaine", "niveau", "niveau_libelle", "places", "coef_maths", "coef_francais", "coef_sciences"]
COLONNES_CANDIDATURES = ["candidature_id", "candidat_id", "annee", "formation_code", "date_candidature", "date_concours", "genre", "region", "diplome_type", "note_bac", "note_maths", "note_francais", "note_sciences", "admis"]
COLONNES_SESSIONS = ["session_id", "candidat_id", "annee", "date_session", "matiere", "duree_minutes", "score_sur20", "termine"]


def catalogue_formations(annee: int, graine: int) -> pd.DataFrame:
    rng = np.random.default_rng([graine, annee, 7])
    lignes = []
    for domaine, (nom, groupe) in DOMAINES.items():
        coef_maths, coef_francais, coef_sciences = COEFFICIENTS[groupe]
        for niveau, libelle in NIVEAUX.items():
            lignes.append({
                "formation_code": f"{domaine}-N{niveau}",
                "nom": f"{nom} - {libelle}",
                "domaine": domaine,
                "niveau": niveau,
                "niveau_libelle": libelle,
                "coef_maths": coef_maths,
                "coef_francais": coef_francais,
                "coef_sciences": coef_sciences,
            })
    catalogue = pd.DataFrame(lignes)
    catalogue["places"] = rng.integers(55, 96, size=len(catalogue))
    catalogue.loc[catalogue["formation_code"] == "GI-N1", "places"] = 75
    return catalogue[COLONNES_FORMATIONS]


def note_vers_lettre(note):
    for seuil, lettre in SEUILS_GCE:
        if note >= seuil:
            return lettre
    return "E"


def generer_candidatures(annee, n, graine, catalogue, anciens, compteur):
    rng = np.random.default_rng([graine, annee, 11])
    groupe = {d: g for d, (nom, g) in DOMAINES.items()}

    n_reins = min(int(round(TAUX_REINSCRIPTION * n)), len(anciens))
    if n_reins:
        ids_reins = list(rng.choice(list(anciens), size=n_reins, replace=False))
        genres = [anciens[c][0] for c in ids_reins]
        regions = [anciens[c][1] for c in ids_reins]
        abilities = [anciens[c][2] for c in ids_reins]
    else:
        ids_reins, genres, regions, abilities = [], [], [], []

    n_nouveaux = n - n_reins
    ids_nouveaux = [f"CAND-{compteur + k + 1:06d}" for k in range(n_nouveaux)]
    compteur += n_nouveaux
    candidat_id = np.array(ids_reins + ids_nouveaux)
    genre = np.array(genres + list(rng.choice(["M", "F"], size=n_nouveaux, p=[0.52, 0.48])))
    region = np.array(regions + list(rng.choice(REGIONS, size=n_nouveaux, p=POIDS_REGIONS)))
    ability = np.array(abilities + list(np.clip(rng.normal(11.0, 3.0, size=n_nouveaux), 5.0, 18.0)))

    permutation = rng.permutation(n)
    candidat_id = candidat_id[permutation]
    genre = genre[permutation]
    region = region[permutation]
    ability = ability[permutation]

    poids = np.array([POIDS_NIVEAU[nv] * POIDS_GROUPE[groupe[d]] for d, nv in zip(catalogue["domaine"], catalogue["niveau"])], dtype=float)
    idx = rng.choice(len(catalogue), size=n, p=poids / poids.sum())
    formation_code = catalogue["formation_code"].to_numpy()[idx]

    rng_concours = np.random.default_rng([graine, annee, 5])
    base = pd.Timestamp(annee, 7, 5)
    concours = {code: base + pd.Timedelta(days=int(j)) for code, j in zip(catalogue["formation_code"], rng_concours.integers(0, 25, size=len(catalogue)))}
    date_concours = pd.to_datetime(pd.Series([concours[c] for c in formation_code]))

    note_maths = np.clip(ability + rng.normal(0, 2.5, n), 3, 20).round(1)
    note_francais = np.clip(ability + rng.normal(0, 2.5, n), 3, 20).round(1)
    note_sciences = np.clip(ability + rng.normal(0, 2.5, n), 3, 20).round(1)
    note_bac_num = np.clip(ability + rng.normal(0, 2.0, n), 4, 20).round(1)
    diplome_type = rng.choice(["BAC", "GCE_A_LEVEL", "AUTRE"], size=n, p=[0.72, 0.18, 0.10])
    note_bac = [note_vers_lettre(v) if d == "GCE_A_LEVEL" else float(v) for v, d in zip(note_bac_num, diplome_type)]
    # Un réinscrit garde son diplôme et sa note du bac.
    for i, cid in enumerate(candidat_id):
        if cid in anciens:
            diplome_type[i] = anciens[cid][3]
            note_bac[i] = anciens[cid][4]

    debut = pd.Timestamp(annee, 3, 1)
    jours = (date_concours - pd.Timedelta(days=7) - debut).dt.days.to_numpy()
    offsets = (rng.random(n) * (jours + 1)).astype(int)
    date_candidature = debut + pd.to_timedelta(offsets, unit="D")

    candidatures = pd.DataFrame({
        "candidature_id": [f"C{annee}-{k + 1:06d}" for k in range(n)],
        "candidat_id": candidat_id,
        "annee": annee,
        "formation_code": formation_code,
        "date_candidature": date_candidature,
        "date_concours": date_concours.to_numpy(),
        "genre": genre,
        "region": region,
        "diplome_type": diplome_type,
        "note_bac": note_bac,
        "note_maths": note_maths,
        "note_francais": note_francais,
        "note_sciences": note_sciences,
    })
    infos = {
        c: (g, r, float(a), d, b)
        for c, g, r, a, d, b in zip(
            candidat_id, genre, region, ability, diplome_type, note_bac
        )
    }
    return candidatures, infos, compteur


def generer_sessions(annee, graine, candidatures, infos):
    rng = np.random.default_rng([graine, annee, 22])
    candidats = candidatures[["candidat_id", "date_concours"]].drop_duplicates("candidat_id")
    n_c = len(candidats)
    p_session = rng.uniform(0.45, 0.65)
    nb = np.where(rng.random(n_c) < p_session, rng.integers(1, 7, size=n_c), 0)
    total = int(nb.sum())
    if total == 0:
        return pd.DataFrame(columns=COLONNES_SESSIONS)
    candidat_id = np.repeat(candidats["candidat_id"].to_numpy(), nb)
    date_concours = np.repeat(candidats["date_concours"].to_numpy(), nb)
    ability = np.repeat(np.array([infos[c][2] for c in candidats["candidat_id"]]), nb)
    date_session = pd.to_datetime(date_concours) + pd.to_timedelta(rng.integers(-150, 0, size=total), unit="D")
    matiere = rng.choice(MATIERES, size=total, p=[0.4, 0.3, 0.3])
    duree_minutes = rng.integers(30, 121, size=total)
    score = np.clip(ability + rng.normal(0, 3.0, size=total), 0, 20).round(1)
    termine = (rng.random(total) < 0.85).astype(int)
    score_sur20 = np.where(termine == 1, score, np.nan)
    sessions = pd.DataFrame({
        "session_id": [f"SES-{annee}-{k + 1:06d}" for k in range(total)],
        "candidat_id": candidat_id,
        "annee": annee,
        "date_session": date_session,
        "matiere": matiere,
        "duree_minutes": duree_minutes,
        "score_sur20": score_sur20,
        "termine": termine,
    })
    return sessions[COLONNES_SESSIONS]


def calculer_admis(candidatures, sessions, catalogue):
    par_formation = catalogue.set_index("formation_code")
    cand = candidatures.copy()
    cand["bac_note"] = [GCE_VERS_NOTE[v] if d == "GCE_A_LEVEL" else float(v) for v, d in zip(cand["note_bac"], cand["diplome_type"])]
    terminees = sessions[sessions["termine"] == 1]
    if len(terminees):
        activite = terminees.groupby("candidat_id")["score_sur20"].agg(nb="count", moyenne="mean")
        cand = cand.merge(activite, left_on="candidat_id", right_index=True, how="left")
        cand["nb"] = cand["nb"].fillna(0)
        cand["moyenne"] = cand["moyenne"].fillna(0)
    else:
        cand["nb"] = 0
        cand["moyenne"] = 0.0
    for coef in ["coef_maths", "coef_francais", "coef_sciences", "places"]:
        cand[coef] = cand["formation_code"].map(par_formation[coef])
    cand["score"] = (cand["note_maths"] * cand["coef_maths"]
                     + cand["note_francais"] * cand["coef_francais"]
                     + cand["note_sciences"] * cand["coef_sciences"]
                     + 1.5 * cand["bac_note"]
                     + 0.5 * cand["nb"] + 0.25 * cand["moyenne"])
    cand = cand.sort_values(["formation_code", "score", "candidature_id"], ascending=[True, False, True])
    cand["rang"] = cand.groupby("formation_code").cumcount()
    cand["admis"] = (cand["rang"] < cand["places"]).astype(int)
    # le score, le rang et l'ability restent internes et ne sont jamais exportés
    return cand[COLONNES_CANDIDATURES].reset_index(drop=True)


def injecter_defauts(df, rng, manquants, notes, dates):
    if len(df) == 0:
        return df.copy()
    sortie = df.copy()
    n = len(sortie)
    for col in dict.fromkeys(list(manquants) + list(notes) + list(dates)):
        sortie[col] = sortie[col].astype(object)
    for col, taux in manquants.items():
        sortie.loc[rng.random(n) < taux, col] = np.nan
    for col in notes:
        valeurs = sortie[col]
        est_numerique = np.array([isinstance(v, (int, float, np.integer, np.floating)) and pd.notna(v) for v in valeurs], dtype=bool)
        masque = (rng.random(n) < TAUX_VIRGULE) & est_numerique
        sortie.loc[masque, col] = [f"{v:.1f}".replace(".", ",") for v in valeurs[masque]]
    for col in dates:
        choix = rng.choice(len(FORMATS_DATE), size=n, p=POIDS_FORMATS_DATE)
        sortie[col] = [v.strftime(FORMATS_DATE[c]) if pd.notna(v) else "" for v, c in zip(sortie[col], choix)]
    n_dup = max(1, int(round(TAUX_DOUBLONS * n)))
    idx = rng.choice(n, size=n_dup, replace=False)
    sortie = pd.concat([sortie, sortie.iloc[idx]], ignore_index=True)
    return sortie.iloc[rng.permutation(len(sortie))].reset_index(drop=True)


def ecrire_export(df, chemin_base, format_fichiers, type_fichier):
    if format_fichiers == "csv" or (format_fichiers == "mixte" and type_fichier == "candidatures"):
        df.to_csv(str(chemin_base) + ".csv", index=False, encoding="utf-8")
    else:
        df.to_excel(str(chemin_base) + ".xlsx", index=False)


def generer_donnees(annees: list[int], candidatures_par_an: int, graine: int, sortie: Path, format_fichiers: str = "mixte") -> None:
    if not annees:
        raise ValueError("Il faut au moins une année.")
    if candidatures_par_an <= 0:
        raise ValueError("Le volume de candidatures doit être positif.")
    if format_fichiers not in ("mixte", "csv", "xlsx"):
        raise ValueError(f"format_fichiers inconnu : {format_fichiers}")
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    anciens = {}
    compteur = 0
    for annee in sorted(annees):
        catalogue = catalogue_formations(annee, graine)
        candidatures, infos, compteur = generer_candidatures(annee, candidatures_par_an, graine, catalogue, anciens, compteur)
        sessions = generer_sessions(annee, graine, candidatures, infos)
        candidatures = calculer_admis(candidatures, sessions, catalogue)

        rng_defauts = np.random.default_rng([graine, annee, 33])
        export_candidatures = injecter_defauts(
            candidatures, rng_defauts,
            manquants={"note_maths": 0.01, "note_francais": 0.01, "note_sciences": 0.01, "note_bac": 0.01, "region": 0.005, "genre": 0.005, "date_candidature": 0.005},
            notes=["note_bac", "note_maths", "note_francais", "note_sciences"],
            dates=["date_candidature", "date_concours"],
        )
        export_sessions = injecter_defauts(
            sessions, rng_defauts,
            manquants={"duree_minutes": 0.01, "score_sur20": 0.01},
            notes=["score_sur20"],
            dates=["date_session"],
        )

        catalogue.to_csv(sortie / f"formations_{annee}.csv", index=False, encoding="utf-8")
        ecrire_export(export_candidatures, sortie / f"candidatures_{annee}", format_fichiers, "candidatures")
        ecrire_export(export_sessions, sortie / f"sessions_{annee}", format_fichiers, "sessions")
        anciens.update(infos)
        print(f"{annee} : {len(candidatures)} candidatures, {len(sessions)} sessions -> {sortie}")


def main():
    parser = argparse.ArgumentParser(description="Génère les exports synthétiques du portail (formations, candidatures, sessions).")
    parser.add_argument("--annees", type=int, nargs="+", default=[2019, 2020, 2021, 2022, 2023, 2024], help="années à générer")
    parser.add_argument("--candidatures-par-an", type=int, default=30000, help="volume de candidatures par année")
    parser.add_argument("--graine", type=int, default=42, help="graine aléatoire")
    parser.add_argument("--sortie", type=Path, default=Path("data/entree"), help="dossier de sortie")
    parser.add_argument("--format-fichiers", choices=["mixte", "csv", "xlsx"], default="mixte", help="format des exports candidatures et sessions")
    args = parser.parse_args()
    generer_donnees(args.annees, args.candidatures_par_an, args.graine, args.sortie, args.format_fichiers)


if __name__ == "__main__":
    main()
