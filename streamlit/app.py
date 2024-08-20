import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

PAGES = [
    "1. Qualité des données",
    "2. Comparaison des modèles",
    "3. Profils de candidats",
    "4. Historique des entraînements",
]

COULEURS = ["#0F5E63", "#2F6B4F", "#8A5A00", "#9B3A3A", "#43535C", "#56666E"]
COULEURS_STATUT = {"ok": "#2F6B4F", "avertissement": "#8A5A00", "echec": "#9B3A3A"}
COULEURS_MODELES = {"arbres": "#0F5E63", "logistique": "#43535C", "reference": "#8A989E"}

CSS = """
<style>
.stApp, div[data-testid="stAppViewContainer"] { background-color: #F4F6F8; }
header[data-testid="stHeader"] { background-color: #F4F6F8; height: 48px; }
div[data-testid="stDecoration"], div[data-testid="stToolbar"] { display: none; }
div.block-container { max-width: 1440px; margin: 0 auto; padding: 64px 32px 48px 32px; }
.stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, input, select, textarea,
div[data-testid="stMetric"], div[data-testid="stCaptionContainer"], div[role="radiogroup"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif !important;
}
.stApp { color: #17242B; }
h1 { color: #17242B !important; font-size: 28px; line-height: 36px; font-weight: 600; }
h2 { color: #17242B !important; font-size: 20px; line-height: 28px; font-weight: 600; }
h3, h4 { color: #17242B !important; font-size: 16px; line-height: 24px; font-weight: 600; }
.stMarkdown p, .stMarkdown li { color: #43535C; }
div[data-testid="stCaptionContainer"] { color: #56666E; }
code, pre { font-family: "Cascadia Mono", Consolas, monospace; }
.stMarkdown code { color: #0A4346; background-color: #EDF2F4; border-radius: 4px; padding: 0 4px; }
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #CBD5DA;
    border-radius: 8px;
    padding: 16px;
    box-shadow: none;
}
div[data-testid="stMetricLabel"] { color: #56666E; }
div[data-testid="stMetricValue"] { color: #17242B; font-variant-numeric: tabular-nums; }
div.source, div.side-note {
    border: 1px solid #000000;
    border-radius: 0;
    background-color: transparent;
    padding: 8px 12px;
    margin: 8px 0;
    color: #000000;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
    line-height: 20px;
}
div.source code {
    color: inherit;
    background-color: transparent;
    padding: 0;
    font-family: inherit;
}
div.side-note {
    margin: 24px 0 8px;
}
section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #CBD5DA; }
section[data-testid="stSidebar"] div[role="radiogroup"] label { min-height: 44px; display: flex; align-items: center; }
section[data-testid="stSidebar"] .stMarkdown p { color: #17242B; }
@media (min-width: 769px) {
    section[data-testid="stSidebar"] { width: 248px !important; min-width: 248px !important; }
    div[data-testid="stSidebarCollapseButton"] { display: none; }
}
@media (max-width: 768px) {
    div.block-container { padding: 64px 16px 48px 16px; }
    div[data-testid="stMetric"] { padding: 12px; }
}
</style>
"""

st.set_page_config(page_title="Rapport technique local", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

url = os.environ.get("DATABASE_URL") or os.environ.get("PROJECT_DATABASE_URL")
if not url:
    st.error("DATABASE_URL ou PROJECT_DATABASE_URL doit être définie pour lire la base PostgreSQL.")
    st.stop()

engine = create_engine(url)


def lire(sql, params=None):
    with engine.connect() as connexion:
        lignes = connexion.execute(text(sql), params or {}).mappings().all()
    return pd.DataFrame(lignes)


def table_presente(nom):
    schema, table = nom.split(".")
    with engine.connect() as connexion:
        total = connexion.execute(
            text(
                "SELECT COUNT(*) FROM information_schema.tables "
                "WHERE table_schema = :schema AND table_name = :table"
            ),
            {"schema": schema, "table": table},
        ).scalar_one()
    return total == 1


def verifier_tables(noms):
    manquantes = [nom for nom in noms if not table_presente(nom)]
    for nom in manquantes:
        st.info(
            f"La table `{nom}` n'existe pas encore sur cette base. "
            "Les traitements la créent pendant la démonstration : rechargez la page après leur passage."
        )
    return not manquantes


def mise_en_forme(figure):
    figure.update_layout(
        font=dict(family="Segoe UI", size=13, color="#17242B"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        colorway=COULEURS,
        margin=dict(l=48, r=24, t=32, b=48),
        legend=dict(orientation="h", yanchor="top", y=-0.3, x=0),
    )
    figure.update_xaxes(gridcolor="#EDF2F4", linecolor="#CBD5DA", zerolinecolor="#CBD5DA")
    figure.update_yaxes(gridcolor="#EDF2F4", linecolor="#CBD5DA", zerolinecolor="#CBD5DA")
    return figure


def source_table(section, source):
    st.markdown(
        f"<div class='source'>Section {section} - Source : <code>{source}</code></div>",
        unsafe_allow_html=True,
    )


def afficher_graphique(figure, phrase, section, source):
    st.markdown(phrase)
    st.plotly_chart(
        mise_en_forme(figure),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    source_table(section, source)


def categorie_conseil(clause):
    if clause.startswith("aucun point faible"):
        return "Aucun point faible détecté"
    if clause.startswith("aucune session"):
        return "Aucune session terminée"
    if clause.startswith("score moyen"):
        return "Score moyen aux sessions faible"
    if " fragile (" in clause:
        return "Note fragile : " + clause.split(" fragile (")[0]
    return "Autre conseil"


def nombre(valeur):
    return f"{int(valeur):,}".replace(",", " ")


def afficher_table(df, **kwargs):
    tableau = df.copy()
    for colonne in tableau.columns:
        if pd.api.types.is_integer_dtype(tableau[colonne]):
            tableau[colonne] = tableau[colonne].map(
                lambda valeur: "" if pd.isna(valeur) else nombre(valeur)
            )
        elif pd.api.types.is_float_dtype(tableau[colonne]):
            tableau[colonne] = tableau[colonne].round(4)
    st.dataframe(tableau, **kwargs)


def page_qualite():
    st.header("1. Qualité des données")
    if not verifier_tables(["qualite.controles"]):
        return

    synthese = lire(
        """
        SELECT COUNT(*) AS total,
               COALESCE(SUM(nb_anomalies), 0) AS anomalies,
               COUNT(*) FILTER (WHERE statut = 'avertissement') AS avertissements,
               COUNT(*) FILTER (WHERE statut = 'echec') AS echecs
        FROM qualite.controles
        """
    ).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Contrôles qualité enregistrés", nombre(synthese["total"]))
    col2.metric("Anomalies cumulées", nombre(synthese["anomalies"]))
    col3.metric("Contrôles en avertissement", nombre(synthese["avertissements"]))
    col4.metric("Contrôles en échec", nombre(synthese["echecs"]))

    with st.container(border=True):
        st.subheader("1.1 Volumes bruts et nettoyés")
        st.markdown(
            "Ce tableau compare les lignes reçues dans la couche brute et les lignes conservées "
            "après nettoyage, pour chaque jeu de données."
        )
        paires = [
            ("Candidatures", "brut.candidatures_brutes", "nettoye.candidatures"),
            ("Sessions d'entraînement", "brut.entrainements_bruts", "nettoye.sessions_entrainement"),
            ("Formations", "brut.formations_brutes", "nettoye.formations"),
        ]
        lignes = []
        for label, brut, net in paires:
            if not verifier_tables([brut, net]):
                continue
            # noms de tables fixes dans la liste ci-dessus, jamais saisis par l'utilisateur
            nb_brut = int(lire(f"SELECT COUNT(*) AS n FROM {brut}").iloc[0]["n"])
            nb_net = int(lire(f"SELECT COUNT(*) AS n FROM {net}").iloc[0]["n"])
            lignes.append({"Jeu de données": label, "Lignes brutes": nb_brut, "Lignes nettoyées": nb_net})
        if lignes:
            afficher_table(pd.DataFrame(lignes), use_container_width=True, hide_index=True)
            source_table("1.1", "brut.* - nettoye.*")

    with st.container(border=True):
        st.subheader("1.2 Dernières anomalies par table et par statut")
        anomalies = lire(
            """
            SELECT table_cible, statut, nb_anomalies AS anomalies
            FROM (
                SELECT DISTINCT ON (table_cible)
                       table_cible, statut, nb_anomalies, date_controle
                FROM qualite.controles
                ORDER BY table_cible, date_controle DESC
            ) derniers_controles
            ORDER BY table_cible
            """
        )
        if anomalies.empty:
            st.info("Aucun contrôle enregistré pour le moment.")
        else:
            figure = px.bar(
                anomalies,
                x="table_cible",
                y="anomalies",
                color="statut",
                barmode="group",
                color_discrete_map=COULEURS_STATUT,
                labels={
                    "table_cible": "Table contrôlée",
                    "anomalies": "Anomalies détectées",
                    "statut": "Statut",
                },
            )
            figure.update_yaxes(rangemode="tozero")
            afficher_graphique(
                figure,
                "Ce graphique montre le nombre d'anomalies détectées lors du dernier contrôle de chaque table, "
                "ventilé par statut : les barres « ok » doivent rester à zéro, tandis que « avertissement » "
                "et « echec » signalent des lignes à revoir dans les traitements.",
                "1.2",
                "qualite.controles",
            )

    with st.container(border=True):
        st.subheader("1.3 Derniers contrôles enregistrés")
        derniers = lire(
            """
            SELECT date_controle, dag_id, table_cible, regle, gravite, statut, nb_anomalies
            FROM qualite.controles
            ORDER BY date_controle DESC
            LIMIT 15
            """
        )
        if derniers.empty:
            st.info("Aucun contrôle enregistré pour le moment.")
        else:
            derniers["date_controle"] = pd.to_datetime(
                derniers["date_controle"], utc=True
            ).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            afficher_table(derniers, use_container_width=True, hide_index=True)
            source_table("1.3", "qualite.controles (15 lignes les plus récentes)")


def page_comparaison():
    st.header("2. Comparaison des modèles")
    if not verifier_tables(["ml.modeles", "ml.evaluations_modeles"]):
        return

    partition = st.radio("Partition lue", ["validation", "test"], horizontal=True)
    st.caption(
        "validation = année 2023 (sert à choisir le modèle) ; "
        "test = année 2024 (évaluation finale, hors sélection)."
    )

    actif = lire(
        "SELECT modele_id, nom, version FROM ml.modeles "
        "WHERE est_actif ORDER BY date_entrainement DESC LIMIT 1"
    )

    comparaison = lire(
        """
        SELECT m.nom AS modele, m.famille, m.est_actif, e.effectif,
               e.accuracy, e.precision, e.rappel, e.f1, e.auc, e.brier
        FROM ml.evaluations_modeles e
        JOIN ml.modeles m ON m.modele_id = e.modele_id
        WHERE e.partition = :partition
          AND m.date_entrainement = COALESCE(
              (SELECT date_entrainement FROM ml.modeles
               WHERE est_actif ORDER BY date_entrainement DESC LIMIT 1),
              (SELECT MAX(date_entrainement) FROM ml.modeles)
          )
        ORDER BY m.nom
        """,
        {"partition": partition},
    )

    with st.container(border=True):
        st.subheader("2.1 Métriques des trois modèles")
        if comparaison.empty:
            st.info("Aucune évaluation enregistrée pour le moment.")
        else:
            if actif.empty:
                st.markdown(
                    "Ce tableau liste les trois modèles de l'entraînement le plus récent sur la "
                    "partition choisie (aucun modèle n'est actif pour le moment)."
                )
            else:
                st.markdown(
                    "Ce tableau liste les trois modèles comparés lors de l'entraînement qui a produit "
                    f"le modèle actif « {actif.iloc[0]['nom']} » ({actif.iloc[0]['version']}), "
                    "sur la partition choisie."
                )
            tableau = comparaison.rename(
                columns={
                    "modele": "Modèle",
                    "famille": "Famille",
                    "est_actif": "Actif",
                    "effectif": "Effectif",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "rappel": "Rappel",
                    "f1": "F1",
                    "auc": "AUC",
                    "brier": "Brier",
                }
            )
            tableau["Actif"] = tableau["Actif"].map({True: "oui", False: "non"})
            afficher_table(tableau.round(4), use_container_width=True, hide_index=True)
            source_table("2.1", "ml.evaluations_modeles - ml.modeles")

    with st.container(border=True):
        st.subheader("2.2 Graphique comparatif")
        if comparaison.empty:
            st.info("Aucune évaluation enregistrée pour le moment.")
        else:
            metriques = ["accuracy", "precision", "rappel", "f1", "auc", "brier"]
            long = comparaison.melt(
                id_vars="modele", value_vars=metriques, var_name="metrique", value_name="valeur"
            )
            figure = px.bar(
                long,
                x="metrique",
                y="valeur",
                color="modele",
                color_discrete_map=COULEURS_MODELES,
                barmode="group",
                labels={"metrique": "Métrique", "valeur": "Valeur", "modele": "Modèle"},
            )
            figure.update_yaxes(range=[0, 1])
            afficher_graphique(
                figure,
                f"Ce graphique compare les six métriques des trois modèles sur la partition "
                f"« {partition} » : les barres les plus hautes sont les meilleures, "
                "sauf pour le Brier où plus bas est mieux.",
                "2.2",
                "ml.evaluations_modeles - ml.modeles",
            )

    with st.container(border=True):
        st.subheader("2.3 Calibration du modèle actif sur le test 2024")
        if verifier_tables(["ml.calibration_modeles"]):
            if actif.empty:
                st.info("Aucun modèle actif enregistré pour le moment.")
            else:
                calibration = lire(
                    """
                    SELECT bin_id, borne_inf, borne_sup, effectif, probabilite_moyenne, taux_observe
                    FROM ml.calibration_modeles
                    WHERE modele_id = :modele AND partition = 'test'
                    ORDER BY bin_id
                    """,
                    {"modele": int(actif.iloc[0]["modele_id"])},
                )
                if calibration.empty:
                    st.info("Aucune calibration enregistrée pour le modèle actif.")
                else:
                    figure = go.Figure()
                    figure.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode="lines",
                            name="Calibration parfaite",
                            line=dict(color="#56666E", dash="dash"),
                        )
                    )
                    figure.add_trace(
                        go.Scatter(
                            x=calibration["probabilite_moyenne"],
                            y=calibration["taux_observe"],
                            mode="lines+markers",
                            name=f"Modèle « {actif.iloc[0]['nom']} » (test 2024)",
                            line=dict(color="#0F5E63"),
                        )
                    )
                    figure.update_layout(
                        xaxis_title="Probabilité moyenne prédite",
                        yaxis_title="Taux d'admission observé",
                    )
                    figure.update_xaxes(range=[0, 1])
                    figure.update_yaxes(range=[0, 1])
                    afficher_graphique(
                        figure,
                        "Ce graphique compare, bac par bac, la probabilité moyenne prédite par le modèle "
                        "actif sur le test 2024 (axe horizontal) au taux d'admission réellement observé "
                        "(axe vertical) : plus les points sont proches de la diagonale, plus les "
                        "probabilités sont fiables.",
                        "2.3",
                        "ml.calibration_modeles",
                    )
                    afficher_table(
                        calibration.rename(
                            columns={
                                "bin_id": "Bac",
                                "borne_inf": "Borne basse",
                                "borne_sup": "Borne haute",
                                "effectif": "Effectif",
                                "probabilite_moyenne": "Probabilité moyenne",
                                "taux_observe": "Taux observé",
                            }
                        ).round(4),
                        use_container_width=True,
                        hide_index=True,
                    )

    with st.container(border=True):
        st.subheader("2.4 Métriques par genre et par région")
        if verifier_tables(["ml.evaluations_groupes"]):
            if actif.empty:
                st.info("Aucun modèle actif enregistré pour le moment.")
            else:
                groupes = lire(
                    """
                    SELECT groupe_type, groupe_valeur, effectif, accuracy, precision, rappel, f1, auc, brier
                    FROM ml.evaluations_groupes
                    WHERE modele_id = :modele AND partition = :partition
                    ORDER BY groupe_type, groupe_valeur
                    """,
                    {"modele": int(actif.iloc[0]["modele_id"]), "partition": partition},
                )
                if groupes.empty:
                    st.info("Aucune métrique par groupe enregistrée pour le moment.")
                else:
                    st.markdown(
                        f"Ce tableau détaille les métriques du modèle actif « {actif.iloc[0]['nom']} » "
                        f"sur la partition « {partition} », ventilées par genre puis par région "
                        "(les valeurs manquantes sont regroupées sous « (non renseigné) »)."
                    )
                    afficher_table(
                        groupes.rename(
                            columns={
                                "groupe_type": "Groupe",
                                "groupe_valeur": "Valeur",
                                "effectif": "Effectif",
                                "accuracy": "Accuracy",
                                "precision": "Precision",
                                "rappel": "Rappel",
                                "f1": "F1",
                                "auc": "AUC",
                                "brier": "Brier",
                            }
                        ).round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                    source_table("2.4", "ml.evaluations_groupes")


def page_profils():
    st.header("3. Profils de candidats")
    st.markdown(
        "Lecture agrégée uniquement : ce rapport n'affiche aucune fiche individuelle de candidat."
    )
    if not verifier_tables(["ml.clusterings", "ml.profils_candidats", "ml.profils_clusters"]):
        return

    actif = lire(
        "SELECT clustering_id, version, k, silhouette FROM ml.clusterings "
        "WHERE est_actif ORDER BY date_entrainement DESC LIMIT 1"
    )
    if actif.empty:
        st.info("Aucun clustering actif enregistré pour le moment.")
        return

    clustering_id = int(actif.iloc[0]["clustering_id"])
    version = actif.iloc[0]["version"]
    silhouette = actif.iloc[0]["silhouette"]
    detail_silhouette = f"{float(silhouette):.4f}" if silhouette is not None else "non calculée"
    st.caption(
        f"Clustering actif : `{version}` (k = {int(actif.iloc[0]['k'])}, "
        f"silhouette = {detail_silhouette})."
    )

    with st.container(border=True):
        st.subheader("3.1 Répartition des profils par cluster")
        repartition = lire(
            """
            SELECT cluster_id, profil, COUNT(*) AS profils
            FROM ml.profils_candidats
            WHERE clustering_version = :version
            GROUP BY cluster_id, profil
            ORDER BY cluster_id
            """,
            {"version": version},
        )
        if repartition.empty:
            st.info("Aucun profil publié pour le moment.")
        else:
            repartition["cluster"] = "Cluster " + repartition["cluster_id"].astype(str)
            col1, col2 = st.columns(2)
            col1.metric("Profils publiés (candidat × année)", nombre(repartition["profils"].sum()))
            col2.metric("Clusters du clustering actif", nombre(repartition["cluster_id"].nunique()))
            figure = px.bar(
                repartition,
                x="cluster",
                y="profils",
                labels={"cluster": "Cluster", "profils": "Profils publiés"},
                color_discrete_sequence=["#0F5E63"],
            )
            figure.update_layout(showlegend=False)
            figure.update_yaxes(rangemode="tozero")
            afficher_graphique(
                figure,
                "Ce graphique montre combien de profils publiés (un par candidat et par année, "
                f"2019 à 2024) tombent dans chaque cluster du clustering actif « {version} ».",
                "3.1",
                "ml.profils_candidats - ml.clusterings",
            )

    with st.container(border=True):
        st.subheader("3.2 Descriptions et centres des clusters")
        profils = lire(
            """
            SELECT cluster_id, nom, description, centre
            FROM ml.profils_clusters
            WHERE clustering_id = :clustering
            ORDER BY cluster_id
            """,
            {"clustering": clustering_id},
        )
        if profils.empty:
            st.info("Aucune description de cluster enregistrée pour le moment.")
        else:
            for ligne in profils.itertuples():
                st.markdown(f"**{ligne.nom}**  \n{ligne.description}")
            st.markdown(
                "Centres des clusters, c'est-à-dire les moyennes de chaque variable "
                "calculées sur le train :"
            )
            centres = pd.json_normalize(
                [c if isinstance(c, dict) else {} for c in profils["centre"]]
            )
            centres.insert(0, "Cluster", ["Cluster " + str(c) for c in profils["cluster_id"]])
            centres = centres.rename(
                columns={
                    "note_bac": "Note bac (/20)",
                    "note_maths": "Maths (/20)",
                    "note_francais": "Français (/20)",
                    "note_sciences": "Sciences (/20)",
                    "moyenne_scores": "Score sessions (/20)",
                    "duree_totale_minutes": "Minutes d'entraînement (total)",
                    "nb_sessions_terminees": "Sessions terminées (nombre)",
                }
            )
            afficher_table(centres.round(2), use_container_width=True, hide_index=True)
            source_table("3.2", "ml.profils_clusters")

    with st.container(border=True):
        st.subheader("3.3 Points à travailler (synthèse)")
        conseils = lire(
            "SELECT points_a_travailler FROM ml.profils_candidats WHERE clustering_version = :version",
            {"version": version},
        )
        if conseils.empty:
            st.info("Aucun conseil publié pour le moment.")
        else:
            clauses = conseils["points_a_travailler"].str.split(" ; ").explode()
            synthese = (
                clauses.map(categorie_conseil)
                .value_counts()
                .rename_axis("conseil")
                .reset_index(name="occurrences")
            )
            figure = px.bar(
                synthese,
                x="occurrences",
                y="conseil",
                orientation="h",
                labels={"occurrences": "Occurrences", "conseil": "Conseil"},
                color_discrete_sequence=["#0F5E63"],
            )
            figure.update_layout(showlegend=False)
            figure.update_yaxes(autorange="reversed")
            afficher_graphique(
                figure,
                "Ce graphique synthétise les conseils « points à travailler » des profils du "
                "clustering actif : chaque clause est comptée séparément, un même profil pouvant "
                "cumuler plusieurs conseils.",
                "3.3",
                "ml.profils_candidats",
            )
            afficher_table(synthese, use_container_width=True, hide_index=True)


def page_historique():
    st.header("4. Historique des entraînements")
    if not verifier_tables(
        ["ml.modeles", "ml.evaluations_modeles", "ml.clusterings", "ml.evaluations_clusters"]
    ):
        return

    with st.container(border=True):
        st.subheader("4.1 Versions de modèles enregistrées")
        modeles = lire(
            """
            SELECT nom, version, famille, est_actif, date_entrainement
            FROM ml.modeles
            ORDER BY date_entrainement DESC, nom
            """
        )
        if modeles.empty:
            st.info("Aucun modèle enregistré pour le moment.")
        else:
            modeles["date_entrainement"] = pd.to_datetime(
                modeles["date_entrainement"], utc=True
            ).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            tableau = modeles.rename(
                columns={
                    "nom": "Modèle",
                    "version": "Version",
                    "famille": "Famille",
                    "est_actif": "Actif",
                    "date_entrainement": "Entraîné le",
                }
            )
            tableau["Actif"] = tableau["Actif"].map({True: "oui", False: "non"})
            afficher_table(tableau, use_container_width=True, hide_index=True)
            source_table("4.1", "ml.modeles")

    with st.container(border=True):
        st.subheader("4.2 Versions de clusterings enregistrées")
        clusterings = lire(
            """
            SELECT version, k, silhouette, est_actif, date_entrainement
            FROM ml.clusterings
            ORDER BY date_entrainement DESC
            """
        )
        if clusterings.empty:
            st.info("Aucun clustering enregistré pour le moment.")
        else:
            clusterings["date_entrainement"] = pd.to_datetime(
                clusterings["date_entrainement"], utc=True
            ).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            tableau = clusterings.rename(
                columns={
                    "version": "Version",
                    "k": "k",
                    "silhouette": "Silhouette",
                    "est_actif": "Actif",
                    "date_entrainement": "Entraîné le",
                }
            )
            tableau["Actif"] = tableau["Actif"].map({True: "oui", False: "non"})
            afficher_table(tableau.round(4), use_container_width=True, hide_index=True)
            source_table("4.2", "ml.clusterings")

    with st.container(border=True):
        st.subheader("4.3 Évolution du F1 et de l'AUC")
        evaluations = lire(
            """
            SELECT m.nom AS modele, m.date_entrainement, e.partition, e.effectif,
                   e.accuracy, e.precision, e.rappel, e.f1, e.auc, e.brier
            FROM ml.evaluations_modeles e
            JOIN ml.modeles m ON m.modele_id = e.modele_id
            ORDER BY m.date_entrainement, m.nom, e.partition
            """
        )
        if evaluations.empty:
            st.info("Aucune évaluation enregistrée pour le moment.")
        else:
            evaluations["date_entrainement"] = pd.to_datetime(
                evaluations["date_entrainement"], utc=True
            )
            tableau = evaluations.copy()
            tableau["date_entrainement"] = tableau["date_entrainement"].dt.strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
            afficher_table(
                tableau.rename(
                    columns={
                        "modele": "Modèle",
                        "date_entrainement": "Entraîné le",
                        "partition": "Partition",
                        "effectif": "Effectif",
                        "accuracy": "Accuracy",
                        "precision": "Precision",
                        "rappel": "Rappel",
                        "f1": "F1",
                        "auc": "AUC",
                        "brier": "Brier",
                    }
                ).round(4),
                use_container_width=True,
                hide_index=True,
            )
            figure_f1 = px.line(
                evaluations,
                x="date_entrainement",
                y="f1",
                color="modele",
                color_discrete_map=COULEURS_MODELES,
                line_dash="partition",
                line_dash_map={"validation": "solid", "test": "dash"},
                markers=True,
                labels={
                    "date_entrainement": "Entraînement",
                    "f1": "F1",
                    "modele": "Modèle",
                    "partition": "Partition",
                },
            )
            figure_f1.update_yaxes(range=[0, 1])
            figure_f1.update_xaxes(tickformat="%d/%m %H:%M")
            afficher_graphique(
                figure_f1,
                "Ce graphique suit le F1 de chaque modèle au fil des entraînements successifs "
                "(trait plein : validation 2023, pointillés : test 2024) ; à données et graine "
                "identiques, les courbes se superposent d'un run à l'autre.",
                "4.3",
                "ml.evaluations_modeles - ml.modeles",
            )
            figure_auc = px.line(
                evaluations,
                x="date_entrainement",
                y="auc",
                color="modele",
                color_discrete_map=COULEURS_MODELES,
                line_dash="partition",
                line_dash_map={"validation": "solid", "test": "dash"},
                markers=True,
                labels={
                    "date_entrainement": "Entraînement",
                    "auc": "AUC",
                    "modele": "Modèle",
                    "partition": "Partition",
                },
            )
            figure_auc.update_yaxes(range=[0, 1])
            figure_auc.update_xaxes(tickformat="%d/%m %H:%M")
            afficher_graphique(
                figure_auc,
                "Ce graphique suit l'AUC de chaque modèle au fil des entraînements successifs, sur "
                "les mêmes partitions : une AUC proche de 1 signifie que le modèle distingue bien "
                "les admis des non-admis.",
                "4.3",
                "ml.evaluations_modeles - ml.modeles",
            )

    with st.container(border=True):
        st.subheader("4.4 Silhouette par nombre de clusters (k)")
        silhouettes = lire(
            """
            SELECT e.k, e.silhouette
            FROM ml.evaluations_clusters e
            WHERE e.clustering_id = COALESCE(
                (SELECT clustering_id FROM ml.clusterings
                 WHERE est_actif ORDER BY date_entrainement DESC LIMIT 1),
                (SELECT clustering_id FROM ml.clusterings
                 ORDER BY date_entrainement DESC LIMIT 1)
            )
            ORDER BY e.k
            """
        )
        if silhouettes.empty:
            st.info("Aucune évaluation de clustering enregistrée pour le moment.")
        else:
            figure = px.line(
                silhouettes,
                x="k",
                y="silhouette",
                markers=True,
                labels={"k": "Nombre de clusters (k)", "silhouette": "Score de silhouette"},
                color_discrete_sequence=["#0F5E63"],
            )
            figure.update_layout(showlegend=False)
            figure.update_xaxes(dtick=1)
            figure.update_yaxes(rangemode="tozero")
            afficher_graphique(
                figure,
                "Ce graphique compare le score de silhouette obtenu pour chaque k testé lors du "
                "clustering retenu (le clustering actif s'il existe, sinon le plus récent) : "
                "le k conservé est celui à la meilleure silhouette.",
                "4.4",
                "ml.evaluations_clusters - ml.clusterings",
            )
            afficher_table(
                silhouettes.rename(columns={"k": "k", "silhouette": "Silhouette"}).round(4),
                use_container_width=True,
                hide_index=True,
            )


# ?page=2 ouvre directement une section pour les liens et les captures.
numero_page = st.query_params.get("page", "1")
index_page = int(numero_page) - 1 if numero_page in {"1", "2", "3", "4"} else 0
page = st.sidebar.radio("Sommaire", PAGES, index=index_page, key="sommaire")
st.sidebar.markdown(
    "<div class='side-note'>Rapport technique local - données synthétiques.<br>"
    "Lecture seule : ce rapport ne lance aucun calcul ni entraînement.</div>",
    unsafe_allow_html=True,
)

st.title("Rapport technique local - données synthétiques")
st.caption(
    "Reconstitution personnelle d’un projet de stage - les chiffres de ce rapport sont lus dans PostgreSQL ; "
    "aucun modèle n'est réentraîné depuis cette page."
)

if page == PAGES[0]:
    page_qualite()
elif page == PAGES[1]:
    page_comparaison()
elif page == PAGES[2]:
    page_profils()
else:
    page_historique()
