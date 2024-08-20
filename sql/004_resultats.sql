-- Tables de résultats publiées par src/resultats.py (tâche publier_resultats du
-- DAG entrainement_evaluation). Elles succèdent à sql/003_ml.sql : les clés
-- étrangères vers ml.modeles et ml.clusterings supposent que ce script a été
-- exécuté avant. Tout est en IF NOT EXISTS : rejouer le script ne change rien.
--
-- Règle commune : aucune ligne n’est supprimée de ces tables. La
-- publication se fait par upsert sur la clé primaire ; l'historique des
-- versions précédentes est conservé.

CREATE TABLE IF NOT EXISTS ml.chances_admission (
    candidature_id text NOT NULL,
    candidat_id text NOT NULL,
    formation_code text NOT NULL,
    annee integer NOT NULL,
    modele_id bigint NOT NULL REFERENCES ml.modeles (modele_id),
    modele_version text NOT NULL,
    probabilite double precision NOT NULL,
    borne_basse double precision NOT NULL,
    borne_haute double precision NOT NULL,
    marge_erreur double precision NOT NULL,
    date_calcul timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT pk_chances_admission PRIMARY KEY (candidature_id, modele_version),
    CONSTRAINT ck_chances_fourchette CHECK (
        borne_basse >= 0
        AND borne_basse <= probabilite
        AND probabilite <= borne_haute
        AND borne_haute <= 1
    ),
    CONSTRAINT ck_chances_marge CHECK (marge_erreur >= 0)
);

CREATE INDEX IF NOT EXISTS idx_chances_admission_annee_version
    ON ml.chances_admission (annee, modele_version);
CREATE INDEX IF NOT EXISTS idx_chances_admission_candidat
    ON ml.chances_admission (candidat_id, annee);

CREATE TABLE IF NOT EXISTS ml.profils_candidats (
    candidat_id text NOT NULL,
    annee integer NOT NULL,
    clustering_id bigint NOT NULL REFERENCES ml.clusterings (clustering_id),
    clustering_version text NOT NULL,
    cluster_id integer NOT NULL,
    profil text NOT NULL,
    description text NOT NULL,
    points_a_travailler text NOT NULL,
    date_calcul timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT pk_profils_candidats PRIMARY KEY (candidat_id, annee, clustering_version),
    CONSTRAINT ck_profils_cluster_id CHECK (cluster_id >= 0)
);

CREATE INDEX IF NOT EXISTS idx_profils_candidats_annee_version
    ON ml.profils_candidats (annee, clustering_version);

-- est_conseille = true marque les trois lignes COURANTES d'un candidat :
-- celles de la dernière publication. La remise à false avant chaque upsert
-- porte sur le couple (annee, candidat), toutes versions confondues : les top 3
-- des publications précédentes (y compris d'autres versions de modèle) passent
-- en historique avec est_conseille = false. Remise à false et upsert du top 3
-- se font dans la même transaction, par lot de candidats : pour un candidat
-- donné, un lecteur voit toujours l'ancien ou le nouveau top 3, jamais un état
-- intermédiaire. L'interface lit donc est_conseille = true ; pour un instantané
-- stable ou de l'historique, elle filtre sur modele_version explicitement.
CREATE TABLE IF NOT EXISTS ml.recommandations_formations (
    candidat_id text NOT NULL,
    annee integer NOT NULL,
    formation_code text NOT NULL,
    modele_id bigint NOT NULL REFERENCES ml.modeles (modele_id),
    modele_version text NOT NULL,
    rang_conseil integer NOT NULL,
    probabilite double precision NOT NULL,
    borne_basse double precision NOT NULL,
    borne_haute double precision NOT NULL,
    marge_erreur double precision NOT NULL,
    motif text NOT NULL,
    est_conseille boolean NOT NULL DEFAULT false,
    date_calcul timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT pk_recommandations_formations
        PRIMARY KEY (candidat_id, annee, formation_code, modele_version),
    CONSTRAINT ck_recommandations_rang CHECK (rang_conseil BETWEEN 1 AND 3),
    CONSTRAINT ck_recommandations_fourchette CHECK (
        borne_basse >= 0
        AND borne_basse <= probabilite
        AND probabilite <= borne_haute
        AND borne_haute <= 1
    ),
    CONSTRAINT ck_recommandations_marge CHECK (marge_erreur >= 0)
);

-- Lecture interface : les recommandations d'une année et d'une version, actives
-- d'abord, dans l'ordre des rangs.
CREATE INDEX IF NOT EXISTS idx_recommandations_lecture
    ON ml.recommandations_formations (annee, modele_version, est_conseille, rang_conseil);

-- Garde-fou explicite : au plus une ligne active par (candidat, année, version,
-- rang), donc au plus trois lignes actives par candidat, année et version.
-- Combiné à la remise à false toutes versions, il garantit exactement trois
-- lignes actives par candidat après chaque publication.
CREATE UNIQUE INDEX IF NOT EXISTS idx_recommandations_un_rang_actif
    ON ml.recommandations_formations (candidat_id, annee, modele_version, rang_conseil)
    WHERE est_conseille;
