CREATE TABLE IF NOT EXISTS ml.modeles (
    modele_id bigserial PRIMARY KEY,
    nom text NOT NULL,
    version text NOT NULL UNIQUE,
    famille text NOT NULL,
    est_actif boolean NOT NULL DEFAULT false,
    chemin_artefact text NOT NULL,
    parametres jsonb NOT NULL DEFAULT '{}'::jsonb,
    date_entrainement timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_modeles_un_seul_actif
    ON ml.modeles (est_actif) WHERE est_actif;

CREATE TABLE IF NOT EXISTS ml.evaluations_modeles (
    evaluation_id bigserial PRIMARY KEY,
    modele_id bigint NOT NULL REFERENCES ml.modeles (modele_id) ON DELETE CASCADE,
    partition text NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    effectif integer NOT NULL CHECK (effectif >= 0),
    accuracy double precision,
    precision double precision,
    rappel double precision,
    f1 double precision,
    auc double precision,
    brier double precision,
    matrice_confusion jsonb,
    date_evaluation timestamptz NOT NULL DEFAULT now(),
    UNIQUE (modele_id, partition)
);

CREATE TABLE IF NOT EXISTS ml.evaluations_groupes (
    evaluation_groupe_id bigserial PRIMARY KEY,
    modele_id bigint NOT NULL REFERENCES ml.modeles (modele_id) ON DELETE CASCADE,
    partition text NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    groupe_type text NOT NULL CHECK (groupe_type IN ('genre', 'region')),
    groupe_valeur text NOT NULL,
    effectif integer NOT NULL CHECK (effectif >= 0),
    accuracy double precision,
    precision double precision,
    rappel double precision,
    f1 double precision,
    auc double precision,
    brier double precision,
    date_evaluation timestamptz NOT NULL DEFAULT now(),
    UNIQUE (modele_id, partition, groupe_type, groupe_valeur)
);

CREATE TABLE IF NOT EXISTS ml.calibration_modeles (
    calibration_id bigserial PRIMARY KEY,
    modele_id bigint NOT NULL REFERENCES ml.modeles (modele_id) ON DELETE CASCADE,
    partition text NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    bin_id integer NOT NULL CHECK (bin_id >= 0),
    borne_inf double precision NOT NULL,
    borne_sup double precision NOT NULL,
    effectif integer NOT NULL CHECK (effectif >= 0),
    probabilite_moyenne double precision,
    taux_observe double precision,
    ajuste_sur_cette_partition boolean NOT NULL DEFAULT false,
    date_evaluation timestamptz NOT NULL DEFAULT now(),
    UNIQUE (modele_id, partition, bin_id)
);

CREATE TABLE IF NOT EXISTS ml.clusterings (
    clustering_id bigserial PRIMARY KEY,
    version text NOT NULL UNIQUE,
    k integer NOT NULL CHECK (k >= 2),
    silhouette double precision,
    est_actif boolean NOT NULL DEFAULT false,
    chemin_artefact text NOT NULL,
    features jsonb NOT NULL,
    date_entrainement timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_clusterings_un_seul_actif
    ON ml.clusterings (est_actif) WHERE est_actif;

CREATE TABLE IF NOT EXISTS ml.evaluations_clusters (
    evaluation_cluster_id bigserial PRIMARY KEY,
    clustering_id bigint NOT NULL REFERENCES ml.clusterings (clustering_id) ON DELETE CASCADE,
    k integer NOT NULL CHECK (k >= 2),
    silhouette double precision,
    date_evaluation timestamptz NOT NULL DEFAULT now(),
    UNIQUE (clustering_id, k)
);

CREATE TABLE IF NOT EXISTS ml.profils_clusters (
    profil_cluster_id bigserial PRIMARY KEY,
    clustering_id bigint NOT NULL REFERENCES ml.clusterings (clustering_id) ON DELETE CASCADE,
    cluster_id integer NOT NULL CHECK (cluster_id >= 0),
    nom text NOT NULL,
    description text NOT NULL,
    effectif integer NOT NULL CHECK (effectif >= 0),
    centre jsonb,
    UNIQUE (clustering_id, cluster_id)
);

CREATE INDEX IF NOT EXISTS idx_evaluations_modeles_modele
    ON ml.evaluations_modeles (modele_id, partition);
CREATE INDEX IF NOT EXISTS idx_evaluations_groupes_modele
    ON ml.evaluations_groupes (modele_id, partition, groupe_type);
CREATE INDEX IF NOT EXISTS idx_calibration_modeles_modele
    ON ml.calibration_modeles (modele_id, partition);
