CREATE SCHEMA IF NOT EXISTS brut;
CREATE SCHEMA IF NOT EXISTS nettoye;
CREATE SCHEMA IF NOT EXISTS pret_analyse;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS qualite;

CREATE TABLE IF NOT EXISTS brut.formations_brutes (
    batch_id text NOT NULL,
    ligne_numero integer NOT NULL,
    ligne_hash text NOT NULL,
    fichier_source text NOT NULL,
    annee text,
    formation_code text,
    nom text,
    domaine text,
    niveau text,
    niveau_libelle text,
    places text,
    coef_maths text,
    coef_francais text,
    coef_sciences text,
    date_import timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (batch_id, ligne_numero)
);

CREATE TABLE IF NOT EXISTS brut.candidatures_brutes (
    batch_id text NOT NULL,
    ligne_numero integer NOT NULL,
    ligne_hash text NOT NULL,
    fichier_source text NOT NULL,
    candidature_id text,
    candidat_id text,
    annee text,
    formation_code text,
    date_candidature text,
    date_concours text,
    genre text,
    region text,
    diplome_type text,
    note_bac text,
    note_maths text,
    note_francais text,
    note_sciences text,
    admis text,
    date_import timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (batch_id, ligne_numero)
);

CREATE TABLE IF NOT EXISTS brut.entrainements_bruts (
    batch_id text NOT NULL,
    ligne_numero integer NOT NULL,
    ligne_hash text NOT NULL,
    fichier_source text NOT NULL,
    session_id text,
    candidat_id text,
    annee text,
    date_session text,
    matiere text,
    duree_minutes text,
    score_sur20 text,
    termine text,
    date_import timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (batch_id, ligne_numero)
);

CREATE TABLE IF NOT EXISTS nettoye.formations (
    formation_code text NOT NULL,
    annee integer NOT NULL,
    nom text NOT NULL,
    domaine text NOT NULL,
    niveau integer NOT NULL CHECK (niveau IN (1, 3, 4, 5)),
    niveau_libelle text NOT NULL,
    places integer NOT NULL CHECK (places BETWEEN 55 AND 95),
    coef_maths numeric(4, 2) NOT NULL,
    coef_francais numeric(4, 2) NOT NULL,
    coef_sciences numeric(4, 2) NOT NULL,
    batch_id text NOT NULL,
    date_maj timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (formation_code, annee)
);

CREATE TABLE IF NOT EXISTS nettoye.candidats (
    candidat_id text PRIMARY KEY,
    genre text,
    region text,
    diplome_type text,
    note_bac numeric(5, 2),
    date_maj timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS nettoye.candidatures (
    candidature_id text PRIMARY KEY,
    candidat_id text NOT NULL REFERENCES nettoye.candidats (candidat_id),
    annee integer NOT NULL,
    formation_code text NOT NULL,
    date_candidature date,
    date_concours date,
    note_maths numeric(5, 2),
    note_francais numeric(5, 2),
    note_sciences numeric(5, 2),
    admis smallint CHECK (admis IN (0, 1)),
    batch_id text NOT NULL,
    date_maj timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (formation_code, annee)
        REFERENCES nettoye.formations (formation_code, annee)
);

CREATE TABLE IF NOT EXISTS nettoye.sessions_entrainement (
    session_id text PRIMARY KEY,
    candidat_id text NOT NULL REFERENCES nettoye.candidats (candidat_id),
    annee integer NOT NULL,
    date_session date,
    matiere text,
    duree_minutes integer,
    score_sur20 numeric(5, 2),
    termine smallint CHECK (termine IN (0, 1)),
    batch_id text NOT NULL,
    date_maj timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS qualite.controles (
    controle_id bigserial PRIMARY KEY,
    batch_id text,
    dag_id text NOT NULL,
    table_cible text NOT NULL,
    regle text NOT NULL,
    gravite text NOT NULL CHECK (gravite IN ('info', 'avertissement', 'bloquant')),
    nb_anomalies integer NOT NULL DEFAULT 0 CHECK (nb_anomalies >= 0),
    statut text NOT NULL CHECK (statut IN ('ok', 'avertissement', 'echec')),
    details text,
    date_controle timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_candidatures_annee_formation
    ON nettoye.candidatures (annee, formation_code);
CREATE INDEX IF NOT EXISTS idx_sessions_candidat_annee
    ON nettoye.sessions_entrainement (candidat_id, annee);
CREATE INDEX IF NOT EXISTS idx_controles_batch
    ON qualite.controles (batch_id, date_controle);
