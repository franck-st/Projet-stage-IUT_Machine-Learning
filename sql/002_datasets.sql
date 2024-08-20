CREATE SCHEMA IF NOT EXISTS pret_analyse;

CREATE TABLE IF NOT EXISTS pret_analyse.dataset_admission (
    candidature_id text PRIMARY KEY,
    candidat_id text NOT NULL,
    annee integer NOT NULL,
    partition text NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    formation_code text NOT NULL,
    date_concours date,
    genre text,
    region text,
    diplome_type text,
    note_bac numeric(5, 2),
    note_maths numeric(5, 2),
    note_francais numeric(5, 2),
    note_sciences numeric(5, 2),
    domaine text,
    niveau integer,
    places integer,
    coef_maths numeric(4, 2),
    coef_francais numeric(4, 2),
    coef_sciences numeric(4, 2),
    nb_sessions_terminees integer NOT NULL DEFAULT 0,
    moyenne_scores numeric(5, 2),
    duree_totale_minutes integer NOT NULL DEFAULT 0,
    admis smallint CHECK (admis IN (0, 1)),
    date_maj timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pret_analyse.dataset_profil (
    candidat_id text NOT NULL,
    annee integer NOT NULL,
    partition text NOT NULL CHECK (partition IN ('train', 'validation', 'test')),
    note_bac numeric(5, 2),
    note_maths numeric(5, 2),
    note_francais numeric(5, 2),
    note_sciences numeric(5, 2),
    nb_sessions_terminees integer NOT NULL DEFAULT 0,
    moyenne_scores numeric(5, 2),
    duree_totale_minutes integer NOT NULL DEFAULT 0,
    date_maj timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (candidat_id, annee)
);

CREATE INDEX IF NOT EXISTS idx_dataset_admission_annee
    ON pret_analyse.dataset_admission (annee);
CREATE INDEX IF NOT EXISTS idx_dataset_admission_partition
    ON pret_analyse.dataset_admission (partition);
CREATE INDEX IF NOT EXISTS idx_dataset_profil_annee
    ON pret_analyse.dataset_profil (annee);
