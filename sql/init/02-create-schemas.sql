CREATE SCHEMA IF NOT EXISTS brut;
CREATE SCHEMA IF NOT EXISTS nettoye;
CREATE SCHEMA IF NOT EXISTS pret_analyse;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS qualite;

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
