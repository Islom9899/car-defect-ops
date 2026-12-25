-- Runs when Postgres starts for the first time. Compose creates the defect database itself, the others are here.
CREATE DATABASE mlflow;
CREATE DATABASE airflow;
CREATE DATABASE defect_test;      -- the tests work here and never touch real data
