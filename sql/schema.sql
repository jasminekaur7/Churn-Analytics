-- Normalised schema: 4 tables + 1 view. Works in SQLite; the same SQL runs in PostgreSQL
-- with no changes, so you can point the project at Postgres later.
DROP VIEW  IF EXISTS customer_360;
DROP TABLE IF EXISTS churn_labels;
DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS services;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id    TEXT PRIMARY KEY,
    gender         TEXT,
    senior_citizen INTEGER,
    partner        TEXT,
    dependents     TEXT,
    tenure_months  INTEGER
);

CREATE TABLE services (
    customer_id      TEXT PRIMARY KEY REFERENCES customers(customer_id),
    phone_service    TEXT,
    internet_service TEXT,
    online_security  TEXT,
    tech_support     TEXT
);

CREATE TABLE billing (
    customer_id       TEXT PRIMARY KEY REFERENCES customers(customer_id),
    contract          TEXT,
    paperless_billing TEXT,
    payment_method    TEXT,
    monthly_charges   REAL,
    total_charges     REAL
);

CREATE TABLE churn_labels (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    churned     INTEGER          -- 1 = left, 0 = stayed
);

CREATE INDEX idx_billing_contract ON billing(contract);
CREATE INDEX idx_services_internet ON services(internet_service);

-- One flat row per customer: what analysts and the ML model both read from.
CREATE VIEW customer_360 AS
SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents, c.tenure_months,
       s.phone_service, s.internet_service, s.online_security, s.tech_support,
       b.contract, b.paperless_billing, b.payment_method, b.monthly_charges, b.total_charges,
       l.churned
FROM customers c
JOIN services     s ON s.customer_id = c.customer_id
JOIN billing      b ON b.customer_id = c.customer_id
JOIN churn_labels l ON l.customer_id = c.customer_id;
