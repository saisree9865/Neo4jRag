// 1) Copy claims.csv into the Neo4j 'import' folder, then run this script.
// 2) Constraints
CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (c:Claim) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT patient_id IF NOT EXISTS FOR (p:Patient) REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT payer_name IF NOT EXISTS FOR (p:Payer) REQUIRE p.name IS UNIQUE;
CREATE CONSTRAINT doctor_name IF NOT EXISTS FOR (d:Doctor) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT dept_name IF NOT EXISTS FOR (d:Department) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT proc_code IF NOT EXISTS FOR (p:Procedure) REQUIRE p.code IS UNIQUE;
CREATE CONSTRAINT dx_code IF NOT EXISTS FOR (d:Diagnosis) REQUIRE d.code IS UNIQUE;

// 3) Load
LOAD CSV WITH HEADERS FROM 'file:///claims.csv' AS row
MERGE (pt:Patient {id: row.patient_id}) SET pt.name = row.patient, pt.age = toInteger(row.age)
MERGE (py:Payer {name: row.payer}) SET py.planType = row.plan_type
MERGE (dep:Department {name: row.department})
MERGE (doc:Doctor {name: row.doctor})
MERGE (doc)-[:WORKS_IN]->(dep)
MERGE (pr:Procedure {code: row.procedure_code}) SET pr.name = row.procedure
MERGE (dg:Diagnosis {code: row.diagnosis_code}) SET dg.name = row.diagnosis
MERGE (c:Claim {id: row.claim_id})
  SET c.serviceDate = date(row.service_date), c.billed = toFloat(row.billed_amount),
      c.allowed = toFloat(row.allowed_amount), c.insurerPaid = toFloat(row.insurer_paid),
      c.patientResponsibility = toFloat(row.patient_responsibility), c.status = row.status
MERGE (pt)-[:COVERED_BY]->(py)
MERGE (pt)-[:HAS_CLAIM]->(c)
MERGE (c)-[:BILLED_BY]->(doc)
MERGE (c)-[:FOR_PROCEDURE]->(pr)
MERGE (c)-[:DIAGNOSED_WITH]->(dg)
MERGE (c)-[:SUBMITTED_TO]->(py)
FOREACH (_ IN CASE WHEN row.denial_reason <> '' THEN [1] ELSE [] END |
  MERGE (dr:DenialReason {name: row.denial_reason})
  MERGE (c)-[:DENIED_FOR]->(dr));

// 4) Example question: total paid by each payer
// MATCH (c:Claim)-[:SUBMITTED_TO]->(p:Payer) RETURN p.name, sum(c.insurerPaid) AS paid ORDER BY paid DESC;
