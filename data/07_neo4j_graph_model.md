# Neo4j Graph Model

## Nodes
- (:Hospital {name})
- (:Department {name})
- (:Doctor {name})
- (:Patient {id, name, age})
- (:Payer {name, planType})
- (:Procedure {code, name, listPrice})
- (:Diagnosis {code, name})
- (:Claim {id, serviceDate, billed, allowed, insurerPaid, patientResponsibility, status})
- (:DenialReason {name})

## Relationships
- (Doctor)-[:WORKS_IN]->(Department)
- (Patient)-[:COVERED_BY]->(Payer)
- (Patient)-[:HAS_CLAIM]->(Claim)
- (Claim)-[:BILLED_BY]->(Doctor)
- (Claim)-[:FOR_PROCEDURE]->(Procedure)
- (Claim)-[:DIAGNOSED_WITH]->(Diagnosis)
- (Claim)-[:SUBMITTED_TO]->(Payer)
- (Claim)-[:DENIED_FOR]->(DenialReason)
