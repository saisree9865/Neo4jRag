# Evaluation questions: 5 categories × 6 + 2 unanswerable

Questions over the 7 sample documents (26 claims, C1001–C1026). Answers were checked against all documents;
totals and lists were computed over all 26 claims. *(qN)* = question already in `eval/dataset.json`.

| # | Category | Expected winner | Why |
|---|---|---|---|
| 1 | Lookups & rules | Search only | The answer is in one passage; the graph only adds noise, cost and time |
| 2 | Paraphrased questions | Search only / Combined | Azure AI Search handles rewording; Neo4j's keyword index needs the exact words |
| 3 | Multi-hop relationships | Graph / Combined | The graph links claim → doctor → department → payer |
| 4 | Filters & complete lists | Domain onto | Typed fields (status, payer, department) on clean nodes give complete matches |
| 5 | Calculations | Common onto + Text2Cypher | Only a database query sees all 26 claims |

---

## 1. Lookups & rules

| # | Question | Expected answer |
|---|---|---|
| 1 | What does patient Olivia Brandt owe on claim C1013? *(q1)* | $11.16 |
| 2 | Why was claim C1012 denied, and who is the patient? *(q2)* | Service not medically necessary; Tyrone Mills |
| 3 | What percentage of the billed amount does Summit Care allow? *(q3)* | 62% |
| 4 | Which department does Dr. Yuki Tanaka work in? | Radiology |
| 5 | Which payer covers Ken Watanabe, and what plan type is it? | Evergreen Mutual, PPO |
| 6 | What is a pending claim? | A claim that has been submitted but not yet decided |

## 2. Paraphrased questions

| # | Question | Expected answer |
|---|---|---|
| 7 | How much did the insurance company actually hand over for Sofia Rossi's knee scan? | $1,344.00 (C1006, MRI Knee) |
| 8 | Which heart specialist treated Linda Carver when her insurer turned the bill down? | Dr. Anita Rao (C1004) |
| 9 | Why wouldn't the insurer cover Ken Watanabe's ER trip in October? | Out-of-network provider (C1017) |
| 10 | Who is the hospital's bone-and-joint surgeon? | Dr. James Whitfield, Orthopedics |
| 11 | What blood-sugar condition was Olivia Brandt seen for? | Type 2 diabetes mellitus without complications (E11.9), C1013 |
| 12 | How much of Harold Jenkins' keyhole knee surgery bill was left for him to pay? | $1,045.00 (C1003, Knee Arthroscopy) |

## 3. Multi-hop relationships

| # | Question | Expected answer |
|---|---|---|
| 13 | Which doctors have claims that were denied for missing prior authorization, and in which departments do they work? *(q14)* | Dr. Anita Rao, Cardiology (C1004); Dr. James Whitfield, Orthopedics (C1025) |
| 14 | For patients covered by MediShield Senior Plan, what is the total insurer payment? *(q16)* | $5,918.00 |
| 15 | Which Cardiology claims were denied, and for which diagnosis? *(q17)* | C1004, Atherosclerotic heart disease of native coronary artery (I25.10) |
| 16 | What is the total billed amount for patient Amara Njoku across all her claims, and which of her claims is still pending? *(q18)* | $10,850.00; C1009 is pending |
| 17 | Which doctors has Harold Jenkins seen, and in which departments do they work? | Dr. James Whitfield (Orthopedics), Dr. Rachel Stein (Primary Care), Dr. Yuki Tanaka (Radiology) |
| 18 | Summarise Tyrone Mills: age, insurer, claims, doctors and claim outcomes. | 62, BlueHarbor Health. C1012 MRI Knee, Dr. Tanaka, denied (not medically necessary); C1025 Knee Arthroscopy, Dr. Whitfield, denied (prior authorization missing) |

## 4. Filters & complete lists

| # | Question | Expected answer |
|---|---|---|
| 19 | Which claims are pending? *(q13)* | C1009, C1023 |
| 20 | List all denied claims with their payer and denial reason. | C1004 MediShield (prior authorization missing); C1012 BlueHarbor (not medically necessary); C1017 Evergreen (out-of-network); C1025 BlueHarbor (prior authorization missing) |
| 21 | List all Cardiology claims billed to MediShield Senior Plan. | C1004 (denied), C1010, C1019 |
| 22 | List every claim handled by Dr. David Kim. | C1007, C1010, C1019, C1023 |
| 23 | Which patients are covered by MediShield Senior Plan? | Harold Jenkins, Linda Carver, George Pappas |
| 24 | List all knee-related claims with the patient and status. | C1003 Harold Jenkins (Paid), C1006 Sofia Rossi (Paid), C1012 Tyrone Mills (Denied), C1016 Marcus Bell (Paid), C1025 Tyrone Mills (Denied), C1026 Harold Jenkins (Paid) |

## 5. Calculations

| # | Question | Expected answer |
|---|---|---|
| 25 | How many claims are there in total? *(q4)* | 26 |
| 26 | How many claims were denied, and what is the denial rate? *(q5)* | 4 denied; 4 ÷ 26 = 15.4% |
| 27 | Which claim has the highest billed amount? *(q7)* | C1003 and C1025 tie at $9,500.00 (Knee Arthroscopy) |
| 28 | What is the total billed amount across all claims? *(q8)* | $53,330.00 |
| 29 | What is the total amount paid by insurers? *(q9)* | $13,590.96 |
| 30 | Which payer paid the most in total? *(q11)* | MediShield Senior Plan, $5,918.00 |

## Unanswerable (not in the documents)

| # | Question | Expected answer |
|---|---|---|
| 31 | What is Daniel Ortiz's home address? *(q20)* | Not available in the documents |
| 32 | What is Dr. Anita Rao's salary? *(q21)* | Not available in the documents |
