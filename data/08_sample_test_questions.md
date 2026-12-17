# Sample Test Questions

All data is fictional. The expected answers are calculated from claims.csv.

## Simple questions

| # | Question | Expected answer |
|---|---|---|
| 1 | How many claims are there in total? | 26 |
| 2 | How many claims were denied, and what is the denial rate? | 4 denied, 15.4% |
| 3 | What are the denial reasons? | Out-of-network provider, Prior authorization missing, Service not medically necessary |
| 4 | Which claim has the highest billed amount? | C1003 (Knee Arthroscopy, $9,500.00) |
| 5 | What is the total billed amount across all claims? | $53,330.00 |
| 6 | What is the total amount paid by insurers? | $13,590.96 |
| 7 | What is the total patient responsibility? | $6,499.54 |
| 8 | Which payer paid the most in total? | MediShield Senior Plan ($5,918.00) |
| 9 | Which department has the highest total billed amount? | Orthopedics ($19,320.00) |
| 10 | Which claims are pending? | C1009, C1023 |
| 11 | What does patient Olivia Brandt owe on claim C1013? | $11.16 |
| 12 | Why was claim C1012 denied, and who is the patient? | Service not medically necessary; patient Tyrone Mills |

## Multi-hop and calculation questions

| # | Question | Expected answer |
|---|---|---|
| 13 | Which doctors have claims that were denied for missing prior authorization, and in which departments do they work? | Dr. Anita Rao (Cardiology), Dr. James Whitfield (Orthopedics) |
| 14 | How much money is tied up in denied claims, grouped by denial reason? | Out-of-network provider: $1,500.00; Prior authorization missing: $11,300.00; Service not medically necessary: $2,400.00 |
| 15 | For patients covered by MediShield Senior Plan, what is the total insurer payment? | $5,918.00 |
| 16 | Which Cardiology claims were denied, and for which diagnosis? | C1004 (Atherosclerotic heart disease of native coronary artery) |
| 17 | What is the total billed amount for patient Amara Njoku across all her claims, and which of her claims is still pending? | $10,850.00; pending: C1009 |
| 18 | Which payers have denied claims, and how many each? | BlueHarbor Health: 2; Evergreen Mutual: 1; MediShield Senior Plan: 1 |
