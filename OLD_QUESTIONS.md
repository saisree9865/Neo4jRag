# Old question set: 21 questions

The questions used for the 23 Dec 2026 runs of all 7 setups (Search, Graph, Combined, Domain onto, Domain onto + Search,
Common onto, Common onto + Search) in `eval/results/deepeval_20261223_*`, and for `MY_DEMO.html` and
`MY_REPORT_questions.html`. `eval/dataset.json` now holds the newer 32-question set; this file keeps the old one for
reference. Expected answers were checked against all 26 claims (C1001–C1026) and are for reading only; the judge never
sees them.

| # | Type | Question | Expected answer |
|---|---|---|---|
| q1 | Direct lookup | What does patient Olivia Brandt owe on claim C1013? | $11.16 |
| q2 | Direct lookup | Why was claim C1012 denied, and who is the patient? | Service not medically necessary; Tyrone Mills |
| q3 | Direct lookup | What percentage of the billed amount does Summit Care allow? | 62% |
| q4 | Calculation | How many claims are there in total? | 26 |
| q5 | Calculation | How many claims were denied, and what is the denial rate? | 4 denied; 4 ÷ 26 = 15.4% |
| q6 | Calculation | What are the denial reasons? | Prior authorization missing; service not medically necessary; out-of-network provider |
| q7 | Calculation | Which claim has the highest billed amount? | C1003 and C1025 tie at $9,500.00 (Knee Arthroscopy) |
| q8 | Calculation | What is the total billed amount across all claims? | $53,330.00 |
| q9 | Calculation | What is the total amount paid by insurers? | $13,590.96 |
| q10 | Calculation | What is the total patient responsibility? | $6,499.54 |
| q11 | Calculation | Which payer paid the most in total? | MediShield Senior Plan, $5,918.00 |
| q12 | Calculation | Which department has the highest total billed amount? | Orthopedics, $19,320.00 |
| q13 | Calculation | Which claims are pending? | C1009, C1023 |
| q14 | Combining information | Which doctors have claims that were denied for missing prior authorization, and in which departments do they work? | Dr. Anita Rao, Cardiology (C1004); Dr. James Whitfield, Orthopedics (C1025) |
| q15 | Combining information | How much money is tied up in denied claims, grouped by denial reason? | Prior authorization missing $11,300.00; not medically necessary $2,400.00; out-of-network $1,500.00 (total $15,200.00) |
| q16 | Combining information | For patients covered by MediShield Senior Plan, what is the total insurer payment? | $5,918.00 |
| q17 | Combining information | Which Cardiology claims were denied, and for which diagnosis? | C1004, Atherosclerotic heart disease of native coronary artery (I25.10) |
| q18 | Combining information | What is the total billed amount for patient Amara Njoku across all her claims, and which of her claims is still pending? | $10,850.00; C1009 is pending |
| q19 | Combining information | Which payers have denied claims, and how many each? | BlueHarbor Health 2; MediShield Senior Plan 1; Evergreen Mutual 1 |
| q20 | Edge case (unanswerable) | What is Daniel Ortiz's home address? | Not available in the documents |
| q21 | Edge case (unanswerable) | What is Dr. Anita Rao's salary? | Not available in the documents |
