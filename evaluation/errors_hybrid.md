# Incorrect responses - hybrid (threshold 0.45)

| Query | Type | Expected | Best match (score) | Outcome |
|---|---|---|---|---|
| Are there any bursaries for students? | paraphrase | SCH-01 | SCH-06 Is there a scholarship for girl students? (0.42) | false fallback |
| What salary do students usually get in placements? | paraphrase | PLC-03 | PLC-02 What companies usually recruit students from this college? (0.56) | wrong answer |
| How many classes must I attend to be allowed in exams? | paraphrase | ACA-05 | EXM-12 Does phones are allowed during exam (0.50) | wrong answer |
| hostal facility availble? | spelling | CMP-01 | CMP-03 What facilities are available on campus? (0.59) | wrong answer |
| hostel | ambiguous | CMP-01/CMP-02 | CMP-02 How do I apply for student accommodation? (0.43) | false fallback |
