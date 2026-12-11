# Incorrect responses - tfidf (threshold 0.50)

| Query | Type | Expected | Best match (score) | Outcome |
|---|---|---|---|---|
| Which degrees can I pursue at this college? | paraphrase | ACA-01 | ACA-01 What programs does the university offer? (0.48) | false fallback |
| What is the procedure to get admitted? | paraphrase | ADM-01 | ADM-01 How can I apply for admission? (0.49) | false fallback |
| Are there any bursaries for students? | paraphrase | SCH-01 | CMP-02 How do I apply for student accommodation? (0.34) | false fallback |
| How do I request a scholarship? | paraphrase | SCH-02 | SCH-02 How can I apply for a scholarship? (0.48) | false fallback |
| Can I live in a hostel on campus? | paraphrase | CMP-01 | CMP-02 How do I apply for student accommodation? (0.44) | false fallback |
| Which firms hire students from the college? | paraphrase | PLC-02 | PLC-02 What companies usually recruit students from this college? (0.50) | false fallback |
| What salary do students usually get in placements? | paraphrase | PLC-03 | PLC-02 What companies usually recruit students from this college? (0.54) | wrong answer |
| Where do I download my admit card for the exam? | paraphrase | EXM-02 | ADM-08 Is there an entrance exam for admission? (0.35) | false fallback |
| How many classes must I attend to be allowed in exams? | paraphrase | ACA-05 | EXM-08 Is the use of calculators allowed in the exam hall? (0.43) | false fallback |
| What is the process to get my answer sheet rechecked? | paraphrase | EXM-04 | EXM-04 How do I apply for revaluation of my answer paper? (0.28) | false fallback |
| Does the college have a place to work out? | paraphrase | CMP-10 | ACA-01 What programs does the university offer? (0.56) | wrong answer |
| What is the time the library opens and closes? | paraphrase | CMP-08 | CMP-07 Is there a campus library? (0.34) | false fallback |
| Is there a doctor available in college? | paraphrase | CMP-13 | CMP-13 Is there a medical centre on campus? (0.33) | false fallback |
| Do you provide coaching for interviews? | paraphrase | PLC-05 | ACA-03 Does the university provide online courses? (0.25) | false fallback |
| Is there a quota of seats for reserved categories? | paraphrase | ADM-11 | ADM-11 Is there a reservation quota for admission? (0.47) | false fallback |
| What marks do I need to pass a subject? | paraphrase | EXM-03 | EXM-06 When are the results announced? (0.29) | false fallback |
| Can a student receive two scholarships together? | paraphrase | SCH-08 | SCH-06 Is there a scholarship for girl students? (0.46) | false fallback |
| Wat scholarshps do you offer | spelling | SCH-01 | ACA-01 What programs does the university offer? (0.31) | false fallback |
| what companys visit for placments | spelling | PLC-02 | PLC-02 What companies usually recruit students from this college? (0.45) | false fallback |
| hostal facility availble? | spelling | CMP-01 | CMP-03 What facilities are available on campus? (0.81) | wrong answer |
| is there a gim in campus | spelling | CMP-10 | CMP-07 Is there a campus library? (0.44) | false fallback |
| is thre wifi on campas | spelling | CMP-11 | CMP-07 Is there a campus library? (0.44) | false fallback |
| tell me about scholarships | ambiguous | SCH-01/SCH-02/SCH-03 | SCH-02 How can I apply for a scholarship? (0.48) | false fallback |
| what about placements | ambiguous | PLC-02/PLC-03/PLC-04/PLC-09 | PLC-08 How can I register with the placement cell? (0.36) | false fallback |
| hostel | ambiguous | CMP-01/CMP-02 | CMP-02 How do I apply for student accommodation? (0.48) | false fallback |
| admission | ambiguous | ADM-01/ADM-02/ADM-03 | ADM-01 How can I apply for admission? (0.49) | false fallback |
| exam | ambiguous | EXM-01/EXM-02/EXM-07 | ADM-08 Is there an entrance exam for admission? (0.36) | false fallback |
