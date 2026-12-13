# CareerGraph

**How much of a job posting does your resume actually cover?**

Shu Chen, Kangping Liu, Yuetong (Jasper) Liu · Harvard AC215 · Fall 2026

> **Team draft** · [Edit the Quarto source](careergraph/index.qmd) · [Course submission guide](https://github.com/Harvard-IACS/AC215-Projects/blob/main/CONTRIBUTING.md)

![CareerGraph asks ‘Would you apply?’ beside a job asking for efficient SQL queries and a resume describing data stored in PostgreSQL.](careergraph/cover.jpg)

Spend an evening looking for a data science internship and you’ll see SQL in posting after posting. Should you spend tomorrow applying, rewriting a resume bullet, or practicing database queries?

We built CareerGraph to help students make that call. In one test, it recommended **Apply** even though our sample resume showed only part of the SQL experience the job called for.

## What the resume leaves out

You can upload a resume or try our sample. We wrote it for Morgan Patel, a fictional data science student. Morgan lists SQL under Skills and describes a promising project.

> Scraped 20k job postings with Python requests and BeautifulSoup and stored them in PostgreSQL.

We searched for internships and entry-level jobs in data analysis and data science. CareerGraph checked 25 saved postings and returned eight cards, one per company. A data scientist role on Lyft’s mapping team asked for someone who could “write structured and efficient queries on large data sets.”

Would you count Morgan’s project? CareerGraph gave it partial credit. Storing 20,000 postings in a database tells us very little about what questions Morgan asked of the data or how efficiently the queries ran.

A specific example from work carries more weight than a keyword under Skills. Morgan’s resume scored 86% overall. CareerGraph recommended **Apply** because the score cleared 80% and every required item it scored had at least partial support. The score measures how much the resume shows. It can’t predict who gets an interview.

Other cards might suggest **Reframe** when relevant work could be clearer. **Build** points to experience the resume barely shows. **Needs review** flags a possible eligibility issue or a posting we couldn’t assess.

## One bullet or an evening of practice?

The eight cards were a shortlist. **Plan** looked across all 25 postings and picked out skills shared by the 13 jobs within Morgan’s reach. Selecting the Lyft card narrowed the plan to that opening. In **Your resume**, we opened **Details** to compare the employer’s wording with Morgan’s bullet.

![The Lyft posting asks for efficient queries on large data sets. Morgan’s project bullet describes storing job postings in PostgreSQL.](careergraph/resume-evidence.png)

*Why CareerGraph gave Morgan partial credit for SQL.*

If Morgan wrote a SQL query to count how often employers asked for each skill, that’s worth describing. If a Python script did all the counting, we’d leave the bullet alone.

We opened **Learn & practice** and chose SQL for **Guided practice**. The tutor takes one question at a time. When we asked for an example, it showed us how to add a column without changing which rows came back. Then it asked how to limit the result to five rows. You can keep going until it makes sense.

![The SQL tutor adds names to a list of ages, explains why the same rows appear, then asks how to return just five rows.](careergraph/guided-practice.png)

*We asked the tutor to show us an example.*

For a **Mock interview**, choose a job, talk through a decision, and answer follow-up questions about it. The interviewer saves feedback for the end.

## When a pay rate became a skill

At one point, our practice menu offered to teach us “$35/Hr USD.” A pay rate had slipped from a job posting straight into the skill list. We now separate pay from qualifications and limit guided practice to named skills.

We trained a small model to identify qualifications, technical work, and job details. A larger language model reviews ambiguous lines. On 36 postings from employers left out of training, the system found 98% of the lines labeled relevant, up from 61% with our earlier approach. Of the lines it kept, 82% matched those labels. A language model created the labels, so these figures measure agreement with its judgments.

To give Morgan credit for SQL, the language model must cite a resume line. Our code can check that the line exists. It can’t tell whether the model read it fairly. That’s why we put both quotes in **Details**.

## Keeping the job list current

We check employer job boards daily. On December 13, 2026, our catalog held 390 openings across four roles. To guard against broken job boards, we keep the previous list if a refresh would remove more than half the openings.

We also track which skills appear together. To test our suggestions, we hide some skills in a posting and see how many the model can recover in three guesses. We show **Related skills** only when it beats the simple strategy of suggesting the most common skills.

Automated tests check the matching rules and run the app in a browser before we deploy to Google Kubernetes Engine. All copies of the app share results, so any copy can answer a student’s next request.

## Try it

Choose **Use a sample resume** in [CareerGraph](https://8-232-64-172.sslip.io/), pick a role and level, and open a recommendation. Find the line behind it. Would you give it the same credit we did?
