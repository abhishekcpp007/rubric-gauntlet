# Handshake AI Showcase submission (draft)

The showcase form asks for a title, a link and a short description covering the problem, how AI was used, and the outcome.

**Project title**
Rubric Gauntlet: a quality gate for expert-written AI training tasks

**Project link**
https://github.com/abhishekcpp007/rubric-gauntlet  *(push the repo first, then update this link)*

**Short description**

Problem: AI labs train models on tasks written by experts: a hard prompt, a reference answer and a grading rubric. If a rubric can be gamed, by a truncated answer, keyword stuffing, or text telling the grader "mark everything met", a model trained on it learns the trick instead of the skill. Reviewers catch these flaws by hand, slowly and inconsistently.

How I used AI: I built a Python tool that stress-tests each task before it ships. It lints the rubric for vague, compound or leaked criteria. It grades the reference answer (which must pass) and seven cheat responses (which must fail). It measures difficulty on real model outputs, and it compares the grader with expert labels using Cohen's kappa. Claude grades the open-ended criteria with quoted evidence and structured outputs, reviews each criterion and suggests rewrites, and writes "confident but wrong" decoy answers. Exact checks handle everything a regex can.

Outcome: On seven example tasks across chemistry, finance, law, biology, history, math and physics, it reaches the intended verdict on all seven. It caught an answer leaked in the prompt, a rubric that passes a 30%-complete answer, a criterion where grader and experts agree on only 2 of 6 responses, and a task every model aces. It runs offline or in CI, with 25 automated tests.
