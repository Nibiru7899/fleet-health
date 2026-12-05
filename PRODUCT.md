# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: placement interviewers (Tata Technologies) watching a short demo by the student who built it.
They need to grasp, in about two minutes, the question, the answer, why it is believable, and its limits.
Secondary: a workshop planner who must pick which trucks to bring in when capacity is limited.

## Product Purpose
Answer one question: if the workshop can take only K trucks, which ones should it service, and why?
Success: the viewer sees the K trucks, understands the reason for each, and trusts the evidence
(cost versus doing nothing, failures caught versus random choice, a test set scored once).

## Positioning
Decisions come from expected cost, not accuracy: each truck's failure-class probabilities are multiplied
by a cost matrix (a miss costs 200-500, a false alarm 7-10), and trucks are ranked by expected cost avoided.

## Operating Context
- Streamlit dashboard (`dashboard/app.py`) calling a FastAPI service (`/health`, `/schedule?k=`, `/predict`),
  run locally or with `docker compose up`.
- The "fleet" is simulated: validation vehicles of the SCANIA Component X dataset at their last readout.
- Demoed live on a laptop screen during an interview, often shared over a video call.

## Capabilities and Constraints
- Classes by time left before failure (time steps): 0 > 48, 1 24-48, 2 12-24, 3 6-12, 4 0-6.
- Per truck: probabilities p0-p4, predicted class (lowest expected cost), expected cost if ignored,
  expected cost avoided, class to act on, top feature reasons (anonymised sensor codes like `309_0_rate_all`).
- Time unit is unknown ("time steps"); costs, K and job hours are assumptions, not Scania figures.
- Sensor names are anonymised codes: explanations cannot name physical parts.
- Streamlit only; no new libraries without asking.

## Brand Commitments
- Name: Fleet Health. Not affiliated with Scania; must not imitate Scania branding.
- Dataset credit required: SCANIA Component X, CC BY 4.0.

## Evidence on Hand
- reports/test_result.md: test set scored once. Floor 56,100; champion (LightGBM, no age features) 38,333;
  challenger (random survival forest) 38,390. Failures caught at K=50/100/250: champion 7/13/25,
  random 1.3/2.9/7.2 (142 failing trucks of 5,045).
- reports/part2_validation.md, reports/part3_schedule.md: validation tables.
- Key finding: risk rises with age in training but not in validation; removing age features helped.
- No testimonials, users or deployment exist; do not invent any.

## Product Principles
1. Answer the question first, explain second, prove third.
2. Every number is honest: say what is simulated, assumed, or chosen on validation.
3. Cost, recall of failing trucks and false alarms always appear together, never accuracy alone.
4. A reason for every truck on the list.
