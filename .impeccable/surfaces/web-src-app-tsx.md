---
version: 1
slug: "web-src-app-tsx"
primary_target: "web/src/App.tsx"
related_targets: []
---

# Surface brief: Fleet Health board (web/)

Scope: the single-page React app served by the API at `/`. Visitor mode: Operate (interview demo first, workshop planner second).
Job: choose K, see which K trucks to bring in and why, then see the evidence and limits.
Constraints: real numbers only (API `/schedule`, `/summary`); simulated fleet and assumed costs stated on screen; no Scania branding.

## Direction contract
THESIS: the answer is a dispatch board with a capacity line. Refuses the default sidebar + stat-card grid + chart wall.
OWN-WORLD: cool enamel-white ground, black ink, a safety-yellow shell band used only for the question and the capacity marker; urgency is a red-orange ramp for classes 4 to 1, class 0 neutral grey. Archivo for all text, tabular figures; JetBrains Mono only for anonymised sensor codes.
STORY: the visitor reads the question, sets K, sees the list cut by the capacity line, opens a truck to see the cost arithmetic and reasons, then checks the test-set evidence and limits.
FIRST VIEWPORT: yellow band with name and top links (Board, Evidence, Method), the question as a sentence with an inline K stepper and slider, the K-specific outcome in one sentence; below, the ranked board table starting at rank 1 with time-left strips; capacity line visible after row K at small K.
FORM: workshop control board (user-pinned); donations: split-flap board (rows ranked, columns never move, state restyles a row without breaking the grid), airport wayfinding (one colour, one meaning). Seed key 07f99add.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
