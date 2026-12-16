# Historical source-1 control

This Run 2 comparison used the earlier direct planner at `c6d14f97`. Both
the array and native family samplers passed at depth 1 and tolerance `1e-4`.
The weighted direct residuals were 0.00058639435 against on-the-fly and
6.0464241 against pyResponse. The worst frozen-track segment L2 was
1.4323493e-5. The [measured record](row-01.jsonl) includes the complete
per-segment errors and exact-empty checks.

The catalogue-wide acceptance run uses `d0b8c137` and measures source 1
again. Its aggregate counts only results from that planner.
