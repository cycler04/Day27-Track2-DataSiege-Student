# Reflection (≤1 page)

**Which fault types were hardest to catch, and why?**

The hardest cases were the subtle AI-infra and lineage faults. Feature skew and embedding drift can sit close to the calibrated clean distribution, so a simple threshold can either miss them or over-alert on ordinary variance. Lineage anomalies are also tricky because some failures look like runtime issues while others are structural (missing upstream edges or orphaned outputs), so the detector needs to combine multiple signals instead of relying on one field.

**What would you change about your cost/coverage tradeoff, if you had another pass?**

I would keep the single-call-per-event strategy for the main run, but I would spend a bit more budget on lightweight persistence across nearby events, such as a short rolling baseline over recent batches. That would improve sensitivity to subtle drift without exploding cost, and it would make the detector less dependent on a single static threshold per pillar.
