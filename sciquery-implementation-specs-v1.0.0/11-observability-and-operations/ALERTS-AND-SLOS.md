# Alerts and service-level objectives

## Alerts

| Alert | Trigger starting point | Severity/action |
|---|---|---|
| API not ready | 3 consecutive checks | critical for active demo; inspect dependencies |
| search p95 breach | >1 s for 15 min on fast profile with sufficient volume | warning; stage latency diagnosis |
| search error ratio | >2% for 5 min | critical |
| queue oldest age | >10 min ingestion or >2 min synthesis during expected operation | warning |
| job failure ratio | >10% in 15 min by stage | warning/critical depending stage |
| arXiv throttle violation | any interval < configured minimum or concurrent request >1 | critical; stop source worker |
| disk pressure | >80% warning, >90% critical | pause ingestion/cleanup |
| outbox/projection lag | >15 min or threshold events | warning; search declares stale projection |
| DB connections | >80% pool/limit | warning |
| model OOM | repeated after batch reduction | critical for model queue |
| GROBID errors | >20% rolling | warning/open breaker |
| agent auth unavailable | provider enabled and health fails | warning; search unaffected |
| agent permission attempt | any during synthesis | security warning; repeated = terminate/open breaker |
| unsupported-claim rate | release evaluation >10% | release blocking |
| restore verification overdue | no successful exercise in release cycle | release blocking |

Thresholds are calibrated to the actual host; the values above are initial policy.

## Availability statement

The capstone has no production uptime SLA. Readiness, latency, and error objectives are measured during controlled runs and demonstration windows. The system prioritizes honest degradation over simulated “availability” that returns incomplete results without diagnostics.
