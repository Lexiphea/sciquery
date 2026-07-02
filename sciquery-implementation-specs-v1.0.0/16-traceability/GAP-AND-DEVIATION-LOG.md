# Gap and deviation log

| ID | Gap/deviation | Reason | Impact | Treatment |
|---|---|---|---|---|
| D-001 | under-one-second end-to-end synthesis changed to search-only | user decision and provider latency reality | abstract wording differs | report as clarified requirement; separate synthesis target |
| D-002 | initial source narrowed to arXiv | user decision | less external citation resolution/coverage | preserve unresolved references and source-adapter extension point |
| D-003 | fixed 5K/100K corpus promise replaced by progressive gates | user uncertainty/resources/source limits | final corpus may be smaller | report achieved gate and synthetic scale separately |
| D-004 | capstone modular monolith instead of production microservices | user decision/one developer feasibility | fewer independent deployments | strong module/port boundaries retain evolution path |
| D-005 | minimal UI added despite API-first scope | user selected API plus evaluation interface | small extra scope | keep UI static/minimal; no advanced graph visualization |
| D-006 | TREC-COVID demoted to diagnostic | out-of-domain for CS/ML/AI | proposal benchmark weighting changes | SciFact + in-domain arXiv set primary |
| D-007 | three raters not hard-required | availability unknown and proposal conflict | lower subjective-evaluation power possible | two minimum with overlap; three preferred; report agreement/limits |
| D-008 | Pi/ACP subscription local-only | security/auth/product boundary | cannot be public SaaS generation backend | provider port and future programmatic adapter |
| D-009 | PostgreSQL canonical graph fallback plus optional Neo4j | capstone feasibility and consistency | Neo4j not required for all dev runs | full profile uses Neo4j for graph comparison |
| D-010 | OpenSearch optional in dev but required for formal BM25 full-profile baseline | resource burden | core dev sparse behavior differs | immutable full-profile evaluation documents difference |
