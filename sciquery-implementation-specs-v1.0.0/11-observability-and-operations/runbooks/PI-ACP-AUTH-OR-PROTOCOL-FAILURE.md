# Runbook: Pi/ACP authentication or protocol failure

1. Confirm search remains healthy; communicate that only synthesis is affected.
2. Check gateway health and redacted child exit/protocol status.
3. If authentication is required, stop gateway and run Pi interactively as the operator; complete `/login`; do not copy tokens.
4. Test one direct Pi prompt in the empty sandbox directory.
5. Run `pi-acp` compatibility smoke test and verify Node/Pi/adapter versions.
6. If protocol changed, keep live provider disabled; use fake provider for non-LLM demo/tests; update contract fixtures and adapter in a branch.
7. If quota/rate limit applies, honor wait time and avoid retry storms.
8. Restart gateway, run unauthorized/authenticated health tests, then one bounded synthesis fixture.
9. Confirm no unexpected tool requests and no sensitive log output.
10. Record compatibility matrix/update ADR before final evaluation reruns.
