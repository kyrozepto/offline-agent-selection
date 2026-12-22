# Deviations from the locked BoxingGym replication protocol (REPLICATION_PROTOCOL.md)

No deviation from the protocol. The study ran on 2026-10-24 (lock `54b193486967`, committed in `b5081bd` at
03:43 UTC; the queue's lock check passed at 03:49 UTC, before any episode) and stopped for efficacy at look 1.

Note on the look records (reporting only, no effect on any decision): `look3.json` records `stopped_at:
"not_reached"`, the decision of look 2, rather than the look-1 efficacy stop, because `cmd_look` copies the previous
look's decision. Both later looks ran no episode.
