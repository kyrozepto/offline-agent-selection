# Deviations from the locked DiscoveryWorld protocol

## 2026-11-15: code changed after the study was complete (no effect on its data or results)

All main-study episodes were collected, the picks frozen and committed (`214feb8`) and the test computed under lock
`d63d3beef788`. Afterwards, for the extension (`protocol/discoveryworld_ext/PROTOCOL.md`), `src/icrl_misrank/dw/agent.py`,
`src/icrl_misrank/dw/run.py` and `src/icrl_misrank/dw/serve.py` gained optional settings for a model that always reasons
(`reasoning_effort`, `reasoning_tokens`) and an offline filter (`--only-histories`). With the defaults, every request is
byte-identical to the main study's (`tests/test_dw_ext.py`). `scripts/dw_lock.py check` reports these three files as
changed; the main study is reproduced from tag `v2-main` (= `214feb8`), at which the check passes.
