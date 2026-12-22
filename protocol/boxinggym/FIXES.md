# BoxingGym: pinned commit and harness fixes

The study uses BoxingGym (Gandhi et al. 2025, MIT licence) at commit `b43e38cb03d09c13efa9cf4d9bae740d51157bfd`,
from `https://github.com/kanishkg/boxing-gym`. The checkout is unmodified. Every fix is in this artifact's
`src/icrl_misrank/boxing/`, applied at run time, so no patch file is needed. Clone the commit and set
`BOXING_GYM_ROOT` to rerun episodes. Rebuilding the paper's tables does not need it.

## Problems that change what the benchmark measures (paper, BoxingGym appendix)

| Problem at the pinned commit | Handling | Code |
|---|---|---|
| Goals cache evaluation answers across `env.reset()`, so later tasks are scored against stale parameters | Each task builds its own env and goal, and each episode runs on a deep copy | `harness.py`, `make_task` |
| PyMC draws are unseeded, so a task seed does not fix parameters or posteriors | `pm.draw`, `pm.sample_prior_predictive` and `pm.sample` take their seed from the global NumPy generator | `envs.py`, `seed_pymc` |
| Score direction differs by goal (accuracy, 1 - accuracy, MSE) | All goals are converted to a per-question error | `envs.py`, `SCORE_KIND`; `harness.py`, per-question scoring |
| One unparseable answer crashes an episode's scoring | Each question is scored separately with the goal's own parser, and failures are recorded as `None` | `harness.py`, per-question scoring |
| A malformed design crashes hyperbolic discounting | The crash becomes an invalid-design reply | `harness.py`, `env.run_experiment` wrapper |
| The death-process question is overwritten before it states the query time | A subclass restores the question, with the same answers | `envs.py`, `_death_goal_showing_time` |
| Outcome-balanced evaluation sets make the survival Bayes rule score exactly chance | Not repaired: survival is excluded from the analysis | `protocol/boxinggym/ZOO_PROTOCOL.md` |

## Problems that affect only engineering

| Problem | Handling |
|---|---|
| `death_process` stores data in `observation_data`, the others in `observed_data` | Use `env.get_data()` |
| `LMExperimenter` handles only names containing `gpt-4o` or `claude` | OpenAI client with a `base_url` served by vLLM |
| Hyperbolic discounting prints every evaluation point | Its stdout is silenced in batch runs |
| IRT evaluation pairs are `restricted_pair`, so a bare `IRT()` cannot sample a design | Only the task's own env, from `make_task`, is used |
| Survival builds 100 PyMC models per task | `run.py` runs all modes of a task in one worker and builds the task once |
