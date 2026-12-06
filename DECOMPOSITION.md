# DECOMPOSITION — the task in named parts, before any code

**Task.** Given the shop, obtain an ordering policy by each of three routes (order-up-to sweep, value
iteration, Q-learning), score all three by one rule, see what changes when one condition of the shop
changes (a delivery fee), and recommend one route in writing.

Notation used below: `S = capacity + 1 = 11` stock levels (states `0..10`), `A = 11` order sizes (actions
`0..10`), `γ = 0.95`, `SEEDS = (0, …, 9)`. A *policy* is a table `π` of shape `(S, A)` whose rows are
probability distributions over legal orders (here always one-hot, i.e. deterministic).

## 1. The subproblems

I split the task into seven subproblems. Four (S0, S4, S5, S6) are shared infrastructure that every route
must go through in the same way; three (S1, S2, S3) are the routes themselves, and each one is a black box
that turns *what that route is allowed to know* into *a policy*.

| # | Name | What it does (one or two sentences) |
|---|---|---|
| S0 | **Shop definition** | Fixes the shop as data: capacity, prices, costs, demand distribution, start stock, horizon, delivery fee `K`. It also derives the two views of the shop the routes are allowed to see: a *simulator* (`reset`/`step`, one sampled day at a time) and a *model* (the transition table `P` and expected rewards `R`), plus the legality mask (which orders fit on the shelf). |
| S1 | **Route A: order-up-to sweep** | Simulates every order-up-to level `0..10` for a number of 100-day episodes, estimates each level's mean discounted return, and returns the level with the best estimate as a policy. Uses only the simulator. |
| S2 | **Route B: value iteration** | Repeats the Bellman optimality backup `Q(s,a) = R(s,a) + γ Σ P(s'|s,a) V(s')`, `V(s) = max_legal Q(s,a)` until `V` stops moving, and returns the greedy policy of the final `Q`. Uses only the model. *My code:* the backup. |
| S3 | **Route C: Q-learning** | Lives in the simulator one day at a time, chooses orders ε-greedily among legal orders, and after each day moves one entry `Q(s,a)` towards `r + γ max_a' Q(s',a')` with a decaying step size. Returns the greedy policy of the learned table. Uses only sampled days. *My code:* the ε-greedy choice and the update. |
| S4 | **Scoring (the one rule)** | Given any policy and the shop, returns its *exact* expected discounted return from start stock 5 in the endless shop (policy evaluation by solving the linear system), and the optimum, so that regret = optimum − score. It is the only judge; no route scores itself. |
| S5 | **Experiment design and running** | Decides the conditions and runs the routes under them: same shop, same γ, same ten seeds for the two random routes, (a) on the lecture shop (`K = 0`), (b) on one shop with a chosen fee `K > 0`, (c) a budget sweep in which Q-learning and the sweep get the same number of days (1,000 … 100,000). Collects score, regret, spread over seeds and costs (days, backups, seconds) into tables and `results.json`. |
| S6 | **Decision and justification** | Turns the tables into a recommendation: which route, for which manager (what they know, what a day costs them), the conditions that reverse the choice, and what the comparison cannot settle. Output is `JUSTIFICATION.md`. |

**Completeness and no overlap.** A reader can check the set against the sentence of the task: *"obtain a
policy by each of three routes"* → S1, S2, S3 (one each); *"given the shop"* → S0; *"score all three by one
rule"* → S4; *"see what changes when one condition changes"* → S5; *"recommend one route in writing"* → S6.
Every verb of the task maps to exactly one subproblem, and the boundaries are drawn at hand-over points that
carry a single kind of object (a shop, a policy, a number, a table), so nothing is computed twice. In
particular, the routes never compute their own score (S4 does), and S5 never changes how a route works, only
which inputs it gets.

**Could the set be smaller?** One could merge S4 into each route (every route already estimates a value).
I keep S4 separate on purpose: the sweep's own estimate is a noisy Monte-Carlo mean over 100-day episodes and
Q-learning's own `max Q` is a biased estimate, so if each route reported its own number the comparison would
mix three different yardsticks. One could also merge S5 and S6, but S5 produces numbers and S6 produces an
argument; keeping them apart forces every claim in S6 to point at a number S5 printed. I also keep S0
separate from the routes because the *difference in what each route may see* (simulator vs model) is the
whole point of the comparison; that difference must be decided once, in S0, not inside each route.

## 2. Inputs, outputs and data flow

| # | Inputs (name: type, shape) | Outputs (name: type, shape) | On bad input / unusable result |
|---|---|---|---|
| S0 | `ShopParams` fields: ints `capacity, price, unit_cost, holding_cost, shortage_cost, start_stock, horizon, order_fixed_cost`; `demand_probs: tuple[float]` (length 7) | `env`: simulator with `reset(seed) → s` and `step(a) → (s', r, terminated, truncated)`; `p_next: float[A, S, S]`; `reward: float[S, A]`; `mask: bool[S, A]` | Rejects negative prices/costs, start stock outside `0..capacity`, demand probabilities that do not sum to 1 (raise `ValueError`). |
| S1 | `env` (via S0), `γ: float`, `n_episodes: int`, `seed: int` | `policy: float[S, A]` (order-up-to level `L*`), `env_steps = 11 · n_episodes · 100`, chosen level `L*` | Can never return an illegal policy (order-up-to never overfills). With too few episodes it may pick a wrong level; that is reported through the score, not hidden. |
| S2 | `p_next: float[A,S,S]`, `reward: float[S,A]`, `mask: bool[S,A]`, `γ < 1`, `tol = 1e-6`, `max_sweeps` | `V: float[S]`, `Q: float[S,A]`, greedy `policy: float[S,A]`, number of sweeps, `backups = sweeps · mask.sum()`, `env_steps = 0` | The backup must return shape `(S, A)` with finite values on legal actions (else `ValueError`); if `V` still moves after `max_sweeps` → `RuntimeError` (no policy is returned rather than an unconverged one). Values on illegal actions are ignored by masking. |
| S3 | `env`, `mask`, `γ`, `n_steps: int` (days), `seed: int`, `alpha = 0.5`, `half_life = 50`, `epsilon = 0.2` | `Q: float[S,A]` (`-inf` on illegal actions), greedy `policy: float[S,A]`, `env_steps = backups = n_steps` | The choice may only return legal orders (illegal Q entries are `-inf` and random draws come from the legal set); the update may only change `Q[s,a]`. A policy that is bad because of too few days is still legal and is scored honestly by S4. |
| S4 | `policy: float[S,A]`, shop (`p_next, reward` via S0), `γ < 1` | `score: float` (tenge, from start stock 5); `optimum = score(π_VI)`; `regret = optimum − score ≥ 0` | Rejects `γ ≥ 1` (endless sum does not converge). A negative regret would mean S2 is wrong, so it is a self-check of S2. |
| S5 | the three route functions, S4, `SEEDS`, `γ`, fees `{0, K}`, budgets `(1000, 3000, 10000, 30000, 100000)` | comparison tables (mean / sd / min / max of score and regret per route; days, backups, sec/run), budget table, `results.json` | Lists anything missing (unchecked functions, `K ≤ 0`, missing budgets) instead of writing a partial file silently. |
| S6 | tables and `results.json` from S5; the principles behind S1–S3 | `JUSTIFICATION.md` | Any number not printed by S5 is not allowed in it. |

**Data flow (in the order one could implement it):**

1. `ShopParams(K)` → **S0** → `env`, `(p_next, reward)`, `mask`.
2. `env` → **S1** → `π_sweep`; `env` + `mask` → **S3** → `π_Q`; `(p_next, reward, mask)` → **S2** → `π_VI`.
3. `π_VI` → **S4** → `optimum`; each of `π_sweep`, `π_Q`, `π_VI` → **S4** → `score` → `regret = optimum − score`.
4. **S5** repeats steps 1–3 for each seed (S1, S3), each shop (`K = 0`, `K > 0`) and each day budget (S1, S3),
   and aggregates into tables and `results.json`.
5. tables → **S6** → recommendation.

```
            ┌─────────── simulator ───────────┐
ShopParams → S0 ──────── model (P, R) ──┐      │
            │                           ▼      ▼
            │                 S2 VI   S1 sweep  S3 Q-learning
            │                   │        │         │
            │                   └─ policy (S×A) ───┘
            └── model ──────────────► S4 score ──► regret
                                        │
                            S5 tables, results.json ──► S6 JUSTIFICATION.md
```

Each route can be implemented from this description alone: its contract is "given *only* these inputs,
return a legal `(S, A)` policy", plus its cost counters. None of them needs to know about the others or about
how it will be scored.

## 3. Constraints, assumptions and the reason for the split

**Constraints, by subproblem.**

- *S1 (sweep)* may use the simulator only, never `P` or `R`, and may only search the order-up-to family, so
  it can be no better than the best order-up-to rule.
- *S2 (VI)* may use `P` and `R` only and no simulated days (`env_steps = 0`); it needs `γ < 1` for the
  backup to be a contraction and therefore to converge.
- *S3 (Q-learning)* may use sampled days only; it must never read `P` or `R`; it must keep illegal orders
  impossible; at the 100-day calendar cut it must still bootstrap (truncation, not termination).
- *All routes* must be held to the same shop, the same `γ = 0.95`, the same scoring rule (S4) and the same
  ten seeds; the only thing allowed to differ between them is the route (and, in the budget experiment, the
  number of days, which is then set equal for S1 and S3 on purpose).
- *S4* must be exact (no sampling noise), otherwise a small difference between routes could be noise of the
  judge rather than of the route.
- *S6*: every number must be one the notebook printed.

**Assumptions, and where each matters.**

- A1 (S0, S2, S4): the shop is a *stationary Markov* process: tomorrow's stock depends only on today's stock,
  today's order and an i.i.d. demand from a fixed distribution. This is what makes `P` well defined, makes
  VI optimal and makes the exact score meaningful.
- A2 (S2): the model `P, R` is *known and correct*. In a real shop it would have to be estimated.
- A3 (S1, S3): days can be simulated cheaply; 100,000 days is ~274 years of a real shop, so this assumption
  only holds for a simulator.
- A4 (S3): the step-size schedule (`α₀ = 0.5`, half-life 50) and `ε = 0.2` are reasonable; I do not tune them.
- A5 (S4, S5): the manager's objective is the discounted expected profit with `γ = 0.95` from start stock 5;
  risk (variance of profit) is not part of the score.
- A6 (S5): ten seeds are enough to see whether a difference between routes is larger than the run-to-run spread.

**Why this split.** The boundaries follow *information*: S0 decides what can be known about the shop, each
route consumes exactly one kind of information (simulator / model / experience) and emits exactly one kind
of object (a policy), and a single judge (S4) turns any policy into a number. This makes the comparison fair
by construction: a route cannot gain by grading itself, and swapping one route for another touches nothing
else.

**Alternative split considered and rejected: by algorithmic phase**: "(1) build a model, (2) evaluate
policies, (3) improve policies, (4) report". Under that split value iteration and the sweep would share an
"evaluation" part and Q-learning would be cut across evaluation and improvement, because it does both in one
update. I rejected it because (a) it hides the very thing being compared, what each route is *allowed to
know*: a shared "build a model" step would tempt one to give the model to routes that should not have it;
(b) Q-learning does not decompose into separate evaluation and improvement phases, so its boundary would be
artificial; and (c) it would put the scoring inside the algorithms, so each route would be graded by its own
estimate. A second rejected alternative was one subproblem per experiment (lecture shop / fee shop / budgets),
which duplicates every route three times.

**The assumption that would hurt most if wrong: A1 + A2 together, i.e. that the shop is a known,
stationary Markov process.** If demand drifts or depends on things not in the state, `P` is wrong, value
iteration's "exact optimum" is optimal for the wrong shop, the score S4 computes is no longer the profit the
manager actually gets, and regret stops being a fair yardstick for every route at once.
