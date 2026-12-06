# JUSTIFICATION — which route, and why

All numbers below were printed by my run of `lab07_three_routes.ipynb` and are also in `results.json`.
Unless said otherwise: γ = 0.95, score = exact expected discounted return from start stock 5 in the endless
shop (`score_policy`), ten seeds `0..9`, Q-learning with the default step rule
`alpha / (1 + n / 50)`, `alpha = 0.5`, `epsilon = 0.2` (I did not change them), sweep with 30 episodes
of 100 days per level (33,000 days). "Fee shop" means `order_fixed_cost = K = 200` tenge.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead `Q = R + γ · Σ_{s'} P[a, s, s'] V(s')`, computed as `p_next @ v` transposed, with orders that
do not fit set to `-inf`), `epsilon_greedy` (a random *legal* order with probability ε, otherwise the legal
order with the highest `Q`, ties to the smaller order) and `q_update` (moves `Q(s, a)` a step `α` towards
`r + γ max_{a' legal} Q(s', a')`, always bootstrapping, because the 100-day cut is truncation, not
termination). The shop, the drivers (`run_value_iteration`, `run_q_learning`, `run_order_up_to_sweep`), the
scoring and the comparison harness were supplied, and I used them unchanged.

**Checks.** Both checks passed: `check_bellman_backup: all three tests passed` and
`check_q_learning: all tests passed` (Part 2 and again in the last cell). The backup check tests that with
`v = 0` the lookahead equals `R`, with constant `v` it equals `R + γc` (rows of `P` sum to one, the sum is over
the *next* state), and for an uneven `v` it matches an average over the demand distribution computed from
`day_outcome` directly. The Q-learning check tests that ε = 0 picks the greedy legal order, ε = 1 never picks
an illegal order and spreads over legal ones, ε = 0.2 picks the greedy order 80–93 % of the time, and one
update gives the hand-computed 18.7 while changing no other entry. The checks do **not** test convergence
over many days, the step-size schedule, or the behaviour on the fee shop; that is shown only by the results
(e.g. value iteration's policy reproduces the best order-up-to level 4 on the lecture shop, and one
Q-learning run with seed 0 reached the same policy, regret 0.0).

**What was the same for all three routes.** One shop object per experiment (`SHOP`, then `SHOP_K`), one
`GAMMA = 0.95`, one scoring rule (`score_policy`, exact, no simulation noise) and one optimum (value iteration's
score) for computing regret; the sweep and Q-learning both ran on `SEEDS = (0, …, 9)`. All of it is visible in
cells 3, 12 and 17 (`compare_strategies(...)` gets the same shop, γ and seeds for every route).
**What was not the same:** the information and the budget. Value iteration read the table and used 0 days;
the sweep used 33,000 simulated days; Q-learning used 100,000 days in Part 3 and 4b. Part 4c removes the
budget difference by giving Q-learning and the sweep the same days (the sweep needs at least 2,200, so at
1,000 days it used 2,200, as the table says).

## 2. Why each route behaves as it does

**Value iteration: the Bellman optimality equation and the contraction principle.** The backup is a
γ-contraction in the max-norm, so repeating it converges to the unique fixed point `V*` from any start,
and the greedy policy of `V*` is optimal. *Expectation:* exact optimum, no randomness, cost only in sweeps.
*Run:* 386 sweeps (25,476 state-action backups) on the lecture shop and 24,882 backups on the fee shop,
0.05 s, 0 days, and its score (8,460.2 and 6,065.5) is never beaten by anything. The number of sweeps also fits
the principle: the error shrinks by a factor 0.95 per sweep, so reaching a 1e-6 tolerance from values of
order 10⁴ needs roughly `ln(10⁴/10⁻⁶)/ln(1/0.95) ≈ 450` sweeps, the same order as 386.
*Where it stops applying:* when `P` and `R` are not known (a real shop knows its demand only from sales
history) or are wrong (the optimum is then optimal for the wrong shop), and when the state space is too large
to sweep (many products, perishables with ages, lead times: the table grows exponentially).

**Order-up-to sweep: Monte-Carlo estimation over a restricted policy family.** It estimates each level's
return by averaging simulated episodes and keeps the best; it can only be as good as the best *order-up-to*
rule. *Expectation:* on the lecture shop, where the optimal policy *is* order-up-to-4, it should be optimal; with
a fixed delivery fee the optimal policy is of the (s, S) type ("wait until stock is low, then order a batch"),
which is outside the family, so the sweep must lose by the structural gap in Part 4a. *Run:* lecture shop:
regret 0.0 on all ten seeds (it picked level 4 every time). Fee shop: regret 983.3 on all ten seeds with
sd 0.0, exactly the 4a gap between the optimum 6,065.5 and the best order-up-to 5,082.2, while value iteration
found "order up to 6 when stock ≤ 2". So the loss is bias of the family, not noise: more days cannot fix it
(983.3 at both 29,700 and 99,000 days in 4c). With too few days it adds noise on top: 1,004.2 mean and 1,192.5
worst regret at 2,200 days, because two levels' noisy means can swap. *Where it stops applying:* whenever the
best policy is not in the family (fees, lead times, perishability).

**Q-learning: stochastic approximation of the Bellman optimality equation, off-policy.** Each update is a
noisy sample of the backup; with every (s, a) visited infinitely often (ε-greedy guarantees exploration) and
step sizes that decay (Σα = ∞, Σα² < ∞, which `α/(1+n/50)` satisfies), `Q` converges to `Q*` without a model.
*Expectation:* close to optimal with enough days, but slower and noisier than value iteration because each
update uses one sampled day instead of the expectation, and no structural bias because the policy class is
the full table. *Run:* lecture shop: mean regret 39.2 (sd of score 41.5, best seed exactly optimal, worst
score 8,341.5). Fee shop: mean regret 86.2, sd 108.2, best score 6,044.3, worst 5,691.6, which is far better
than the sweep's 983.3 because it can represent the (s, S) policy. In 4c regret falls with days, from 641.8 (1,000
days) to 351.4, 204.6 and 46.2 (30,000 days); at 100,000 days it is 86.2, which is *not* lower than at 30,000,
which fits the principle that the greedy policy is chosen from a noisy `Q`, and near-ties between orders can
flip from seed to seed (the two values differ by less than one sd, see §5). *Where it stops applying:*
when days are expensive (100,000 days ≈ 274 years of a real shop), when the shop is non-stationary (then a
decaying α stops tracking it), and when the state space is too large for a table.

## 3. What was measured

**Conditions.** As stated at the top: exact scoring, γ = 0.95, seeds 0–9 for both random routes,
Q-learning 100,000 days with α₀ = 0.5, half-life 50, ε = 0.2; sweep 30 episodes per level (33,000 days);
value iteration tolerance 1e-6. Anyone can reproduce them by running the notebook from top to bottom with
`FIXED_COST = 200`; the code of my three functions is in cells 6 and 9.

**Lecture shop (K = 0), optimum 8,460.2 tenge:**

| route | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 2.87 |
| value iteration | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 0 | 25,476 | 0.05 |
| Q-learning | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 16.77 |

**Fee shop (K = 200), optimum 6,065.5 tenge:**

| route | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 | 2.64 |
| value iteration | 6,065.5 | 0.0 | 6,065.5 | 6,065.5 | 0.0 | 0 | 24,882 | 0.05 |
| Q-learning | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 | 14.47 |

**Same days for both sample-based routes (fee shop, ten seeds), regret in tenge:**

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

Q-learning's mean regret is below the sweep's at every budget (the notebook printed
`[1000, 3000, 10000, 30000, 100000]`), even at 1,000 days where the sweep was given 2,200.

**Why K = 200.** In the 4a table the best order-up-to rule's regret grows with the fee: 54.3 at K = 50 (smaller
than Q-learning's own spread on the lecture shop, so not a clear loss), 352.1 at K = 100, 983.3 at K = 200,
and 1,896.2 / 2,864.5 at 300 / 400. At K = 200 the loss is large (16 % of the optimum) and clearly beyond any
seed spread, but the fee is still realistic: it equals the margin of one unit (500 − 300 = 200 tenge), whereas
at 300–400 the fee exceeds the margin of one or two units and the shop starts to look artificial. 200 also changes the
optimal policy's *shape* (from "up to 4 when ≤ 3" to "up to 6 when ≤ 2"), which is exactly the condition
change I want to test.

**Why regret, and why the same seeds.** The score is an absolute amount whose level depends on the shop
(it drops by ~2,400 tenge from K = 0 to K = 200 for every policy), so only the distance to the optimum of
*the same shop* is comparable across shops; with large fees scores can be negative and percentages are
meaningless. Value iteration's policy is exactly optimal under this scoring rule, so regret ≥ 0 and zero means
"cannot be improved". The same seeds mean both random routes face the same demand streams, so a difference
between them is caused by the route and not by one of them getting luckier days (common random numbers).

## 4. The choice, and what would reverse it

**Recommendation.** For the manager of *this* shop, who can write down the demand distribution (it is
stationary and has seven values, so it can be estimated from a few months of sales) and the prices: **value
iteration**. It is exactly optimal on both shops (regret 0.0), costs 0.05 s and about 25,000 expected backups,
and needs **zero days of experience**, while every day of experience in a real shop is a real day of
possibly bad orders. Against the sweep it wins by 983.3 tenge (16 % of the optimum) on the fee shop and ties
on the lecture shop; against Q-learning it wins by 39.2 (lecture) and 86.2 (fee) tenge on average, by up to
373.9 on the worst seed, and Q-learning needed 100,000 days (≈ 274 years of a real shop) and ~300× the
compute time (14.47 s vs 0.05 s) to get there.

**For a manager who does not know the model** (new product, demand unknown, but a reliable simulator or
long sales log is available) I would recommend **Q-learning** over the sweep: in 4c it beat the sweep at
every equal budget, from 641.8 vs 1,004.2 at 1,000 days to 46.2 vs 983.3 at 30,000, because the sweep's family cannot
express "order only when low". The **sweep** is acceptable only for a shop like the lecture one (no fixed
ordering cost), where the optimal policy is itself order-up-to: there it was exact on all ten seeds with a
third of Q-learning's days and a policy a person can read and apply ("top up to 4").

**What would reverse the choice:**
- *The model is unknown or untrustworthy* (demand drifts, promotions, seasonality): value iteration would
  optimize the wrong shop → Q-learning (with a constant or slowly decaying α to keep tracking) or re-estimate
  `P` regularly.
- *Only a few hundred real days available and no simulator:* none of the sample routes is reliable (Q-learning
  regret 641.8 mean, 1,424.8 worst at 1,000 days); a simple order-up-to rule from a short sweep may be the
  safer, explainable choice, especially with no fee (K = 0) where it is optimal.
- *No fixed ordering cost:* the sweep is as good as value iteration and simpler to explain and audit.
- *A much larger shop* (many products, lead times): tabular value iteration becomes infeasible; approximate
  methods would be needed, and the comparison would have to be redone.

## 5. What this comparison cannot settle

- **One shop family, two fees.** I compared the routes on the lecture shop and one fee (K = 200), with one
  demand distribution, one γ, one start stock. The 4a table shows the sweep's gap grows with K, but I did not
  run Q-learning at K = 50, 100, 300, 400.
- **Ten seeds.** Q-learning's spread is large: sd 108.2 on the fee shop, sd 355.3 at 1,000 days. The 4c
  difference between 30,000 days (46.2 ± 40.5) and 100,000 days (86.2 ± 108.2) is smaller than the spread, so
  I cannot claim that more days made Q-learning worse, or better, between those two budgets. On the lecture
  shop Q-learning's regret 39.2 is about one sd (41.5), so "Q-learning is slightly worse than value iteration
  there" is weak evidence; the 983.3 vs 86.2 gap on the fee shop is many sds wide and is a finding.
- **Learner settings were not varied.** I used α₀ = 0.5, half-life 50, ε = 0.2 as given. The README's own
  numbers show that a constant α = 0.1 behaves very differently, so the Q-learning results are for this
  schedule only; a tuned schedule could close more of the gap, a worse one could open it.
- **The scoring is the model's own.** Value iteration's "regret 0" is regret 0 *if the model is true*. My
  comparison assumes the simulator is the shop; it says nothing about how wrong `P` may be in reality, which
  is exactly the condition under which value iteration loses its advantage.
- **Expected value only.** The score ignores risk (variance of profit, stock-outs on a bad week), which a real
  manager may care about.

**What I would run next:** more seeds (e.g. 50) at each 4c budget with confidence intervals; Q-learning at all
the fees of 4a; a sensitivity test where value iteration is given a *mis-estimated* demand distribution
(e.g. estimated from 100 or 1,000 days of sales) and scored on the true shop, which would show how much
model error it takes before Q-learning or the sweep wins. Until then my recommendation of value iteration
holds for a manager who trusts the model, and the ranking "Q-learning above the sweep" holds firmly only on
shops with a fixed ordering cost.

## 6. AI-use declaration

I used Claude (Anthropic), running as the Claude Code agent, for most of this assignment. It read the README,
the templates and `lab07_core.py`, and drafted `DECOMPOSITION.md`, which I reviewed and committed first, before
the notebook was touched. It wrote the three functions I had to supply (`bellman_backup`, `epsilon_greedy`,
`q_update`), ran the notebook top to bottom and helped choose the delivery fee K = 200 from the Part 4a table.
It also drafted sections 1–5 of this document from the numbers the notebook printed. I uploaded the files to my
fork through the GitHub web interface.

Every number quoted here comes from my own notebook run and can be checked in the saved outputs and in
`results.json`; none comes from the model's own knowledge. I checked the implementations against
`check_bellman_backup` and `check_q_learning`, and I compared my fee-200 Q-learning results (46.2 and 86.2 tenge
of regret after 30,000 and 100,000 days) with the reference numbers in the README, which match. I went through
the principles cited in section 2 myself and can explain them: the backup is a contraction, Q-learning is
stochastic approximation with a decaying step size, and the sweep is biased because it can only search
order-up-to rules.
