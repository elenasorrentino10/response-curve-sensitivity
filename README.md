# response-curve-sensitivity

![status: v0.1 under review](https://img.shields.io/badge/status-v0.1%20under%20review-yellow))
![tests](https://github.com/elenasorrentino10/response-curve-sensitivity/actions/workflows/tests.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue)

> **Status: v0.1, under review.** Code, tests and docs are complete for this version; a final review of sources and assumptions is in progress.

**The problem in one line:** three saturation curves (Hill, logarithmic, exponential) can fit the same media data almost equally well and still produce different budget splits across channels.

![Fitted curves vs the true response](docs/curves.png)

## Why it matters

In media planning and media mix modelling (MMM), each channel gets a *response curve*: how much reach (or sales) you get for each euro. The optimiser then splits the budget where the next euro earns the most. The shape of the curve is usually a modelling choice: Hill is the default in tools like Robyn, but log and exponential curves are common too. Practitioners already know the choice matters. This repo makes that visible with a small, reproducible experiment that you can run in about two minutes.

## What the experiment shows

All numbers below come from `python experiment.py` (seed 42) and are written to [`docs/results.md`](docs/results.md). The data is synthetic, so the numbers show what *can* happen. They are not a claim about any real market.

- **The fits are the same.** Within each channel the three curves have R² that differ by at most 0.002 (0.971–0.976 overall) and almost the same RMSE. The fit statistics give no reason to prefer one curve.
- **The plans are not.** With a weekly budget of 300 k€, the share given to Online video ranges from 24% (log) to 49% (exp). The share given to Display ranges from 20% to 40%.
- **Inside the observed spend range, the wrong curve costs little reach.** At 300 k€ the loss is at most 0.6 points against the best true plan. That is the trap: the plans differ a lot, but the error is easy to miss.
- **Outside the observed range, the cost can jump.** At 1.2 M€ per week the log curve, which has no ceiling, puts 97% of the budget in a single channel and loses 9.5 points of reach (up to 14.4 points at 1.3 M€).
- **A robust plan helps.** A plan that minimises the worst loss across the three curves stays within 0.5 points of the best true plan in the whole budget sweep (100 k€ to 1.6 M€).
- **Uncertainty depends on the curve.** When the weeks are resampled (bootstrap), the Hill plan's Social share moves between 27% and 49%. The exponential plan's share moves only between 28% and 34%. It looks more certain, but the exponential curve is not more right.

![Budget split by curve choice](docs/allocation.png)

![Reach lost when planning with one curve and the world follows another](docs/regret.png)

![Reach lost as the budget grows](docs/budget_sweep.png)

## How it works

1. **A hidden "truth" that is none of the three curves** (`synth.py`). Four invented channels (CTV, Online video, Social, Display). Each has an invented CPM and audience concentration. Spend becomes impressions (spend / CPM × 1000), then reach, using the negative binomial (NBD) exposure model of [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it), copied unchanged in `third_party/`.
2. **Observed data.** 104 weeks per channel. Spend only varies within a limited range per channel (grey band in the first chart), and measured reach has 5% multiplicative noise. Seed 42.
3. **Three fits per channel** (`curves.py`). Hill `a·xˢ/(xˢ+hˢ)`, log `a·ln(1+x/b)`, exponential `a·(1−e^(−x/b))`, fitted by least squares from many starting points. Reported with R², RMSE and AIC.
4. **Budget split** (`optimizer.py`). Maximise combined reach `1 − ∏(1 − rᵢ)`, the Sainsbury formula also used in ctv-planner-it, with the constraint that the spends add up to the budget. The Hill curve can be S-shaped, so we use SLSQP from many starting points.
5. **Comparison** (`experiment.py`).
   - a "regret" matrix: the reach lost when you plan with curve X and the world follows curve Y or the true NBD;
   - a budget sweep from 100 k€ to 1.6 M€;
   - a robust plan (minimax regret over the three curves);
   - a bootstrap of the weeks (50 resamples) to see how stable each plan is.

## How this relates to the ICT Lab paper

The idea comes from a different field. Agosta, Sciangula, Carucci and Bertolotti (ICT Lab, LIUC, WOA 2026) show that in an agent-based model of Monopoly, three plausible purchase rules lead to very different evolutionary outcomes. Their conclusion is that a model's functional form should be tested, not chosen on face validity. This repo applies the same question to a standard media-planning tool. The code is written from scratch: nothing is taken from the paper's implementation.

## Limits (declared)

- **Synthetic data only.** CPMs, audiences and spend ranges are invented. The "truth" is a model too (NBD), chosen because it is none of the three curves.
- **Reach, not sales.** The response is weekly reach. There is no adstock (carry-over between weeks), no seasonality and no interaction between channels beyond Sainsbury's independence assumption, which tends to overestimate combined reach.
- **Each week is treated as an independent flight**, with no frequency targets or caps.
- **The log curve has no ceiling.** Its reach is clipped at 100%. Beyond about 1.1 M€ the log curve predicts that one channel alone can reach almost everyone. The best plan in a "log world" then becomes degenerate (many splits tie), so the log numbers in that zone are unstable. That instability is itself a warning sign.
- **Point estimates.** The fits are least squares, not Bayesian. The bootstrap only covers sampling noise, not the choice of curve.
- **Small and stylised:** 4 channels and 1 seed. Other seeds and settings will give other numbers; the pattern is what the repo is about.

## Run it

```bash
pip install -r requirements.txt
python experiment.py          # about 2 minutes; writes docs/ (charts, results.md, results.json)
python experiment.py --quick  # faster, fewer budgets and resamples
pytest -q
```

Python 3.11+, numpy, scipy, matplotlib.

## Related repos

- [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it): the CTV calculator whose NBD reach model and Sainsbury formula are reused here.
- [adserver-log-analyzer](https://github.com/elenasorrentino10/adserver-log-analyzer): measured vs estimated reach and frequency on synthetic ad-server logs.

## Sources

- A. Agosta, S. Sciangula, F. Carucci, F. Bertolotti, *Evaluating the Sensitivity of ABMs to Agents' Decision Functions*, WOA 2026, CEUR Workshop Proceedings Vol-4307 (CC BY 4.0). <https://ceur-ws.org/Vol-4307/paper9.pdf>
- Y. Jin, Y. Wang, Y. Sun, D. Chan, J. Koehler, *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects*, Google, 2017. Introduces the Hill shape effect in MMM and selects the functional form with BIC. <https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/>
- D. Chan, M. Perry, *Challenges and Opportunities in Media Mix Modeling*, Google, 2017. Covers MMM limits, including model specification. <https://research.google/pubs/challenges-and-opportunities-in-media-mix-modeling/>
- *Packaging Up Media Mix Modeling: An Introduction to Robyn's Open-Source Approach*, arXiv:2403.14674, 2024. <https://arxiv.org/abs/2403.14674>
- Robyn (Meta's open-source MMM), which uses Hill saturation curves. <https://github.com/facebookexperimental/Robyn>
- NBD exposure model and Sainsbury's formula: see the sources section of [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it).

## License

MIT for the code. The cited papers keep their own licenses.
