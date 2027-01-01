"""Share of patients with ATRX loss that may stay untested before leaving them out is worse than no adjustment."""

import numpy as np
import pandas as pd

from safeadjust.config import ATRX_LOSS, SITES, results_file
from safeadjust.rule import break_even_share, sigmoid
from safeadjust.shared_models import MAIN_MODELS, shared_models

SHARES = np.linspace(0, 1, 21)


def simulated_error(rng, y, lost, n, draws):
    """Mean error of the rate among tested patients for each share of untested patients."""
    rate, out = y.mean(), []
    for share in SHARES:
        errors = []
        for _ in range(draws):
            i = rng.integers(0, len(y), n)
            loss = lost[i] if lost is not None else rng.random(n) < np.where(y[i] == 1, ATRX_LOSS[1], ATRX_LOSS[0])
            untested = loss & (rng.random(n) < share)
            errors.append(abs(((y[i] * ~untested).sum() + 0.5) / ((~untested).sum() + 1) - rate))
        out.append(np.mean(errors))
    return np.array(out)


def crossing(error, gap):
    """0: worse even with complete testing. infinity: better at every share."""
    if error[0] > gap:
        return 0.0
    return np.inf if error[-1] < gap else np.interp(gap, error, SHARES)


if __name__ == "__main__":
    models, rng, rows = shared_models(), np.random.default_rng(4), []
    for site in SITES:
        here = [m for m in models if m.site == site]
        y, lost = here[0].y, here[0].lost
        rate = y.mean()
        loss = (ATRX_LOSS[1], ATRX_LOSS[0]) if lost is None else (lost[y == 1].mean(), lost[y == 0].mean())
        errors = {n: simulated_error(rng, y, lost, n, 4000 if n < 100 else 1500) for n in (20, 40, 2000)}
        for name in MAIN_MODELS:
            average = np.mean([sigmoid(m.raw).mean() for m in here if m.model == name])
            rows.append(
                dict(
                    model=name,
                    site=site,
                    predicted=100 * average,
                    rate=100 * rate,
                    break_even=break_even_share(average, rate, *loss),
                    **{f"simulated_{n}": crossing(e, abs(average - rate)) for n, e in errors.items()},
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(results_file("break_even.csv"), index=False)
    print(table.round(2).to_string(index=False))
