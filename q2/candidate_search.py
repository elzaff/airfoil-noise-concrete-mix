"""Generate concrete proposals. Final calibration and lab decisions stay in the notebook."""

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import ndtri
from scipy.stats import qmc


@dataclass
class CandidateSearch:
    reference: np.ndarray
    strength: np.ndarray
    columns: list[str]
    baseline: float
    deviations: np.ndarray
    radius: float
    maximum: np.ndarray
    minimum: np.ndarray
    wb_min: float
    valid: Callable
    water_ok: Callable
    primary_margin: float
    predict: Callable
    screen: Callable
    nearest: Callable
    seed: int

    def filter(self, x, water=True):
        keep = self.valid(x)
        if water:
            keep &= self.water_ok(x)
        return x[keep]

    def score(self, x):
        result = self.screen(x)
        result["closest"] = self.nearest(x)
        return result

    def transplant(self, cement, n=11):
        # Replace cement with slag or ash. Adjust fine aggregate to keep total mass fixed.
        starts = self.reference[(self.strength >= 40) | (self.reference[:, 0] <= 150)]
        draws = qmc.Sobol(6, scramble=True, seed=self.seed).random_base2(n)
        C, S, F, W, P, G, _ = starts.T[:, :, None]
        total = starts.sum(axis=1)[:, None]
        change = C - cement
        S2 = S + draws[:, 0] * change + 70 * (draws[:, 1] - 0.5)
        F2 = F + (1 - draws[:, 0]) * change + 70 * (draws[:, 2] - 0.5)
        W2 = W + 40 * (draws[:, 3] - 0.6)
        P2 = P + 6 * (draws[:, 4] - 0.5)
        G2 = G + 80 * (draws[:, 5] - 0.5)
        A2 = total - cement - S2 - F2 - W2 - P2 - G2
        x = np.stack([np.full_like(S2, cement), S2, F2, W2, P2, G2, A2], axis=-1)
        return np.unique(self.filter(x.reshape(-1, 7).round(1), water=False), axis=0)

    def fixed_dose(self, cement, carry=None, steps=4):
        x = self.transplant(cement)
        if carry is not None:
            # Offset the cement cut with ash, slag or both, conserving total binder.
            descendants = []
            for fraction in (0, 0.5, 1):
                child = carry.copy()
                diff = child[:, 0] - cement
                child[:, 0] = cement
                child[:, 1] += fraction * diff
                child[:, 2] += (1 - fraction) * diff
                descendants.append(child)
            x = np.unique(
                np.vstack([x, self.filter(np.vstack(descendants).round(1), water=False)]),
                axis=0,
            )
        fronts = []
        for step in range(steps + 1):
            pred = self.predict(x)
            # Spend the slower stress checks on top primary candidates, including a W/B-supported stratum.
            local = self.water_ok(x)
            top = np.unique(
                np.r_[
                    np.argsort(pred)[-256:],
                    np.flatnonzero(local)[np.argsort(pred[local])[-256:]],
                    np.flatnonzero(pred >= 40 + self.primary_margin),
                ]
            )
            part = self.screen(x[top], primary_only=True)
            part["water_ok"] = local[top]
            fronts.append(part)
            if step == steps:
                break
            leaders = pd.concat(fronts, ignore_index=True).drop_duplicates(self.columns)
            elite = pd.concat(
                [leaders.nlargest(10, "floor"), leaders[leaders.water_ok].nlargest(10, "floor")]
            ).drop_duplicates(self.columns)
            offsets = qmc.Sobol(6, scramble=True, seed=530 + step).random_base2(9) - 0.5
            span = np.array([22, 20, 6, 1.5, 20, 20]) * 0.58**step
            new = elite[self.columns[1:]].to_numpy()[:, None, :] + 2 * offsets * span
            new = new.reshape(-1, 6).round(1)
            x = self.filter(np.c_[np.full(len(new), cement), new], water=False)
        checked = pd.concat(fronts, ignore_index=True).drop_duplicates(self.columns)
        return checked.loc[checked.water_ok, self.columns + ["floor"]]

    def starting_points(self):
        """Refine coarse cement doses before varying all seven masses."""
        carry = None
        pool = []
        for dose in [140, 135, 130, 125, 120, 115, 110, 105, 102]:
            screened = self.fixed_dose(dose, carry)
            carry = screened.nlargest(30, "floor")[self.columns].to_numpy()
            pool.append(screened)
        expanded = pd.concat(pool, ignore_index=True)
        for step in range(5):
            passed = expanded[expanded.floor >= 40]
            centroids = pd.concat(
                [
                    expanded.nlargest(5, "floor"),
                    passed.nsmallest(8, "cement"),
                    *[
                        expanded.loc[(expanded.floor - w * expanded.cement).nlargest(6).index]
                        for w in [0.08, 0.2, 0.4]
                    ],
                ]
            )
            centroids = centroids.drop_duplicates(self.columns)[self.columns].to_numpy()
            jump = qmc.Sobol(7, scramble=True, seed=651 + step).random_base2(10) - 0.5
            span = np.array([7, 10, 12, 4, 1, 12, 12]) * 0.6**step
            fresh = (centroids[:, None, :] + 2 * span * jump).reshape(-1, 7).round(1)
            fresh = self.filter(fresh[fresh[:, 0] < self.baseline])
            data_new = self.screen(fresh, primary_only=True)
            expanded = pd.concat([expanded, data_new], ignore_index=True).drop_duplicates(
                self.columns
            )
        choices = expanded[expanded.floor >= 40].sort_values(
            ["cement", "floor"], ascending=[True, False]
        )
        return np.vstack(
            [
                choices.loc[choices.floor >= cut, self.columns].iloc[0].to_numpy()
                for cut in [40, 40.5, 41]
            ]
        )

    def objective(self, x, threshold):
        arr = x.round(1)
        valid = (arr[:, 0] < self.baseline) & self.valid(arr) & self.water_ok(arr)
        score = np.full(len(arr), -1e4)
        if valid.any():
            weakest = self.screen(arr[valid]).dual.to_numpy()
            score[valid] = np.where(
                weakest >= threshold, self.baseline - arr[valid, 0], weakest - threshold
            )
        return score

    def tournament(self, starts, seed, threshold, steps=32, size=96):
        """Keep qualifying proposals from six search strategies, not their test scores."""
        spans = np.array([5, 8, 9, 4, 0.8, 10, 10])
        rng = np.random.default_rng(seed)
        # Random, annealing, particle swarm, genetic, differential evolution, island genetic.
        initial = starts[rng.integers(len(starts), size=size)].copy()
        initial[: len(starts)] = starts
        pop = np.tile(initial, (6, 1, 1))
        fit = np.tile(self.objective(initial, threshold), (6, 1))
        pbest = pop.copy()
        quality = fit.copy()
        speed = np.zeros_like(initial)
        ar = np.arange(size)
        for t in range(steps):
            decay = 0.12 + 0.88 * (1 - t / steps)
            proposal = np.empty_like(pop)
            proposal[0] = initial + rng.uniform(-1, 1, initial.shape) * spans
            proposal[1] = pop[1] + rng.normal(size=initial.shape) * spans * 0.35 * decay
            speed = (
                0.65 * speed
                + 1.5 * rng.random(initial.shape) * (pbest[2] - pop[2])
                + 1.5 * rng.random(initial.shape) * (pbest[2, quality[2].argmax()] - pop[2])
            )
            proposal[2] = pop[2] + np.clip(speed, -spans, spans)
            for method, islands in [(3, 1), (5, 4)]:
                for island in np.array_split(ar, islands):
                    elite = island[np.argsort(-fit[method, island])[: len(island) // 3]]
                    parents = pop[method, rng.choice(elite, (2, len(island)))]
                    child = np.where(rng.random(parents[0].shape) < 0.5, *parents)
                    proposal[method, island] = (
                        child + rng.normal(size=child.shape) * spans * 0.25 * decay
                    )
            if t % 5 == 4:
                proposal[5, :: size // 4] = pbest[5, quality[5].argmax()]
            # DE/rand/1/bin, distinct donors, one forced crossover coordinate per target.
            dissimilarity = rng.random((size, size))
            np.fill_diagonal(dissimilarity, 2.0)
            i, j, k = np.argpartition(dissimilarity, 2, axis=1)[:, :3].T
            mutant = pop[4, i] + 0.8 * (pop[4, j] - pop[4, k])
            cross = rng.random(initial.shape) < 0.5
            cross[ar, rng.integers(7, size=size)] = True
            proposal[4] = np.where(cross, mutant, pop[4])
            proposal = proposal.round(1)
            scores = self.objective(proposal.reshape(-1, 7), threshold).reshape(fit.shape)
            take = scores >= fit
            take[1] |= (scores[1] - fit[1]) > np.log(rng.random(size)) * 1.5 * decay
            take[2] = scores[2] > -1e4
            pop[take] = proposal[take]
            fit[take] = scores[take]
            better = fit > quality
            pbest[better] = pop[better]
            quality[better] = fit[better]
        best = quality.argmax(axis=1)
        return pbest[np.arange(6), best][quality.max(axis=1) > 0]

    def neighbourhoods(self, seed, lower, upper):
        # Sample inside each attainable 7D d1 ball, conditioning its other six radii on cement.
        centers = self.reference[
            (self.reference[:, 0] >= lower - self.radius * self.deviations[0])
            & (self.reference[:, 0] <= upper + self.radius * self.deviations[0])
        ]
        v = qmc.Sobol(8, scramble=True, seed=seed).random_base2(11)
        direction = ndtri(v[:, 2:])
        direction = direction / np.linalg.norm(direction, axis=1)[:, None]
        distance_fraction = v[:, 1] ** (1 / 6)
        cs = lower + v[:, 0] * (upper - lower)
        cs[::4] = upper
        cs[1::16] = lower
        blocks = []
        for center in centers:
            radius = np.sqrt(
                np.maximum(0, self.radius**2 - ((cs - center[0]) / self.deviations[0]) ** 2)
            )
            tail = (
                center[1:]
                + (radius * distance_fraction)[:, None] * direction * self.deviations[1:]
            )
            x = np.c_[cs, tail]
            blocks.append(x)
        return np.vstack(blocks)

    def project(self, x):
        # Projection proposes candidates, never bypasses any of the original checks.
        x = np.clip(x, self.minimum[:7], self.maximum[:7])
        C, S, F, W = x[:, :4].T
        S[:] = np.minimum(
            S, np.floor(10 * self.maximum[9] * (C + F) / (1 - self.maximum[9])) / 10
        )
        W[:] = np.maximum(W, np.ceil(10 * self.wb_min * (C + S + F)) / 10)
        return np.unique(self.filter(x.round(1)), axis=0)

    def refine(self, starts, seed, lower, upper, steps=13):
        rng = np.random.default_rng(seed)
        samples = self.neighbourhoods(seed, lower, upper)
        inherited = np.vstack([starts, starts.copy()])
        inherited[:, 0] = upper
        inherited[len(starts) :, 2] += starts[:, 0] - upper
        population = self.project(np.vstack([samples, inherited]))
        assert (population[:, 0] == upper).any() and (population[:, 0] == lower).any()
        frontier = self.score(population)
        for t in range(steps):
            # Preserve multiple neighbourhoods and compete on both headroom and cement.
            top = frontier.nlargest(12, "dual")
            spread = (
                frontier.sort_values("dual", ascending=False)
                .drop_duplicates("closest")
                .head(12)
            )
            short = frontier[frontier.dual >= 40].nsmallest(6, "cement")
            elite = (
                pd.concat([top, spread, short])
                .drop_duplicates(self.columns)[self.columns]
                .to_numpy()
            )
            offsets = qmc.Sobol(7, scramble=True, seed=seed + t + 1).random_base2(8) - 0.5
            width = np.array([6, 23, 22, 6, 1.6, 20, 20]) * max(0.77**t, 0.06)
            trial = elite[:, None, :] + 2 * width * offsets
            other = elite[rng.integers(len(elite), size=(len(elite), 64))]
            trial[:, :64] += np.where(
                rng.random(other.shape) < 0.5, other - elite[:, None, :], 0
            )
            trial = trial.reshape(-1, 7)
            trial[:, 0] = np.clip(trial[:, 0], lower, upper)
            revised = self.project(trial)
            frontier = pd.concat(
                [frontier, self.score(revised)], ignore_index=True
            ).drop_duplicates(self.columns)
            if len(frontier) > 6000:
                frontier = pd.concat(
                    [
                        frontier.nlargest(2500, "dual"),
                        frontier.sort_values("dual", ascending=False)
                        .groupby("closest")
                        .head(10),
                        frontier[frontier.dual >= 40].nsmallest(500, "cement"),
                    ]
                ).drop_duplicates(self.columns)
        return frontier

    def descend(self, z, seed, lower, upper):
        rng = np.random.default_rng(seed)
        elite = z[self.columns].to_numpy()
        retained = []
        for t in range(16):
            base = elite[rng.integers(len(elite), size=8192)].copy()
            nearest_ids = self.nearest(base)
            parent = self.reference[nearest_ids]
            step = np.array([2.0, 7, 7, 4, 1, 10, 10]) * max(0.82**t, 0.045)
            proposed = base + rng.normal(size=base.shape) * step
            proposed[:, 0] = np.clip(proposed[:, 0], lower, upper)
            # Redistribute the cement reduction into ash and optionally decrease slag.
            proposed[:, 2] += np.maximum(0, base[:, 0] - proposed[:, 0]) * rng.random(len(base))
            # Pay for reducing cement with a shorter displacement in the other six ingredients.
            radius = np.sqrt(
                np.maximum(
                    0,
                    self.radius**2
                    - ((proposed[:, 0] - parent[:, 0]) / self.deviations[0]) ** 2,
                )
            )
            disp = (proposed[:, 1:] - parent[:, 1:]) / self.deviations[1:]
            use = radius / np.maximum(np.linalg.norm(disp, axis=1), 1e-10)
            proposed[:, 1:] = (
                parent[:, 1:] + (proposed[:, 1:] - parent[:, 1:]) * np.minimum(1, use)[:, None]
            )
            x = self.project(proposed)
            if not len(x):
                break
            res = self.score(x)
            res = pd.concat([res, *retained], ignore_index=True).drop_duplicates(self.columns)
            retained = [
                res.nlargest(20, "dual"),
                res[res.dual >= 40]
                .sort_values(["cement", "dual"], ascending=[True, False])
                .head(20),
            ]
            for penalty in [0.15, 0.4]:
                retained.append(res.loc[(res.dual - penalty * res.cement).nlargest(12).index])
            elite = pd.concat(retained).drop_duplicates(self.columns)[self.columns].to_numpy()
        return pd.concat(retained, ignore_index=True).drop_duplicates(self.columns)

    def proposals(self):
        """Seed the search near low doses and refine the most promising recipes."""
        starts = self.starting_points()
        seeds = [self.seed, 2026, 777]
        previous = np.vstack(
            [self.tournament(starts, s, cut) for cut in (40.0, 41.0) for s in seeds]
        )
        mixed = self.score(pd.DataFrame(previous).drop_duplicates().to_numpy())

        def sweep(lower, upper):
            frames = [self.refine(starts, s, lower, upper) for s in seeds]
            return pd.concat(frames, ignore_index=True).drop_duplicates(self.columns)

        low = sweep(self.minimum[0], 119.9)
        high = sweep(120.0, 131.9)
        best = (
            high[high.dual >= 40]
            .sort_values(["cement", "dual"], ascending=[True, False])
            .head(25)
        )
        below = self.descend(
            pd.concat([best, low.nlargest(10, "dual")]), self.seed, self.minimum[0], 119.9
        )
        above = self.descend(best, self.seed, 120.0, best.cement.min())
        pool = pd.concat([low, below, high, above, mixed], ignore_index=True).drop_duplicates(
            self.columns
        )
        return pool[pool.dual >= 40].sort_values(["cement", "dual"], ascending=[True, False])

    def focus(self, water):
        """Combine Sobol points with paths towards the nearest measured pass."""
        rng = np.random.default_rng(31337)
        parents = water[rng.choice(len(water), min(2048, len(water)), replace=False)]
        passed = self.reference[self.strength >= 40]
        idx = cKDTree(passed / self.deviations).query(parents / self.deviations)[1]
        paths = [parents + t * (passed[idx] - parents) for t in (0.2, 0.4, 0.6, 0.8)]
        focused = self.project(np.vstack([self.neighbourhoods(31337, 125.0, 140.0), *paths]))
        focused = focused[(focused[:, 0] >= 125) & (focused[:, 0] <= 140)]
        if len(focused) > 8192:
            focused = focused[rng.choice(len(focused), 8192, replace=False)]
        return focused
