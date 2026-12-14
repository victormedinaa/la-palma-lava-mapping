"""Statistics across training seeds: per-run scores, mean and std, and two intervals across seeds.

Every function here is pure; the only randomness comes from the
`numpy.random.Generator` passed in.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from fractal_transunet.evaluate import DateScore
from fractal_transunet.metrics import Counts, f1, iou

POOLED = "pooled"
DATE_MEAN = "date_mean"
CONFIDENCE = 0.95

RunTiles = Sequence[NDArray[np.int64]]


@dataclass(frozen=True)
class RunScore:
    """One run of one method on one scope: a test date, `pooled` or `date_mean`.

    For `pooled`, IoU and F1 come from counts summed over the test dates; for
    `date_mean` they are the mean of the per-date values. For both, the area
    errors are the mean over test dates of the signed and absolute per-date
    errors, in hectares.
    """

    method: str
    run: str
    scope: str
    iou: float
    f1: float
    area_error_ha: float
    abs_area_error_ha: float


@dataclass(frozen=True)
class SeedSummary:
    """Mean and sample standard deviation (ddof 1) across the runs of one method and scope.

    A standard deviation is `None` when the method has a single run.
    """

    method: str
    scope: str
    runs: int
    iou_mean: float
    iou_std: float | None
    f1_mean: float
    f1_std: float | None
    area_error_ha_mean: float
    area_error_ha_std: float | None
    abs_area_error_ha_mean: float
    abs_area_error_ha_std: float | None


@dataclass(frozen=True)
class SeedComparison:
    """Observed difference `a - b` of seed-mean pooled test IoU and two 95 % intervals.

    `low` and `high` are the percentile interval of the location-and-seed
    bootstrap; `t_low`, `t_high` and `t_df` the Welch t interval over the
    per-seed pooled IoUs (see `seed_t_interval`), `None` when both methods
    have a single run.
    """

    a: str
    b: str
    runs_a: int
    runs_b: int
    observed: float
    low: float
    high: float
    resamples: int
    t_low: float | None
    t_high: float | None
    t_df: float | None


def mean_std(values: Sequence[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation (ddof 1); the std is `None` for one value.

    Raises
    ------
    ValueError
        If `values` is empty.
    """
    if not values:
        raise ValueError("no values to summarise")
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else None
    return float(array.mean()), std


def run_scores(
    method: str, run: str, test_dates: Sequence[DateScore], pooled: Counts
) -> list[RunScore]:
    """Per-test-date scores of one run followed by its pooled score."""
    per_date = [
        RunScore(method, run, s.date, s.iou, s.f1, s.area_error_ha, abs(s.area_error_ha))
        for s in test_dates
    ]
    pooled_score = RunScore(
        method,
        run,
        POOLED,
        iou(pooled),
        f1(pooled),
        float(np.mean([s.area_error_ha for s in per_date])),
        float(np.mean([s.abs_area_error_ha for s in per_date])),
    )
    return [*per_date, pooled_score]


def date_mean_scores(scores: Sequence[RunScore]) -> list[RunScore]:
    """Per `(method, run)`, the mean over its test-date scores, scope `date_mean`.

    Every test date weighs the same, unlike `pooled`, where dates with more
    valid lava pixels weigh more.
    """
    groups: dict[tuple[str, str], list[RunScore]] = {}
    for score in scores:
        if score.scope not in (POOLED, DATE_MEAN):
            groups.setdefault((score.method, score.run), []).append(score)
    return [
        RunScore(
            method,
            run,
            DATE_MEAN,
            float(np.mean([s.iou for s in group])),
            float(np.mean([s.f1 for s in group])),
            float(np.mean([s.area_error_ha for s in group])),
            float(np.mean([s.abs_area_error_ha for s in group])),
        )
        for (method, run), group in groups.items()
    ]


def _summary(method: str, scope: str, group: Sequence[RunScore]) -> SeedSummary:
    iou_stats = mean_std([s.iou for s in group])
    f1_stats = mean_std([s.f1 for s in group])
    error = mean_std([s.area_error_ha for s in group])
    abs_error = mean_std([s.abs_area_error_ha for s in group])
    return SeedSummary(method, scope, len(group), *iou_stats, *f1_stats, *error, *abs_error)


def summarise_seeds(scores: Sequence[RunScore]) -> list[SeedSummary]:
    """Group run scores by `(method, scope)` in first-seen order and summarise each group."""
    groups: dict[tuple[str, str], list[RunScore]] = {}
    for score in scores:
        groups.setdefault((score.method, score.scope), []).append(score)
    return [_summary(method, scope, group) for (method, scope), group in groups.items()]


def iou_of_counts(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """IoU along the last axis of `(..., 3)` `(tp, fp, fn)` counts; 1 where the union is empty."""
    tp = counts[..., 0]
    union = counts.sum(axis=-1)
    return np.divide(tp, union, out=np.ones_like(tp), where=union > 0)


def location_weights(
    n_locations: int, resamples: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """How often each tile location is drawn in each resample, shape `(resamples, n_locations)`.

    Each resample draws `n_locations` locations with replacement.
    """
    draws = rng.integers(n_locations, size=(resamples, n_locations))
    rows = np.repeat(np.arange(resamples), n_locations)
    counts = np.zeros((resamples, n_locations))
    np.add.at(counts, (rows, draws.ravel()), 1.0)
    return counts


def resampled_pooled_iou(tiles: RunTiles, weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pooled IoU of one run in every resample, shape `(resamples,)`.

    `tiles[d]` is the `(n_locations, 3)` count array of test date `d`, rows
    in the same location order on every date, and `weights` the
    `(resamples, n_locations)` draw counts, applied to every date alike.
    """
    per_location = np.sum([t.astype(np.float64) for t in tiles], axis=0)
    return iou_of_counts(weights @ per_location)


def _shared_locations(runs: Sequence[RunTiles]) -> int:
    if not runs:
        raise ValueError("a method needs at least one run")
    shapes = {tuple(t.shape for t in run) for run in runs}
    if len(shapes) != 1:
        raise ValueError(f"runs do not share the same dates and tiles: {sorted(shapes)}")
    locations = {len(t) for t in runs[0]}
    if len(locations) != 1:
        raise ValueError(f"test dates do not share the same tile locations: {sorted(locations)}")
    return locations.pop()


def _seed_means(
    iou_by_run: NDArray[np.float64], resamples: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    n_runs = iou_by_run.shape[0]
    picks = rng.integers(n_runs, size=(resamples, n_runs))
    return np.take_along_axis(iou_by_run.T, picks, axis=1).mean(axis=1)


def seed_tile_differences(
    runs_a: Sequence[RunTiles],
    runs_b: Sequence[RunTiles],
    resamples: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Bootstrap distribution of `mean_seed IoU(a) - mean_seed IoU(b)`, shape `(resamples,)`.

    Two-stage resampling. Locations: every test date covers the same tile
    grid, so one draw of tile locations with replacement is applied to every
    date (a cluster bootstrap by location) and to every run of both methods,
    which keeps the comparison paired on the reference pixels. Seeds: each
    method's runs are drawn with replacement, independently for `a` and `b`,
    because seed `k` of two architectures shares the data order but not the
    weights. The statistic is the mean over drawn runs of each run's pooled
    test IoU.

    Raises
    ------
    ValueError
        If a method has no run, the runs do not share dates and tiles, or
        the test dates differ in tile count.
    """
    weights = location_weights(_shared_locations([*runs_a, *runs_b]), resamples, rng)
    iou_a = np.stack([resampled_pooled_iou(run, weights) for run in runs_a])
    iou_b = np.stack([resampled_pooled_iou(run, weights) for run in runs_b])
    return _seed_means(iou_a, resamples, rng) - _seed_means(iou_b, resamples, rng)


def pooled_iou(run: RunTiles) -> float:
    """IoU of the `(tp, fp, fn)` counts of one run summed over dates and tiles."""
    tp, fp, fn = (int(v) for v in np.concatenate(run).sum(axis=0))
    return iou(Counts(tp, fp, fn))


def seed_t_interval(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Welch t 95 % interval of `mean(a) - mean(b)` and its degrees of freedom.

    `a` and `b` hold one pooled IoU per seed. A method with a single run
    (a deterministic threshold) contributes no variance, so against it the
    interval reduces to the one-sample t interval of the other method with
    `n - 1` degrees of freedom. Welch-Satterthwaite degrees of freedom
    otherwise.

    Raises
    ------
    ValueError
        If neither method has two runs.
    """
    variances = [(np.var(x, ddof=1) / len(x), len(x) - 1) for x in (a, b) if len(x) > 1]
    if not variances:
        raise ValueError("a t interval needs at least two runs of one method")
    difference = float(np.mean(a) - np.mean(b))
    se_squared = sum(v for v, _ in variances)
    if se_squared == 0:
        return difference, difference, float("inf")
    df = se_squared**2 / sum(v**2 / dof for v, dof in variances)
    half_width = float(stats.t.ppf(1 - (1 - CONFIDENCE) / 2, df)) * float(np.sqrt(se_squared))
    return difference - half_width, difference + half_width, float(df)


def compare_seeds(
    pair: tuple[str, str],
    runs_a: Sequence[RunTiles],
    runs_b: Sequence[RunTiles],
    resamples: int,
    rng: np.random.Generator,
) -> SeedComparison:
    """Observed difference, bootstrap percentile interval and seed-level t interval.

    Neighbouring locations are spatially correlated and three seeds give few
    distinct seed draws, so read the bootstrap interval as descriptive; the
    t interval uses the seed variation alone.
    """
    differences = seed_tile_differences(runs_a, runs_b, resamples, rng)
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    iou_a = [pooled_iou(run) for run in runs_a]
    iou_b = [pooled_iou(run) for run in runs_b]
    single_runs = len(iou_a) == len(iou_b) == 1
    t_low, t_high, t_df = (None, None, None) if single_runs else seed_t_interval(iou_a, iou_b)
    return SeedComparison(
        a=pair[0],
        b=pair[1],
        runs_a=len(runs_a),
        runs_b=len(runs_b),
        observed=float(np.mean(iou_a) - np.mean(iou_b)),
        low=float(low),
        high=float(high),
        resamples=resamples,
        t_low=t_low,
        t_high=t_high,
        t_df=t_df,
    )
