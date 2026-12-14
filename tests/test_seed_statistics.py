import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from fractal_transunet.config import SeedEvaluateConfig
from fractal_transunet.evaluate import DateScore
from fractal_transunet.metrics import Counts
from fractal_transunet.seed_statistics import (
    DATE_MEAN,
    POOLED,
    compare_seeds,
    date_mean_scores,
    iou_of_counts,
    location_weights,
    mean_std,
    resampled_pooled_iou,
    run_scores,
    seed_t_interval,
    seed_tile_differences,
    summarise_seeds,
)


def date_score(date, iou, f1, error):
    return DateScore("m", date, "test", 0.0, 1.0, iou, f1, 0.0, 0.0, error, 0.0)


def random_run(rng, tiles=(12, 12)):
    return [rng.integers(0, 40, size=(n, 3)) for n in tiles]


def test_mean_and_sample_std_by_hand():
    mean, std = mean_std([0.2, 0.4, 0.6])
    assert mean == pytest.approx(0.4)
    assert std == pytest.approx(0.2)
    assert mean_std([0.5]) == (0.5, None)
    with pytest.raises(ValueError, match="no values"):
        mean_std([])


def test_run_scores_pool_counts_and_average_area_errors():
    scores = run_scores(
        "unet",
        "unet_seed1",
        [date_score("d1", 0.5, 0.6, -10.0), date_score("d2", 0.7, 0.8, 30.0)],
        Counts(tp=3, fp=1, fn=0),
    )
    assert [s.scope for s in scores] == ["d1", "d2", POOLED]
    pooled = scores[-1]
    assert pooled.iou == pytest.approx(0.75)
    assert pooled.f1 == pytest.approx(6 / 7)
    assert pooled.area_error_ha == pytest.approx(10.0)
    assert pooled.abs_area_error_ha == pytest.approx(20.0)
    assert scores[0].abs_area_error_ha == 10.0


def test_date_mean_weighs_every_test_date_equally():
    first = run_scores(
        "unet",
        "s1",
        [date_score("d1", 0.2, 0.3, -10.0), date_score("d2", 0.6, 0.5, 30.0)],
        Counts(1, 0, 99),
    )
    second = run_scores("fractal", "s1", [date_score("d1", 0.4, 0.4, 0.0)], Counts(1, 0, 0))
    means = date_mean_scores([*first, *second])
    assert [(s.method, s.run, s.scope) for s in means] == [
        ("unet", "s1", DATE_MEAN),
        ("fractal", "s1", DATE_MEAN),
    ]
    assert means[0].iou == pytest.approx(0.4)
    assert means[0].f1 == pytest.approx(0.4)
    assert means[0].area_error_ha == pytest.approx(10.0)
    assert means[0].abs_area_error_ha == pytest.approx(20.0)
    assert means[1].iou == pytest.approx(0.4)


def test_summary_groups_runs_by_method_and_scope():
    first = run_scores("unet", "s1", [date_score("d1", 0.2, 0.3, -10.0)], Counts(1, 1, 2))
    second = run_scores("unet", "s2", [date_score("d1", 0.6, 0.5, 30.0)], Counts(1, 0, 0))
    summary = {s.scope: s for s in summarise_seeds([*first, *second])}
    assert summary["d1"].runs == 2
    assert summary["d1"].iou_mean == pytest.approx(0.4)
    assert summary["d1"].iou_std == pytest.approx(np.sqrt(0.08))
    assert summary["d1"].area_error_ha_mean == pytest.approx(10.0)
    assert summary["d1"].abs_area_error_ha_mean == pytest.approx(20.0)
    assert summary[POOLED].iou_mean == pytest.approx((0.25 + 1.0) / 2)


def test_iou_of_counts_by_hand_and_empty_union():
    counts = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    assert iou_of_counts(counts).tolist() == [0.25, 1.0]


def test_resampled_pooled_iou_applies_draw_counts_by_hand():
    tiles = [np.array([[1, 0, 0], [0, 1, 1]])]
    weights = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    assert resampled_pooled_iou(tiles, weights) == pytest.approx([1.0, 0.0, 1 / 3])


def test_location_weights_draw_every_location_count_once_per_resample():
    weights = location_weights(5, 50, np.random.default_rng(0))
    assert weights.shape == (50, 5)
    assert np.all(weights.sum(axis=1) == 5)


def test_one_location_draw_is_shared_by_every_date():
    hit_on_first_date = np.array([[1, 0, 0], [0, 0, 0]])
    false_alarm_on_second_date = np.array([[0, 0, 0], [0, 1, 0]])
    run = [hit_on_first_date, false_alarm_on_second_date]
    weights = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    assert resampled_pooled_iou(run, weights) == pytest.approx([1.0, 0.0, 0.5])
    empty = [np.zeros((2, 3), dtype=np.int64)] * 2
    differences = seed_tile_differences([run], [empty], 400, np.random.default_rng(0))
    assert set(np.round(differences, 6)) == {-1.0, -0.5, 0.0}


def test_bootstrap_is_deterministic_under_a_fixed_seed():
    rng = np.random.default_rng(3)
    runs_a = [random_run(rng) for _ in range(3)]
    runs_b = [random_run(rng) for _ in range(3)]
    first = seed_tile_differences(runs_a, runs_b, 300, np.random.default_rng(7))
    again = seed_tile_differences(runs_a, runs_b, 300, np.random.default_rng(7))
    other = seed_tile_differences(runs_a, runs_b, 300, np.random.default_rng(8))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_tile_pairing_is_preserved_across_methods():
    run = random_run(np.random.default_rng(0))
    differences = seed_tile_differences([run], [run], 500, np.random.default_rng(1))
    assert np.all(differences == 0.0)
    copies = seed_tile_differences([run] * 3, [run] * 2, 500, np.random.default_rng(1))
    np.testing.assert_allclose(copies, 0.0, atol=1e-12)


def test_seed_resampling_draws_whole_runs():
    perfect = [np.array([[4, 0, 0]])]
    missed = [np.array([[0, 0, 4]])]
    half = [np.array([[2, 1, 1]])]
    differences = seed_tile_differences([perfect, missed], [half], 400, np.random.default_rng(2))
    assert set(np.round(differences, 6)) == {-0.5, 0.0, 0.5}
    result = compare_seeds(("a", "b"), [perfect, missed], [half], 10, np.random.default_rng(0))
    assert result.observed == pytest.approx(0.0)


def test_interval_brackets_a_clear_difference():
    rng = np.random.default_rng(4)
    worse = [random_run(rng) for _ in range(3)]
    better = [[t * np.array([3, 1, 1]) for t in run] for run in worse]
    result = compare_seeds(("a", "b"), better, worse, 500, np.random.default_rng(0))
    assert 0 < result.low <= result.observed <= result.high
    assert result.t_low <= result.observed <= result.t_high
    assert (result.runs_a, result.runs_b, result.resamples) == (3, 3, 500)


def test_single_runs_get_a_bootstrap_but_no_t_interval():
    rng = np.random.default_rng(5)
    result = compare_seeds(
        ("a", "b"), [random_run(rng)], [random_run(rng)], 50, np.random.default_rng(0)
    )
    assert result.low <= result.high
    assert (result.t_low, result.t_high, result.t_df) == (None, None, None)


def test_runs_on_different_tiles_are_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="same dates and tiles"):
        seed_tile_differences(
            [random_run(rng)], [random_run(rng, (12, 8))], 10, np.random.default_rng(0)
        )


def test_dates_on_different_tile_grids_are_rejected():
    run = random_run(np.random.default_rng(0), (12, 8))
    with pytest.raises(ValueError, match="same tile locations"):
        seed_tile_differences([run], [run], 10, np.random.default_rng(0))


def test_welch_interval_matches_scipy():
    a, b = [0.25, 0.27, 0.26], [0.22, 0.27, 0.24]
    low, high, df = seed_t_interval(a, b)
    reference = stats.ttest_ind(a, b, equal_var=False)
    expected = reference.confidence_interval(0.95)
    assert (low, high) == pytest.approx((expected.low, expected.high))
    assert df == pytest.approx(reference.df)


def test_t_interval_against_a_single_run_is_one_sample_by_hand():
    low, high, df = seed_t_interval([1.0, 2.0, 3.0], [0.5])
    half_width = 4.302653 / np.sqrt(3)
    assert df == pytest.approx(2.0)
    assert (low, high) == pytest.approx((1.5 - half_width, 1.5 + half_width), rel=1e-6)
    with pytest.raises(ValueError, match="at least two runs"):
        seed_t_interval([0.3], [0.2])


def test_config_rejects_comparisons_of_unknown_methods(tmp_path):
    with pytest.raises(ValidationError, match="unknown methods"):
        SeedEvaluateConfig(
            data_config=tmp_path,
            runs={"unet": (tmp_path,)},
            comparisons=(("fractal", "unet"),),
            output_dir=tmp_path,
            figures_dir=tmp_path,
        )
