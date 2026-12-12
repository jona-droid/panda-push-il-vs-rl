from eval.metrics import bootstrap_ci, wilson_interval


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    lo, hi = wilson_interval(100, 100)
    assert hi > 0.999 and 0.96 < lo < 0.97


def test_bootstrap_ci_contains_mean():
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert lo <= 2.5 <= hi
