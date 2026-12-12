"""The two RQ3 sensitivity analyses of experiments/rq3_fingerprints/rq3_full_extended.py."""
import numpy as np


def test_length_reweighting_makes_the_length_model_gain_zero(rq3_extended):
    """Applied to the length-only classifier itself (model prediction = length prediction), reweighting T3 within
    each true paraphraser to T1's length-prediction distribution reproduces T1's confusion matrix exactly."""
    rng = np.random.default_rng(0)
    L = len(rq3_extended.PARAPHRASERS)
    counts = np.stack([rng.multinomial(100, rng.dirichlet(np.ones(L)), size=L) for _ in range(2)]).astype(float)
    S = np.zeros((2, L, L, L))                  # [round, true, length-only prediction, model prediction]
    for k in range(L):
        S[:, :, k, k] = counts[:, :, k]
    t1, t3_matched, missing = rq3_extended.matched_conf(S)
    assert missing == 0
    np.testing.assert_allclose(t3_matched, t1)
    assert rq3_extended.f1(t3_matched) == rq3_extended.f1(t1)


def test_length_reweighting_changes_nothing_when_lengths_already_match(rq3_extended):
    rng = np.random.default_rng(1)
    L = len(rq3_extended.PARAPHRASERS)
    t1_counts = rng.integers(1, 30, size=(L, L, L)).astype(float)
    S = np.stack([t1_counts, 2 * t1_counts])   # T3 has the same distribution, twice the texts
    _, t3_matched, _ = rq3_extended.matched_conf(S)
    np.testing.assert_allclose(t3_matched, S[1].sum(-2))


def test_permutation_importance_leaves_data_and_fitted_model_unchanged(rq3_extended):
    rng = np.random.default_rng(2)
    labels, stages = rq3_extended.PARAPHRASERS, rq3_extended.STAGES
    X_train = rng.normal(size=(200, 6))
    y_train = np.array(labels)[(X_train[:, 0] > 0) * 2 + (X_train[:, 2] > 0)]
    _, est = rq3_extended.make_model("stylometric")
    est.fit(X_train, y_train)
    coef, X_train_before = est.named_steps["clf"].coef_.copy(), X_train.copy()

    X = rng.normal(size=(60, 6))
    X_before, y, st = X.copy(), rng.choice(labels, 60), rng.choice(stages, 60)
    families = [np.array([0, 1]), np.array([2, 3, 4, 5])]
    perm = rq3_extended.permutation_confusions(est, X, y, st, families, 3, np.random.default_rng(3))

    assert perm.shape == (2, 3, 3, len(labels), len(labels))
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(X_train, X_train_before)
    np.testing.assert_array_equal(est.named_steps["clf"].coef_, coef)
    # each shuffle scores the same held-out texts: row totals per round and true class are unchanged
    base = rq3_extended.conf_by_stage(y, est.predict(X), st)
    np.testing.assert_array_equal(perm.sum(-1), np.broadcast_to(base.sum(-1), perm.shape[:-1]))
    # shuffling the family that carries the label signal changes the predictions
    assert any((perm[0, j] != base).any() for j in range(3))
