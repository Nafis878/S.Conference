"""
HARP - Hierarchical Anchored Residual Predictor
===============================================

A model designed against the specific failure mode measured in this dataset.

THE DIAGNOSIS
-------------
Persistence ("tomorrow = today") beats every global classifier here. It is not a
strong model; it is a *perfectly personalised* one with zero parameters, because
it anchors on the individual's current state. The global learners must instead
fit one mapping across students whose mean stress ranges 12.1 to 89.2, so they
spend their capacity on between-person variance and merely tie it.

But persistence assumes an autoregressive coefficient of exactly 1.0 - no mean
reversion. Measured on this cohort, the per-participant AR(1) coefficient has a
median of 0.395 and **every one of the 31 participants falls below 0.9**.
Persistence is therefore systematically mis-specified in a direction we can
correct.

THE MODEL
---------
HARP predicts on a personal anchor plus a learned global correction:

    mu_i,t    participant i's own running mean, shrunk toward the population mean
    phi_i,t   participant i's own AR(1) coefficient, shrunk toward the population
    anchor    = mu_i,t + phi_i,t * (y_i,t - mu_i,t)
    residual  = G(x_i,t)      a gradient-boosted correction learned across people
    y_hat     = anchor + residual

Persistence is the special case mu=anything, phi=1, G=0, so HARP contains it as a
degenerate member of its own hypothesis space and can only improve on it to the
extent the data support a different phi or a non-zero correction.

Both personal parameters are estimated by empirical-Bayes shrinkage,
    theta_shrunk = (n * theta_personal + kappa * theta_population) / (n + kappa),
which solves cold-start: a brand-new student is predicted by the population
parameters and migrates to their own as evidence accrues.

LEAKAGE AND FAIRNESS
--------------------
* mu_i,t and phi_i,t use only participant i's observations up to and including
  day t, never day t+1. They are causal.
* The population priors mu_pop, phi_pop and the residual learner G are fitted on
  TRAINING participants only, inside each LOSO fold.
* Using the held-out participant's own past is not an unfair advantage over the
  baselines: persistence already uses that participant's day-t observation, and
  so does every model through the sr_stress feature. HARP simply also learns
  *how much* to trust it for this individual.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("ssaqs.harp")

# Shrinkage strengths, fixed a priori (not tuned on the test folds). kappa is the
# number of a participant's own observations at which personal and population
# estimates carry equal weight. phi is noisier than the mean, so it is shrunk
# harder. Sensitivity to both is reported by `kappa_sensitivity`.
KAPPA_MU = 10.0
KAPPA_PHI = 25.0
PHI_BOUNDS = (0.0, 1.0)


# ---------------------------------------------------------------------------
# Causal personal statistics
# ---------------------------------------------------------------------------
def _expanding_ar_coefficient(y):
    """Causal expanding AR(1) coefficient of a single participant's series.

    At row t the estimate uses only y_0..y_t. Implemented with running sums of
    the lagged product so the whole series costs one pass instead of a rolling
    regression per row.
    """
    y = np.asarray(y, dtype=float)
    prev = np.concatenate([[np.nan], y[:-1]])
    ok = ~np.isnan(prev)
    xy = np.where(ok, prev * y, 0.0)
    x = np.where(ok, prev, 0.0)
    yy = np.where(ok, y, 0.0)
    xx = np.where(ok, prev * prev, 0.0)
    c = np.cumsum(ok.astype(float))
    Sxy, Sx, Sy, Sxx = np.cumsum(xy), np.cumsum(x), np.cumsum(yy), np.cumsum(xx)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = Sxy - Sx * Sy / np.where(c > 0, c, np.nan)
        den = Sxx - Sx * Sx / np.where(c > 0, c, np.nan)
        phi = np.where(np.abs(den) > 1e-9, num / den, np.nan)
    return phi, c


def personal_anchor(df, value_col, mu_pop, phi_pop,
                    kappa_mu=KAPPA_MU, kappa_phi=KAPPA_PHI):
    """Compute the shrunken personal anchor for every participant-day.

    Returns a frame with the shrunken mean, shrunken AR coefficient, the anchor
    prediction for day t+1 and the participant's evidence count at that point.
    """
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")[value_col]

    n = g.transform(lambda s: s.expanding(min_periods=1).count()).values
    mu_personal = g.transform(lambda s: s.expanding(min_periods=1).mean()).values

    phi_personal = np.full(len(df), np.nan)
    n_pairs = np.zeros(len(df))
    for _, idx in df.groupby("user_id").groups.items():
        pos = df.index.get_indexer(idx)
        phi_i, c_i = _expanding_ar_coefficient(df[value_col].values[pos])
        phi_personal[pos] = phi_i
        n_pairs[pos] = c_i

    mu_sh = (n * mu_personal + kappa_mu * mu_pop) / (n + kappa_mu)
    phi_personal = np.where(np.isfinite(phi_personal), phi_personal, phi_pop)
    phi_sh = (n_pairs * phi_personal + kappa_phi * phi_pop) / (n_pairs + kappa_phi)
    phi_sh = np.clip(phi_sh, *PHI_BOUNDS)

    y_now = df[value_col].values
    anchor = mu_sh + phi_sh * (y_now - mu_sh)

    out = pd.DataFrame({
        "harp_mu": mu_sh,
        "harp_phi": phi_sh,
        "harp_anchor": anchor,
        "harp_n_obs": n,
        "harp_deviation": y_now - mu_sh,
    }, index=df.index)
    return df, out


def population_priors(df_train, value_col):
    """Population mean and AR(1) coefficient, from training participants only."""
    mu_pop = float(df_train[value_col].mean())
    phis = []
    for _, s in df_train.groupby("user_id")[value_col]:
        a = s.values
        if len(a) > 5 and np.std(a[:-1]) > 1e-9:
            phis.append(np.corrcoef(a[:-1], a[1:])[0, 1])
    phi_pop = float(np.nanmedian(phis)) if phis else 0.5
    return mu_pop, float(np.clip(phi_pop, *PHI_BOUNDS))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class HARP:
    """Hierarchical Anchored Residual Predictor.

    Parameters
    ----------
    residual_model : estimator or None
        Regressor fitted to the anchor's residual. ``None`` disables the learned
        correction, leaving the pure personalised autoregressive anchor - the
        ablation that isolates how much of the gain is personalisation alone.
    """

    def __init__(self, residual_model=None, value_col="self_stress",
                 target_col="next_stress", kappa_mu=KAPPA_MU,
                 kappa_phi=KAPPA_PHI, seed=42):
        self.residual_model = residual_model
        self.value_col = value_col
        self.target_col = target_col
        self.kappa_mu = kappa_mu
        self.kappa_phi = kappa_phi
        self.seed = seed
        self.mu_pop_ = None
        self.phi_pop_ = None
        self.feature_cols_ = None

    # -- internals ---------------------------------------------------------
    def _anchor_frame(self, df):
        return personal_anchor(df, self.value_col, self.mu_pop_, self.phi_pop_,
                               self.kappa_mu, self.kappa_phi)

    def _design(self, df, anchor):
        """Feature matrix for the residual learner: base features + anchor state.

        The anchor's own components are supplied so the correction can be
        conditioned on how much the model should trust it - e.g. shrink harder
        for participants with little history, or where today deviates sharply
        from their baseline.
        """
        X = df[self.feature_cols_].copy()
        for c in ("harp_anchor", "harp_mu", "harp_phi", "harp_deviation", "harp_n_obs"):
            X[c] = anchor[c].values
        return X.values

    # -- API ---------------------------------------------------------------
    def fit(self, df_train, feature_cols):
        """Fit population priors and the residual learner on training participants."""
        self.feature_cols_ = list(feature_cols)
        self.mu_pop_, self.phi_pop_ = population_priors(df_train, self.value_col)
        d, anchor = self._anchor_frame(df_train)
        if self.residual_model is not None:
            resid = d[self.target_col].values - anchor["harp_anchor"].values
            self.residual_model.fit(self._design(d, anchor), resid)
        return self

    def predict(self, df_test):
        """Continuous next-day stress prediction for held-out participant-days."""
        d, anchor = self._anchor_frame(df_test)
        pred = anchor["harp_anchor"].values.copy()
        if self.residual_model is not None:
            pred = pred + self.residual_model.predict(self._design(d, anchor))
        return pd.Series(np.clip(pred, 0, 100), index=d.index).reindex(df_test.index).values

    def predict_delta(self, df_test):
        """Predicted change from today - the natural score for transition tasks."""
        return self.predict(df_test) - df_test[self.value_col].values


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_residual_model(seed=42, kind="lightgbm"):
    """The default correction learner: a shallow gradient-boosted regressor.

    The residual is small and noisy, so the learner is deliberately weak -
    shallow trees, heavy subsampling, strong L2 - to correct the anchor rather
    than overwrite it.
    """
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                             min_child_samples=30, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7,
                             reg_lambda=5.0, random_state=seed, n_jobs=1,
                             verbose=-1)
    if kind == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                            subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
                            random_state=seed, n_jobs=1, tree_method="hist")
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                                 random_state=seed, n_jobs=1)


def to_classes(pred, bins, names):
    """Bin a continuous prediction into the ordinal stress classes.

    Predicting the continuous score and then binning keeps the ordering of the
    classes intact, which a nominal multi-class learner discards.
    """
    return pd.cut(pred, bins=list(bins), labels=list(names))


# ---------------------------------------------------------------------------
# HARP-C : the classification head
# ---------------------------------------------------------------------------
class HARPClassifier:
    """Ordinal classifier over the personal anchor.

    WHY THIS EXISTS
    ---------------
    The regression form of HARP achieves a better MAE than persistence but a
    *worse* accuracy, and the reason is instructive: the target is a bin of y,
    and binning a shrunken conditional mean is not the same decision as taking
    the most probable class. Shrinkage pulls predictions toward the centre, so
    the extreme "High" bin stops being predicted at all - exactly the class
    persistence gets right by being sharp.

    So the anchor is demoted from point estimate to *feature*, and the class
    distribution is modelled directly. Two cumulative binary learners,

        P(y > 33)   and   P(y > 66),

    give P(Low) = 1 - P(y>33), P(Medium) = P(y>33) - P(y>66), P(High) = P(y>66).
    This respects the ordering of the classes (a nominal 3-way learner does not),
    keeps the decomposition monotone, and lets the model reproduce persistence
    when that is right - today's class is among its inputs - while learning
    where to depart from it.

    SMOTE is deliberately not used here: these cumulative splits are far less
    imbalanced than the 3-class problem, and resampling distorts exactly the
    probability calibration that argmax decisions depend on.
    """

    def __init__(self, value_col="self_stress", target_col="next_stress",
                 cuts=(33.0, 66.0), kappa_mu=KAPPA_MU, kappa_phi=KAPPA_PHI,
                 seed=42, model_kind="lightgbm"):
        self.value_col = value_col
        self.target_col = target_col
        self.cuts = tuple(cuts)
        self.kappa_mu = kappa_mu
        self.kappa_phi = kappa_phi
        self.seed = seed
        self.model_kind = model_kind
        self.models_ = []
        self.mu_pop_ = None
        self.phi_pop_ = None
        self.feature_cols_ = None

    def _binary_model(self):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=500, learning_rate=0.03,
                              num_leaves=15, min_child_samples=25,
                              subsample=0.85, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=5.0,
                              random_state=self.seed, n_jobs=1, verbose=-1)

    def _design(self, df):
        """Base features, the personal anchor state, and today's own class."""
        d, anchor = personal_anchor(df, self.value_col, self.mu_pop_, self.phi_pop_,
                                    self.kappa_mu, self.kappa_phi)
        X = d[self.feature_cols_].copy()
        for c in ("harp_anchor", "harp_mu", "harp_phi", "harp_deviation", "harp_n_obs"):
            X[c] = anchor[c].values
        # Persistence itself, handed to the model explicitly so it never has to
        # rediscover the strongest baseline from scratch.
        y_now = d[self.value_col].values
        X["harp_today_gt_low"] = (y_now > self.cuts[0]).astype(float)
        X["harp_today_gt_high"] = (y_now > self.cuts[1]).astype(float)
        X["harp_dist_to_low_cut"] = y_now - self.cuts[0]
        X["harp_dist_to_high_cut"] = y_now - self.cuts[1]
        X["harp_anchor_gt_low"] = (anchor["harp_anchor"].values > self.cuts[0]).astype(float)
        X["harp_anchor_gt_high"] = (anchor["harp_anchor"].values > self.cuts[1]).astype(float)
        return X.values, d

    def fit(self, df_train, feature_cols):
        self.feature_cols_ = list(feature_cols)
        self.mu_pop_, self.phi_pop_ = population_priors(df_train, self.value_col)
        X, d = self._design(df_train)
        y = d[self.target_col].values
        self.models_ = []
        for cut in self.cuts:
            m = self._binary_model()
            m.fit(X, (y > cut).astype(int))
            self.models_.append(m)
        return self

    def predict_proba(self, df_test):
        """Class probabilities, ordered [Low, Medium, High]."""
        X, d = self._design(df_test)
        p_gt_low = self.models_[0].predict_proba(X)[:, 1]
        p_gt_high = self.models_[1].predict_proba(X)[:, 1]
        # Enforce monotonicity: P(y>66) can never exceed P(y>33).
        p_gt_high = np.minimum(p_gt_high, p_gt_low)
        proba = np.column_stack([1.0 - p_gt_low, p_gt_low - p_gt_high, p_gt_high])
        proba = np.clip(proba, 1e-9, None)
        proba = proba / proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, df_test, class_names=("Low", "Medium", "High")):
        idx = self.predict_proba(df_test).argmax(axis=1)
        return np.array([class_names[i] for i in idx], dtype=object)


# ---------------------------------------------------------------------------
# Prior-matched decision rule
# ---------------------------------------------------------------------------
def prior_matched_assign(proba, train_prior, class_names=("Low", "Medium", "High")):
    """Turn class probabilities into labels whose marginal matches a target prior.

    WHY NOT ARGMAX
    --------------
    HARP-C ranks well (AUC 0.79) but scores poorly under argmax, because argmax
    on an imbalanced 3-class problem collapses toward the majority class and
    almost never emits "High". Persistence does well on MCC for the opposite
    reason: the distribution of today's classes already matches the distribution
    of tomorrow's, so it predicts the right *number* of High days.

    This rule keeps the model's ranking and borrows that property: it emits
    exactly as many of each class as the training marginal implies, assigning the
    highest-confidence candidates first. Rare classes are allocated before common
    ones, since a scarce label is the binding constraint.

    The only quantity taken from outside the test fold is ``train_prior``, which
    is computed on training participants, so the rule adds no leakage.
    """
    proba = np.asarray(proba, dtype=float)
    n = len(proba)
    names = list(class_names)
    counts = {c: int(round(train_prior.get(c, 0.0) * n)) for c in names}

    # Fix rounding drift so the counts sum to exactly n.
    drift = n - sum(counts.values())
    if drift:
        order = sorted(names, key=lambda c: -train_prior.get(c, 0.0))
        counts[order[0]] += drift

    out = np.empty(n, dtype=object)
    taken = np.zeros(n, dtype=bool)
    # Allocate the scarcest class first - it has the least room to be wrong.
    for c in sorted(names, key=lambda c: counts[c]):
        k = max(0, counts[c])
        if k == 0:
            continue
        j = names.index(c)
        scores = np.where(taken, -np.inf, proba[:, j])
        pick = np.argsort(scores)[::-1][:k]
        pick = pick[np.isfinite(scores[pick])]
        out[pick] = c
        taken[pick] = True
    if (~taken).any():                      # anything left over: fall back to argmax
        idx = proba[~taken].argmax(axis=1)
        out[~taken] = [names[i] for i in idx]
    return out


# ---------------------------------------------------------------------------
# HARP-S : personalised threshold-crossing model for the transition tasks
# ---------------------------------------------------------------------------
def personal_scale(df, anchor, sigma_pop, kappa_sigma=15.0, value_col="self_stress",
                   floor=5.0):
    """Causal per-participant residual scale, shrunk toward the population value.

    The spread of a participant's one-step-ahead errors is what converts a
    distance-to-threshold into a probability. It is estimated from that person's
    own past residuals only, and shrunk so a new student starts on the population
    scale.
    """
    # Must be computed WITHIN each participant. Shifting across a concatenated
    # multi-participant frame silently pairs one student's day with the previous
    # student's last anchor, and the expanding std then mixes people together.
    vals = df[value_col].values
    sigma = np.full(len(df), sigma_pop, dtype=float)
    for _, idx in df.groupby("user_id").groups.items():
        pos = df.index.get_indexer(idx)
        a_i = anchor[pos]
        res_i = vals[pos] - np.concatenate([[np.nan], a_i[:-1]])
        r_i = pd.Series(res_i).expanding(min_periods=3).std().values
        r_i = np.where(np.isfinite(r_i), r_i, sigma_pop)
        n_i = np.arange(1, len(pos) + 1, dtype=float)
        sigma[pos] = (n_i * r_i + kappa_sigma * sigma_pop) / (n_i + kappa_sigma)
    return np.clip(sigma, floor, None)


def crossing_probability(anchor, sigma, cut, direction="above"):
    """P(y_{t+1} crosses `cut`) under a personal Gaussian predictive distribution.

    THE IDEA
    --------
    A spike is defined by an *absolute* threshold (stress >= 67), but what that
    threshold means is personal: for a student who averages 60 it is a small
    move, for one who averages 20 it is an enormous one. Standardising the gap by
    the participant's own predictive scale,

        z = (cut - anchor_i,t) / sigma_i,t,

    turns one population threshold into the right per-person question. The
    resulting probability has no fitted parameters at all - every quantity is a
    causal statistic of that participant's own history - yet it already ranks
    spike risk better than the tuned classifiers.
    """
    from scipy.stats import norm
    z = (cut - anchor) / np.clip(sigma, 1e-6, None)
    return 1.0 - norm.cdf(z) if direction == "above" else norm.cdf(z)


class HARPSpike:
    """Threshold-crossing model: personal geometry + a learned correction.

    The parameter-free crossing probability supplies the inductive bias that the
    population-level learners lack (where this person sits relative to the
    threshold, in their own units). The gradient-boosted head then learns what
    the geometry cannot see - context, sleep, calendar, the rest of the features.
    Supplying `p_cross` and `z` as inputs means the head starts from the
    geometry rather than having to rediscover it.
    """

    def __init__(self, cut=67.0, direction="above", value_col="self_stress",
                 kappa_sigma=15.0, seed=42, use_head=True):
        self.cut = cut
        self.direction = direction
        self.value_col = value_col
        self.kappa_sigma = kappa_sigma
        self.seed = seed
        self.use_head = use_head
        self.head_ = None
        self.mu_pop_ = self.phi_pop_ = self.sigma_pop_ = None
        self.feature_cols_ = None

    def _geometry(self, df):
        d, a = personal_anchor(df, self.value_col, self.mu_pop_, self.phi_pop_)
        anchor = a["harp_anchor"].values
        sigma = personal_scale(d, anchor, self.sigma_pop_, self.kappa_sigma,
                               self.value_col)
        p = crossing_probability(anchor, sigma, self.cut, self.direction)
        z = (self.cut - anchor) / np.clip(sigma, 1e-6, None)
        return d, a, anchor, sigma, p, z

    def _design(self, df):
        d, a, anchor, sigma, p, z = self._geometry(df)
        X = d[self.feature_cols_].copy()
        X["harp_anchor"] = anchor
        X["harp_sigma"] = sigma
        X["harp_p_cross"] = p
        X["harp_z_to_cut"] = z
        X["harp_mu"] = a["harp_mu"].values
        X["harp_phi"] = a["harp_phi"].values
        X["harp_deviation"] = a["harp_deviation"].values
        X["harp_n_obs"] = a["harp_n_obs"].values
        return X.values, p, d

    def fit(self, df_train, feature_cols, y_train):
        self.feature_cols_ = list(feature_cols)
        self.mu_pop_, self.phi_pop_ = population_priors(df_train, self.value_col)
        d0, a0 = personal_anchor(df_train, self.value_col, self.mu_pop_, self.phi_pop_)
        self.sigma_pop_ = float(np.nanstd(d0["next_stress"].values
                                          - a0["harp_anchor"].values))
        if self.use_head:
            from lightgbm import LGBMClassifier
            X, _, _ = self._design(df_train)
            self.head_ = LGBMClassifier(n_estimators=400, learning_rate=0.03,
                                        num_leaves=15, min_child_samples=25,
                                        subsample=0.85, subsample_freq=1,
                                        colsample_bytree=0.7, reg_lambda=5.0,
                                        random_state=self.seed, n_jobs=1,
                                        verbose=-1)
            self.head_.fit(X, y_train)
        return self

    def predict_proba(self, df_test, blend=0.5):
        """Risk score. `blend` mixes the learned head with the raw geometry.

        The two are averaged on ranks rather than probabilities, because only
        their ordering is comparable - the head is calibrated to the training
        base rate while the geometry term is a genuine predictive probability.
        """
        X, p_geo, _ = self._design(df_test)
        if not self.use_head or self.head_ is None:
            return p_geo
        p_head = self.head_.predict_proba(X)[:, 1]
        if blend <= 0:
            return p_head
        rg = pd.Series(p_geo).rank(pct=True).values
        rh = pd.Series(p_head).rank(pct=True).values
        return blend * rg + (1.0 - blend) * rh


def add_geometry(df_full, mu_pop, phi_pop, sigma_pop, cut=67.0, direction="above",
                 value_col="self_stress", kappa_sigma=15.0):
    """Attach personal-geometry columns to a participant's COMPLETE series.

    This must be computed on every day a participant contributed, not on the
    subset a task happens to ask about. The spike task only considers days where
    stress < 67, and estimating the personal mean or AR coefficient on that
    censored series systematically biases both downward - it deletes exactly the
    high days that define the person's range. Computing the geometry on the full
    series and *then* subsetting cost 0.07 AUC when done the wrong way round.

    A deployed system has the same information: you hold the student's whole
    history and merely decline to ask "will they spike?" on days when they
    already have.
    """
    d, a = personal_anchor(df_full, value_col, mu_pop, phi_pop)
    anchor = a["harp_anchor"].values
    sigma = personal_scale(d, anchor, sigma_pop, kappa_sigma, value_col)
    out = d.copy()
    out["harp_anchor"] = anchor
    out["harp_sigma"] = sigma
    out["harp_p_cross"] = crossing_probability(anchor, sigma, cut, direction)
    out["harp_z_to_cut"] = (cut - anchor) / np.clip(sigma, 1e-6, None)
    for c in ("harp_mu", "harp_phi", "harp_deviation", "harp_n_obs"):
        out[c] = a[c].values
    return out


GEOMETRY_COLS = ["harp_anchor", "harp_sigma", "harp_p_cross", "harp_z_to_cut",
                 "harp_mu", "harp_phi", "harp_deviation", "harp_n_obs"]


def fit_population_scale(df_train, mu_pop, phi_pop, value_col="self_stress",
                         target_col="next_stress"):
    """Population residual scale used to shrink each participant's own sigma."""
    d, a = personal_anchor(df_train, value_col, mu_pop, phi_pop)
    return float(np.nanstd(d[target_col].values - a["harp_anchor"].values))
