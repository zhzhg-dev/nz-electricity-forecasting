"""Matched high-load risk, alert trade-offs and episode evaluation for V8."""
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from src.models.demand_v2 import ZONE
from src.v8 import paired, qmetrics, revents

MODELS = ("R0", "R1", "R2dry", "R2")
PAIRS = (("R1", "R0"), ("R2", "R2dry"), ("R2", "R0"))
CUTS = (.1, .2, .5)
BINS = np.array([0., .05, .10, .20, .40, .60, .80, 1.])


def _probability(y, p):
    positive = int(y.sum())
    if not len(y):
        return dict(n=0, high_n=0, observed=np.nan, mean_probability=np.nan,
                    brier=np.nan, pr_auc=np.nan, average_precision=np.nan)
    if positive:
        precision, recall, _ = precision_recall_curve(y, p)
        area = auc(recall, precision)
        ap = average_precision_score(y, p)
    else:
        area = ap = np.nan
    return dict(n=len(y), high_n=positive, observed=y.mean(), mean_probability=p.mean(),
                brier=np.mean((p-y)**2), pr_auc=area, average_precision=ap)


def _reliability(y, p):
    ids = np.searchsorted(BINS[1:-1], p, side="right")
    for i, (left, right) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
        mask = ids == i
        yield dict(left=left, right=right, n=mask.sum(), high_n=y[mask].sum(),
                   mean_probability=p[mask].mean() if mask.any() else np.nan,
                   observed=y[mask].mean() if mask.any() else np.nan)


def _bounds(target, diff):
    result = paired.bounds(target, diff)
    result["equal_date_delta"] = result.pop("equal_date_mw")
    return result


def _start_uncertainty(targets, starts, delta):
    """Paired change in start coverage. Keep the zero-event dates in the blocks."""
    dates = targets.tz_convert(ZONE).tz_localize(None).normalize()
    daily = pd.DataFrame({"delta": delta, "starts": starts}, index=dates).groupby(level=0).sum()
    out = {}
    for span in (7, 14):
        totals = np.zeros((paired.DRAWS, 2))
        rng = np.random.default_rng(paired.SEED)
        for segment in paired._segments(daily):
            if len(segment) < span:
                totals += segment.sum(axis=0)
            else:
                totals += paired._draw(segment, span, len(segment), rng)
        valid = totals[:, 1] > 0
        lo, hi = np.quantile(totals[valid, 0]/totals[valid, 1], [.025, .975]) if valid.any() else (
            np.nan, np.nan)
        out.update({f"lo_{span}d": lo, f"hi_{span}d": hi, f"valid_{span}d": valid.sum()})
    return out


def _decision(scores, alerts):
    ref, challenger = (scores.loc[m, "brier"] for m in ("R0", "R1"))
    base, candidate = (alerts.loc[m] for m in ("R0", "R1"))
    gain = 1-challenger/ref if ref else np.nan
    # Compare to a count bound when the reference false alarm rate is zero, too.
    ceiling = 1.05*base.false_per_100_days
    return pd.DataFrame([
        ("starts", base.starts, ">=", 50., base.starts >= 50),
        ("brier_gain", gain, ">=", .03, gain >= .03),
        ("weighted_loss", candidate.loss_4to1, "<=", base.loss_4to1,
         candidate.loss_4to1 <= base.loss_4to1),
        ("caught", candidate.caught, ">=", base.caught, candidate.caught >= base.caught),
        ("false_per_100_days", candidate.false_per_100_days, "<=", ceiling,
         candidate.false_per_100_days <= ceiling),
    ], columns=["rule", "value", "operator", "threshold", "passed"])


def _audit(frame):
    values = frame[list(MODELS)].to_numpy(float)
    if (not frame.index.equals(qmetrics._schedule()) or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()):
        raise ValueError("expected all risk strategies for every scheduled target")
    if not frame.point_fitted.equals(frame.q101_mw.notna()):
        raise ValueError("point baselines use different samples")
    keep = frame.point_fitted
    if not np.isfinite(frame.loc[keep, ["D10", "q101_mw", "ridge_mw", "gam_mw"]]).all().all():
        raise ValueError("incomplete matched point baselines")


def evaluate(frame):
    """Score complete policies on all observed slots, including fallback routes."""
    _audit(frame)
    targets = pd.DatetimeIndex(frame.target_utc)
    y = frame.actual_mw.to_numpy(float)
    actual = np.isfinite(y)
    high = y >= revents.HIGH_MW
    marked = {(m, c): revents.mark(frame, m, c) for m in MODELS for c in CUTS}
    scores, bins, warnings, contrasts, events, points, routes = [], [], [], [], [], [], []
    for period, mask in qmetrics._periods(targets):
        use = mask & actual
        t = targets[use]
        days = t.tz_convert(ZONE).normalize().nunique()
        key = dict(period=period, scheduled=mask.sum(), days=days)
        routes.append(dict(**key, n=use.sum(), high_n=high[use].sum(),
                           missing=(mask & ~actual).sum(), direct=frame.route.eq("direct")[mask].sum(),
                           r0_ridge=frame.r0_route.eq("ridge")[mask].sum(),
                           r1_platt=frame.r1_route.eq("platt")[mask].sum(),
                           r1_raw=frame.r1_route.eq("raw")[mask].sum(),
                           r2_logistic=frame.r2_route.eq("logistic")[mask].sum()))
        losses = {}
        for name in MODELS:
            p = frame[name].to_numpy(float)[use]
            losses[name] = (p-high[use])**2
            scores.append(dict(model=name, **key, **_probability(high[use], p)))
            bins.extend(dict(period=period, model=name, **row) for row in _reliability(high[use], p))
            for cutoff in CUTS:
                stats = revents.summary(marked[name, cutoff], use)
                starts = stats["starts"]
                n_high = high[use].sum()
                warnings.append(dict(model=name, threshold=cutoff, **key, **stats,
                                     n=len(t), high_n=n_high,
                                     false_per_100_days=100*stats["false"]/days if days else np.nan,
                                     missed_per_100_starts=100*(1-stats["caught"]/starts) if starts else np.nan,
                                     slot_recall=1-stats["missed"]/n_high if n_high else np.nan))

        point = use & frame.point_fitted.to_numpy()
        for model in ("gam_mw", "ridge_mw", "D10", "q101_mw"):
            err = frame[model].to_numpy()[point]-y[point]
            points.append(dict(period=period, model=model, n=len(err),
                               mae_mw=np.mean(abs(err)) if len(err) else np.nan,
                               rmse_mw=np.mean(err**2)**.5 if len(err) else np.nan,
                               bias_mw=err.mean() if len(err) else np.nan))
        if "-" in period:
            continue
        for a, b in PAIRS:
            delta = losses[a]-losses[b]
            ref = losses[b].mean()
            pair = dict(period=period, contrast=a+"-"+b)
            contrasts.append(dict(**pair, n=len(t), delta=delta.mean(),
                                  gain_fraction=-delta.mean()/ref if ref else np.nan,
                                  **_bounds(t, delta)))
            for kind in ("caught", "exact", "loose"):
                left, right = (marked[m, .2].loc[use] for m in (a, b))
                starts = left.start.to_numpy(int)
                diff = left[kind].to_numpy(int)-right[kind].to_numpy(int)
                events.append(dict(**pair, metric=kind, threshold=.2, starts=starts.sum(),
                                   recovered=(diff == 1).sum(), lost=(diff == -1).sum(),
                                   delta=diff.sum()/starts.sum() if starts.sum() else np.nan,
                                   **_start_uncertainty(t, starts, diff)))
    scores, alerts = pd.DataFrame(scores), pd.DataFrame(warnings)
    operating = alerts[(alerts.period == "all") & alerts.threshold.eq(.2)]
    decision = _decision(scores[scores.period == "all"].set_index("model"),
                         operating.set_index("model"))
    return dict(coverage=pd.DataFrame(routes), probabilities=scores,
                reliability=pd.DataFrame(bins), warnings=alerts, contrasts=pd.DataFrame(contrasts),
                events=pd.DataFrame(events), decision=decision, points=pd.DataFrame(points))
