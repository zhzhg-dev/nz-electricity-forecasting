"""Out-of-time mixture of experts. Comparison only, not on the HTTP path."""
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.v4.model import raw

EXPERTS = ["cat", "net", "ramp", "seasonal"]


def experts(net, x, median):
    nn = net.predict(x) * 50 + x.ramp
    return np.column_stack([median, nn, x.ramp, x.seasonal])


def context(x, pred):
    spread = pred - pred[:, :1]
    return np.column_stack([np.ones(len(x)), np.log1p(x.lead), x.delay / 7,
                            np.log1p(x.effective), x.holiday, x.weekday >= 5,
                            x.sin, x.cos, x.profile_sd / 100, (x["last"]-1500)/400,
                            np.abs(x.diff_2.fillna(0))/100, np.abs(spread[:, 1:])/100])


def fit_gate(z, pred, y, penalty=.06):
    """Analytic softmax gradient; regularize toward neutral routing."""
    def objective(flat):
        beta = flat.reshape(z.shape[1], pred.shape[1])
        weights = softmax(z @ beta, axis=1)
        center = (weights * pred).sum(1, keepdims=True)
        diff = center - y[:, None]
        loss = np.sqrt(1 + diff**2)
        grad = z.T @ ((diff / loss) * weights * (pred-center)) / len(z)
        return loss.mean() + penalty * np.sum(beta**2), (grad + 2*penalty*beta).ravel()

    result = minimize(objective, np.zeros(z.shape[1]*pred.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(z.shape[1], pred.shape[1])


def fit_stack(bundle, train, validation):
    x, y = train
    net = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        MLPRegressor(hidden_layer_sizes=(64, 32), batch_size=512, max_iter=34, random_state=7642,
                                     tol=0., n_iter_no_change=35))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # fixed epoch budget
        net.fit(x, (y - x.ramp)/50)
    x, y = validation
    pred = experts(net, x, raw(bundle, x)[0][:, 3])
    fixed = minimize(lambda w: np.abs(pred @ w - y).mean(), np.full(4, .25),
                     method="SLSQP", bounds=[(0., 1.)]*4,
                     constraints={"type":"eq", "fun":lambda w: w.sum()-1})
    if not fixed.success:
        raise ValueError(fixed.message)
    return net, fixed.x, fit_gate(context(x, pred), pred, y)


def route(stack, x, median):
    net, fixed, gate = stack
    pred = experts(net, x, median)
    weights = softmax(context(x, pred) @ gate, axis=1)
    return pred[:, 1], pred @ fixed, (pred*weights).sum(1), weights
