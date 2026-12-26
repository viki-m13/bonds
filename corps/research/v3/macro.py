"""Treasury futures-like excess returns from FRED constant-maturity yields, trend signals, equity/vol regime inputs."""
from sim import *
def tsy(B, name, D0):
    """Daily excess return of a constant-maturity note (roll-down ignored), per $1 notional; yields as published, day t."""
    y = B.fred(name, 0) / 100; r = np.r_[0, -D0 * np.diff(y) + .5 * D0 * D0 * 1.15 * np.diff(y) ** 2] + np.r_[0, y[:-1]] / 365 - B.rf
    return np.nan_to_num(r)
def trend(r, looks=(21, 63, 126, 252), lag=2):
    """Mean sign of trailing excess return over several lookbacks, in [-1,1]; calendar-day lookbacks scaled by 365/252."""
    c = pd.Series(np.cumsum(r)); s = sum(np.sign(c - c.shift(int(l * 365 / 252))) for l in looks) / len(looks); return s.shift(lag).fillna(0).to_numpy()
def ovl(pos, r, tc=.0001):
    """Overlay daily return for a position held from t-1, 1bp of notional per unit traded, 2bp/yr roll."""
    p = np.r_[0, pos[:-1]]; return p * r - tc * np.abs(np.diff(np.r_[0, pos])) - np.abs(p) * .0002 / 365
