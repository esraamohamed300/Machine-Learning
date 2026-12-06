
import numpy as np

GRID = (1, 3, 5, 9, 15)
M_LOCAL = 10         
R_PRED = 3           
THRESHOLD = 0.2      


def knn_idx(A, B, k, exclude_self=False, chunk=1500):

    A = np.asarray(A, float); B = np.asarray(B, float)
    a2 = (A ** 2).sum(1)
    out = []
    for s in range(0, len(B), chunk):
        Bc = B[s:s + chunk]
        d = a2[None, :] + (Bc ** 2).sum(1)[:, None] - 2.0 * Bc @ A.T
        if exclude_self:
            d[np.arange(len(Bc)), np.arange(s, s + len(Bc))] = np.inf
        part = np.argpartition(d, k, axis=1)[:, :k]
        order = np.take_along_axis(d, part, 1).argsort(1, kind="stable")
        out.append(np.take_along_axis(part, order, 1))
    return np.vstack(out)


def fit(X, y, grid=GRID, M=M_LOCAL, t=THRESHOLD):
    y = np.asarray(y, float)
    kmax = max(grid)
    nb = knn_idx(X, X, max(kmax, M), exclude_self=True)          

    err = {k: 4 * (y == 1) * (y[nb[:, :k]].mean(1) < t) + (y == 0) * (y[nb[:, :k]].mean(1) >= t) for k in grid}
    hood = np.c_[np.arange(len(X)), nb[:, :M]]                    
    local = np.stack([err[k][hood].mean(1) for k in grid], 1)     
    ki = np.asarray(grid)[local.argmin(1)]                        
    csum = np.cumsum(y[nb[:, :kmax]], axis=1)
    cons = (2 * y + csum[np.arange(len(X)), ki - 1]) / (2 + ki)
    return {"X": np.asarray(X, float), "y": y, "k": ki, "cons": cons}


def predict(model, Xnew, r=R_PRED):
    return model["cons"][knn_idx(model["X"], Xnew, r)].mean(1)
