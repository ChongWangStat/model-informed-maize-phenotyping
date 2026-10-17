"""Faithful port of height_measure.R (KAT4IA) and late_height_measure.R (SS-CNN).
Heights come out in pixels of the working grid, exactly as in the R code; no cm conversion here."""
import numpy as np

def loess_q(y, span=0.05):
    """R loess(y~x, span) default: degree 2, tricube weights, family gaussian; evaluated at the data x."""
    n = len(y); x = np.arange(1, n + 1, dtype=float); k = max(int(np.ceil(span * n)), 4); out = np.empty(n)
    for i in range(n):
        d = np.abs(x - x[i]); idx = np.argpartition(d, k - 1)[:k]; h = d[idx].max()
        w = (1 - (d[idx] / h) ** 3) ** 3 if h > 0 else np.ones(k)
        X = np.stack([np.ones(k), x[idx] - x[i], (x[idx] - x[i]) ** 2], 1)
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y[idx] * np.sqrt(w), rcond=None)[0]
        out[i] = beta[0]
    return out

def first_row_peak(img, cr0=0.2, cr1=0.05, cr2=0.075, sep=10):
    """Front-row band from the bottom-up row profile. Returns (top_row, bottom_row) as 1-based R indices."""
    n1 = img.shape[0]; row_mean = img.mean(1)[::-1]
    s = np.maximum(loess_q(row_mean, 0.05), 0)
    ind1 = np.where(s > s.max() * cr0)[0] + 1                       # 1-based
    temp = np.where(np.diff(ind1) > sep)[0] + 1
    ind2 = len(ind1) if len(temp) == 0 else temp[0]                  # R: ind2 <- temp[1]  (an index into ind1)
    ind3 = int(np.argmax(s[ind1[:ind2] - 1])) + 1
    ind_peak = ind1[ind3 - 1]
    lb = np.where(s[:ind_peak] > cr1 * s[ind_peak - 1])[0]
    ind_lb = lb[0] + 1 if len(lb) else 1
    ub = np.where(s[ind_peak - 1:] < cr2 * s[ind_peak - 1])[0]
    ind_ub = ind_peak + ub[0] if len(ub) else n1                     # R: ind_peak + which(...)[1]  (1-based which)
    return (n1 - ind_ub + 1, n1 - ind_lb + 1)

def cpt_mean_amoc(x):
    """changepoint::cpt.mean(x, Q=1) location: single mean shift minimising SSE. Returns R's cpts() (1-based last index of segment 1)."""
    x = np.asarray(x, float); n = len(x); best, arg = np.inf, 1
    for t in range(1, n):
        sse = ((x[:t] - x[:t].mean()) ** 2).sum() + ((x[t:] - x[t:].mean()) ** 2).sum()
        if sse < best: best, arg = sse, t
    return arg

def column_peaks_early(img, row_ind, p=2, cr0=0.2, sep=50):
    img1 = img[row_ind[0] - 1:row_ind[1], :]; col_mean = img1.mean(0)
    ind1 = np.where(col_mean ** p > (col_mean ** p).max() * cr0)[0] + 1
    ind2 = np.where(np.diff(ind1) > sep)[0] + 1
    n_peak = len(ind2) + 1; ind2 = np.concatenate([[0], ind2, [len(ind1)]])
    peaks = []
    for i in range(n_peak):
        seg = ind1[ind2[i]:ind2[i + 1]]; peaks.append(seg[int(np.argmax(col_mean[seg - 1]))])
    return n_peak, np.array(peaks)

def height_measure(img, cr1=0.1, cr2=0.1, cr=0.05):
    """Early-stage single-plant extent (rows) inside its column band. Returns (m_ind, row_lb, row_ub) 1-based or NaNs."""
    if img.sum() == 0: return (np.nan, np.nan, np.nan)
    n1, n2 = img.shape; col_mean = img.mean(0); max_col = col_mean.max(); m = int(np.argmax(col_mean)) + 1
    flag_lb = col_mean[:m] < cr1 * max_col
    col_lb = (np.where(flag_lb)[0][-1] + 1) if flag_lb.any() else 1
    flag_ub = col_mean[m - 1:] < cr2 * max_col
    col_ub = (np.where(flag_ub)[0][0] + m) if flag_ub.any() else n2
    row_mean = img[:, col_lb - 1:col_ub].mean(1); rows = np.where(row_mean > cr * row_mean.max())[0] + 1
    return (m, rows[0], rows[-1])

def height_measure_late(img, cr1=0.1, cr2=0.1, cr3=0.05, cr4=0.025):
    if img.sum() == 0: return (np.nan, np.nan, np.nan)
    n1, n2 = img.shape; col_mean = img.mean(0); col_mean1 = img[n1 // 2 - (1 if n1 % 2 == 0 else 0):, :].mean(0)
    max_col = col_mean.max(); m = int(np.argmax(col_mean1)) + 1
    flag_lb = col_mean[:m] < cr1 * max_col; col_lb = (np.where(flag_lb)[0][-1] + 1) if flag_lb.any() else 1
    flag_rb = col_mean[m - 1:] < cr2 * max_col; col_rb = (np.where(flag_rb)[0][0] + m) if flag_rb.any() else n2
    row_mean = img[:, col_lb - 1] if col_lb == col_rb else img[:, col_lb - 1:col_rb].mean(1)
    max_row = row_mean.max(); mr = int(np.argmax(row_mean)) + 1
    fl = row_mean[:mr] < cr3 * max_row; row_lb = (np.where(fl)[0][-1] + 1) if fl.any() else 1
    fu = row_mean[mr - 1:] < cr4 * max_row; row_ub = (np.where(fu)[0][0] + mr) if fu.any() else n1
    return (m, row_lb, row_ub)

def row_cut_late(img, cr1=0.075, cr2=0.025):
    n1 = img.shape[0]; s = np.maximum(loess_q(img.mean(1), 0.05), 0); pk = int(np.argmax(s)) + 1
    i1 = np.where(s[:pk] < cr1 * s.max())[0] + 1; i2 = pk + np.where(s[pk - 1:] < cr2 * s.max())[0]
    return (i1.max() if len(i1) else 1, i2.min() if len(i2) else n1)

def column_peaks_late(img, row_ind, p=1, cr0=0.4, sep=30):
    img1 = img[row_ind[0] - 1:row_ind[1], :]; col_mean = img1.mean(0)
    ind1 = np.where(col_mean ** p > (col_mean ** p).max() * cr0)[0] + 1
    ind2 = np.where(np.diff(ind1) > sep)[0] + 1; n_peak = len(ind2) + 1
    if n_peak == 1: return 1, np.array([1, img.shape[1]])
    ind2 = np.concatenate([[0], ind2, [len(ind1)]]); peaks = []
    for i in range(n_peak):
        seg = ind1[ind2[i]:ind2[i + 1]]; peaks.append(seg[int(np.argmax(col_mean[seg - 1]))])
    peaks = np.array(peaks); cut0 = np.floor((peaks[1:] + peaks[:-1]) / 2).astype(int)
    return n_peak, np.concatenate([[1], cut0, [img.shape[1]]])

def early_sequence(masks, cr10=0.1, cr11=0.025, cr12=0.075, sep1=10, p=2, cr20=0.2, sep2=50, cr31=0.1, cr32=0.1, cr3=0.025, K_override=None):
    """column_row_early + height_measure_seq with the parameter values the authors ran (script tail). masks: list of 0/1 arrays in time order."""
    nn = len(masks); height = np.zeros(nn); cut = np.zeros((nn, 2), int)
    for i, m in enumerate(masks):
        cut[i] = first_row_peak(m, cr10, cr11, cr12, sep1); height[i] = cut[i, 1] - cut[i, 0]
    change_ind = cpt_mean_amoc(height) - 1 + 1                       # R: cpts(...) - 1 ; cpts is 1-based last index of segment 1 -> our arg is that; minus 1
    change_ind = cpt_mean_amoc(height) - 1
    if change_ind < 2: change_ind = nn                                # degenerate: no change found -> use all
    bound = np.quantile(height[change_ind:], 0.5) if change_ind < nn else np.inf
    use0 = np.where(height[:change_ind] < bound)[0]
    n_plant = np.zeros(change_ind, int); peaks = []
    for i in range(change_ind):
        n, pk = column_peaks_early(masks[i], cut[i], p, cr20, sep2); n_plant[i] = n; peaks.append(pk)
    vals, cnts = np.unique(n_plant, return_counts=True); plant_num = int(vals[np.argmax(cnts)]) if K_override is None else int(K_override)
    use1 = np.where(n_plant == plant_num)[0]; use = np.intersect1d(use0, use1)
    if len(use) == 0: return dict(change_ind=change_ind, plant_num=plant_num, use=use, heights=np.zeros((plant_num, 0)))
    col_mat = np.stack([peaks[i] for i in use]); mean_peaks = col_mat.mean(0)
    de = np.median(col_mat, 1) - np.median(mean_peaks)
    final_peaks = mean_peaks[None, :] + de[:, None]
    W = masks[0].shape[1]; cuts = np.zeros((len(use), plant_num + 1), int)
    for r in range(len(use)):
        c0 = np.floor((final_peaks[r, 1:] + final_peaks[r, :-1]) / 2).astype(int)
        delta = int(np.max(np.diff(c0))) if len(c0) > 1 else int(c0[0])
        cuts[r] = np.concatenate([[max(1, c0[0] - delta)], c0, [min(W, c0[-1] + delta)]])
    H = np.full((plant_num, len(use)), np.nan); col_pos = np.full((plant_num, len(use)), np.nan)
    for r, i in enumerate(use):
        rows = slice(cut[i, 0] - 1, cut[i, 1])
        for j in range(plant_num):
            sub = masks[i][rows, cuts[r, j] - 1:cuts[r, j + 1]]
            mi, lb, ub = height_measure(sub, cr31, cr32, cr3)
            H[j, r] = ub - lb; col_pos[j, r] = (cuts[r, j] - 1 + mi) if not np.isnan(mi) else np.nan
    return dict(change_ind=change_ind, plant_num=plant_num, use=use, heights=H, col_pos=col_pos, row_cut=cut, cuts=cuts, row_height=height)

def late_sequence(masks, K, cr11=0.075, cr12=0.025, p=2, cr20=0.4, sep=30, cr31=0.15, cr32=0.15, cr33=0.025, cr34=0.01):
    """height_measure_late_seq with the authors' growth_curve_est.R settings. Returns per-image (n_plant, heights, col positions)."""
    out = []
    for m in masks:
        rc = row_cut_late(m, cr11, cr12); n, cuts = column_peaks_late(m, rc, p, cr20, sep)
        hh, cp = [], []
        for j in range(n):
            sub = m[rc[0] - 1:rc[1], cuts[j] - 1:cuts[j + 1]]; mi, lb, ub = height_measure_late(sub, cr31, cr32, cr33, cr34)
            hh.append(ub - lb); cp.append((cuts[j] - 1 + mi) if not np.isnan(mi) else np.nan)
        out.append(dict(n_plant=n, heights=np.array(hh, float), col_pos=np.array(cp, float), row_cut=rc, cuts=cuts))
    return out
