"""Pilot study analysis (P01-P10), following the IMS paper's methods.

Reads pilot_samples.csv (from pilot_extract.py) and segments.csv / alpha.csv
(from batch_summary.py); writes figures/*.png and stats.json to --out.

Paper processing kept: first/last 2% of each run trimmed, tool speed < 0.5 mm/s
excluded from velocity analyses, 2,000 bootstrap resamples for alpha CIs.
MSF levels: 1.0 = fixed run, 0.5 / 2.0 = constant-scale segments of the step run.

Usage: python pilot_analysis.py [--res DIR]
"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

# Paper Table I (IMS): alpha, CI low, CI high, v_ref
PAPER = pd.DataFrame({
    'id': [f'P{i}' for i in range(1, 9)],
    'alpha': [0.26, 0.46, 0.45, 0.52, 0.52, 0.37, 0.36, 0.32],
    'lo': [0.18, 0.23, 0.32, 0.39, 0.28, 0.24, 0.21, 0.20],
    'hi': [0.36, 0.69, 0.57, 0.69, 0.75, 0.51, 0.51, 0.44],
    'vref': [9.1, 9.3, 6.9, 7.0, 5.6, 5.4, 7.8, 7.9]})
PAPER_ERR_MM = (1.27, 1.72)   # paper's mean tracking error range at MSF 2.0 (Sec. IV-B)

MSF = [0.5, 1.0, 2.0]
# reference palette, light mode (categorical slots 1-3, validated all-pairs)
C = {'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a',
     'ink': '#0b0b0b', 'ink2': '#52514e', 'muted': '#8a8984', 'grid': '#e4e3df', 'surface': '#fcfcfb'}
MSF_COLOR = {0.5: C['blue'], 1.0: C['orange'], 2.0: C['aqua']}
RNG = np.random.default_rng(0)
TRIM, STATIC = 0.02, 0.5


def style():
    plt.rcParams.update({
        'figure.facecolor': C['surface'], 'axes.facecolor': C['surface'], 'savefig.facecolor': C['surface'],
        'axes.edgecolor': C['muted'], 'axes.labelcolor': C['ink2'], 'xtick.color': C['ink2'],
        'ytick.color': C['ink2'], 'text.color': C['ink'], 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'legend.frameon': False, 'lines.linewidth': 2})


def boot_ci(x, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    m = RNG.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def load(res):
    d = pd.read_csv(res / 'pilot_samples.csv')
    d = d.groupby('bag', group_keys=False).apply(
        lambda g: g.iloc[int(TRIM * len(g)):len(g) - int(TRIM * len(g))])
    # tool speed from tip positions (same as batch_summary: 5-sample smoothing)
    out = []
    for _, g in d.groupby('bag', sort=False):
        g = g.copy()
        p = g[['psm2_x', 'psm2_y', 'psm2_z']].to_numpy(float)
        t = g['timestamp'].to_numpy(float)
        v = np.r_[np.nan, np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)] * 1e3
        g['tool_speed'] = pd.Series(v, index=g.index).rolling(5, center=True, min_periods=1).mean()
        g['hand_speed'] = g['mtm_speed'].astype(float) * 1e3
        g['t_rel'] = t - t[0]
        out.append(g)
    d = pd.concat(out)
    d['msf'] = d['scale'].round(2)
    return d


def level_table(d):
    """Samples at the paper's three constant MSF levels."""
    x = d[(d.trial_label == 'fixed') | ((d.trial_label == 'step') & d.msf.isin([0.5, 2.0]))].copy()
    return x[x.msf.isin(MSF)]


def per_participant_slope(tab, col):
    """Slope of col vs log2(MSF) per participant, then one-sample t-test (stand-in for
    the paper's mixed model: same fixed effect, participant-level random slope)."""
    sl = {}
    for p, g in tab.groupby('participant'):
        sl[p] = np.polyfit(np.log2(g.msf), g[col], 1)[0]
    s = pd.Series(sl)
    t = stats.ttest_1samp(s, 0)
    return s, float(s.mean()), float(t.pvalue)


def fig_error_vs_msf(tab, out):
    m = tab.groupby(['participant', 'msf']).err3d_mm.mean().unstack()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for p, r in m.iterrows():
        ax.plot(MSF, r[MSF], color=C['muted'], lw=1, alpha=0.6, marker='o', ms=3)
    mean = m[MSF].mean(); ci = np.array([boot_ci(m[k]) for k in MSF])
    ax.fill_between(MSF, ci[:, 0], ci[:, 1], color=C['blue'], alpha=0.15, lw=0)
    ax.plot(MSF, mean, color=C['blue'], marker='o', ms=8, lw=2.5, label='Group mean (95% CI)')
    for k, v in zip(MSF, mean):
        ax.annotate(f'{v:.1f} mm', (k, v), textcoords='offset points', xytext=(8, -4), color=C['ink'], fontsize=10)
    ax.axhspan(*PAPER_ERR_MM, color=C['orange'], alpha=0.18, lw=0)
    ax.text(0.52, PAPER_ERR_MM[1] + 0.25, 'IMS paper, 1.3-1.7 mm', color=C['ink2'], fontsize=9)
    ax.plot([], [], color=C['muted'], lw=1, label='Individual participants')
    ax.set_xscale('log', base=2); ax.set_xticks(MSF); ax.set_xticklabels(['0.5x', '1.0x', '2.0x'])
    ax.set_xlabel('Motion scaling factor (MSF)'); ax.set_ylabel('Mean tracking error (mm)')
    ax.set_ylim(0, None); ax.set_title('Tracking error vs. motion scale'); ax.legend(loc='upper left')
    fig.tight_layout(); fig.savefig(out / 'fig1_error_vs_msf.png', dpi=200); plt.close(fig)
    return m


def fig_error_breakdown(tab, out):
    m = tab.groupby(['participant', 'msf'])[['err_inplane_mm', 'err_depth_mm', 'err3d_mm']].mean()
    g = m.groupby('msf').mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    x = np.arange(3); w = 0.36
    for i, (col, lab, c) in enumerate([('err_inplane_mm', 'In-plane (what the screen shows)', C['blue']),
                                         ('err_depth_mm', 'Depth (toward/away from camera)', C['orange'])]):
        vals = g[col].reindex(MSF).to_numpy()
        cis = np.array([boot_ci(m.xs(k, level='msf')[col]) for k in MSF])
        ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=c, label=lab, zorder=2)
        ax.errorbar(x + (i - 0.5) * (w + 0.02), vals, yerr=[vals - cis[:, 0], cis[:, 1] - vals],
                    fmt='none', ecolor=C['ink2'], lw=1, capsize=3, zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 0.5) * (w + 0.02), v / 2, f'{v:.1f}', ha='center', color='white', fontsize=10, weight='bold')
    ax.axhspan(*PAPER_ERR_MM, color=C['muted'], alpha=0.2, lw=0)
    ax.text(-0.5, PAPER_ERR_MM[0] - 0.35, 'IMS paper total error', ha='left', color=C['ink2'], fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(['0.5x', '1.0x', '2.0x']); ax.set_xlabel('Motion scaling factor (MSF)')
    ax.set_ylabel('Mean error component (mm)'); ax.set_title('Depth error dominates')
    ax.legend(loc='upper left'); fig.tight_layout(); fig.savefig(out / 'fig2_error_breakdown.png', dpi=200); plt.close(fig)
    return g


def power(m, vref, a):
    return vref * m ** a


def fit_alpha(points):
    """points: DataFrame msf, tool_speed (segment/run means). Fit on MSF-grouped means,
    bootstrap over points within each level."""
    g = points.groupby('msf').tool_speed.mean()
    (vref, a), _ = curve_fit(power, g.index.to_numpy(float), g.to_numpy(), p0=[10, 0.5], maxfev=10000)
    boots = []
    for _ in range(2000):
        rs = points.groupby('msf', group_keys=False).apply(lambda q: q.sample(len(q), replace=True, random_state=RNG.integers(1e9)))
        gb = rs.groupby('msf').tool_speed.mean()
        try:
            boots.append(curve_fit(power, gb.index.to_numpy(float), gb.to_numpy(), p0=[vref, a], maxfev=5000)[0][1])
        except RuntimeError:
            pass
    pred = power(g.index.to_numpy(float), vref, a)
    r2 = 1 - np.sum((g - pred) ** 2) / np.sum((g - g.mean()) ** 2) if len(g) > 2 else np.nan
    return a, vref, *np.percentile(boots, [2.5, 97.5]), r2


def segment_points(tab):
    """Per-segment mean tool speed (moving samples only) at each MSF level."""
    mv = tab[tab.tool_speed >= STATIC]
    return mv.groupby(['participant', 'bag', 'current_segment', 'msf']).agg(
        tool_speed=('tool_speed', 'mean'), hand_speed=('hand_speed', 'mean'),
        on_track=('on_track', 'mean')).reset_index()


def fig_power_law(seg, fits, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    xs = np.geomspace(0.5, 2.0, 50)
    lv = seg.groupby(['participant', 'msf']).tool_speed.mean().unstack()
    for p, r in lv.iterrows():
        ax.scatter(MSF, r[MSF], s=14, color=C['muted'], alpha=0.7, zorder=2)
        f = fits.loc[p]; ax.plot(xs, power(xs, f.vref, f.alpha), color=C['muted'], lw=1, alpha=0.5)
    gm = lv[MSF].mean()
    (vref, a), _ = curve_fit(power, np.array(MSF), gm.to_numpy(), p0=[10, 0.5])
    ax.plot(xs, power(xs, vref, a), color=C['blue'], lw=2.5, label=f'Group fit: alpha = {a:.2f}')
    ax.scatter(MSF, gm, s=60, color=C['blue'], zorder=3, edgecolor=C['surface'], linewidth=2)
    ax.plot(xs, power(xs, vref, 1.0), color=C['ink2'], ls='--', lw=1.2, label='alpha = 1 (no compensation)')
    ax.plot(xs, power(xs, vref, 0.0), color=C['ink2'], ls=':', lw=1.2, label='alpha = 0 (full compensation)')
    ax.plot(xs, power(xs, vref, 0.41), color=C['orange'], lw=2, label='IMS paper mean slope: alpha = 0.41')
    ax.set_xscale('log', base=2); ax.set_yscale('log', base=2)
    ax.set_xticks(MSF); ax.set_xticklabels(['0.5x', '1.0x', '2.0x'])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel('Motion scaling factor (MSF)'); ax.set_ylabel('Mean tool speed (mm/s, log scale)')
    ax.set_title('Tool speed vs. scale: power-law fits')
    ax.legend(loc='upper left', fontsize=9); fig.tight_layout()
    fig.savefig(out / 'fig3_power_law.png', dpi=200); plt.close(fig)
    return a, vref


def fig_alpha_forest(fits, within, out):
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ours = fits.sort_index()
    y = np.arange(len(ours))[::-1] + len(PAPER) + 1.5
    ax.errorbar(ours.alpha, y, xerr=[ours.alpha - ours.lo, ours.hi - ours.alpha], fmt='o', color=C['blue'],
                ms=7, lw=1.5, capsize=0, label='This pilot: 3-level fit (95% CI)')
    ax.scatter(within.reindex(ours.index), y - 0.3, marker='D', s=30, color=C['aqua'], zorder=3,
               label='This pilot: within step run only')
    yp = np.arange(len(PAPER))[::-1]
    ax.errorbar(PAPER.alpha, yp, xerr=[PAPER.alpha - PAPER.lo, PAPER.hi - PAPER.alpha], fmt='s',
                color=C['orange'], ms=6, lw=1.5, capsize=0, label='IMS paper (Table I)')
    ax.axvline(0.41, color=C['orange'], lw=1, ls='--'); ax.axvline(ours.alpha.mean(), color=C['blue'], lw=1, ls='--')
    ax.axvspan(-0.2, 0, color=C['grid'], alpha=0.6, lw=0); ax.axvspan(1, 1.5, color=C['grid'], alpha=0.6, lw=0)
    ax.set_yticks(list(y) + list(yp)); ax.set_yticklabels(list(ours.index) + [f'IMS {p}' for p in PAPER.id], fontsize=9)
    ax.set_xlim(-0.1, 1.45); ax.set_xlabel('Adaptation exponent alpha  (0 = full compensation, 1 = none)')
    ax.set_title('alpha per participant vs. the IMS paper')
    ax.legend(loc='lower right', fontsize=8.5); ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(out / 'fig4_alpha_forest.png', dpi=200); plt.close(fig)


def fig_hand_ratio(seg, out):
    lv = seg.groupby(['participant', 'msf']).hand_speed.mean().unstack()
    ratio = lv[MSF].div(lv[1.0], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for p, r in ratio.iterrows():
        bad = r[2.0] > 1
        ax.plot(MSF, r, color=C['orange'] if bad else C['muted'], lw=1.4 if bad else 1, alpha=0.8, marker='o', ms=3)
    ax.plot(MSF, ratio.mean(), color=C['blue'], lw=2.5, marker='o', ms=8, label='Group mean')
    ax.plot(MSF, [2, 1, 0.5], color=C['ink2'], ls=':', lw=1.2, label='Full compensation (1/MSF)')
    ax.axhline(1, color=C['ink2'], ls='--', lw=1, label='No compensation')
    faster = ', '.join(ratio.index[ratio[2.0] > 1])
    ax.plot([], [], color=C['orange'], lw=1.4, label=f'Hand faster at 2.0x than 1.0x\n({faster})')
    ax.set_xscale('log', base=2); ax.set_xticks(MSF); ax.set_xticklabels(['0.5x', '1.0x', '2.0x'])
    ax.set_xlabel('Motion scaling factor (MSF)'); ax.set_ylabel('Hand speed / hand speed at 1.0x')
    ax.set_title('Hand speed response (paper Fig. 2b)'); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'fig5_hand_ratio.png', dpi=200); plt.close(fig)
    return ratio


def fig_curvature_heatmap(tab, out):
    t = tab.copy()
    t['kappa'] = t.curvature.astype(float) / 1000.0  # 1/m -> 1/mm
    # quartile-ish bins: these paths never reach the paper's circles (0.09-0.21 /mm)
    edges = [0, 0.004, 0.01, 0.02, np.inf]
    labels = ['<0.004 (near straight)', '0.004-0.01', '0.01-0.02', '>0.02 (curviest)']
    t['kbin'] = pd.cut(t.kappa, edges, labels=labels, right=False)
    pm = t.groupby(['participant', 'kbin', 'msf'], observed=True).err3d_mm.mean()
    h = pm.groupby(['kbin', 'msf'], observed=True).mean().unstack().reindex(labels)[MSF]
    share = t.groupby('kbin', observed=True).size().reindex(labels) / len(t)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(h.to_numpy(), cmap='Blues', aspect='auto', vmin=0)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.iat[i, j]
            ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=11,
                    color='white' if v > 0.6 * np.nanmax(h.to_numpy()) else C['ink'])
    ax.set_xticks(range(3)); ax.set_xticklabels(['0.5x', '1.0x', '2.0x'])
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([f'{l}\n{s:.0%} of time' for l, s in zip(labels, share)], fontsize=8.5)
    ax.set_xlabel('Motion scaling factor (MSF)'); ax.set_ylabel('Path curvature (1/mm)')
    ax.grid(False); ax.set_title('Error (mm): curvature x MSF')
    fig.colorbar(im, ax=ax, label='Mean tracking error (mm)', shrink=0.85)
    fig.tight_layout(); fig.savefig(out / 'fig6_curvature_msf.png', dpi=200); plt.close(fig)
    return h


def fig_switch(d, out):
    st = d[d.trial_label == 'step'].sort_values(['bag', 'timestamp'])
    win = np.arange(-3, 6.01, 0.1); res = {'up': [], 'down': []}
    for _, g in st.groupby('bag'):
        sc = g.scale.to_numpy(); t = g.timestamp.to_numpy(); v = g.tool_speed.to_numpy(); h = g.hand_speed.to_numpy()
        for i in np.where(np.diff(sc) != 0)[0]:
            kind = 'up' if sc[i + 1] > sc[i] else 'down'
            rel = t - t[i + 1]
            res[kind].append((np.interp(win, rel, v, left=np.nan, right=np.nan),
                              np.interp(win, rel, h, left=np.nan, right=np.nan)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, kind, title in [(axes[0], 'up', 'Switch 0.5x -> 2.0x'), (axes[1], 'down', 'Switch 2.0x -> 0.5x')]:
        arr = np.array(res[kind])
        for k, (lab, c) in enumerate([('Tool speed', C['blue']), ('Hand speed', C['orange'])]):
            m = np.nanmean(arr[:, k], axis=0); ax.plot(win, m, color=c, label=lab)
        ax.axvline(0, color=C['ink2'], lw=1, ls='--')
        ax.set_title(f'{title}  (n = {len(arr)})', fontsize=11); ax.set_xlabel('Time from scale change (s)')
    axes[0].set_ylabel('Speed (mm/s)'); axes[0].legend(fontsize=9)
    fig.suptitle('Response to a scale change during the step run', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(); fig.savefig(out / 'fig7_switch_response.png', dpi=200); plt.close(fig)
    out_stats = {}
    for kind in res:
        arr = np.array(res[kind]); tool = np.nanmean(arr[:, 0], axis=0); hand = np.nanmean(arr[:, 1], axis=0)
        pre = lambda a: float(np.nanmean(a[(win >= -2) & (win < 0)]))
        post = lambda a, lo, hi: float(np.nanmean(a[(win >= lo) & (win < hi)]))
        out_stats[kind] = {'n': len(arr), 'tool_pre': pre(tool), 'tool_0_1s': post(tool, 0, 1), 'tool_2_5s': post(tool, 2, 5),
                           'hand_pre': pre(hand), 'hand_0_1s': post(hand, 0, 1), 'hand_2_5s': post(hand, 2, 5)}
    return out_stats


def fig_quadratic(d, fits, out):
    q = d[(d.trial_label == 'quadratic') & (d.tool_speed >= STATIC)].copy()
    bins = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.01])
    q['sbin'] = pd.cut(q.scale, bins, right=False)
    rows = []
    for (p, b), g in q.groupby(['participant', 'sbin'], observed=True):
        f = fits.loc[p]; s = g.scale.mean()
        rows.append({'participant': p, 'scale': s, 'measured': g.tool_speed.mean(),
                     'pred_model': power(s, f.vref, f.alpha), 'pred_naive': f.vref * s})
    r = pd.DataFrame(rows)
    err_model = np.mean(np.abs(r.pred_model - r.measured) / r.measured)
    err_naive = np.mean(np.abs(r.pred_naive - r.measured) / r.measured)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    lim = [0, max(r.measured.max(), r.pred_naive.max()) * 1.05]
    ax.plot(lim, lim, color=C['ink2'], lw=1, ls='--')
    ax.scatter(r.measured, r.pred_naive, s=22, color=C['orange'], alpha=0.8,
               label=f'Naive v_ref x MSF (mean error {err_naive:.0%})')
    ax.scatter(r.measured, r.pred_model, s=22, color=C['blue'], alpha=0.9,
               label=f'Per-person power law (mean error {err_model:.0%})')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    ax.set_xlabel('Measured tool speed in quadratic run (mm/s)'); ax.set_ylabel('Predicted tool speed (mm/s)')
    ax.set_title('Predicting the quadratic run'); ax.legend(fontsize=8.5, loc='upper left')
    fig.tight_layout(); fig.savefig(out / 'fig8_quadratic_prediction.png', dpi=200); plt.close(fig)
    return float(err_model), float(err_naive)


def fig_on_track(seg_all, out):
    m = seg_all.groupby(['participant', 'msf']).on_track.mean().unstack()[MSF] * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(3); mean = m.mean()
    ax.bar(x, mean, 0.55, color=[MSF_COLOR[k] for k in MSF], zorder=2)
    for i, k in enumerate(MSF):
        ax.scatter(np.full(len(m), i) + RNG.uniform(-0.12, 0.12, len(m)), m[k], s=14, color=C['ink2'], zorder=3)
        ax.text(i, 3, f'{mean[k]:.0f}%', ha='center', color='white', weight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['0.5x', '1.0x', '2.0x']); ax.set_ylim(0, 100)
    ax.set_xlabel('Motion scaling factor (MSF)'); ax.set_ylabel('% of time tip within 4.5 mm of path')
    ax.set_title('Time on the path drops at 2.0x'); ax.grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(out / 'fig9_on_track.png', dpi=200); plt.close(fig)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.expanduser('~/pilot_results'))
    res = Path(ap.parse_args().res); out = res / 'figures'; out.mkdir(exist_ok=True)
    style()
    d = load(res)
    tab = level_table(d)
    S = {}

    err_pp = fig_error_vs_msf(tab, out)
    brk = fig_error_breakdown(tab, out)
    S['error_by_msf_mean'] = err_pp[MSF].mean().round(2).to_dict()
    S['error_by_msf_sd'] = err_pp[MSF].std().round(2).to_dict()
    S['error_components_by_msf'] = brk.round(2).to_dict()
    S['depth_share_of_sq_error'] = float((tab.err_depth_mm ** 2).mean() / (tab.err3d_mm ** 2).mean())
    S['depth_signed_mean_mm'] = float(tab.depth_signed_mm.mean())
    for col in ['err3d_mm', 'err_inplane_mm', 'err_depth_mm']:
        s, mean, p = per_participant_slope(tab, col)
        S[f'slope_{col}_per_doubling'] = {'mean': mean, 'p': p, 'n_positive': int((s > 0).sum())}
    S['error_cv_between_participants_at_1x'] = float(err_pp[1.0].std() / err_pp[1.0].mean())

    seg = segment_points(tab)
    fits = {}
    for p, g in seg.groupby('participant'):
        a, vref, lo, hi, r2 = fit_alpha(g)
        fits[p] = {'alpha': a, 'vref': vref, 'lo': lo, 'hi': hi, 'r2': r2}
    fits = pd.DataFrame(fits).T.astype(float)
    lv = seg[seg.trial_label == 'step'] if 'trial_label' in seg else None
    st_lv = seg[seg.bag.isin(d[d.trial_label == 'step'].bag.unique())].groupby(['participant', 'msf']).tool_speed.mean().unstack()
    within = np.log2(st_lv[2.0] / st_lv[0.5]) / 2
    ga, gv = fig_power_law(seg, fits, out)
    fig_alpha_forest(fits, within, out)
    ratio = fig_hand_ratio(seg, out)
    S['alpha_fits'] = fits.round(3).to_dict(orient='index')
    S['alpha_mean_sd'] = [float(fits.alpha.mean()), float(fits.alpha.std())]
    S['alpha_within_step_mean_sd'] = [float(within.mean()), float(within.std())]
    S['alpha_within_step'] = within.round(3).to_dict()
    S['vref_mean_sd'] = [float(fits.vref.mean()), float(fits.vref.std())]
    S['group_alpha'] = float(ga)
    S['alpha_vs_paper_welch_p'] = float(stats.ttest_ind(fits.alpha, PAPER.alpha, equal_var=False).pvalue)
    S['alpha_within_vs_paper_welch_p'] = float(stats.ttest_ind(within, PAPER.alpha, equal_var=False).pvalue)
    S['alpha_var_vs_paper_levene_p'] = float(stats.levene(fits.alpha, PAPER.alpha).pvalue)
    S['hand_faster_at_2x'] = list(ratio.index[ratio[2.0] > 1])
    S['hand_ratio_mean'] = ratio.mean().round(3).to_dict()

    h = fig_curvature_heatmap(tab, out)
    S['curv_msf_error'] = {str(k): v for k, v in h.round(2).to_dict(orient='index').items()}
    S['switch'] = fig_switch(d, out)
    S['quadratic_pred_error_model'], S['quadratic_pred_error_naive'] = fig_quadratic(d, fits, out)
    ot = fig_on_track(segment_points(tab.assign(tool_speed=tab.tool_speed.fillna(1))), out)
    S['on_track_pct_by_msf'] = ot.mean().round(1).to_dict()
    S['on_track_pp'] = ot.round(0).to_dict(orient='index')
    S['duration_by_run'] = d.groupby(['participant', 'trial_label']).t_rel.max().unstack().round(0).to_dict(orient='index')

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    (res / 'stats.json').write_text(json.dumps(clean(S), indent=1))
    print(json.dumps(clean(S), indent=1))


if __name__ == '__main__':
    main()
