"""
Batch summary of all recorded sessions, following the IMS paper's processing
(Sec. III-C, III-D).

Scans <data_root>/<participant>/sliding_*/ bags and writes three CSVs:

  trials.csv    one row per run x iteration: tracking error, tool and hand
                speed, duration, tool path length, clutch presses, and the
                effective gain (tool/hand displacement; should equal the scale)
  segments.csv  one row per run x iteration x segment, with the motion scale
                over that segment (constant for fixed/step, ramped for quadratic)
  alpha.csv     per participant: power-law fit v_tool = v_ref * MSF^alpha on
                constant-scale segments, with a bootstrap 95% CI on alpha, plus
                the hand-speed ratio at each MSF relative to 1.0x

Processing, as in the paper:
  - first and last 2% of each trial (iteration) removed
  - samples where the tool moves slower than 0.5 mm/s excluded from speed means
  - tracking error = jaw tip to nearest reference point (closest_dist)
  - per-segment metrics skip each segment's first 0.3 s (settling after a
    scale change); trial metrics use every sample

Usage:
    python batch_summary.py                                  # default data root
    python batch_summary.py ~/intel_motion_scaling/bezier_data --out ~/pilot_results
    python batch_summary.py --exclude-label practice         # drop practice runs from the fit
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from read_bezier_bag_v2 import SlidingWindowBagReader

TRIM_FRACTION = 0.02
STATIC_SPEED_MM_S = 0.5
SPEED_SMOOTH_SAMPLES = 5
# Per-segment metrics skip the first 0.3 s of each segment: right after a scale
# change (step mode) the tool is still settling to the new speed, which would
# bias the per-MSF speeds used in the alpha fit toward each other
SEGMENT_SETTLE_S = 0.3
# Effective gain = tool displacement / hand displacement over 1 s windows where
# the hand moved > 5 mm and the clutch was up. Should match the scale setting;
# a mismatch means the teleop isn't applying the scale it was given.
GAIN_WINDOW_SAMPLES = 30
GAIN_MIN_HAND_MOVE_M = 0.005
BOOTSTRAP_RESAMPLES = 2000


def _tool_speed_mm_s(df):
    """Tool tip speed from consecutive tip positions (the paper's v_tool),
    lightly smoothed. psm2_velocity_magnitude is the wrist link's twist, not
    the tip's."""
    pos = df[['psm2_x', 'psm2_y', 'psm2_z']].to_numpy(dtype=float)
    t = df['timestamp'].to_numpy(dtype=float)
    speed = np.full(len(df), np.nan)
    if len(df) > 1:
        dt = np.diff(t)
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            speed[1:] = np.where(dt > 0, step / dt, np.nan) * 1000.0
    return pd.Series(speed, index=df.index).rolling(SPEED_SMOOTH_SAMPLES, center=True, min_periods=1).mean()


def _trim(df):
    n = len(df)
    k = int(np.floor(n * TRIM_FRACTION))
    return df.iloc[k:n - k] if n - 2 * k > 0 else df.iloc[0:0]


def _effective_gain(df):
    if df['mtm_x'].isna().all() or len(df) <= GAIN_WINDOW_SAMPLES:
        return np.nan
    k = GAIN_WINDOW_SAMPLES
    tip = df[['psm2_x', 'psm2_y', 'psm2_z']].to_numpy(dtype=float)
    hand = df[['mtm_x', 'mtm_y', 'mtm_z']].to_numpy(dtype=float)
    d_tool = np.linalg.norm(tip[k:] - tip[:-k], axis=1)
    d_hand = np.linalg.norm(hand[k:] - hand[:-k], axis=1)
    clutched = (df['clutch'] == True).to_numpy()  # noqa: E712
    ok = (d_hand > GAIN_MIN_HAND_MOVE_M) & ~clutched[k:] & ~clutched[:-k]
    return float(np.nanmedian(d_tool[ok] / d_hand[ok])) if ok.any() else np.nan


def _metrics(df):
    """Error/speed metrics for a block of samples (trimmed trial or segment)."""
    err = df['closest_dist'].astype(float) * 1000.0
    moving = df['tool_speed'] >= STATIC_SPEED_MM_S
    on_track = df['on_track'] == True  # noqa: E712 (column may hold None)
    hand = df['mtm_speed'].astype(float) * 1000.0
    pos = df[['psm2_x', 'psm2_y', 'psm2_z']].to_numpy(dtype=float)
    return {
        'n_samples': len(df),
        'duration_s': float(df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) if len(df) > 1 else 0.0,
        'err_mean_mm': err.mean(),
        'err_median_mm': err.median(),
        'err_rms_mm': float(np.sqrt(np.nanmean(err ** 2))) if len(err) else np.nan,
        'err_mean_on_track_mm': err[on_track].mean() if on_track.any() else np.nan,
        'pct_on_track': 100.0 * on_track.mean() if 'on_track' in df and df['on_track'].notna().any() else np.nan,
        'tool_speed_mean_mm_s': df.loc[moving, 'tool_speed'].mean(),
        'hand_speed_mean_mm_s': hand[moving].mean() if hand.notna().any() else np.nan,
        'tool_path_length_mm': float(np.nansum(np.linalg.norm(np.diff(pos, axis=0), axis=1))) * 1000.0,
        'curvature_mean_1_per_m': df['curvature'].astype(float).mean() if 'curvature' in df else np.nan,
        'effective_gain': _effective_gain(df),
        'scale_mean': df['scale'].astype(float).mean(),
        'scale_min': df['scale'].astype(float).min(),
        'scale_max': df['scale'].astype(float).max(),
    }


def _ensure_columns(df):
    for col in ('mtm_speed', 'mtm_x', 'mtm_y', 'mtm_z', 'clutch', 'on_track', 'curvature', 'clutch_count',
                'psm2_x', 'psm2_y', 'psm2_z'):
        if col not in df:
            df[col] = np.nan
    return df


def summarize_bag(bag_dir):
    """(trial rows, segment rows) for one bag."""
    reader = SlidingWindowBagReader(str(bag_dir))
    meta = reader.metadata
    df = reader.get_comprehensive_df()
    if df.empty:
        return [], []
    df = _ensure_columns(df).dropna(subset=['psm2_x', 'closest_dist']).reset_index(drop=True)

    scaling = meta.get('motion_scaling') or meta.get('motion_scaling_info') or {}
    base = {
        'participant': meta.get('participant_id', bag_dir.parent.name),
        'bag': bag_dir.name,
        'trial_label': meta.get('trial_label'),
        'mode': scaling.get('mode'),
        'ratios': ','.join(str(r) for r in scaling.get('fixed_ratios', [])),
        'layout': meta.get('layout'),
        'pattern': meta.get('pattern'),
        'num_segments': meta.get('num_segments'),
        'seed': meta.get('seed'),
        'has_hand_data': bool(df['mtm_speed'].notna().any()),
    }
    events = pd.DataFrame(reader.events)
    trials, segments = [], []
    for it, block in df.groupby('iteration', sort=True):
        block = block.copy()
        block['tool_speed'] = _tool_speed_mm_s(block)
        block = _trim(block)
        if block.empty:
            continue
        clutches = 0
        if not events.empty and 'event' in events:
            clutches = int(((events['event'] == 'clutch_press') & (events.get('iteration') == it)).sum())
        trials.append({**base, 'iteration': int(it), 'completion_pct': 100.0 * block['completion_pct'].max(),
                       'clutch_presses': clutches, **_metrics(block)})
        for seg, sblock in block.groupby('current_segment', sort=True):
            sblock = sblock[sblock['timestamp'] >= sblock['timestamp'].iloc[0] + SEGMENT_SETTLE_S]
            if len(sblock) < 3:
                continue
            segments.append({**base, 'iteration': int(it), 'segment': int(seg), **_metrics(sblock)})
    return trials, segments


def _power_law(msf, v_ref, alpha):
    return v_ref * np.power(msf, alpha)


def fit_alpha(seg_df, rng):
    """Per-participant v_tool = v_ref * MSF^alpha on constant-scale segments,
    fitted to MSF-grouped mean tool speeds (as in the paper), with a bootstrap
    95% CI on alpha from resampling segments within each MSF group."""
    rows = []
    const = seg_df[(seg_df['scale_max'] - seg_df['scale_min']) < 0.01].dropna(subset=['tool_speed_mean_mm_s']).copy()
    const['msf'] = const['scale_mean'].round(2)
    for participant, p in const.groupby('participant'):
        groups = {m: g['tool_speed_mean_mm_s'].to_numpy() for m, g in p.groupby('msf')}
        row = {'participant': participant, 'msf_levels': ','.join(str(m) for m in sorted(groups)),
               'n_segments': len(p)}
        hand = p.groupby('msf')['hand_speed_mean_mm_s'].mean()
        for m in sorted(groups):
            row[f'tool_speed_mm_s@{m}'] = float(groups[m].mean())
            if 1.0 in hand.index and hand.get(1.0, np.nan) > 0:
                row[f'hand_ratio@{m}'] = float(hand.get(m, np.nan) / hand[1.0])
        if len(groups) < 2:
            row['note'] = 'need constant-scale segments at 2+ MSF values'
            rows.append(row)
            continue
        msf = np.array(sorted(groups))
        means = np.array([groups[m].mean() for m in msf])
        try:
            (v_ref, alpha), _ = curve_fit(_power_law, msf, means, p0=(means.mean(), 0.5), maxfev=10000)
        except RuntimeError:
            row['note'] = 'fit did not converge'
            rows.append(row)
            continue
        pred = _power_law(msf, v_ref, alpha)
        ss_res = np.sum((means - pred) ** 2)
        ss_tot = np.sum((means - means.mean()) ** 2)
        boot = []
        for _ in range(BOOTSTRAP_RESAMPLES):
            bm = np.array([rng.choice(groups[m], size=len(groups[m]), replace=True).mean() for m in msf])
            try:
                boot.append(curve_fit(_power_law, msf, bm, p0=(v_ref, alpha), maxfev=5000)[0][1])
            except RuntimeError:
                pass
        row.update({'alpha': alpha, 'v_ref_mm_s': v_ref,
                    'r2': 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
                    'alpha_ci_low': np.percentile(boot, 2.5) if boot else np.nan,
                    'alpha_ci_high': np.percentile(boot, 97.5) if boot else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='Summarize all recorded sessions into trial/segment/alpha tables')
    parser.add_argument('data_root', nargs='?', default=os.path.expanduser('~/intel_motion_scaling/bezier_data'))
    parser.add_argument('--out', default=os.path.expanduser('~/pilot_results'), help='Output directory')
    parser.add_argument('--participants', nargs='*', help='Only these participant folders')
    parser.add_argument('--exclude-label', nargs='*', default=['practice'],
                        help='Trial labels left out of the alpha fit (default: practice)')
    parser.add_argument('--seed', type=int, default=0, help='Bootstrap random seed')
    args = parser.parse_args()

    root = Path(args.data_root)
    bags = sorted(p for p in root.glob('*/sliding_*') if p.is_dir())
    if args.participants:
        bags = [b for b in bags if b.parent.name in args.participants]
    trials, segments, skipped = [], [], []
    for bag in bags:
        if not (bag / 'metadata.yaml').exists():
            skipped.append(bag)
            continue
        try:
            t, s = summarize_bag(bag)
        except Exception as e:  # one bad bag shouldn't stop the batch
            print(f"  ! {bag}: {e}", file=sys.stderr)
            skipped.append(bag)
            continue
        trials += t
        segments += s

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials_df, seg_df = pd.DataFrame(trials), pd.DataFrame(segments)
    trials_df.to_csv(out / 'trials.csv', index=False)
    seg_df.to_csv(out / 'segments.csv', index=False)
    fit_df = pd.DataFrame()
    if not seg_df.empty:
        fit_input = seg_df[~seg_df['trial_label'].isin(args.exclude_label)] if args.exclude_label else seg_df
        fit_df = fit_alpha(fit_input, np.random.default_rng(args.seed))
    fit_df.to_csv(out / 'alpha.csv', index=False)

    print(f"\nBags read: {len(bags) - len(skipped)} of {len(bags)}")
    if skipped:
        print("Skipped (no metadata.yaml or unreadable; try `ros2 bag reindex <dir>`):")
        for b in skipped:
            print(f"  {b}")
    if not trials_df.empty:
        # Only meaningful where the scale is constant (whole fixed trials, or
        # single segments of step trials); a trial mixing scales has no single gain
        checks = pd.concat([trials_df, seg_df])
        checks = checks[(checks['scale_max'] - checks['scale_min']) < 0.01]
        off = checks[(checks['effective_gain'] / checks['scale_mean'] - 1).abs() > 0.15]
        if not off.empty:
            print(f"WARNING: {len(off)} trial(s)/segment(s) where tool/hand gain differs from the scale setting by "
                  f">15% (median gain/scale {np.nanmedian(off['effective_gain'] / off['scale_mean']):.2f}) "
                  f"-- the teleop may not be applying the scale (see effective_gain)")
        no_hand = trials_df.loc[~trials_df['has_hand_data'], 'bag'].unique()
        if len(no_hand):
            print(f"{len(no_hand)} run(s) have no hand (MTM) data -- recorded before the dVRK topic fix")
        cols = ['participant', 'trial_label', 'mode', 'iteration', 'scale_mean', 'effective_gain', 'err_mean_mm',
                'tool_speed_mean_mm_s', 'hand_speed_mean_mm_s', 'duration_s']
        print('\n' + trials_df[cols].round(2).to_string(index=False))
    if not fit_df.empty:
        print('\nPower-law fit per participant:')
        print(fit_df.round(3).to_string(index=False))
    print(f"\nWrote {out / 'trials.csv'}, {out / 'segments.csv'}, {out / 'alpha.csv'}")


if __name__ == '__main__':
    main()
