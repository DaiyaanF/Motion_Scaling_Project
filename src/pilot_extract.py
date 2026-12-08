"""Pull every sample of the P01-P10 study runs into one table (pilot_samples.csv)
with the tracking error split into in-plane and depth parts.

Usage: python pilot_extract.py [--root DIR] [--out DIR]
"""
import argparse, contextlib, io, os
from pathlib import Path
import numpy as np, pandas as pd
from read_bezier_bag_v2 import SlidingWindowBagReader

PARTICIPANTS = [f'P{i:02d}' for i in range(1, 11)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.expanduser('~/intel_motion_scaling/bezier_data'))
    ap.add_argument('--out', default=os.path.expanduser('~/pilot_results'))
    a = ap.parse_args()
    frames, paths = [], []
    for p in PARTICIPANTS:
        for bag in sorted(Path(a.root, p).glob('sliding_*')):
            if not (bag / 'metadata.yaml').exists():
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                r = SlidingWindowBagReader(str(bag))
                df = r.get_comprehensive_df()
            m = r.metadata
            label = m.get('trial_label')
            if label not in ('fixed', 'step', 'quadratic') or df.empty:
                continue
            pts = np.asarray(r.trajectory_points, dtype=float)
            df = df.dropna(subset=['psm2_x', 'closest_dist']).reset_index(drop=True)
            tip = df[['psm2_x', 'psm2_y', 'psm2_z']].to_numpy(float)
            # nearest path point, searched around progress like the collector
            lo = np.clip(df['progress_idx'].to_numpy(int) - 100, 0, len(pts) - 1)
            hi = np.clip(df['progress_idx'].to_numpy(int) + 200, 1, len(pts))
            near, d3, dxy = np.empty((len(df), 3)), np.empty(len(df)), np.empty(len(df))
            for i in range(len(df)):
                seg = pts[lo[i]:hi[i]]
                j = np.argmin(np.linalg.norm(seg - tip[i], axis=1)); near[i] = seg[j]
                d3[i] = np.linalg.norm(seg[j] - tip[i])
                dxy[i] = np.min(np.linalg.norm(seg[:, :2] - tip[i, :2], axis=1))
            df['err3d_mm'] = d3 * 1e3
            df['err_inplane_mm'] = dxy * 1e3
            df['err_depth_mm'] = np.abs(tip[:, 2] - near[:, 2]) * 1e3
            df['depth_signed_mm'] = (tip[:, 2] - near[:, 2]) * 1e3  # + = toward camera
            df['participant'] = p; df['trial_label'] = label; df['bag'] = bag.name
            frames.append(df)
            paths.append({'participant': p, 'trial_label': label, 'bag': bag.name,
                          'plane_z': float(np.median(pts[:, 2])), 'plane_z_std': float(pts[:, 2].std()),
                          'n_points': len(pts), 'path_len_mm': float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) * 1e3),
                          'segment_boundaries': m.get('segment_boundaries')})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out / 'pilot_samples.csv', index=False)
    pd.DataFrame(paths).to_csv(out / 'pilot_paths.csv', index=False)
    print(f'{len(frames)} runs -> {out / "pilot_samples.csv"}')

if __name__ == '__main__':
    main()
