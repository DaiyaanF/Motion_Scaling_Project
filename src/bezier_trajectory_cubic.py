"""
Cubic Bezier Trajectory Generator

Generates smooth 3D trajectories using cubic Bezier curves for trajectory
tracking experiments. Provides control over arc length, curvature, and
workspace bounds. 
"""

import numpy as np
from scipy.optimize import minimize_scalar


class CubicBezierSegment:
    def __init__(self, P0, P1, P2, P3):
        self.P0 = np.array(P0)
        self.P1 = np.array(P1)
        self.P2 = np.array(P2)
        self.P3 = np.array(P3)
        self.arc_length = None
        self.curvature_max = None
        self.curvature_avg = None
        self.euclidean_distance = None
        self.arc_ratio = None

    def compute_metrics(self, num_samples=1000):
        self.arc_length = self._calculate_arc_length(num_samples)
        self.curvature_max, self.curvature_avg = self._calculate_curvature(num_samples)
        self.euclidean_distance = np.linalg.norm(self.P3 - self.P0)
        self.arc_ratio = self.arc_length / self.euclidean_distance if self.euclidean_distance > 0 else 1.0

    def _calculate_arc_length(self, num_samples):
        t_values = np.linspace(0, 1, num_samples)
        derivatives = self._bezier_derivative(t_values)
        speeds = np.linalg.norm(derivatives, axis=1)
        arc_length = np.trapz(speeds, t_values)
        return arc_length

    def _calculate_curvature(self, num_samples):
        t_values = np.linspace(0.01, 0.99, num_samples)
        
        first_deriv = self._bezier_derivative(t_values)
        second_deriv = self._bezier_second_derivative(t_values)
        
        cross_products = np.cross(first_deriv, second_deriv)
        cross_norms = np.linalg.norm(cross_products, axis=1)
        first_deriv_norms = np.linalg.norm(first_deriv, axis=1)
        
        curvatures = cross_norms / (first_deriv_norms ** 3 + 1e-10)
        
        return np.max(curvatures), np.mean(curvatures)

    def _bezier_derivative(self, t):
        t = np.atleast_1d(t)
        derivatives = np.zeros((len(t), 3))
        for i, t_val in enumerate(t):
            derivatives[i] = (
                3 * (1 - t_val)**2 * (self.P1 - self.P0) +
                6 * (1 - t_val) * t_val * (self.P2 - self.P1) +
                3 * t_val**2 * (self.P3 - self.P2)
            )
        return derivatives

    def _bezier_second_derivative(self, t):
        t = np.atleast_1d(t)
        second_derivs = np.zeros((len(t), 3))
        for i, t_val in enumerate(t):
            second_derivs[i] = (
                6 * (1 - t_val) * (self.P2 - 2*self.P1 + self.P0) +
                6 * t_val * (self.P3 - 2*self.P2 + self.P1)
            )
        return second_derivs

    def sample_points(self, num_points=100):
        t_values = np.linspace(0, 1, num_points)
        points = []
        for t in t_values:
            point = (
                (1 - t)**3 * self.P0 +
                3 * (1 - t)**2 * t * self.P1 +
                3 * (1 - t) * t**2 * self.P2 +
                t**3 * self.P3
            )
            points.append(tuple(point))
        return points
    
    def get_curvature_at_t(self, t_values):
        """Per-point curvature at the given parametric t values (vectorized).
        Pass the same t_values used for sample_points() to get a curvature
        array aligned index-for-index with the sampled points."""
        t_values = np.atleast_1d(np.clip(t_values, 0.001, 0.999))
        first_deriv = self._bezier_derivative(t_values)
        second_deriv = self._bezier_second_derivative(t_values)
        cross_products = np.cross(first_deriv, second_deriv)
        cross_norms = np.linalg.norm(cross_products, axis=1)
        first_deriv_norms = np.linalg.norm(first_deriv, axis=1)
        return cross_norms / (first_deriv_norms ** 3 + 1e-10)

    def get_point_at_t(self, t):
        return (
            (1 - t)**3 * self.P0 +
            3 * (1 - t)**2 * t * self.P1 +
            3 * (1 - t) * t**2 * self.P2 +
            t**3 * self.P3
        )


class CubicBezierTrajectoryGenerator:
    def __init__(self, boundary_size=0.1, bounding_box=None, max_attempts=100):
        """
        Args:
            boundary_size: Local randomization range for control points
            bounding_box: Overall workspace bounds dict with keys:
                         'x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max'
                         If None, only local boundary_size is used
            max_attempts: Max generation attempts before fallback
        """
        self.boundary_size = boundary_size
        self.bounding_box = bounding_box
        self.max_attempts = max_attempts

    def generate_segment(self, start_point, target_arc_length, end_point=None, curvature_range=None):
        start_point = np.array(start_point)
        
        for attempt in range(self.max_attempts):
            if end_point is None:
                P1, P2, P3 = self._generate_random_points(start_point)
            else:
                P1, P2 = self._generate_intermediate_points(start_point, np.array(end_point))
                P3 = np.array(end_point)
            
            scale_factor = self._find_scale_for_arc_length(start_point, P1, P2, P3, target_arc_length)
            
            if scale_factor is None:
                continue
            
            direction_P1 = P1 - start_point
            direction_P2 = P2 - start_point
            direction_P3 = P3 - start_point
            
            P1_scaled = start_point + direction_P1 * scale_factor
            P2_scaled = start_point + direction_P2 * scale_factor
            P3_scaled = start_point + direction_P3 * scale_factor
            
            # Check local bounds
            if not self._within_bounds_relative(P1_scaled, start_point) or \
               not self._within_bounds_relative(P2_scaled, start_point) or \
               not self._within_bounds_relative(P3_scaled, start_point):
                continue
            
            # Check global bounding box
            if self.bounding_box is not None:
                segment_temp = CubicBezierSegment(start_point, P1_scaled, P2_scaled, P3_scaled)
                if not self._segment_within_bounding_box(segment_temp):
                    continue
            
            segment = CubicBezierSegment(start_point, P1_scaled, P2_scaled, P3_scaled)
            segment.compute_metrics()
            
            if abs(segment.arc_length - target_arc_length) < 0.001:
                if curvature_range is not None:
                    if curvature_range[0] <= segment.curvature_max <= curvature_range[1]:
                        return segment
                else:
                    return segment
        
        # Fallback: generate simple segment
        angle = np.random.uniform(0, 2*np.pi)
        direction = np.array([np.cos(angle), np.sin(angle), np.random.uniform(-0.2, 0.2)])
        direction = direction / np.linalg.norm(direction)
        
        P1 = start_point + direction * target_arc_length * 0.2
        P2 = start_point + direction * target_arc_length * 0.6
        P3 = start_point + direction * target_arc_length
        
        # Clamp to bounding box if defined
        if self.bounding_box is not None:
            P1 = self._clamp_to_bounding_box(P1)
            P2 = self._clamp_to_bounding_box(P2)
            P3 = self._clamp_to_bounding_box(P3)
        
        segment = CubicBezierSegment(start_point, P1, P2, P3)
        segment.compute_metrics()
        return segment

    def _generate_random_points(self, start_point):
        half_bound = self.boundary_size / 2
        
        offset_P1 = np.random.uniform(-half_bound, half_bound, 3)
        offset_P2 = np.random.uniform(-half_bound, half_bound, 3)
        offset_P3 = np.random.uniform(-half_bound, half_bound, 3)
        
        P1 = start_point + offset_P1
        P2 = start_point + offset_P2
        P3 = start_point + offset_P3
        
        return P1, P2, P3
    
    def _generate_intermediate_points(self, P0, P3):
        direction = P3 - P0
        length = np.linalg.norm(direction)
        
        perp1 = np.random.uniform(-length*0.3, length*0.3, 3)
        perp2 = np.random.uniform(-length*0.3, length*0.3, 3)
        
        P1 = P0 + direction * 0.33 + perp1
        P2 = P0 + direction * 0.67 + perp2
        
        return P1, P2

    def _find_scale_for_arc_length(self, P0, P1, P2, P3, target_length):
        def arc_length_diff(scale):
            P1_s = P0 + (P1 - P0) * scale
            P2_s = P0 + (P2 - P0) * scale
            P3_s = P0 + (P3 - P0) * scale
            temp_segment = CubicBezierSegment(P0, P1_s, P2_s, P3_s)
            current_length = temp_segment._calculate_arc_length(100)
            return abs(current_length - target_length)
        
        result = minimize_scalar(arc_length_diff, bounds=(0.1, 5.0), method='bounded')
        
        if result.fun < 0.001:
            return result.x
        return None

    def _within_bounds_relative(self, point, reference_point):
        relative_pos = point - reference_point
        half_bound = self.boundary_size / 2
        return np.all(np.abs(relative_pos) <= half_bound)
    
    def _point_within_bounding_box(self, point):
        if self.bounding_box is None:
            return True
        bb = self.bounding_box
        return (bb['x_min'] <= point[0] <= bb['x_max'] and
                bb['y_min'] <= point[1] <= bb['y_max'] and
                bb['z_min'] <= point[2] <= bb['z_max'])
    
    def _segment_within_bounding_box(self, segment, num_samples=50):
        if self.bounding_box is None:
            return True
        
        # Check control points
        for p in [segment.P0, segment.P1, segment.P2, segment.P3]:
            if not self._point_within_bounding_box(p):
                return False
        
        # Check sampled points along curve
        points = segment.sample_points(num_samples)
        for p in points:
            if not self._point_within_bounding_box(np.array(p)):
                return False
        
        return True
    
    def _clamp_to_bounding_box(self, point):
        if self.bounding_box is None:
            return point
        bb = self.bounding_box
        return np.array([
            np.clip(point[0], bb['x_min'], bb['x_max']),
            np.clip(point[1], bb['y_min'], bb['y_max']),
            np.clip(point[2], bb['z_min'], bb['z_max'])
        ])


class PathCoverageTracker:
    """Track path coverage using bins evenly spaced by ARC LENGTH along the Bezier segment.
    
    Each bin represents a section of the path. A bin is marked visited when the PSM
    comes close to ANY point within that bin's section of the path, not just the center.
    """
    
    def __init__(self, segment, num_bins=20, coverage_threshold=0.85, visit_threshold=0.003):
        """
        Args:
            segment: CubicBezierSegment to track
            num_bins: Number of bins to divide the segment into
            coverage_threshold: Fraction of bins that must be visited (0.0-1.0)
            visit_threshold: Distance threshold to consider a bin visited (meters)
        """
        self.segment = segment
        self.num_bins = num_bins
        self.coverage_threshold = coverage_threshold
        self.visit_threshold = visit_threshold
        
        # Pre-compute points for each bin (multiple points per bin for better coverage detection)
        self.points_per_bin = 10  # Check 10 points per bin instead of just center
        self.bin_points, self.point_to_bin = self._compute_arc_length_bins()
        
        # Track which bins have been visited
        self.bins_visited = np.zeros(num_bins, dtype=bool)
        
        # For display: bin center points
        self.bin_centers = self._compute_bin_centers()
    
    def _compute_arc_length_bins(self):
        """Compute multiple points per bin, evenly spaced by arc length"""
        total_points = self.num_bins * self.points_per_bin
        num_samples = 500
        t_values = np.linspace(0, 1, num_samples)
        
        # Get all sampled points
        sampled_points = np.array([self.segment.get_point_at_t(t) for t in t_values])
        
        # Compute cumulative arc length
        diffs = np.diff(sampled_points, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        cumulative_length = np.zeros(num_samples)
        cumulative_length[1:] = np.cumsum(segment_lengths)
        total_length = cumulative_length[-1]
        
        # Generate evenly spaced points along arc length
        bin_points = []
        point_to_bin = []  # Maps each point to its bin index
        
        for i in range(total_points):
            # Target arc length for this point
            target_length = (i + 0.5) / total_points * total_length
            
            # Find the index where cumulative length crosses target
            idx = np.searchsorted(cumulative_length, target_length)
            idx = min(idx, num_samples - 1)
            
            # Linear interpolation for accuracy
            if idx > 0 and idx < num_samples:
                len_before = cumulative_length[idx - 1]
                len_after = cumulative_length[idx]
                if len_after > len_before:
                    alpha = (target_length - len_before) / (len_after - len_before)
                    point = sampled_points[idx - 1] * (1 - alpha) + sampled_points[idx] * alpha
                else:
                    point = sampled_points[idx]
            else:
                point = sampled_points[idx]
            
            bin_points.append(point)
            point_to_bin.append(i // self.points_per_bin)  # Which bin this point belongs to
        
        return np.array(bin_points), np.array(point_to_bin)
    
    def _compute_bin_centers(self):
        """Compute center point of each bin for display purposes"""
        centers = []
        for bin_idx in range(self.num_bins):
            # Get all points in this bin
            mask = self.point_to_bin == bin_idx
            bin_pts = self.bin_points[mask]
            if len(bin_pts) > 0:
                centers.append(np.mean(bin_pts, axis=0))
            else:
                # Fallback: use t-parameter
                t = (bin_idx + 0.5) / self.num_bins
                centers.append(self.segment.get_point_at_t(t))
        return np.array(centers)
        
    def update(self, psm_pos):
        """Update coverage based on current PSM position.
        
        Checks distance to ALL points in each bin, not just center.
        If PSM is close to ANY point in a bin, that bin is marked visited.
        """
        psm_pos = np.array(psm_pos)
        
        # Calculate distance to all points
        distances = np.linalg.norm(self.bin_points - psm_pos, axis=1)
        
        # Find which points are within threshold
        close_points = distances < self.visit_threshold
        
        # Mark bins as visited if ANY of their points are close
        for point_idx in np.where(close_points)[0]:
            bin_idx = self.point_to_bin[point_idx]
            self.bins_visited[bin_idx] = True
        
    def get_coverage(self):
        """Return fraction of bins visited (0.0 to 1.0)"""
        return np.sum(self.bins_visited) / self.num_bins
    
    def get_visited_count(self):
        """Return number of bins visited"""
        return np.sum(self.bins_visited)
    
    def is_complete(self):
        """Check if coverage threshold met"""
        return self.get_coverage() >= self.coverage_threshold
    
    def get_unvisited_bin_centers(self):
        """Return center points of unvisited bins"""
        return self.bin_centers[~self.bins_visited]
    
    def get_visited_bin_centers(self):
        """Return center points of visited bins"""
        return self.bin_centers[self.bins_visited]
    
    def reset(self):
        """Reset for new iteration"""
        self.bins_visited = np.zeros(self.num_bins, dtype=bool)


def projected_clearance_px(points, camera_z=-0.05, fov_y=np.radians(55), image_height=480,
                           neighbor_arc=0.03, closed=True):
    """Smallest on-screen distance (pixels) between two parts of a path that are
    not neighbors along it. A crossing, or one part sitting behind another,
    shows up as a clearance near 0.

    points: (N, 3) in CameraFrame; the camera sits at z=camera_z looking toward -z.
    neighbor_arc: pairs closer than this along the path (m) are skipped, since
    adjacent samples are trivially close on screen.
    """
    points = np.asarray(points)
    f_px = (image_height / 2) / np.tan(fov_y / 2)
    depth = camera_z - points[:, 2]
    uv = f_px * points[:, :2] / depth[:, None]

    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(step)])
    ds = np.abs(s[:, None] - s[None, :])
    if closed:
        total = s[-1] + np.linalg.norm(points[0] - points[-1])
        ds = np.minimum(ds, total - ds)

    d_uv = np.linalg.norm(uv[:, None, :] - uv[None, :, :], axis=2)
    d_uv[ds < neighbor_arc] = np.inf
    return float(d_uv.min())


def generate_screen_loop(bounding_box, num_segments, fill=0.9, rho_min=0.55,
                         harmonics=(2, 3, 4), camera_z=-0.05, rng=None):
    """One closed loop around the bounding box's center, built from
    num_segments cubic Bezier segments.

    The loop is a polar curve r(theta) in x/y with theta increasing
    monotonically, so seen from a camera on the box's center axis every point
    of the path sits at a different angle on screen: the path never crosses
    itself or passes behind itself, while depth (z) still varies along it.
    The shape comes from random low-order harmonics of r(theta), so each call
    gives a different loop.

    Returns a list of CubicBezierSegment; the last segment ends exactly at the
    first segment's start.
    """
    rng = rng or np.random
    bb = bounding_box
    c = np.array([(bb['x_min'] + bb['x_max']) / 2,
                  (bb['y_min'] + bb['y_max']) / 2,
                  (bb['z_min'] + bb['z_max']) / 2])
    rx = fill * (bb['x_max'] - bb['x_min']) / 2
    ry = fill * (bb['y_max'] - bb['y_min']) / 2
    hz = fill * (bb['z_max'] - bb['z_min']) / 2 * rng.uniform(0.3, 1.0)

    k = np.array(harmonics)
    amps = rng.uniform(0.2, 1.0, len(k))
    phases = rng.uniform(0, 2 * np.pi, len(k))
    z_phase = rng.uniform(0, 2 * np.pi)
    # Map 1 + sum(a cos) from [1 - A, 1 + A] onto [rho_min, 1] so the loop
    # stays inside the box and never pinches in toward the center.
    A = amps.sum()
    gain = (1 - rho_min) / (2 * A)

    def rho(t):
        return rho_min + gain * (A + np.sum(amps * np.cos(k * t + phases)))

    def drho(t):
        return gain * np.sum(-amps * k * np.sin(k * t + phases))

    def C(t):
        r = rho(t)
        return c + np.array([rx * r * np.cos(t), ry * r * np.sin(t), hz * np.sin(t + z_phase)])

    def dC(t):
        r, dr = rho(t), drho(t)
        return np.array([rx * (dr * np.cos(t) - r * np.sin(t)),
                         ry * (dr * np.sin(t) + r * np.cos(t)),
                         hz * np.cos(t + z_phase)])

    theta0 = rng.uniform(0, 2 * np.pi)
    direction = rng.choice([-1.0, 1.0])
    dt = direction * 2 * np.pi / num_segments
    thetas = theta0 + dt * np.arange(num_segments + 1)

    # Hermite -> Bezier: control points from the curve's tangent at each end
    segments = []
    for i in range(num_segments):
        t0, t1 = thetas[i], thetas[i + 1]
        P0, P3 = C(t0), C(t1)
        if i == num_segments - 1:
            P3 = segments[0].P0.copy()
        P1 = P0 + dC(t0) * dt / 3
        P2 = P3 - dC(t1) * dt / 3
        segments.append(CubicBezierSegment(P0, P1, P2, P3))
    return segments


def _catmull_rom_segments(waypoints, closed):
    """Cubic Bezier segments through waypoints with Catmull-Rom tangents."""
    W = waypoints
    n = len(W)
    segments = []
    for i in range(n if closed else n - 1):
        p0, p3 = W[i], W[(i + 1) % n]
        prev = W[(i - 1) % n] if (closed or i > 0) else 2 * W[0] - W[1]
        nxt = W[(i + 2) % n] if (closed or i + 2 < n) else 2 * W[-1] - W[-2]
        t0 = (p3 - prev) / 2
        t1 = (nxt - p0) / 2
        segments.append(CubicBezierSegment(p0, p0 + t0 / 3, p3 - t1 / 3, p3))
    return segments


def fill_bounding_box(segments, bounding_box, max_aspect_stretch=1.5):
    """Scale and center a path in x/y so it reaches the box's edges.

    x and y are scaled separately so the path spans the box end to end in both
    directions, except that one axis is never stretched more than
    max_aspect_stretch times the other (keeps shapes from looking squashed).
    Bezier curves are affine-invariant, so transforming the control points
    transforms the curve exactly. Returns new segments.
    """
    bb = bounding_box
    pts = np.vstack([np.asarray(s.sample_points(60)) for s in segments])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = (lo + hi) / 2
    box_center = np.array([(bb['x_min'] + bb['x_max']) / 2, (bb['y_min'] + bb['y_max']) / 2])
    box_half = np.array([(bb['x_max'] - bb['x_min']) / 2, (bb['y_max'] - bb['y_min']) / 2])
    k = box_half / np.maximum((hi - lo)[:2] / 2, 1e-9)
    k = np.minimum(k, k.min() * max_aspect_stretch)

    def tf(P):
        P = np.array(P, dtype=float)
        P[:2] = box_center + (P[:2] - center[:2]) * k
        return P

    return [CubicBezierSegment(tf(s.P0), tf(s.P1), tf(s.P2), tf(s.P3)) for s in segments]


def generate_screen_walk(bounding_box, num_segments, seg_length, min_clearance_px=40,
                         closed=True, max_attempts=200, camera_z=-0.05,
                         fov_y=np.radians(55), image_height=480, rng=None):
    """Free-form random walk through the bounding box that never crosses or
    passes behind itself on screen.

    Waypoints are placed one at a time, each about seg_length from the last in
    a random direction (turns up to +/-90 deg, with some depth change), and a
    waypoint is only accepted if its chord keeps clear of earlier chords on
    screen. A smooth Catmull-Rom spline through the waypoints is then checked
    with projected_clearance_px. With closed=True the last segment returns to
    the first waypoint. A box with zero depth (z_min == z_max) gives a flat
    path at that depth, facing the camera.

    Returns a list of num_segments CubicBezierSegment, or None if no walk met
    min_clearance_px within max_attempts (try a shorter seg_length).
    """
    rng = rng or np.random.default_rng()
    bb = bounding_box
    lo = np.array([bb['x_min'], bb['y_min'], bb['z_min']])
    hi = np.array([bb['x_max'], bb['y_max'], bb['z_max']])
    # Keep waypoints off the walls so the spline's overshoot stays inside
    margin = 0.1 * (hi - lo)
    w_lo, w_hi = lo + margin, hi - margin
    depth_change = 0.3 if hi[2] - lo[2] > 1e-6 else 0.0
    tol = 1e-9
    f_px = (image_height / 2) / np.tan(fov_y / 2)

    def proj(p):
        p = np.atleast_2d(p)
        return f_px * p[:, :2] / (camera_z - p[:, 2])[:, None]

    def chord(a, b, t0=0.0):
        return proj(a + np.linspace(t0, 1, 8)[:, None] * (b - a))

    num_waypoints = num_segments if closed else num_segments + 1
    for _ in range(max_attempts):
        W = [w_lo + rng.uniform(0, 1, 3) * (w_hi - w_lo)]
        heading = rng.uniform(0, 2 * np.pi)
        while len(W) < num_waypoints:
            for _ in range(30):
                a = heading + rng.uniform(-np.pi / 2, np.pi / 2)
                d = np.array([np.cos(a), np.sin(a), rng.uniform(-depth_change, depth_change)])
                w = W[-1] + d / np.linalg.norm(d) * seg_length * rng.uniform(0.8, 1.2)
                if np.any(w < w_lo - tol) or np.any(w > w_hi + tol):
                    continue
                if len(W) > 2:
                    # Compare against all chords except the one we extend from;
                    # 1.3x leaves room for the spline bulging past its chords
                    new = chord(W[-1], w, 0.3)
                    old = np.vstack([chord(W[k], W[k + 1]) for k in range(len(W) - 2)])
                    if np.min(np.linalg.norm(new[:, None] - old[None], axis=2)) < 1.3 * min_clearance_px:
                        continue
                W.append(w)
                heading = a
                break
            else:
                break  # boxed in; start over
        if len(W) < num_waypoints:
            continue

        segments = _catmull_rom_segments(np.array(W), closed)
        pts = np.vstack([s.sample_points(40)[:-1] for s in segments])
        if np.any(pts < lo - tol) or np.any(pts > hi + tol):
            continue
        if projected_clearance_px(pts, camera_z, fov_y, image_height, closed=closed) >= min_clearance_px:
            return segments
    return None


# ---------------------------------------------------------------------------
# Surgical training patterns
# ---------------------------------------------------------------------------
# Each pattern is a list of smooth pieces (f(u), f'(u) for u in [0, 1], in 2D
# normalized units). Corners only occur between pieces, and segment
# boundaries are placed on them so corners stay sharp.

SURGICAL_PATTERNS = ('circle_cut', 'ellipse_excision', 'lazy_s', 'z_plasty',
                     'running_suture', 'u_flap')


def _line_piece(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (lambda u: a + (b - a) * u), (lambda u: b - a)


def _arc_piece(center, r, a0, a1):
    c = np.asarray(center, float)
    return ((lambda u: c + r * np.array([np.cos(a0 + (a1 - a0) * u), np.sin(a0 + (a1 - a0) * u)])),
            (lambda u: r * (a1 - a0) * np.array([-np.sin(a0 + (a1 - a0) * u), np.cos(a0 + (a1 - a0) * u)])))


def _pattern_pieces(name, rng):
    """(pieces, closed) for a pattern, with randomized proportions."""
    if name == 'circle_cut':
        # FLS pattern cutting: cut out a marked circle
        a0 = rng.uniform(0, 2 * np.pi)
        return [_arc_piece((0, 0), 1.0, a0, a0 + 2 * np.pi)], True

    if name == 'ellipse_excision':
        # Elliptical (lens-shaped) skin excision, ~3:1 length to width, two
        # arcs meeting at sharp tips; starts at one tip
        L, h = 1.0, rng.uniform(0.28, 0.4)
        R = (L * L + h * h) / (2 * h)
        phi = np.arctan2(L, R - h)
        top = _arc_piece((0, h - R), R, np.pi / 2 - phi, np.pi / 2 + phi)
        bottom = _arc_piece((0, R - h), R, -np.pi / 2 - phi, -np.pi / 2 + phi)
        return [top, bottom], True

    if name == 'lazy_s':
        # Lazy-S incision: one smooth S along the incision axis
        A = rng.uniform(0.25, 0.4)
        return [((lambda u: np.array([2 * u - 1, A * np.sin(2 * np.pi * u)])),
                 (lambda u: np.array([2.0, 2 * np.pi * A * np.cos(2 * np.pi * u)])))], False

    if name == 'z_plasty':
        # Z-plasty: central limb with two equal limbs at 50-70 deg, on
        # opposite sides and parallel to each other
        ang = np.radians(rng.uniform(50, 70))
        p1, p2 = np.array([-0.5, 0.0]), np.array([0.5, 0.0])
        limb = np.array([np.cos(ang), np.sin(ang)])
        return [_line_piece(p1 + limb, p1), _line_piece(p1, p2), _line_piece(p2, p2 - limb)], False

    if name == 'running_suture':
        # Running suture: needle path weaving back and forth across a wound line
        n = rng.integers(3, 5)
        A = rng.uniform(0.18, 0.28)
        return [((lambda u: np.array([2 * u - 1, A * np.sin(2 * np.pi * n * u)])),
                 (lambda u: np.array([2.0, 2 * np.pi * n * A * np.cos(2 * np.pi * n * u)])))], False

    if name == 'u_flap':
        # U-shaped (trapdoor) flap: down one side, round the base, back up
        w, depth = 0.5, rng.uniform(0.9, 1.4)
        return [_line_piece((-w, depth), (-w, 0)),
                _arc_piece((0, 0), w, np.pi, 2 * np.pi),
                _line_piece((w, 0), (w, depth))], False

    raise ValueError(f"Unknown pattern '{name}', expected one of {SURGICAL_PATTERNS}")


def generate_surgical_pattern(bounding_box, num_segments, pattern=None, rng=None):
    """Path shaped like a surgical training exercise, in the bounding box's
    x/y plane at its center depth, uniformly scaled to fill the box.

    pattern: one of SURGICAL_PATTERNS, or None to pick one at random. The
    shape's proportions, rotation and direction are randomized each call.

    Returns (segments, pattern_name, closed). At least one segment is used per
    piece of the pattern, so num_segments may be raised for patterns with
    corners (e.g. z_plasty needs 3).
    """
    rng = rng or np.random.default_rng()
    name = pattern or SURGICAL_PATTERNS[rng.integers(len(SURGICAL_PATTERNS))]
    pieces, closed = _pattern_pieces(name, rng)

    # Split segments across pieces in proportion to their length
    lengths = []
    for f, _ in pieces:
        p = np.array([f(u) for u in np.linspace(0, 1, 200)])
        lengths.append(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    lengths = np.array(lengths)
    n_total = max(num_segments, len(pieces))
    counts = np.maximum(1, np.floor(lengths / lengths.sum() * n_total)).astype(int)
    while counts.sum() < n_total:
        counts[np.argmax(lengths / counts)] += 1
    while counts.sum() > n_total:
        counts[np.argmax(np.where(counts > 1, counts, 0))] -= 1

    rot = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    z = (bounding_box['z_min'] + bounding_box['z_max']) / 2

    def to3(p):
        q = R @ p
        return np.array([q[0], q[1], z])

    segments = []
    for (f, df), k in zip(pieces, counts):
        us = np.linspace(0, 1, k + 1)
        for u0, u1 in zip(us[:-1], us[1:]):
            du = u1 - u0
            P0, P3 = f(u0), f(u1)
            P1, P2 = P0 + df(u0) * du / 3, P3 - df(u1) * du / 3
            segments.append(CubicBezierSegment(to3(P0), to3(P1), to3(P2), to3(P3)))
    if closed:
        segments[-1].P3 = segments[0].P0.copy()

    if rng.random() < 0.5:
        segments = [CubicBezierSegment(s.P3, s.P2, s.P1, s.P0) for s in reversed(segments)]

    return fill_bounding_box(segments, bounding_box, max_aspect_stretch=1.0), name, closed


def generate_rolling_chain(bounding_box, num_segments, seg_length, min_clearance_px=40,
                           corner_prob=0.2, max_attempts=5000, rng=None):
    """Long open path for a rolling two-segment display: only the current and
    next segment are ever on screen, and finished segments are gone.

    Each segment must keep min_clearance_px on screen from itself and from the
    segment before it (the only one it is shown with). It may freely overlap
    anything older, so a long path can reuse the same screen space.

    Segments join smoothly into arcs and S-bends, with a sharp corner at a
    fraction corner_prob of the joins. Returns a list of num_segments
    CubicBezierSegment, or None if it couldn't be built (try a shorter
    seg_length).
    """
    rng = rng or np.random.default_rng()
    bb = bounding_box
    lo = np.array([bb['x_min'], bb['y_min'], bb['z_min']])
    hi = np.array([bb['x_max'], bb['y_max'], bb['z_max']])
    margin = 0.1 * (hi - lo)
    w_lo, w_hi = lo + margin, hi - margin
    tol = 1e-9

    def direction(a):
        return np.array([np.cos(a), np.sin(a), 0.0])

    start = w_lo + rng.uniform(0, 1, 3) * (w_hi - w_lo)
    segments, end_headings = [], []
    fails = 0
    for _ in range(max_attempts):
        if len(segments) == num_segments:
            break
        P0 = segments[-1].P3 if segments else start
        h = end_headings[-1] if segments else rng.uniform(0, 2 * np.pi)
        if segments and rng.random() < corner_prob:
            h += rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(60, 120))
        a = h + np.radians(rng.uniform(-60, 60))
        length = seg_length * rng.uniform(0.8, 1.2)
        P3 = P0 + length * direction(a)
        P3[2] = rng.uniform(w_lo[2], w_hi[2])
        # End heading mirrors the turn for an arc, or undoes it for an S-bend
        e = a + (a - h) * rng.uniform(-1, 1)
        dz = np.array([0.0, 0.0, (P3[2] - P0[2]) / 3])
        seg = CubicBezierSegment(P0, P0 + length / 3 * direction(h) + dz,
                                 P3 - length / 3 * direction(e) - dz, P3)

        pts = np.asarray(seg.sample_points(40))
        ok = not (np.any(pts < lo - tol) or np.any(pts > hi + tol))
        if ok:
            window = np.vstack([np.asarray(segments[-1].sample_points(40))[:-1], pts]) if segments else pts
            ok = projected_clearance_px(window, closed=False) >= min_clearance_px
        if ok:
            segments.append(seg)
            end_headings.append(e)
            fails = 0
        else:
            fails += 1
            if fails > 60 and segments:  # boxed in: back up one segment
                segments.pop()
                end_headings.pop()
                fails = 0
    return segments if len(segments) == num_segments else None
