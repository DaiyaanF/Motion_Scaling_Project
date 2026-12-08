"""
Sliding Window Trajectory Tracking Experiment (ROS 2 / rclpy version)

Implements a trajectory tracking task for studying human adaptation to motion
scaling in teleoperated surgical robotics. Users follow a Bezier curve path
displayed as a sliding window of points around their current
position.

This script provides:
Sliding window visualization with fixed point cloud size
Rate-limited progress updates to prevent visual jumps
Configurable motion scaling ratios across iterations
Records PSM/MTM kinematics, tracking metrics, and stereo video

Dependencies: frame_transform_manager.py, bezier_trajectory_cubic.py

Usage:
    python bezier_collector.py --participant P001 --segments 4 --fixed "0.5,1.0,2.0"

IMPORTANT (ROS2 conversion notes):
- Data is now recorded as a ROS2 bag DIRECTORY (metadata.yaml + .db3), not a
  single .bag file. Use src/read_bezier_bag_v2.py (also converted) to read it.
- The ROS1 version dynamically registered '/ambf/env/World/trajectory' into
  AMBF's global '/ambf/env/World/point_cloud_topics' rosparam so the point
  cloud would render without any ADF changes. ROS2 has no global parameter
  server (parameters are per-node), and AMBF's own ROS2 examples
  (point_cloud_example.py) instead expect the PointCloud object to be
  predefined in the ADF/world file. That dynamic registration has been
  DROPPED here (it was already best-effort/wrapped in try-except in the
  original) -- you must ensure a PointCloud-type body publishing on
  '/ambf/env/World/trajectory' is declared in your world ADF, or add the
  equivalent parameter-service call yourself once you know the AMBF World
  node's exact ROS2 node name.
"""

import time
import json
import numpy as np
import sys
import os
import threading
import subprocess
from datetime import datetime
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.serialization import serialize_message
import rosbag2_py

from std_msgs.msg import String, Float32
from sensor_msgs.msg import PointCloud, CompressedImage, Joy
from geometry_msgs.msg import Point32, PoseStamped, TwistStamped
from ambf_msgs.msg import RigidBodyState

from frame_transform_manager import get_frame_manager
from bezier_trajectory_cubic import (CubicBezierTrajectoryGenerator, generate_screen_loop,
                                     generate_screen_walk, projected_clearance_px,
                                     fill_bounding_box, generate_surgical_pattern,
                                     SURGICAL_PATTERNS, generate_rolling_chain)

# Default trajectory workspace, sized to guarantee the whole box stays inside
# cameraL/cameraR's fixed frustum (ADF/world/world_stereo.yaml: 55 deg vertical
# FOV, camera at z=-0.05 in CameraFrame) so the camera never has to move mid-trial,
# AND pulled back in close to z=-0.1..-0.2 -- the depth range the team's original
# (pre-camera-fit) defaults used, which is presumably where the PSM tooltip
# naturally reaches in CameraFrame-relative coordinates. The previous version of
# this box (z=-0.17..-0.35) was FOV-safe but too deep for the PSM to reach.
# At the box's nearest wall (0.08m in front of the camera, the tightest point
# since the frustum is narrowest there), the vertical FOV allows +/-0.0416m;
# +/-0.03m keeps some margin. x/y reuse that same half-extent for a symmetric
# box. If this still isn't reachable, the fix is to narrow/shift z further based
# on where psm_pos actually sits during a comfortable teleop pose (see the
# 'Progress:'/dist console log at runtime), not to widen the FOV assumption.
#
# The box is now sized to what each eye sees in the Goovis headset and flattened
# to a single plane facing the camera, so the whole path sits at one depth
# ("eye level") and spans the view edge to edge. cameraR (world_stereo.yaml)
# renders passive left/right stereo into a 2560x1440 window: each eye gets a
# 1280x1440 half, and chai3d (CCamera.cpp) halves the horizontal frustum to
# match, so per eye the view is +/-27.5 deg vertically but only
# tan^-1(0.5 * 2560/1440 * tan 27.5) = +/-24.8 deg horizontally. The plane
# stays at the z=-0.19 depth used so far (0.14m in front of the camera).
CAMERA_Z = -0.05
GOOVIS_WINDOW = (2560, 1440)
CAMERA_FOV_Y = np.radians(55)
GOOVIS_EYE_SEPARATION = 0.005
TRAJECTORY_PLANE_Z = -0.19
# Fraction of each eye's view the box spans (the rest is margin at the edges)
SCREEN_FILL = 0.9


def _goovis_bounding_box(plane_z=TRAJECTORY_PLANE_Z, fill=SCREEN_FILL):
    depth = CAMERA_Z - plane_z
    tan_v = np.tan(CAMERA_FOV_Y / 2)
    tan_h = 0.5 * (GOOVIS_WINDOW[0] / GOOVIS_WINDOW[1]) * tan_v
    # Each eye sits half the separation off center, so trim that from x
    half_x = fill * tan_h * depth - GOOVIS_EYE_SEPARATION / 2
    half_y = fill * tan_v * depth
    return {'x_min': -half_x, 'x_max': half_x,
            'y_min': -half_y, 'y_max': half_y,
            'z_min': plane_z, 'z_max': plane_z}


# Previous (3D slab) box, still used for --layout random, whose generator
# needs depth to move in
RANDOM_LAYOUT_BOX = {
    'x_min': -0.03, 'x_max': 0.03,
    'y_min': -0.03, 'y_max': 0.03,
    'z_min': -0.25, 'z_max': -0.13,
}
DEFAULT_BOUNDING_BOX = _goovis_bounding_box()
# Walk/loop layouts: the path must keep at least this much on-screen space
# (pixels at 640x480) between any two parts of it that aren't neighbors, so no
# part of the curve crosses or hides behind another.
SCREEN_MIN_CLEARANCE_PX = 40
LOOP_MAX_ATTEMPTS = 50
# Walk layout segment length. ~0.035m generates reliably in the default box
# (8 segments, ~0.28m total); at 0.045m+ most walks can't keep the clearance.
WALK_DEFAULT_SEG_LENGTH = 0.035
# A segment boundary counts as a corner when the path direction turns by more
# than this there (recorded as corner_indices for vertex/deceleration analysis)
CORNER_ANGLE_DEG = 20.0
# Chain layout segment length: two joined segments span most of the view
CHAIN_DEFAULT_SEG_LENGTH = 0.08

# Detection zone: a sphere at the jaw tip (fraction 1.0 of the way from the
# toolyawlink origin to the tip, ~9.9mm apart). The tool counts as touching the
# path / start dot when it is within detection_radius of the tip, i.e. roughly
# when the tips touch the red dot, so the dot only rides along while the tips
# are on the curve. A mid-jaw 12mm zone was tried and felt far too loose.
DETECTION_CENTER_FRACTION = 1.0
DEFAULT_DETECTION_RADIUS = 0.0045

# Which hand the participant uses. Teleop (mtm_psm_pair_run.py) pairs MTMR with
# PSM2 and MTML with PSM1 and applies /ambf/teleop/scale to both, so choosing an
# arm only changes which leader and tool this script records and tracks.
ARMS = {'right': ('MTMR', 'psm2'), 'left': ('MTML', 'psm1')}
# Live feedback (red dot + detection ring) is published straight from the PSM
# state callback, capped at this rate.
FEEDBACK_MAX_HZ = 100.0
DETECTION_RING_POINTS = 24
# Ring dots drawn smaller than the trail so they don't cover the jaw tip or red dot
DETECTION_RING_POINT_SIZE = 1.0
RANDOM_DEFAULT_ARC_LENGTH = 0.05
DEFAULT_START_POSITION = [0.0, 0.0, -0.19]  # box center

# Where the trail and target marker are parked once the experiment is done.
# The camera sits at z=-0.05 in CameraFrame looking toward -z, so anything at
# positive z is behind it and never rendered. Used instead of publishing an
# empty cloud because AMBF expects a fixed point count (see _publish_window).
HIDDEN_POSITION = [0.0, 0.0, 1.0]

# On-screen scale readout (--show-scale): plain text over the Goovis image,
# drawn by scale_overlay.py (not part of the simulator scene). The top
# SCALE_BAND of the path box is kept free so the path never runs under it.
SCALE_BAND = 0.016           # m trimmed off the top of the path box
SCALE_DECIMALS = 1


def _quadratic_ease(t):
    """Ease-in-out quadratic, t in [0, 1]. Zero slope at both endpoints so
    consecutive segments splice together without a velocity kink."""
    t = max(0.0, min(1.0, t))
    return 2 * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 2) / 2


class MotionScalingController:
    """
    Controls motion scaling ratio during teleoperation.

    Supports four modes:
    - fixed: Cycles through predetermined scaling ratios across iterations
    - step: One ratio per trajectory segment, changing abruptly at
      each segment boundary -- e.g. ratios [0.5, 1.0] gives a hard jump from
      0.5x to 1.0x the instant the operator crosses into the next segment.
    - quadratic: Same per-segment target ratios as 'step', but the value
      ramps smoothly from the current segment's ratio to the next segment's
      ratio over the course of the segment (ease-in-out quadratic), so the
      operator experiences intermediate values (e.g. 0.6, 0.7, ...) instead
      of an instantaneous jump.
    - curvature: Continuous, geometry-driven scaling (per paper Sec. V-C).
      Scale is recomputed every tick from the trajectory's local curvature
      at the operator's current position -- not quantized to segments at
      all. Low curvature (straight, fast stretches) maps to the low end of
      fixed_ratios, since that's where tracking error amplifies most at high
      MSF; high curvature maps to the high end, since the operator's natural
      deceleration there provides a protective effect.
    - adaptive: Adjusts scaling based on tracking error (experimental)
    """

    def __init__(self, mode='fixed', fixed_ratios=None, initial_scale=1.0,
                 adaptation_rate=0.1, window_size=10, logger=None):
        self.mode = mode
        self.fixed_ratios = fixed_ratios or [1.0, 2.0, 3.0]
        self.current_ratio_idx = 0
        self.iteration_count = 0
        self.current_scale = self.fixed_ratios[0] if mode in ('fixed', 'step', 'quadratic') else initial_scale
        self.initial_scale = initial_scale
        self.adaptation_rate = adaptation_rate
        self.error_history = deque(maxlen=window_size)
        self.last_error = None
        self.logger = logger
        self._last_seg_idx = None
        # Path length in segments, set by the experiment (quadratic: the last
        # segment holds its value)
        self.num_segments = None
        # Set via set_curvature_range() once the trajectory (and its
        # curvature distribution) has been generated.
        self.kappa_min = None
        self.kappa_max = None

    def set_curvature_range(self, kappa_min, kappa_max):
        self.kappa_min = kappa_min
        self.kappa_max = kappa_max
        if self.logger:
            scale_min, scale_max = self.fixed_ratios[0], self.fixed_ratios[-1]
            self.logger.info(
                f"Curvature-aware scaling: kappa [{kappa_min:.1f}, {kappa_max:.1f}] "
                f"-> scale [{scale_min}x, {scale_max}x]")

    def update_by_curvature(self, curvature):
        """Continuous scale from instantaneous local curvature. Call every
        tick with the curvature at the operator's current trajectory point."""
        if self.mode != 'curvature' or self.kappa_min is None:
            return
        scale_min, scale_max = self.fixed_ratios[0], self.fixed_ratios[-1]
        if self.kappa_max <= self.kappa_min:
            frac = 0.0
        else:
            frac = (curvature - self.kappa_min) / (self.kappa_max - self.kappa_min)
        frac = max(0.0, min(1.0, frac))
        self.current_scale = scale_min + (scale_max - scale_min) * frac

    def get_current_scale(self):
        return self.current_scale

    def on_iteration_complete(self):
        if self.mode == 'fixed':
            self.iteration_count += 1
            old_scale = self.current_scale
            self.current_ratio_idx = (self.current_ratio_idx + 1) % len(self.fixed_ratios)
            self.current_scale = self.fixed_ratios[self.current_ratio_idx]
            if self.logger:
                self.logger.info(f"Scale: {old_scale}x -> {self.current_scale}x")

    def update_by_segment(self, seg_idx, progress_in_segment):
        """Set current_scale for 'step'/'quadratic' modes. Call every tick
        with the trajectory segment index and fractional progress [0, 1]
        through that segment. No-op for other modes."""
        if self.mode not in ('step', 'quadratic'):
            return

        n = len(self.fixed_ratios)
        start_val = self.fixed_ratios[seg_idx % n]
        end_val = self.fixed_ratios[(seg_idx + 1) % n]
        # The last segment of the path has no next segment to ramp toward:
        # hold its value instead of wrapping back to the first ratio.
        if self.num_segments is not None and seg_idx >= self.num_segments - 1:
            end_val = start_val

        if self.mode == 'step':
            new_scale = start_val
        else:
            new_scale = start_val + (end_val - start_val) * _quadratic_ease(progress_in_segment)

        if self.logger and seg_idx != self._last_seg_idx:
            self.logger.info(f"Segment {seg_idx}: scale target {start_val}x -> {end_val}x ({self.mode})")
            self._last_seg_idx = seg_idx

        self.current_scale = new_scale

    def update_adaptive(self, error):
        if self.mode != 'adaptive':
            return
        self.error_history.append(error)
        if len(self.error_history) < 2:
            self.last_error = error
            return

        avg_error = np.mean(self.error_history)
        error_rate = avg_error - (self.last_error or avg_error)
        self.last_error = avg_error

        adjustment = -np.clip(error_rate * 200, -1, 1) * self.adaptation_rate * self.current_scale
        new_scale = np.clip(self.current_scale + adjustment,
                           self.current_scale * 0.8, self.current_scale * 1.2)
        new_scale = np.clip(new_scale, 0.1, 5.0)

        if abs(new_scale - self.current_scale) / self.current_scale > 0.01:
            self.current_scale = new_scale

    def get_info(self):
        info = {'mode': self.mode, 'current_scale': float(self.current_scale)}
        if self.mode == 'fixed':
            info.update({
                'fixed_ratios': self.fixed_ratios,
                'current_ratio_idx': self.current_ratio_idx,
                'iteration_count': self.iteration_count
            })
        elif self.mode in ('step', 'quadratic'):
            info.update({'fixed_ratios': self.fixed_ratios})
        elif self.mode == 'curvature':
            info.update({
                'scale_range': [self.fixed_ratios[0], self.fixed_ratios[-1]],
                'kappa_range': [self.kappa_min, self.kappa_max],
            })
        return info


class SlidingWindowExperiment(Node):
    """
    Trajectory tracking experiment with sliding window visualization.

    The trajectory is pre-sampled into a continuous array of points. Visualization
    shows two joined segments at a time: S1+S2 at the start, S2+S3 once S1 is
    complete, and so on (see _get_display_window). A completed segment is removed
    and can no longer be touched, so its space can be reused by later segments.
    Progress updates are rate-limited to prevent visual jumps.

    The point cloud maintains a fixed size to ensure consistent AMBF rendering.
    """

    def __init__(self, participant_id, num_segments=10, scaling_mode='fixed',
                 fixed_ratios=None, initial_scale=1.0, adaptation_rate=0.1,
                 bounding_box=None, start_position=None,
                 max_forward_speed=25,
                 points_per_segment=200, detection_radius=DEFAULT_DETECTION_RADIUS,
                 show_detection=False,
                 search_ahead=120, search_behind=20,
                 arc_length=None, trail_size=2.0, layout='chain', pattern=None,
                 incision=True, arm='right', trial_label=None, seed=None,
                 show_scale=False):

        super().__init__('sliding_window_experiment')

        # Configuration
        self.participant_id = participant_id
        self.num_segments = num_segments
        # Per-segment arc length. Above ~0.06m segments stop fitting reliably
        # inside DEFAULT_BOUNDING_BOX and the generator falls back to clamped
        # straight lines -- lengthen the trajectory with more segments instead.
        if arc_length is None:
            arc_length = {'walk': WALK_DEFAULT_SEG_LENGTH,
                          'chain': CHAIN_DEFAULT_SEG_LENGTH}.get(layout, RANDOM_DEFAULT_ARC_LENGTH)
        self.arc_length = arc_length
        # AMBF point size for the trajectory trail (was 5.0, too thick to see
        # the curve's shape). Start dot (10.0) and target marker (8.0) stay
        # larger so they stand out against the thinner trail.
        self.trail_size = trail_size
        # 'chain': long path for the rolling display; only segments on screen
        # together must keep clear of each other, older ones may be overlapped.
        # 'surgical': one training-exercise shape, see --pattern.
        # 'walk': free-form random walk that never crosses or hides behind
        # itself on screen. 'loop': one such loop around the view center.
        # Both place the start dot on the path. 'random': the original random
        # walk of arc_length segments from start_position, which can cross itself.
        self.layout = layout
        # Free-text condition name saved in metadata (e.g. practice/fixed/step/quadratic)
        self.trial_label = trial_label
        # Same seed + same settings = same path, e.g. to compare conditions on one path
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            np.random.seed(seed)  # the 'random' layout's generator uses np.random
        # Hand in use: its leader (MTM) pose/velocity is recorded and its tool (PSM) is tracked
        self.arm = arm
        self.mtm, self.psm = ARMS[arm]
        # 'surgical' layout: one of SURGICAL_PATTERNS, or None for a random one
        self.pattern = pattern
        self.path_closed = True
        # Color the traced part of the path as an opened incision
        self.incision = incision
        # Furthest trajectory point the tool has touched this iteration: where
        # the red dot sits. Only moves forward, see _publish_live_feedback.
        self.touched_idx = 0
        self.screen_clearance_px = None
        self.boundary_size = 0.15
        self.bounding_box = bounding_box or (RANDOM_LAYOUT_BOX if layout == 'random' else DEFAULT_BOUNDING_BOX)
        # Scale readout: keep the top band of the box free and centre the text in it
        self.show_scale = show_scale
        self._scale_text = None
        self._overlay = None
        if show_scale:
            box = dict(self.bounding_box)
            box['y_max'] -= SCALE_BAND
            self.bounding_box = box
            self._start_overlay()
        self.start_position = np.array(start_position or DEFAULT_START_POSITION)
        self.video_rate = 10.0

        # Progress parameters
        self.max_forward_speed = max_forward_speed
        self.points_per_segment = points_per_segment
        self.detection_radius = detection_radius
        self.show_detection = show_detection
        # fixed_cloud_size depends on the generated segments, set after
        # _generate_trajectory() runs below
        self.fixed_cloud_size = 0

        # Search constraints prevent jumping to distant trajectory points
        self.search_ahead = search_ahead
        self.search_behind = search_behind

        # Controllers
        self.scaling = MotionScalingController(
            scaling_mode, fixed_ratios, initial_scale, adaptation_rate, logger=self.get_logger())
        self.scaling.num_segments = num_segments
        self.total_iterations = len(fixed_ratios) if scaling_mode == 'fixed' else 1

        # Thread synchronization
        self.bag_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.bag_closed = False

        # Start spinning this node in the background immediately. Everything
        # below (FrameTransformManager's blocking wait, subscriptions, timers)
        # depends on the node actually being spun to receive callbacks, and
        # rclpy's executor picks up entities added to an already-spinning
        # node dynamically, so it's safe to start this before setup finishes.
        self._spin_thread = threading.Thread(target=self._spin_forever, daemon=True)
        self._spin_thread.start()

        # Frame manager for coordinate transforms
        self.get_logger().info("Initializing frame transform manager...")
        self.frame_mgr = get_frame_manager(self, 'CameraFrame', '/ambf/env/phantom')
        if not self.frame_mgr.is_ready():
            self.get_logger().error("Frame manager failed. Check AMBF simulation.")
            sys.exit(1)

        # Trajectory generator
        self.bezier_gen = CubicBezierTrajectoryGenerator(self.boundary_size, self.bounding_box)

        # Trajectory data
        self.all_segments = []
        self.trajectory_points = None
        self.trajectory_curvatures = None
        self.total_points = 0
        self.segment_boundaries = []

        # PSM state
        self.psm_pos = None
        self.psm_pos_world = None
        self.psm_pos_smoothed = None
        self.psm_orientation = None
        self.psm_velocity = None
        self.psm_vel_mag = None
        # Median of 3 samples: rejects single-sample spikes with ~1 sample lag
        self.position_buffer = deque(maxlen=3)
        self.detect_pos = None
        self.detect_pos_smoothed = None
        self.detect_buffer = deque(maxlen=3)
        self.detect_dist = float('inf')
        self.on_dot = False  # tool is holding the red dot (see _advance_dot)
        self.last_feedback_time = 0.0

        # MTM (hand) state, from /<mtm>/measured_cp and /<mtm>/measured_cv. Both are
        # in the dVRK's HRSV (stereo viewer) frame: measured_cv is labelled
        # <mtm>_base but its linear part matches the derivative of measured_cp.
        self.mtm_position = None
        self.mtm_orientation = None
        self.mtm_velocity = None
        self.mtm_angular_velocity = None
        self.mtm_speed = None
        self.mtm_cp_count = 0
        self.mtm_cv_count = 0
        self.clutch_pressed = False
        self.clutch_count = 0
        self.corner_indices = []

        # Experiment state
        self.progress_idx = 0
        self.closest_idx = 0
        self.closest_dist = float('inf')
        self.init_complete = False
        self.waiting_for_start = False
        self.experiment_done = False
        self.left_start_area = True
        self.current_iter = 0
        self.last_visible_start = -1
        self.last_visible_end = -1
        self.frames_since_start = 0

        # Timing
        self.last_video_time = {'left': 0, 'right': 0}
        self.last_status_time = 0
        self.last_progress_log_time = 0
        self.last_publish_time = 0

        # Initialize
        self._setup_bag()
        self._setup_ros()
        self._generate_trajectory()
        self.scaling.num_segments = self.num_segments  # a pattern may change the count
        # Every published cloud pads up to the same point count for stable AMBF
        # rendering, sized to the largest two-segment window.
        self.fixed_cloud_size = max(
            self._get_display_window(b)[1] - b for b in self.segment_boundaries)
        self._record_metadata()
        self._publish_start_dot()

        # Timers (rclpy timer callbacks take no arguments, unlike rospy.Timer)
        self.create_timer(1.0 / 30.0, self._scale_timer_cb)
        self.create_timer(0.1, self._republish_timer_cb)
        self.create_timer(1.0 / 30.0, self._main_loop)

        self._log_config()

    def _spin_forever(self):
        try:
            rclpy.spin(self)
        except ExternalShutdownException:
            pass  # Ctrl+C: rclpy shut the context down; main() closes the bag
        except Exception:
            # Depending on timing, a Ctrl+C shutdown can also surface as an
            # RCLError from the wait set; only re-raise real errors
            if rclpy.ok():
                raise

    def _now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _setup_bag(self):
        """Initialize ROS2 bag for data recording."""
        data_dir = os.path.expanduser(f"~/intel_motion_scaling/bezier_data/{self.participant_id}")
        os.makedirs(data_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # ROS2 bags are a directory (metadata.yaml + .db3 files), not a single file.
        self.bag_path = os.path.join(data_dir, f"sliding_{timestamp}")

        self.bag_writer = rosbag2_py.SequentialWriter()
        storage_options = rosbag2_py.StorageOptions(uri=self.bag_path, storage_id='sqlite3')
        converter_options = rosbag2_py.ConverterOptions('', '')
        self.bag_writer.open(storage_options, converter_options)

        topic_types = {
            '/session_metadata': 'std_msgs/msg/String',
            '/bezier_events': 'std_msgs/msg/String',
            '/bezier_comprehensive': 'std_msgs/msg/String',
            '/camera_left': 'sensor_msgs/msg/CompressedImage',
            '/camera_right': 'sensor_msgs/msg/CompressedImage',
        }
        for i, (name, type_str) in enumerate(topic_types.items()):
            self.bag_writer.create_topic(rosbag2_py.TopicMetadata(
                id=i, name=name, type=type_str, serialization_format='cdr'))

    def _setup_ros(self):
        """Configure ROS publishers and subscribers."""
        # NOTE: the ROS1 version dynamically registered this topic into AMBF's
        # global point_cloud_topics rosparam here. See module docstring --
        # that mechanism doesn't exist in ROS2; ensure the ADF predefines it.

        latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.traj_pub = self.create_publisher(PointCloud, '/ambf/env/World/trajectory', 10)
        self.traj_size_pub = self.create_publisher(Float32, '/ambf/env/World/trajectory/radius', latched_qos)
        # Traced part of the path, drawn as an opened incision (--no-incision to disable)
        self.cut_pub = self.create_publisher(PointCloud, '/ambf/env/World/trajectory_cut', 10)
        self.cut_size_pub = self.create_publisher(Float32, '/ambf/env/World/trajectory_cut/radius', latched_qos)
        # Red single-point marker at progress_idx -- visual-only "next point to
        # head toward"; does not gate progress (see _update_progress).
        self.target_pub = self.create_publisher(PointCloud, '/ambf/env/World/target_marker', 10)
        self.target_size_pub = self.create_publisher(Float32, '/ambf/env/World/target_marker/radius', latched_qos)
        # Optional ring showing the tool's detection zone; drawn in the
        # "on" cloud while the path/start dot is inside it, else the "off"
        # cloud (colors set in ADF/trajectory_point_cloud/point_cloud.yaml)
        self.zone_on_pub = self.create_publisher(PointCloud, '/ambf/env/World/detection_zone_on', 10)
        self.zone_off_pub = self.create_publisher(PointCloud, '/ambf/env/World/detection_zone_off', 10)
        self.zone_on_size_pub = self.create_publisher(Float32, '/ambf/env/World/detection_zone_on/radius', latched_qos)
        self.zone_off_size_pub = self.create_publisher(Float32, '/ambf/env/World/detection_zone_off/radius', latched_qos)
        self.dist_pub = self.create_publisher(Float32, f'/ambf/env/{self.psm}/trajectory_dist', 1)
        self.scale_pub = self.create_publisher(Float32, '/ambf/teleop/scale', latched_qos)

        self.create_subscription(RigidBodyState, f'/ambf/env/{self.psm}/toolyawlink/State', self._psm_cb, 1)
        self.create_subscription(
            CompressedImage, '/ambf/env/cameras/cameraL/ImageData/compressed',
            lambda m: self._camera_cb(m, 'left'), 1)
        self.create_subscription(
            CompressedImage, '/ambf/env/cameras/cameraR/ImageData/compressed',
            lambda m: self._camera_cb(m, 'right'), 1)

        # Give discovery a moment before checking for MTM topics (ROS2 graph
        # discovery on a just-created node can lag briefly).
        time.sleep(1.0)
        self._setup_mtm()

    def _setup_mtm(self):
        """Subscribe to the leader arm's pose and velocity, and the clutch pedal.

        The ROS2 dVRK publishes /<mtm>/measured_cp (PoseStamped) and
        /<mtm>/measured_cv (TwistStamped). Subscribing doesn't need the topics
        to exist yet, so the dVRK can be started after the collector.
        """
        self.create_subscription(PoseStamped, f'/{self.mtm}/measured_cp', self._mtm_cp_cb, 1)
        self.create_subscription(TwistStamped, f'/{self.mtm}/measured_cv', self._mtm_cv_cb, 1)
        self.create_subscription(Joy, '/console1/clutch', self._clutch_cb, 10)
        self.get_logger().info(f"MTM: /{self.mtm}/measured_cp, /{self.mtm}/measured_cv; clutch: /console1/clutch")

    def _generate_random_segments(self):
        """Original layout: random walk of arc_length segments from
        start_position, with the last segment returning to it."""
        segments = []
        last_pt = self.start_position.copy()
        for i in range(self.num_segments - 1):
            seg = self.bezier_gen.generate_segment(last_pt, self.arc_length)
            segments.append(seg)
            last_pt = seg.P3
        segments.append(self.bezier_gen.generate_segment(
            last_pt, self.arc_length, end_point=self.start_position))
        return segments

    def _generate_loop_segments(self):
        """Screen-loop layout: one closed loop around the view center whose
        parts never cross or hide behind each other on screen. Regenerates
        until the loop keeps SCREEN_MIN_CLEARANCE_PX between its parts."""
        best, best_clearance = None, -1.0
        for _ in range(LOOP_MAX_ATTEMPTS):
            segments = generate_screen_loop(self.bounding_box, self.num_segments, rng=self.rng)
            pts = np.vstack([seg.sample_points(40)[:-1] for seg in segments])
            clearance = projected_clearance_px(pts)
            if clearance > best_clearance:
                best, best_clearance = segments, clearance
            if clearance >= SCREEN_MIN_CLEARANCE_PX:
                break
        else:
            self.get_logger().warn(
                f"No loop reached {SCREEN_MIN_CLEARANCE_PX}px clearance in {LOOP_MAX_ATTEMPTS} tries; "
                f"using best ({best_clearance:.0f}px)")
        self.screen_clearance_px = best_clearance
        return best

    def _generate_walk_segments(self):
        """Walk layout: free-form random walk, closed back to its start, that
        never crosses or hides behind itself on screen. Shortens the segment
        length if the box is too tight, then falls back to the loop layout."""
        seg_length = self.arc_length
        for _ in range(4):
            segments = generate_screen_walk(
                self.bounding_box, self.num_segments, seg_length, SCREEN_MIN_CLEARANCE_PX, rng=self.rng)
            if segments is not None:
                if seg_length != self.arc_length:
                    self.get_logger().warn(
                        f"Walk segments shortened to {seg_length*1000:.0f}mm to keep clearance")
                return segments
            seg_length *= 0.85
        self.get_logger().warn("Could not fit a non-overlapping walk in the box; using loop layout")
        return self._generate_loop_segments()

    def _generate_chain_segments(self):
        """Chain layout: long open path where each pair of joined segments
        keeps clear of itself but may overlap older, already removed segments.
        Shortens the segment length if the box is too tight."""
        seg_length = self.arc_length
        for _ in range(5):
            segments = generate_rolling_chain(
                self.bounding_box, self.num_segments, seg_length, SCREEN_MIN_CLEARANCE_PX, rng=self.rng)
            if segments is not None:
                if seg_length != self.arc_length:
                    self.get_logger().warn(f"Chain segments shortened to {seg_length*1000:.0f}mm to keep clearance")
                self.path_closed = False
                self.screen_clearance_px = min(
                    projected_clearance_px(
                        np.vstack([a.sample_points(40)[:-1], b.sample_points(40)]), closed=False)
                    for a, b in zip(segments[:-1], segments[1:])) if len(segments) > 1 else None
                return segments
            seg_length *= 0.85
        raise RuntimeError("Could not build a chain in the bounding box; use a shorter --arc-length or a larger box")

    def _generate_surgical_segments(self):
        """Surgical layout: a path shaped like a training exercise (circle
        cutting, elliptical excision, Z-plasty, ...), filling the view.
        Open patterns end away from the start dot; the operator returns to the
        dot between iterations."""
        for _ in range(20):
            segments, name, closed = generate_surgical_pattern(
                self.bounding_box, self.num_segments, self.pattern, rng=self.rng)
            pts = np.vstack([seg.sample_points(40)[:-1] for seg in segments] + [segments[-1].P3[None]])
            clearance = projected_clearance_px(pts, closed=closed)
            if clearance >= SCREEN_MIN_CLEARANCE_PX:
                break
        self.pattern_name = name
        self.path_closed = closed
        self.screen_clearance_px = clearance
        if len(segments) != self.num_segments:
            self.get_logger().warn(f"{name} needs {len(segments)} segments (one per corner piece)")
            self.num_segments = len(segments)
        self.get_logger().info(f"  Pattern: {name} ({'closed' if closed else 'open'})")
        return segments

    def _generate_trajectory(self):
        """Generate Bezier trajectory and sample into continuous point array."""
        self.get_logger().info(f"Generating trajectory ({self.layout} layout)...")

        if self.layout == 'chain':
            segments = self._generate_chain_segments()
            self.start_position = segments[0].P0.copy()
        elif self.layout == 'surgical':
            segments = self._generate_surgical_segments()
            self.start_position = segments[0].P0.copy()
        elif self.layout in ('walk', 'loop'):
            if self.layout == 'walk':
                segments = self._generate_walk_segments()
            else:
                segments = self._generate_loop_segments()
            # Stretch the path to reach the box edges (spacing only grows)
            segments = fill_bounding_box(segments, self.bounding_box)
            pts = np.vstack([seg.sample_points(40)[:-1] for seg in segments])
            self.screen_clearance_px = projected_clearance_px(pts)
            # The trajectory starts and ends on the path itself
            self.start_position = segments[0].P0.copy()
        else:
            segments = self._generate_random_segments()

        all_points = []
        all_curvatures = []
        self.segment_boundaries = [0]
        t_values = np.linspace(0, 1, self.points_per_segment)

        for i, seg in enumerate(segments):
            seg.compute_metrics()
            self.all_segments.append(seg)

            points = seg.sample_points(self.points_per_segment)
            curvatures = seg.get_curvature_at_t(t_values)
            last = i == len(segments) - 1
            # Drop each segment's last point (it repeats the next one's first),
            # except on the final segment
            all_points.append(points if last else points[:-1])
            all_curvatures.append(curvatures if last else curvatures[:-1])
            if not last:
                self.segment_boundaries.append(len(all_points[-1]) + self.segment_boundaries[-1])

            label = " (return)" if last else ""
            self.get_logger().info(
                f"  Seg {i}{label}: arc={seg.arc_length*1000:.1f}mm, curv_max={seg.curvature_max:.1f}")

        if self.screen_clearance_px is not None:
            self.get_logger().info(f"  Screen clearance between path parts: {self.screen_clearance_px:.0f}px")

        self.trajectory_points = np.vstack(all_points)
        # Built once and reused by every trail/cut publish (the trail can be
        # redrawn up to FEEDBACK_MAX_HZ while the incision advances)
        self.trajectory_points32 = [Point32(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                                    for p in self.trajectory_points]
        self.trajectory_curvatures = np.concatenate(all_curvatures)
        self.total_points = len(self.trajectory_points)

        if self.scaling.mode == 'curvature':
            self.scaling.set_curvature_range(
                float(np.min(self.trajectory_curvatures)), float(np.max(self.trajectory_curvatures)))

        # Corners: segment boundaries where the direction jumps (sharp turns)
        self.corner_indices = []
        for k in range(1, len(self.all_segments)):
            a, b = self.all_segments[k - 1], self.all_segments[k]
            t_in, t_out = a.P3 - a.P2, b.P1 - b.P0
            if np.linalg.norm(t_in) > 0 and np.linalg.norm(t_out) > 0:
                cos = np.dot(t_in, t_out) / (np.linalg.norm(t_in) * np.linalg.norm(t_out))
                if np.degrees(np.arccos(np.clip(cos, -1, 1))) > CORNER_ANGLE_DEG:
                    self.corner_indices.append(int(self.segment_boundaries[k]))

        self.get_logger().info(f"Generated trajectory: {self.num_segments} segments, {self.total_points} points, "
                               f"{len(self.corner_indices)} corners")

    def _record_metadata(self):
        """Record session metadata to bag."""
        self._record_to_bag('session_start', {
            'event': 'session_start',
            'participant_id': self.participant_id,
            'trial_label': self.trial_label,
            'seed': self.seed,
            'arm': self.arm,
            'mtm': self.mtm,
            'psm': self.psm,
            'mtm_frame': 'HRSV',
            'corner_indices': self.corner_indices,
            'corner_angle_deg': CORNER_ANGLE_DEG,
            'num_segments': self.num_segments,
            'total_iterations': self.total_iterations,
            'total_points': self.total_points,
            'arc_length': self.arc_length,
            'layout': self.layout,
            'pattern': getattr(self, 'pattern_name', None),
            'path_closed': self.path_closed,
            'incision': self.incision,
            'screen_clearance_px': self.screen_clearance_px,
            'bounding_box': self.bounding_box,
            'start_position': self.start_position.tolist(),
            'display_window': 'two_segments',
            'fixed_cloud_size': self.fixed_cloud_size,
            'max_forward_speed': self.max_forward_speed,
            'search_ahead': self.search_ahead,
            'search_behind': self.search_behind,
            'detection_radius': self.detection_radius,
            'detection_center_fraction': DETECTION_CENTER_FRACTION,
            'show_detection': self.show_detection,
            'show_scale': self.show_scale,
            'motion_scaling': self.scaling.get_info(),
        })

        self._record_to_bag('segment_definitions', {
            'event': 'segment_definitions',
            'segment_boundaries': self.segment_boundaries,
            'all_segments': [{
                'id': i,
                'P0': s.P0.tolist(), 'P1': s.P1.tolist(),
                'P2': s.P2.tolist(), 'P3': s.P3.tolist(),
                'arc_length': float(s.arc_length),
                'curvature_max': float(s.curvature_max),
                'curvature_avg': float(s.curvature_avg),
            } for i, s in enumerate(self.all_segments)]
        })

        self._record_to_bag('trajectory_points', {
            'event': 'trajectory_points',
            'points': self.trajectory_points.tolist(),
        })

    def _psm_cb(self, msg):
        """Process PSM state update."""
        pos_ref, pos_world = self.frame_mgr.compute_tool_tip_positions(msg)

        q = msg.pose.orientation
        self.psm_orientation = {'x': q.x, 'y': q.y, 'z': q.z, 'w': q.w}

        l = msg.twist.linear
        self.psm_velocity = {'x': l.x, 'y': l.y, 'z': l.z}
        self.psm_vel_mag = np.linalg.norm([l.x, l.y, l.z])

        self.psm_pos = pos_ref
        self.psm_pos_world = pos_world

        if pos_ref is not None:
            self.position_buffer.append(pos_ref.copy())
            if len(self.position_buffer) >= 3:
                self.psm_pos_smoothed = np.median(list(self.position_buffer), axis=0)
            else:
                self.psm_pos_smoothed = pos_ref.copy()

        detect = self.frame_mgr.compute_tool_point_reference(msg, DETECTION_CENTER_FRACTION)
        if detect is not None:
            self.detect_pos = detect
            self.detect_buffer.append(detect.copy())
            self.detect_pos_smoothed = np.median(list(self.detect_buffer), axis=0)
            self._publish_live_feedback()

    def _nearest_in_window(self, pos, progress):
        """Closest trajectory index to pos within the search window around
        progress, and its distance."""
        start = max(0, progress - self.search_behind)
        end = min(self.total_points, progress + self.search_ahead)
        if start >= end:
            return progress, float('inf')
        d = np.linalg.norm(self.trajectory_points[start:end] - pos, axis=1)
        i = int(np.argmin(d))
        return start + i, float(d[i])

    def _advance_dot(self, pos):
        """Move the red dot forward only while the tool is holding it.

        The tool holds the dot when the dot is inside its detection sphere. The
        dot then moves to the path point nearest the tool, searching forward
        only along the stretch of path that stays inside the sphere without a
        break. Touching some other part of the curve -- further ahead, or
        across a bend -- does nothing, so the path can't be skipped and the dot
        never jumps. After losing the dot, the participant must come back to it.

        Returns (on_dot, advanced).
        """
        with self.state_lock:
            t = self.touched_idx
            end = min(self.total_points, t + self.search_ahead)
            d = np.linalg.norm(self.trajectory_points[t:end] - pos, axis=1)
            if d.size == 0 or d[0] > self.detection_radius:
                return False, False
            gaps = np.flatnonzero(d > self.detection_radius)
            run = d[:gaps[0]] if gaps.size else d
            i = int(np.argmin(run))
            if i > 0:
                self.touched_idx = t + i
            return True, i > 0

    def _publish_live_feedback(self):
        """Red dot and detection ring, updated on every PSM state message
        (capped at FEEDBACK_MAX_HZ) instead of the 30Hz main loop, using the
        raw detection point rather than the smoothed one, for minimal lag."""
        now = self._now_sec()
        if now - self.last_feedback_time < 1.0 / FEEDBACK_MAX_HZ:
            return
        if self.trajectory_points is None or self.fixed_cloud_size == 0:
            return
        self.last_feedback_time = now

        with self.state_lock:
            if self.experiment_done:
                return
            tracking = self.init_complete and not self.waiting_for_start
            progress = self.progress_idx

        pos = self.detect_pos
        if tracking:
            # Only this (raw tip, up to 100Hz) moves the dot; see _advance_dot.
            # The ring shows whether the tool is holding the dot.
            detected, advanced = self._advance_dot(pos)
            self.on_dot = detected
            self._publish_target_marker(self.trajectory_points[self.touched_idx])
            if self.incision and advanced:
                self._publish_window(progress, force=True, with_marker=False)
        else:
            detected = np.linalg.norm(pos - self.start_position) <= self.detection_radius

        if self.show_detection:
            self._publish_detection_ring(pos, detected)

    def _publish_detection_ring(self, center, detected):
        """Camera-facing ring of radius detection_radius around the detection
        point -- the on-screen outline of the detection sphere."""
        stamp = self.get_clock().now().to_msg()
        angles = np.linspace(0, 2 * np.pi, DETECTION_RING_POINTS, endpoint=False)
        # check_fields=False skips rclpy's per-point type check (~2ms per 800
        # points); every point here is a Point32 we built
        ring = PointCloud(check_fields=False)
        ring.header.stamp = stamp
        ring.header.frame_id = 'CameraFrame'
        ring.points = [Point32(x=float(center[0] + self.detection_radius * np.cos(a)),
                               y=float(center[1] + self.detection_radius * np.sin(a)),
                               z=float(center[2])) for a in angles]
        hidden = PointCloud(check_fields=False)
        hidden.header.stamp = stamp
        hidden.header.frame_id = 'CameraFrame'
        hidden.points = [Point32(x=HIDDEN_POSITION[0], y=HIDDEN_POSITION[1], z=HIDDEN_POSITION[2])] * len(angles)

        (self.zone_on_pub if detected else self.zone_off_pub).publish(ring)
        (self.zone_off_pub if detected else self.zone_on_pub).publish(hidden)
        self.zone_on_size_pub.publish(Float32(data=DETECTION_RING_POINT_SIZE))
        self.zone_off_size_pub.publish(Float32(data=DETECTION_RING_POINT_SIZE))

    def _camera_cb(self, msg, side):
        """Record camera frames at configured rate."""
        now = self._now_sec()
        if now - self.last_video_time[side] >= 1.0 / self.video_rate:
            topic = '/camera_left' if side == 'left' else '/camera_right'
            stamp_ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            with self.bag_lock:
                if not self.bag_closed:
                    self.bag_writer.write(topic, serialize_message(msg), stamp_ns)
            self.last_video_time[side] = now

    def _mtm_cp_cb(self, msg):
        """Hand (MTM) pose."""
        p, q = msg.pose.position, msg.pose.orientation
        self.mtm_position = {'x': p.x, 'y': p.y, 'z': p.z}
        self.mtm_orientation = {'x': q.x, 'y': q.y, 'z': q.z, 'w': q.w}
        self.mtm_cp_count += 1

    def _mtm_cv_cb(self, msg):
        """Hand (MTM) linear and angular velocity."""
        v, w = msg.twist.linear, msg.twist.angular
        self.mtm_velocity = {'x': v.x, 'y': v.y, 'z': v.z}
        self.mtm_angular_velocity = {'x': w.x, 'y': w.y, 'z': w.z}
        self.mtm_speed = float(np.linalg.norm([v.x, v.y, v.z]))
        self.mtm_cv_count += 1

    def _clutch_cb(self, msg):
        """Clutch pedal: count presses so clutching can be analysed per trial."""
        pressed = bool(msg.buttons and msg.buttons[0])
        if pressed and not self.clutch_pressed:
            self.clutch_count += 1
            self._record_to_bag('event', {'event': 'clutch_press', 'iteration': self.current_iter,
                                          'clutch_count': self.clutch_count})
        self.clutch_pressed = pressed

    def _scale_timer_cb(self):
        """Publish motion scaling at 30Hz."""
        scale = self.scaling.get_current_scale()
        self.scale_pub.publish(Float32(data=scale))
        if self.show_scale and not self.experiment_done:
            self._publish_scale_display(scale)

    def _start_overlay(self):
        """Launch scale_overlay.py; the scale is sent to it over stdin."""
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scale_overlay.py')
        try:
            self._overlay = subprocess.Popen([sys.executable, script], stdin=subprocess.PIPE, text=True)
        except OSError as e:
            self.get_logger().error(f"Could not start the scale overlay: {e}")

    def _publish_scale_display(self, scale, hide=False):
        """Send the current scale to the on-screen overlay, e.g. "1.5x" (only
        when the text changes); an empty line hides it."""
        text = '' if hide else f'{scale:.{SCALE_DECIMALS}f}x'
        if text == self._scale_text or self._overlay is None or self._overlay.poll() is not None:
            return
        try:
            self._overlay.stdin.write(text + '\n')
            self._overlay.stdin.flush()
            self._scale_text = text
        except (BrokenPipeError, ValueError):
            self._overlay = None

    def _stop_overlay(self):
        if getattr(self, '_overlay', None) is not None:
            try:
                self._overlay.stdin.close()
                self._overlay.wait(timeout=2)
            except Exception:
                self._overlay.kill()
            self._overlay = None

    def _republish_timer_cb(self):
        """Republish trajectory at 10Hz for rendering stability."""
        with self.state_lock:
            if not self.init_complete or self.waiting_for_start or self.experiment_done:
                return
            progress = self.progress_idx
        # Marker is kept live by _publish_live_feedback; republishing it here
        # at the (lagging) progress point would make it flicker
        self._publish_window(progress, force=True, with_marker=False)

    def _main_loop(self):
        """Main experiment loop running at 30Hz."""
        now = self._now_sec()

        if self.psm_pos is None:
            if now - self.last_status_time > 2.0:
                self.get_logger().warn(f"Waiting for {self.psm.upper()} data...")
                self.last_status_time = now
            return

        with self.state_lock:
            waiting = self.waiting_for_start
            init = self.init_complete
            progress = self.progress_idx

        detect_pos = self.detect_pos if self.detect_pos is not None else self.psm_pos
        dist_to_start = np.linalg.norm(detect_pos - self.start_position)

        if waiting:
            # Must clear the dot by a full zone width before it can re-arm
            if dist_to_start > self.detection_radius * 2:
                self.left_start_area = True

            if now - self.last_status_time > 0.5:
                if not self.left_start_area:
                    self.get_logger().info(f"Move away from DOT first... (dist: {dist_to_start*1000:.1f}mm)")
                else:
                    self.get_logger().info(
                        f"Touch DOT for iteration {self.current_iter + 1}/{self.total_iterations} "
                        f"(dist: {dist_to_start*1000:.1f}mm, scale: {self.scaling.get_current_scale()}x)")
                self.last_status_time = now

            if self.left_start_area and dist_to_start <= self.detection_radius:
                with self.state_lock:
                    self.waiting_for_start = False
                    self.progress_idx = 0
                    self.closest_idx = 0
                    self.frames_since_start = 0

                self.get_logger().info(f"Starting iteration {self.current_iter + 1}/{self.total_iterations}")

                for _ in range(3):
                    self._publish_window(0, force=True)
                    time.sleep(0.03)

                self._record_to_bag('event', {'event': 'iteration_start', 'iteration': self.current_iter})
            return

        if not init:
            if now - self.last_status_time > 0.5:
                self.get_logger().info(f"Touch DOT to begin (dist: {dist_to_start*1000:.1f}mm)")
                if self.mtm_cp_count == 0 or self.mtm_cv_count == 0:
                    self.get_logger().warn(
                        f"No hand data yet from /{self.mtm}/measured_cp or measured_cv -- "
                        f"is the dVRK running? Hand position/velocity won't be recorded.")
                self.last_status_time = now

            if dist_to_start <= self.detection_radius:
                with self.state_lock:
                    self.init_complete = True
                    self.progress_idx = 0
                    self.closest_idx = 0
                    self.frames_since_start = 0

                self.get_logger().info("Experiment started")
                self._publish_window(0, force=True)
                self._record_to_bag('event', {'event': 'experiment_start', 'iteration': 0})
            return

        self.frames_since_start += 1
        new_progress, window_changed = self._update_progress()

        if self.scaling.mode == 'adaptive' and self.closest_dist < float('inf'):
            self.scaling.update_adaptive(self.closest_dist)
        elif self.scaling.mode in ('step', 'quadratic'):
            seg_idx_now = self._get_segment_for_point(new_progress)
            seg_start = self.segment_boundaries[seg_idx_now]
            # segment_boundaries holds only segment starts, so the last
            # segment ends at total_points
            if seg_idx_now + 1 < len(self.segment_boundaries):
                seg_end = self.segment_boundaries[seg_idx_now + 1]
            else:
                seg_end = self.total_points
            progress_in_segment = (new_progress - seg_start) / max(1, seg_end - seg_start)
            self.scaling.update_by_segment(seg_idx_now, progress_in_segment)
        elif self.scaling.mode == 'curvature':
            self.scaling.update_by_curvature(self.trajectory_curvatures[new_progress])

        if now - self.last_progress_log_time > 2.0:
            pct = (new_progress / self.total_points) * 100
            seg_idx = self._get_segment_for_point(new_progress)
            search_start = max(0, new_progress - self.search_behind)
            search_end = min(self.total_points, new_progress + self.search_ahead)

            if self.detect_dist > self.detection_radius:
                status = "OFF TRACK"
            elif not self.on_dot:
                status = "LOST DOT (go back to it)"
            elif self.closest_idx == search_end - 1:
                status = "AT EDGE (fwd)"
            elif self.closest_idx == search_start:
                status = "AT EDGE (back)"
            else:
                status = "OK"

            self.get_logger().info(
                f"Progress: {new_progress}/{self.total_points} ({pct:.1f}%) | "
                f"Seg {seg_idx} | dist: {self.closest_dist*1000:.2f}mm | {status}")
            self.last_progress_log_time = now

        force_publish = self.frames_since_start < 30
        should_publish = window_changed or force_publish or (self.frames_since_start % 3 == 0)

        if should_publish:
            self._publish_window(new_progress, force=force_publish, with_marker=False)

        if new_progress >= self.total_points - 1:
            self._iteration_complete()
            return

        self._record_comprehensive()

    def _update_progress(self):
        """
        Update progress index based on PSM position.

        Searches for closest trajectory point within a constrained window around
        current progress. Rate-limits progress changes to prevent visual jumps.

        Returns:
            tuple: (new_progress_index, window_changed_flag)
        """
        pos = self.psm_pos_smoothed
        if pos is None:
            pos = self.psm_pos
        if pos is None:
            return self.progress_idx, False

        with self.state_lock:
            current_progress = self.progress_idx

        search_start = max(0, current_progress - self.search_behind)
        search_end = min(self.total_points, current_progress + self.search_ahead)

        if search_start >= search_end:
            return current_progress, False

        # Tracking error (recorded/analysed) stays measured from the jaw tip
        search_points = self.trajectory_points[search_start:search_end]
        distances = np.linalg.norm(search_points - pos, axis=1)
        self.closest_dist = distances[int(np.argmin(distances))]
        self.dist_pub.publish(Float32(data=self.closest_dist))

        # Progress follows the detection zone (see DETECTION_CENTER_FRACTION),
        # the same zone the start dot and the optional ring use
        detect = self.detect_pos_smoothed if self.detect_pos_smoothed is not None else pos
        # detect_dist / on_track: distance from the tip to the nearby path
        # (kept for analysis). It no longer moves the dot: only holding the
        # dot does (_advance_dot, in _publish_live_feedback).
        self.closest_idx, self.detect_dist = self._nearest_in_window(
            detect, max(current_progress, self.touched_idx))

        with self.state_lock:
            # Progress catches up to the dot, and never moves backward
            new_progress = min(self.touched_idx, current_progress + self.max_forward_speed)
            new_progress = max(current_progress, new_progress)  # never backward
            new_progress = max(0, min(self.total_points - 1, new_progress))
            self.progress_idx = new_progress

            old_start, old_end = self._get_display_window(current_progress)
            new_start, new_end = self._get_display_window(new_progress)

            window_changed = (old_start != new_start) or (old_end != new_end)

        return new_progress, window_changed

    def _get_display_window(self, progress):
        """
        Rolling window: the segment being traced plus the next one. Once
        progress enters the next segment, the completed one drops out.
        """
        seg = self._get_segment_for_point(progress)
        start = self.segment_boundaries[seg]
        end = self.segment_boundaries[seg + 2] if seg + 2 < len(self.segment_boundaries) else self.total_points
        return start, end

    def _get_segment_for_point(self, point_idx):
        """Get segment index containing the given point index."""
        for i, boundary in enumerate(self.segment_boundaries[1:], 1):
            if point_idx < boundary:
                return i - 1
        return len(self.segment_boundaries) - 1

    def _publish_window(self, progress, force=False, with_marker=True):
        """
        Publish trajectory visualization point cloud.

        Always publishes fixed_cloud_size points for AMBF rendering stability.
        Pads with duplicates of last visible point when window is smaller.
        """
        now = self._now_sec()

        if not force and (now - self.last_publish_time < 0.05):
            return

        visible_start, visible_end = self._get_display_window(progress)

        if visible_end <= visible_start:
            self.get_logger().warn(f"Invalid window: [{visible_start}:{visible_end}], progress={progress}")
            return

        if self.incision:
            # Green shows only what's still ahead of the cut
            visible_start = min(max(visible_start, self.touched_idx), visible_end - 1)
        visible_points = self.trajectory_points[visible_start:visible_end]

        if len(visible_points) == 0:
            self.get_logger().warn(f"Empty visible points at progress={progress}")
            return

        pc = PointCloud(check_fields=False)
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = 'CameraFrame'

        pts32 = self.trajectory_points32[visible_start:visible_end]
        pc.points = pts32 + [pts32[-1]] * max(0, self.fixed_cloud_size - len(pts32))

        self.traj_pub.publish(pc)
        self.traj_size_pub.publish(Float32(data=self.trail_size))
        if self.incision:
            # Only the current window: completed segments are gone entirely
            self._publish_cut(self.trajectory_points32[self._get_display_window(progress)[0]:self.touched_idx + 1])
        if with_marker:
            self._publish_target_marker(self.trajectory_points[progress])

        self.last_visible_start = visible_start
        self.last_visible_end = visible_end
        self.last_publish_time = now

    def _publish_cut(self, points32):
        """Publish the traced (cut) part of the path (a list of Point32),
        padded to fixed_cloud_size so the cloud size never changes."""
        pc = PointCloud(check_fields=False)
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = 'CameraFrame'
        pad = points32[-1] if points32 else Point32(
            x=HIDDEN_POSITION[0], y=HIDDEN_POSITION[1], z=HIDDEN_POSITION[2])
        pc.points = list(points32) + [pad] * (self.fixed_cloud_size - len(points32))
        self.cut_pub.publish(pc)
        self.cut_size_pub.publish(Float32(data=self.trail_size))

    def _publish_target_marker(self, point):
        """Publish the red single-point marker at the given trajectory point."""
        pc = PointCloud(check_fields=False)
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = 'CameraFrame'
        pc.points = [Point32(x=float(point[0]), y=float(point[1]), z=float(point[2]))] * self.fixed_cloud_size

        self.target_pub.publish(pc)
        self.target_size_pub.publish(Float32(data=8.0))

    def _publish_start_dot(self):
        """Publish start position indicator with fixed point cloud size."""
        pc = PointCloud()
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = 'CameraFrame'

        for _ in range(self.fixed_cloud_size):
            pc.points.append(Point32(
                x=self.start_position[0],
                y=self.start_position[1],
                z=self.start_position[2]
            ))

        self.traj_pub.publish(pc)
        self.traj_size_pub.publish(Float32(data=10.0))
        self._publish_target_marker(self.start_position)
        self.touched_idx = 0
        self.on_dot = False
        if self.incision:
            self._publish_cut([])

        self.get_logger().info(
            f"Start position: [{self.start_position[0]:.3f}, "
            f"{self.start_position[1]:.3f}, {self.start_position[2]:.3f}]")

        self.last_visible_start = -1
        self.last_visible_end = -1
        self.last_publish_time = self._now_sec()

    def _iteration_complete(self):
        """Handle iteration completion and prepare for next iteration."""
        self._record_to_bag('event', {
            'event': 'iteration_complete',
            'iteration': self.current_iter,
            'final_progress': self.progress_idx,
        })
        self.current_iter += 1
        self.scaling.on_iteration_complete()

        self.get_logger().info(f"Iteration {self.current_iter}/{self.total_iterations} complete")

        if self.current_iter >= self.total_iterations:
            self._record_to_bag('event', {'event': 'experiment_complete'})
            self.get_logger().info("All iterations complete")
            self._hide_trail()
            self.shutdown()
            return

        with self.state_lock:
            self.progress_idx = 0
            self.closest_idx = 0
            self.closest_dist = float('inf')
            self.waiting_for_start = True
            self.left_start_area = False
            self.last_visible_start = -1
            self.last_visible_end = -1
            self.frames_since_start = 0

        self._publish_start_dot()
        self.get_logger().info(f"Next: iteration {self.current_iter + 1}, scale {self.scaling.get_current_scale()}x")

    def _hide_trail(self):
        """Remove the trail and target marker from view to signal the experiment is done."""
        with self.state_lock:
            self.experiment_done = True

        pc = PointCloud()
        pc.header.frame_id = 'CameraFrame'
        for _ in range(self.fixed_cloud_size):
            pc.points.append(Point32(
                x=HIDDEN_POSITION[0], y=HIDDEN_POSITION[1], z=HIDDEN_POSITION[2]))

        # Publish a few times (as at iteration start) so the update lands
        # before shutdown() tears down the node.
        for _ in range(3):
            pc.header.stamp = self.get_clock().now().to_msg()
            self.traj_pub.publish(pc)
            self.target_pub.publish(pc)
            if self.incision:
                self._publish_cut([])
            if self.show_detection:
                self._publish_detection_ring(HIDDEN_POSITION, True)
                self._publish_detection_ring(HIDDEN_POSITION, False)
            if self.show_scale:
                self._publish_scale_display(0.0, hide=True)
            time.sleep(0.03)

        self.get_logger().info("Trail cleared -- experiment done")

    def _record_to_bag(self, topic_suffix, data):
        """Write data to the ROS2 bag."""
        data['timestamp'] = self._now_sec()
        msg = String(data=json.dumps(data))

        topic_map = {
            'session_start': '/session_metadata',
            'segment_definitions': '/session_metadata',
            'trajectory_points': '/session_metadata',
            'session_end': '/session_metadata',
            'event': '/bezier_events',
            'comprehensive': '/bezier_comprehensive',
        }
        topic = topic_map.get(topic_suffix, '/bezier_events')
        try:
            stamp_ns = self.get_clock().now().nanoseconds
        except Exception:
            stamp_ns = time.time_ns()  # clock unavailable after Ctrl+C shutdown

        with self.bag_lock:
            if not self.bag_closed:
                self.bag_writer.write(topic, serialize_message(msg), stamp_ns)

    def _record_comprehensive(self):
        """Record comprehensive tracking data for current frame."""
        with self.state_lock:
            progress = self.progress_idx

        seg_idx = self._get_segment_for_point(progress)
        completion_pct = progress / self.total_points if self.total_points > 0 else 0
        search_start = max(0, progress - self.search_behind)
        search_end = min(self.total_points, progress + self.search_ahead)
        visible_start, visible_end = self._get_display_window(progress)

        self._record_to_bag('comprehensive', {
            'participant_id': self.participant_id,
            'motion_scaling': self.scaling.get_info(),
            'current_iteration': self.current_iter,
            'progress_idx': progress,
            'closest_idx': self.closest_idx,
            'total_points': self.total_points,
            'completion_pct': completion_pct,
            'current_segment': seg_idx,
            'closest_dist': float(self.closest_dist) if self.closest_dist < float('inf') else None,
            'visible_start': visible_start,
            'visible_end': visible_end,
            'search_start': search_start,
            'search_end': search_end,
            # psm2_* keys hold the active arm's tool (PSM1 with --arm left; see
            # session_start 'psm'), named so for the existing readers
            'psm2_position': self.psm_pos.tolist() if self.psm_pos is not None else None,
            'psm2_position_smoothed': self.psm_pos_smoothed.tolist() if self.psm_pos_smoothed is not None else None,
            'psm2_position_world': self.psm_pos_world.tolist() if self.psm_pos_world is not None else None,
            'psm2_orientation': self.psm_orientation,
            'psm2_velocity': self.psm_velocity,
            'psm2_velocity_magnitude': self.psm_vel_mag,
            'mtm_position': self.mtm_position,
            'mtm_orientation': self.mtm_orientation,
            'mtm_velocity': self.mtm_velocity,
            'mtm_angular_velocity': self.mtm_angular_velocity,
            'mtm_speed': self.mtm_speed,
            'clutch': self.clutch_pressed,
            'clutch_count': self.clutch_count,
            # Path curvature (1/m) at the nearest point, and whether the tool tip
            # is within the detection zone of the path (i.e. actually tracing it)
            'curvature': float(self.trajectory_curvatures[self.closest_idx]),
            'detect_dist': float(self.detect_dist) if self.detect_dist < float('inf') else None,
            'on_track': bool(self.detect_dist <= self.detection_radius),
            'on_dot': bool(self.on_dot),
        })

    def _log_config(self):
        """Log experiment configuration."""
        self.get_logger().info(f"Participant: {self.participant_id}")
        self.get_logger().info(f"Segments: {self.num_segments}, Points: {self.total_points}")
        self.get_logger().info(f"Iterations: {self.total_iterations}")
        self.get_logger().info(f"Scaling: {self.scaling.mode}, ratios: {self.scaling.fixed_ratios}")
        self.get_logger().info(f"Display window: rolling, {self.fixed_cloud_size} pts max (2 segments)")
        self.get_logger().info(f"Fixed cloud size: {self.fixed_cloud_size} points")
        self.get_logger().info(f"Search window: {self.search_behind} behind, {self.search_ahead} ahead")
        self.get_logger().info(f"Speed limit: fwd={self.max_forward_speed} pts/frame (progress never moves backward)")

    def close_bag(self, interrupted=False):
        """Record session_end and close the bag (writes metadata.yaml). Safe to
        call more than once, and after rclpy has already shut down (Ctrl+C)."""
        self._stop_overlay()
        if self.bag_closed:
            return
        self._record_to_bag('session_end', {
            'event': 'session_end',
            'interrupted': interrupted,
            'iterations_completed': self.current_iter,
            'motion_scaling_info': self.scaling.get_info(),
        })
        with self.bag_lock:
            if not self.bag_closed:
                self.bag_closed = True
                if hasattr(self.bag_writer, 'close'):
                    self.bag_writer.close()
                print(f"Saved: {self.bag_path}" + (" (interrupted)" if interrupted else ""), flush=True)

    def shutdown(self):
        """Clean shutdown with data saving."""
        self.get_logger().info("Shutting down...")
        self.close_bag()
        if rclpy.ok():
            rclpy.shutdown()

    def spin(self):
        """Block the calling (main) thread until the background spin thread exits."""
        self._spin_thread.join()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Sliding Window Bezier Trajectory Experiment')

    parser.add_argument('--participant', required=True, help='Participant ID')
    parser.add_argument('--segments', type=int, default=20, help='Number of segments')
    parser.add_argument('--arc-length', type=float, default=None,
                        help='Segment length in meters (chain: default 0.08; walk: default 0.035; random: default 0.05; '
                             'unused by loop)')
    parser.add_argument('--trail-size', type=float, default=2.0,
                        help='Rendered point size of the trajectory trail')
    parser.add_argument('--pattern', choices=list(SURGICAL_PATTERNS) + ['random'], default='random',
                        help='Surgical layout pattern (default: a random one each run)')
    parser.add_argument('--trial-label', type=str, default=None,
                        help='Condition name saved in the bag metadata, e.g. practice, fixed, step, quadratic')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed: the same seed and settings give the same path')
    parser.add_argument('--arm', choices=list(ARMS), default='right',
                        help='Hand the participant uses: right = MTMR/PSM2 (default), left = MTML/PSM1')
    parser.add_argument('--no-incision', action='store_true',
                        help="Don't color the traced part of the path as an opened incision")
    parser.add_argument('--layout', choices=['chain', 'surgical', 'walk', 'loop', 'random'], default='chain',
                        help='chain: long path whose finished segments are removed and whose space '
                             'can be reused (default); '
                             'surgical: one shape from a surgical training exercise, best with --segments 8; '
                             'walk: free-form path that never crosses or hides behind itself; '
                             'loop: same guarantee, as one loop around the view center; '
                             'random: original random walk, which can cross itself')

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fixed', type=str, help='Fixed ratios, e.g., "0.5,1.0,2.0"')
    group.add_argument('--step', type=str,
                        help='Per-segment ratios, e.g., "0.5,1.0" -- abrupt change at each segment boundary')
    group.add_argument('--quadratic', type=str,
                        help='Per-segment ratios, e.g., "0.5,1.0" -- smooth quadratic ramp across each segment')
    group.add_argument('--curvature', type=str,
                        help='Scale range, e.g., "0.5,2.0" -- continuous scale driven by local trajectory '
                             'curvature (low curvature -> low end, high curvature -> high end)')
    group.add_argument('--adaptive', action='store_true', help='Adaptive scaling')
    parser.add_argument('--initial-scale', type=float, default=1.0)
    parser.add_argument('--adaptation-rate', type=float, default=0.1)

    # Raised from 10/50 so progress (and the live red dot, which searches the
    # same window) keeps up with fast movement: ~125mm/s, ~20mm ahead
    parser.add_argument('--max-forward-speed', type=int, default=25)
    parser.add_argument('--max-backward-speed', type=int, default=None,
                        help='No longer used: progress only moves forward')
    parser.add_argument('--points-per-segment', type=int, default=200)
    parser.add_argument('--search-ahead', type=int, default=120)
    parser.add_argument('--search-behind', type=int, default=20)

    parser.add_argument('--bounding-box', type=str, help='"x_min,x_max,y_min,y_max,z_min,z_max"')
    parser.add_argument('--start-position', type=str, help='"x,y,z"')
    parser.add_argument('--detection-radius', type=float, default=DEFAULT_DETECTION_RADIUS,
                        help='Radius (m) of the detection zone around the jaw tip (default: 0.0045)')
    parser.add_argument('--show-scale', action='store_true',
                        help='Show the current motion scale (e.g. "1.5x") at the top of the view; '
                             'the path keeps clear of the top 16 mm for it')
    parser.add_argument('--show-detection', action='store_true',
                        help='Draw the detection zone as a ring around the tool tip')
    parser.add_argument('--proximity-threshold', type=float, default=None,
                        help='Replaced by --detection-radius')

    args = parser.parse_args()

    if args.fixed:
        mode, ratio_str = 'fixed', args.fixed
    elif args.step:
        mode, ratio_str = 'step', args.step
    elif args.quadratic:
        mode, ratio_str = 'quadratic', args.quadratic
    elif args.curvature:
        mode, ratio_str = 'curvature', args.curvature
    else:
        mode, ratio_str = 'adaptive', None
    ratios = [float(x) for x in ratio_str.split(',')] if ratio_str else [1.0]

    if mode in ('step', 'quadratic') and len(ratios) < 2:
        print("Error: --step/--quadratic need at least 2 ratios (start and target)")
        sys.exit(1)
    if mode == 'curvature' and len(ratios) != 2:
        print("Error: --curvature needs exactly 2 values: scale_min,scale_max")
        sys.exit(1)

    bbox = None
    if args.bounding_box:
        p = [float(x) for x in args.bounding_box.split(',')]
        if len(p) != 6:
            print("Error: bounding-box needs 6 values")
            sys.exit(1)
        bbox = {'x_min': p[0], 'x_max': p[1], 'y_min': p[2], 'y_max': p[3], 'z_min': p[4], 'z_max': p[5]}

    if args.max_backward_speed is not None:
        print("Note: --max-backward-speed is ignored; progress now only moves forward")

    if args.proximity_threshold is not None:
        print("Note: --proximity-threshold is replaced by --detection-radius (one zone for the start dot "
              "and the path); ignoring it")

    if args.start_position and args.layout != 'random':
        print(f"Note: --start-position is ignored with --layout {args.layout} (the start dot is placed on the path)")

    start = None
    if args.start_position:
        start = [float(x) for x in args.start_position.split(',')]
        if len(start) != 3:
            print("Error: start-position needs 3 values")
            sys.exit(1)

    rclpy.init()
    exp = None
    try:
        exp = SlidingWindowExperiment(
            participant_id=args.participant,
            num_segments=args.segments,
            scaling_mode=mode,
            fixed_ratios=ratios,
            initial_scale=args.initial_scale,
            adaptation_rate=args.adaptation_rate,
            bounding_box=bbox,
            start_position=start,
            max_forward_speed=args.max_forward_speed,
            points_per_segment=args.points_per_segment,
            detection_radius=args.detection_radius,
            show_detection=args.show_detection,
            show_scale=args.show_scale,
            search_ahead=args.search_ahead,
            search_behind=args.search_behind,
            arc_length=args.arc_length,
            trail_size=args.trail_size,
            layout=args.layout,
            pattern=None if args.pattern == 'random' else args.pattern,
            incision=not args.no_incision,
            arm=args.arm,
            trial_label=args.trial_label,
            seed=args.seed,
        )
        exp.spin()
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        # Ctrl+C doesn't raise KeyboardInterrupt here: rclpy shuts the context
        # down and spin() simply returns. Either way, close the bag so it has a
        # metadata.yaml and can be read.
        if exp is not None:
            exp.close_bag(interrupted=not exp.experiment_done)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()


"""
Usage:
    python bezier_collector.py --participant <ID> --segments <N> --fixed "<ratios>"

Examples:
    # Single iteration at 1x scaling
    python bezier_collector.py --participant P001 --segments 4 --fixed "1.0"

    # Three iterations with different scaling ratios
    python bezier_collector.py --participant P001 --segments 4 --fixed "0.5,1.0,2.0"

    # Custom closest-point search window (the display window always shows two
    # joined segments, see --segments)
    python bezier_collector.py --participant P001 --segments 4 --fixed "1.0" \
        --search-ahead 75 --search-behind 30

    # Custom workspace bounds (overrides the camera-fitted default box --
    # widening this risks the trajectory leaving the camera's fixed FOV)
    python bezier_collector.py --participant P001 --fixed "1.0" \
        --bounding-box "-0.045,0.045,-0.05,0.05,-0.19,-0.19"

    # Original random-walk layout (can cross itself on screen)
    python bezier_collector.py --participant P001 --fixed "1.0" --layout random \
        --start-position "0,0,-0.19"

Arguments:
    --participant          Participant ID (required)
    --layout               chain (default): long open path, shown two joined
                            segments at a time. Finished segments are removed
                            and can't be touched, so later ones may overlap them;
                            segments on screen together never overlap.
                           surgical: one shape from a surgical training
                            exercise, see --pattern; use --segments 8. Open patterns
                            end away from the start dot; return to the dot
                            between iterations.
                           walk: free-form path in any direction
                            that never crosses or hides behind itself on
                            screen, ending back at the start dot. loop: same guarantee, as one loop
                            around the view center. random: the original
                            random walk, which can cross itself.
    --segments             Number of Bezier segments (default: 20). Two joined
                            segments show at a time (S1+S2 -> S2+S3 -> ...), and
                            each one is removed once completed.
    --fixed                Comma-separated scaling ratios (required unless --adaptive)
    --adaptive             Use adaptive scaling mode
    --bounding-box         Workspace bounds "x_min,x_max,y_min,y_max,z_min,z_max"
                            (default: a flat plane at z=-0.19 filling 90% of
                            each Goovis eye's view, ~11 x 13cm; see
                            DEFAULT_BOUNDING_BOX). Use z_min == z_max for a
                            flat path. --layout random uses RANDOM_LAYOUT_BOX.
    --max-forward-speed    Max forward progress per frame (default: 25)
    --search-ahead         Search window ahead for closest point (default: 120)
    --search-behind        Search window behind for closest point (default: 20)
    --points-per-segment   Sampling density per segment (default: 200)
    --arc-length           Segment length in meters. chain: default 0.08.
                            walk: default 0.035
                            (longer is shortened automatically if the walk
                            can't keep clearance). random: default 0.05,
                            above ~0.06 segments often don't fit the box.
                            Unused by loop.
    --trail-size           Rendered point size of the trajectory trail (default: 2.0)
    --pattern              Surgical pattern (default: random each run):
                            circle_cut        FLS pattern cutting circle
                            ellipse_excision  lens-shaped skin excision, sharp tips
                            lazy_s            lazy-S incision
                            z_plasty          Z-plasty, three limbs, sharp corners
                            running_suture    running suture across a wound line
                            u_flap            U-shaped (trapdoor) flap
                           Proportions, rotation and direction vary each run.
    --no-incision          Don't color the traced part of the path dark red
    --detection-radius     Radius in meters of the detection zone around the
                            jaw tip (default: 0.0045). The path or start dot
                            counts as touched when inside it.
    --show-detection       Draw the detection zone as a ring around the tool
                            tip: "on" color while the path/start dot is inside
                            it, "off" color otherwise. Needs the
                            DETECTION_ZONE_ON/OFF clouds in the AMBF ADF.
    --start-position       Start position "x,y,z", --layout random only
                            (default: box center, see DEFAULT_START_POSITION).
                            With walk/loop the start dot is on the path.
"""
