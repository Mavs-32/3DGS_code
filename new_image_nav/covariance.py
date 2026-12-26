"""SE(2) EKF with fixed visual measurement variance and a motion consistency check."""
import numpy as np
from gate import PoseTracker, motion, relative, wrap

# Per-axis XY (m²) and yaw (rad²) MSE of the 662 unaugmented training pairs.
# Same calibration as the previous fixed-R control, independent of noise.npz.
VISUAL_VARIANCE = (0.0028479846015232605, 0.00036221444339006915)


def consistent_motion(history, visual, odometry):
    if len(history) < 2:
        return False
    for prev, old in history:
        delta = motion(old, odometry)
        diff = relative(prev, visual) - delta
        if not (np.linalg.norm(delta[:2]) < .6 and abs(wrap(diff[2])) < .14
                and np.linalg.norm(diff[:2]) < .10):
            return False
    return True


class CovTracker(PoseTracker):
    def __init__(self, mount, *, variance=VISUAL_VARIANCE):
        super().__init__(mount, mode='tuned', reanchor=False)
        xy, yaw = variance
        if not np.isfinite([xy, yaw]).all() or min(xy, yaw) <= 0:
            raise ValueError('Expected positive finite XY and yaw variances')
        self.R = np.diag([xy, xy, yaw]).astype(float)
        self.reset()

    def reset(self):
        super().reset()
        self.history = []
        self.info = {}
        self.decision = 'init'

    def correct(self, estimate, odom, epoch):
        self.info = {}
        if self.epoch is not None and epoch != self.epoch:
            self.decision = 'stale'
            return False
        if self.last_odometry is None:
            self.predict(odom, epoch)
        m = self.measurement(estimate, odom)
        if not np.isfinite(m).all():
            self.decision = 'invalid'
            return False
        now = self.last_odometry.copy()
        if self.x is None:
            self.history = [(m.copy(), now)]
            self.x = m.copy()
            self.P = self.R.copy()
            self.decision = 'init'
            return True

        residual = m - self.x
        residual[2] = wrap(residual[2])
        # A coherent visual sequence can correct a drifting odometry prior.
        inflation = (estimate.inliers >= 25 and np.linalg.norm(residual[:2]) > .25
                     and consistent_motion(self.history, m, now))
        self.history = self.history[-1:] + [(m.copy(), now)]
        P = self.P.copy()
        if inflation:
            P[:2, :2] += np.outer(residual[:2], residual[:2])
        K = np.linalg.solve((P + self.R).T, P.T).T
        self.x += K @ residual
        self.x[2] = wrap(self.x[2])
        I = np.eye(3) - K
        post = I @ P @ I.T + K @ self.R @ K.T
        self.P = (post + post.T) * .5
        self.decision = 'prior_inflated' if inflation else 'weighted'
        self.info = dict(sigma_cm=float(np.sqrt(self.R[0, 0]) * 100),
                         yaw_sigma_rad=float(np.sqrt(self.R[2, 2])),
                         gain_xy=float((K[0, 0] + K[1, 1]) / 2),
                         gain_yaw=float(K[2, 2]), gain=K.tolist(),
                         innovation=residual.tolist(), prior_cov=P.tolist(),
                         post_cov=self.P.tolist())
        return True
