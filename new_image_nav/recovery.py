"""Fixed-R EKF with optional depth recovery on visual dropouts."""
from covariance import CovTracker


class Recovery(CovTracker):
    def __init__(self,mount,variant,depth_mode="C"):
        if depth_mode not in ("A","B","C"):raise ValueError(depth_mode)
        self.depth_mode=depth_mode
        if variant not in ("G", "D"):
            raise ValueError("Expected G (EKF) or D (EKF with depth)")
        self.use_depth = variant == "D"
        super().__init__(mount)

    def reset(self):
        super().reset()
        self.missing = False
        self.events = []
        self.pending_depth = None

    def correct(self, estimate, odom, epoch):
        accepted = super().correct(estimate, odom, epoch)
        if accepted:
            self.missing = False
            self.pending_depth = None
        return accepted

    def miss(self,frame,renderer,now,delay):
        self.missing=True
        row=dict(t=now)
        self.events.append(row)
        if self.use_depth:
            from depth import align
            result=align(frame,self.x.copy(),renderer,row,mode=self.depth_mode)
            if result is not None:
                self.pending_depth=(now+delay,result,row)

    def flush(self,now):
        if self.pending_depth is None or self.pending_depth[0]>now+1e-6:return
        _,res,row=self.pending_depth
        self.pending_depth=None
        if not self.missing:return
        from depth import fuse
        fuse(self,res,row)
