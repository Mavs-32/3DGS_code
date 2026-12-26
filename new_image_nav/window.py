"""One-dimensional fixed-lag smoother for a straight corridor. Poses >=0, tag IDs negated."""
import numpy as np

class Window:
    def __init__(self,lag=30):
        self.lag=lag
        self.keys=[0]
        self.H=np.array([[1/.005**2]])
        self.b=np.zeros(1)
        self.x=np.zeros(1)

    def add(self,key,ref,delta,sd):
        j=self.keys.index(ref)
        self.keys.append(key)
        n=len(self.keys)
        H=np.zeros((n,n))
        H[:-1,:-1]=self.H
        self.H=H
        self.x=np.append(self.x,self.x[j]+delta)
        self.b=np.append(self.b,0.)
        self.factor(n-1,j,delta,1/sd**2)

    def factor(self,i,j,d,w):
        self.H[i,i]+=w
        self.H[j,j]+=w
        self.H[i,j]-=w
        self.H[j,i]-=w
        self.b[i]+=w*d
        self.b[j]-=w*d

    def remove(self,key):
        # Exact marginal prior for the retained variables under frozen robust weights.
        j=self.keys.index(key)
        use=np.arange(len(self.keys))!=j
        h=self.H[use,j]
        inv=1/self.H[j,j]
        self.H=self.H[use][:,use]-np.outer(h,h)*inv
        self.b=self.b[use]-h*(inv*self.b[j])
        self.x=self.x[use]
        self.keys.pop(j)

    def step(self,k,dx,drop,offset,obs):
        if k:self.add(k,k-1,dx,.04)
        if drop:self.add(-drop,k,offset,.015)
        i=self.keys.index(k)
        # Reweight fresh measurements for outliers. A large common innovation
        # after odometry drift should not itself suppress a first observation.
        edges=[(self.keys.index(-m),z) for m,z in obs.items() if -m in self.keys]
        if edges:
            H,b=self.H,self.b
            for it in range(3):
                self.H,self.b=H.copy(),b.copy()
                for j,z in edges:
                    err=abs(self.x[i]-self.x[j]-z)
                    w=1 if it==0 else .025/max(.025,err)
                    self.factor(i,j,z,w/.008**2)
                self.x=np.linalg.solve(self.H,self.b)
        if k>=self.lag:self.remove(k-self.lag)
        if drop>5:self.remove(-(drop-5))
        i=self.keys.index(k)
        return float(self.x[i]),float(np.linalg.inv(self.H)[i,i])

class Chain:
    def __init__(self):
        self.landmarks={}
        self.x=0.
    def step(self,k,dx,drop,offset,obs):
        self.x+=dx
        if obs:
            latest=max(obs)
            self.x=self.landmarks[latest]+obs[latest]
        if drop:self.landmarks[drop]=self.x+offset
        return self.x,.04**2

class Online:
    def __init__(self,method):
        self.graph=Window() if method=='D' else Chain()
        self.prev=None
        self.k=0
        self.progress=0.
        self.count=0
        self.pending=None
        self.log=[]

    def capture(self,t,tr,odom,frame,reader,delay,offset,spacing):
        yaw=tr.x[2]
        dx=0.
        if self.prev is not None:
            old,heading=self.prev
            delta=old[:3,:3].T@(odom[:3,3]-old[:3,3])
            dx=np.cos(heading)*delta[0]-np.sin(heading)*delta[1]
        self.prev=odom.copy(),yaw
        self.progress+=dx
        drop=0
        if self.k==0 or (self.progress>=spacing and self.count<49):
            self.count+=1
            drop=self.count
            self.progress=0.
        obs={} if frame is None else {m:z for m,z in reader.read(frame,yaw)
                                      if max(1,self.count-4)<=m<=self.count-bool(drop)}
        x,var=self.graph.step(self.k,dx,drop,offset*np.cos(yaw),obs)
        r=dict(t=t,dx=dx,drop=drop,obs=obs,x=x,var=var)
        self.log.append(r)
        assert self.pending is None
        self.pending=(t+delay,r)
        self.k+=1
        return drop

    def flush(self,tr,t):
        if not self.pending or t+1e-7<self.pending[0]:return
        _,r=self.pending
        self.pending=None
        # Delay shorter than sensor period. Replace the longitudinal estimate,
        # never feed odometry back as an independent absolute measurement.
        tr.x[0]=r['x']
        tr.P[:,0]=0.
        tr.P[0,:]=0.
        tr.P[0,0]=r['var']
        r['fused_at']=t
