"""Periodic smooth circuit with both left and right turns, parameterized by arc length."""
import numpy as np
from scipy.interpolate import CubicSpline
from cone_racing.tracks.cone_track import ConeTrack,TrackConfig


class SplineConeTrack(ConeTrack):
    def __init__(self,control_points,config=None):
        self.config=config or TrackConfig()
        self.straight=None
        points=np.asarray(control_points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<6 or not np.isfinite(points).all():
            raise ValueError('Invalid spline control points')
        if np.allclose(points[0],points[-1]):
            points=points[:-1]
        if len(points)<6 or np.any(np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)<1e-6):
            raise ValueError('Duplicate or insufficient spline points')
        closed=np.vstack((points,points[0]))
        u=np.arange(len(closed),dtype=float)
        curve=CubicSpline(u,closed,bc_type='periodic')
        dense_u=np.linspace(0,u[-1],32001)
        dense=curve(dense_u)
        distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
        if distance[-1]<=0:
            raise ValueError('Zero-length spline')
        self.scale=self.config.length/distance[-1]
        center=(dense.min(axis=0)+dense.max(axis=0))/2
        self.curve=CubicSpline(u,(closed-center)*self.scale,bc_type='periodic')
        self.arc_s=distance*self.scale
        self.arc_u=dense_u
        self.samples_s=np.arange(0,self.config.length,0.1)
        self.samples=self.pose(self.samples_s)[0]
        self._validate_geometry()
        positions=[]
        s=0.0
        while s<self.config.length-1e-9:
            point,yaw=self.pose(s)
            normal=np.array([-np.sin(yaw),np.cos(yaw)])
            positions.extend((point-self.config.width/2*normal,point+self.config.width/2*normal))
            spacing=self.config.bend_spacing if abs(self.curvature(s))>0.02 else self.config.straight_spacing
            s+=spacing
        self.cones=np.asarray(positions)

    def pose(self,s):
        scalar=np.ndim(s)==0
        s=np.atleast_1d(np.asarray(s,dtype=float)) % self.config.length
        u=np.interp(s,self.arc_s,self.arc_u)
        xy=self.curve(u)
        derivative=self.curve(u,1)
        yaw=np.arctan2(derivative[:,1],derivative[:,0])
        return (xy[0],float(yaw[0])) if scalar else (xy,yaw)

    def curvature(self,s):
        u=np.interp(np.asarray(s)%self.config.length,self.arc_s,self.arc_u)
        d,dd=self.curve(u,1),self.curve(u,2)
        return (d[...,0]*dd[...,1]-d[...,1]*dd[...,0])/np.linalg.norm(d,axis=-1)**3

    def _validate_geometry(self):
        half=self.config.width/2
        if np.any(np.abs(self.samples).max(axis=0)+half>np.array([88,53])):
            raise ValueError('Spline track does not fit the training pad')
        if np.max(np.abs(self.curvature(self.samples_s)))*half>=0.8:
            raise ValueError('Spline curvature is too tight for offset cone boundaries')
        # Reject nonlocal near passes, including self-crossings and overlapping lanes.
        sample_s=np.arange(0,self.config.length,0.5)
        sample=self.pose(sample_s)[0]
        difference=np.abs(sample_s[:,None]-sample_s[None,:])
        arc_gap=np.minimum(difference,self.config.length-difference)
        distance=np.linalg.norm(sample[:,None,:]-sample[None,:,:],axis=-1)
        nonlocal_pair=arc_gap>max(12,3*self.config.width)
        if np.any(distance[nonlocal_pair]<self.config.width+1):
            raise ValueError('Spline lanes intersect or are too close')
