"""Lorenz–Mie scattering cross sections for optically homogeneous spheres."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .native import InputError


@dataclass(frozen=True)
class Sphere:
    p: np.ndarray
    s: np.ndarray
    extinction_um2: float
    scattering_um2: float
    absorption_um2: float
    terms: int
    wavelength_um: float
    diameter_um: float

    def branch(self, polar):
        return {'s':self.s,'p':self.p,'unpolarized':.5*(self.s+self.p)}[polar]


@lru_cache(maxsize=4096)
def multipoles(diameter_um,wavelength_um,particle_index,medium_index):
    if min(diameter_um,wavelength_um,medium_index)<=0 or particle_index.real<=0:
        raise InputError('Physical diameter, wavelength and material indices must be positive.')
    k=2.*np.pi*medium_index/wavelength_um
    x=k*diameter_um*.5
    if x>390:
        raise InputError('This instrument solver supports spherical size parameters at most 390.')
    m=complex(particle_index)/medium_index
    size=max(4,int(np.ceil(x+4.2*x**(1./3.)+2.)))
    n=np.arange(1,size+1)
    f=spherical_jn(n,x)
    df=spherical_jn(n,x,derivative=True)
    y=spherical_yn(n,x)
    dy=spherical_yn(n,x,derivative=True)
    j=spherical_jn(n,m*x)
    dj=spherical_jn(n,m*x,derivative=True)
    psi=x*f
    psid=f+x*df
    xi=x*(f+1j*y)
    xid=f+1j*y+x*(df+1j*dy)
    q=m*x*j
    qd=j+m*x*dj
    electric=(m*q*psid-psi*qd)/(m*q*xid-xi*qd)
    magnetic=(q*psid-m*psi*qd)/(q*xid-m*xi*qd)
    norm=2.*np.pi/k**2
    ext=float(norm*np.sum((2*n+1)*(electric+magnetic).real))
    scat=float(norm*np.sum((2*n+1)*(np.abs(electric)**2+np.abs(magnetic)**2)))
    if not np.all(np.isfinite(electric)) or not np.all(np.isfinite(magnetic)) or not np.isfinite(ext+scat):
        raise InputError('The declared particle response exceeds the stable homogeneous sphere solver range.')
    return n,electric,magnetic,k,ext,scat


def _angular(theta,n,electric,magnetic,wavenumber):
    mu=np.cos(theta)
    last=np.zeros(theta.shape)
    pi=np.ones(theta.shape)
    s=np.zeros(theta.shape,dtype=complex)
    p=np.zeros_like(s)
    for order,a,b in zip(n,electric,magnetic):
        tau=order*mu*pi-(order+1)*last
        coeff=(2*order+1)/(order*(order+1))
        s+=coeff*(a*pi+b*tau)
        p+=coeff*(a*tau+b*pi)
        following=((2*order+1)*mu*pi-(order+1)*last)/order
        last,pi=pi,following
    return np.abs(p/wavenumber)**2,np.abs(s/wavenumber)**2


def model(diameter,wavelength,own_index,medium,thetas):
    n,electric,magnetic,k,ext,scat=multipoles(float(diameter),float(wavelength),complex(own_index),float(medium))
    theta=np.asarray(thetas,dtype=float)
    p,s=_angular(np.deg2rad(theta),n,electric,magnetic,k)
    return Sphere(p,s,ext,scat,max(ext-scat,0.),len(n),float(wavelength),float(diameter))


def total_angular(diameter,wavelength,index,medium,edges):
    r=model(diameter,wavelength,index,medium,edges)
    angles=np.deg2rad(edges)
    series=2.*np.pi*np.sin(angles)*r.branch('unpolarized')
    pieces=.5*(series[1:]+series[:-1])*np.diff(angles)
    return np.r_[0,np.cumsum(pieces)],r
