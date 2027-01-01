"""Chunked likelihood of a binary whose data start with the orbit tables, in the code before #159.

Tables with a step of 50 s. nodes=0 drops the first sample (a delay of 58 s is more than a step outside): this is
what #159 does in both. nodes=32 went on with the splines before the first row."""
import numpy as np, lisatools
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import WDMSettings
from gbgpu.gbcomps import GBWDMComputations
print(lisatools.__file__)
F=1.0e6; ROWS=40000
def orbits(before=0): return EqualArmlengthOrbits(force_backend="cpu",linear_interp_setup=False,t_arr=F+50.0*np.arange(-before,ROWS))
class Data(list): pass
def ip(t0,nodes,orb,Nf=128,Nt=128,dt=15.0):
    s=WDMSettings(Nf,Nt,dt,t0=t0,force_backend="cpu")
    c=GBWDMComputations(s,t_ref=t0,Nt_sub=64,n_pad=8,N_sparse=128,N_cp_orbit=nodes,tukey_alpha=0.0,orbits=orb,tdi_config="2nd generation",force_backend="cpu")
    c.convert_to_ra_dec=False
    a=(3,int(s.ind_max_f)+1-int(s.ind_min_f),Nt); h=Data([0])
    h.linear_data_arr=[np.zeros(a).ravel()]; h.linear_psd_arr=[(np.eye(3)[:,:,None,None]*np.ones(a[1:])).ravel()]
    c.get_ll_wdm(np.array([[1.0,8e-3,0,0,1.2,0.7,0.4,2.0,0.5]]),h); return c.h_h_out[0]
long=orbits(20); short=orbits()
ref=ip(F,32,long)
for n in (0,32): print("nodes",n,"short tables against long ones, <h|h>:",f"{ip(F,n,short)/ref-1:.2e}","| start 100 s later:",f"{ip(F+100,n,short)/ip(F+100,n,long)-1:.2e}")
