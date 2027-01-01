"""memory and accuracy of the tables of orbits; the README numbers"""
import resource, subprocess, sys
CASES = {
  "nothing": "from lisatools.detector import EqualArmlengthOrbits",
  "equal default": "from lisatools.detector import EqualArmlengthOrbits as O; o=O(force_backend='cpu'); o._ensure_configured(); print(o.dt, len(o.t))",
  "equal 600": "from lisatools.detector import EqualArmlengthOrbits as O; o=O(dt=600.0, linear_interp_setup=False, force_backend='cpu'); o._ensure_configured(); print(o.dt, len(o.t))",
  "ESA default": "from lisatools.detector import ESAOrbits as O; o=O(force_backend='cpu'); o._ensure_configured(); print(o.dt, len(o.t))",
  "ESA 600": "from lisatools.detector import ESAOrbits as O; o=O(dt=600.0, linear_interp_setup=False, force_backend='cpu'); o._ensure_configured(); print(o.dt, len(o.t))",
}
for name, code in CASES.items():
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code + "\nimport resource; print(round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2), 'GB')"], capture_output=True, text=True)
    print(name, out.stdout.split("\n"), out.stderr[-300:])
print(subprocess.run([sys.executable, "-W", "ignore", "-c", """
import numpy as np
from lisatools.detector import EqualArmlengthOrbits as O
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.sensitivity import get_sensitivity
Y=31558149.76
f=np.logspace(-4.3,-1.5,3000); S=np.array([get_sensitivity(f,sens_fn=c+'1TDISens') for c in 'AET'])
def w(**k):
    return BBHWaveformFD(response_kwargs=dict(orbits=O(force_backend='cpu',**k)),force_backend='cpu')(1e6,5e5,.2,.4,5.5e26,0.,0.,1.,.6,.7,.5,.5*Y,freqs=f,length=1024,fill=True)[0]
a=w(); b=w(dt=600.0,linear_interp_setup=False)
ip=lambda x,y: np.sum((x.conj()*y/S).real)
print('bbhx mismatch default table against 600 s', 1-ip(a,b)/np.sqrt(ip(a,a)*ip(b,b)))
"""], capture_output=True, text=True))
