#include "LISAResponse.hh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
using std::vector;
int main(int argc, char **argv) {
    srand48(3);
    int N = 2000; double dt = 600.0, t0 = 1e6;
    vector<double> n(N*18), l(N*6), x(N*9); int links[6]={12,23,31,13,32,21}, r[6]={1,2,3,1,3,2}, e[6]={2,3,1,3,2,1};
    for (int i=0;i<N;i++) { double a = 2*M_PI*(t0+i*dt)/3.15e7;
      for (int s=0;s<3;s++){ double b=a+2.0*s; x[9*i+3*s]=1.5e11*cos(a)+1.4e9*cos(2*b); x[9*i+3*s+1]=1.5e11*sin(a)+1.4e9*sin(2*b); x[9*i+3*s+2]=-2.5e9*cos(b);}
      for (int k=0;k<6;k++) l[6*i+k]=8.33+0.01*sin(a+k); }
    Orbits orb(t0,dt,N,t0,dt,N,n.data(),l.data(),x.data(),links,r,e,2.5e9);
    // the units: pairs of chains of 1 to 4 links
    vector<int> us,ul,bl,ch,lc; vector<double> sg;
    for (int u=0;u<24;u++){ us.push_back(lc.size()); int m=u%4; ul.push_back(m?m:1); if(!m) lc.push_back(-11); for(int j=0;j<m;j++) lc.push_back(links[(u+2*j)%6]); bl.push_back(links[u%6]); ch.push_back(u%3); sg.push_back(u%2?1:-1);}
    TDIConfig tc(us.data(),ul.data(),bl.data(),lc.data(),sg.data(),ch.data(),24,3);
    LISAResponse resp(&orb,&tc);
    int M=20000, order=25, nA=1001; double fs=0.1, t00=2e7/20+5e4;
    vector<cmplx> h(M); vector<double> t(M), A(nA), E(40);
    for(int i=0;i<M;i++){ double p=2*M_PI*3e-3*i/fs; h[i]=cmplx(cos(p),-sin(p)); t[i]=i/fs; }
    for(int i=0;i<nA;i++) A[i]=0.5+0.1*drand48(); for(int i=0;i<40;i++) E[i]=(i%2?1:-1)*exp(-0.3*i)*drand48();
    double lam=4.0,beta=-0.8,cb=cos(beta),sb=sin(beta),cl=cos(lam),sl=sin(lam);
    double k[3]={-cb*cl,-cb*sl,-sb},u[3]={sl,-cl,0},v[3]={-sb*cl,-sb*sl,cb};
    vector<double> y(6*M,0.0), out(3*M,0.0);
    resp.get_response(y.data(),t.data(),k,u,v,1/fs,M,h.data(),M,order,fs,51,A.data(),1.0/(nA-1),nA,E.data(),780,&t00,1,false);
    resp.get_tdi_delays(out.data(),y.data(),M,M,t.data(),order,fs,51,A.data(),1.0/(nA-1),nA,E.data(),1000,&t00,1,false);
    FILE*f=fopen(argv[1],"wb"); fwrite(y.data(),8,y.size(),f); fwrite(out.data(),8,out.size(),f); fclose(f);
}
