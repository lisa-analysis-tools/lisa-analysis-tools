# the response kernels alone, with several flags: are the results inside the tables the same bits?
cd $(dirname $0); git clone -q --depth 1 -b tidy https://github.com/lisa-analysis-tools/GPUBackendTools.git gbt
g++ --version | head -1; lscpu | grep "Model name"
for o in "-O3 -DNDEBUG -fPIC -march=native -mno-avx512f" "-O3 -march=haswell" "-O2 -march=native -mno-avx512f" "-O3" "-O3 -march=native -mno-avx512f -ffp-contract=off"; do
  echo "== $o"
  for w in old new after old_if; do
    g++ -std=c++17 $o -w -x c++ -I$w -Igbt/src/gpubackendtools/cutils -I../../../src/lisatools/cutils main.cpp $w/Detector.cu $w/LISAResponse.cu -o $w/run && ./$w/run $w.bin
  done
  python3 - old new after old_if <<'PY'
import sys,array
d=[array.array('d',open(w+'.bin','rb').read()) for w in sys.argv[1:]]
M=20000
for w,b in zip(sys.argv[2:],d[1:]):
    for nm,a,z in(("links",0,6*M),("TDI",6*M,9*M)):
        q=[abs(p-q) for p,q in zip(d[0][a:z],b[a:z])]
        print(f"{w:8s}{nm:6s} different numbers {sum(x!=0 for x in q)}, largest {max(q)} of {max(map(abs,d[0][a:z]))}")
PY
done
