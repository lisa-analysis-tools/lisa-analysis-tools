"""What the time of each call goes into: `perf script --no-demangle -F time,ip,sym,symoff,dso` on stdin.

    perf script ... | python read_profile.py MARKS
"""
import collections, json, re, subprocess, sys

marks = json.load(open(sys.argv[1]))
OURS = re.compile(r"/(gpubackendtools|lisatools|gbgpu|bbhx|lat|gbt)[^ ]*\.so")
samples, cur = [], None
for line in sys.stdin:
    s = line.split()
    if not s:
        continue
    if re.fullmatch(r"\d+\.\d+:", s[0]):
        cur = (float(s[0][:-1]), [])
        samples.append(cur)
    elif cur is not None:
        m = re.match(r"([0-9a-f]+) (.*) \((.*)\)$", line.strip())
        if m:
            cur[1].append((m[2], m[3]))
nm, want = {}, collections.defaultdict(set)


def address(sym, dso):
    if dso not in nm:
        t = {}
        for x in subprocess.run(["nm", dso], capture_output=True, text=True).stdout.splitlines():
            x = x.split()
            if len(x) == 3:
                t[x[2]] = int(x[0], 16)
        nm[dso] = t
    m = re.match(r"(.*)\+0x([0-9a-f]+)$", sym)
    return None if not m or m[1] not in nm[dso] else nm[dso][m[1]] + int(m[2], 16)


rows = []
for t, chain in samples:
    call = next((i for i, m in enumerate(marks) if m[1] <= t <= m[2]), None)
    if call is None or not chain:
        continue
    k = next((i for i, (s, d) in enumerate(chain[:12]) if OURS.search(d)), None)
    a = None
    if k is not None:
        a = address(*chain[k])
        if a is not None:
            a -= 1 if k else 0          # a return address: the line of the call
            want[chain[k][1]].add(a)
    rows.append((call, chain[0], k, chain[k] if k is not None else None, a))
where = {}
for dso, adr in want.items():
    adr = sorted(adr)
    out = subprocess.run(["addr2line", "-a", "-f", "-i", "-C", "-e", dso], input="\n".join(map(hex, adr)),
                         capture_output=True, text=True).stdout.splitlines()
    frames = None
    i = 0
    while i < len(out):
        if out[i].startswith("0x"):
            frames = where.setdefault((dso, int(out[i], 16)), []); i += 1
        else:
            fn, loc = out[i], out[i + 1].split(" (")[0].rsplit("/", 1)[-1]
            frames.append((re.sub(r"\(.*", "", fn).split(" ")[-1], loc)); i += 2
cuts = {}
base = re.compile(r".*/")
for i, (name, a, b, n) in enumerate(marks):
    mine = [r for r in rows if r[0] == i]
    N = len(mine) or 1
    print(f"\n==== {name}: {1e3 * (b - a) / n:.3f} ms, {len(mine)} samples")
    lib = collections.Counter(base.sub("", r[1][1]) for r in mine)
    print("   ", ", ".join(f"{k} {100 * v / N:.0f}%" for k, v in lib.most_common(7)))
    fun, lin, mth = collections.Counter(), collections.Counter(), collections.Counter()
    for _, top, k, c, adr in mine:
        if k is None:
            fun["(outside: " + base.sub("", top[1]) + ") " + top[0].split("+")[0][:60]] += 1
            continue
        fr = where.get((c[1], adr), [(c[0], "?")])
        fun[fr[-1][0]] += 1
        # the innermost line that is not a helper for complex numbers, then the one that called it
        inner = next((f for f in fr if "omplex" not in f[1]), fr[0])
        j = fr.index(inner)
        up = f" < {fr[j + 1][1]}" if j + 1 < len(fr) else ""
        lin[f"{inner[1]}{up}"] += 1
        if k:
            mth[f"{top[0].split('+')[0]:28s} {inner[1]}{up}"] += 1
    print("  functions:"); [print(f"    {100 * v / N:5.1f}%  {k}") for k, v in fun.most_common(14) if v > 0.01 * N]
    print("  lines (with what they call):"); [print(f"    {100 * v / N:5.1f}%  {k}") for k, v in lin.most_common(34) if v > 0.006 * N]
    print("  calls out of our code:"); [print(f"    {100 * v / N:5.1f}%  {k}") for k, v in mth.most_common(16) if v > 0.006 * N]
