import json, collections, sqlite3

# ---- real profile: add kernels by type+grid (count, busy ms) ----
con = sqlite3.connect(r'target\profile_round8\prof3.sqlite'); cur = con.cursor()
names = {r[0]: r[1] for r in cur.execute('select id,value from StringIds')}
rows = list(cur.execute('select start,end,demangledName,graphNodeId,gridX from CUPTI_ACTIVITY_KIND_KERNEL order by start'))
gr = [r for r in rows if r[3] is not None]
clusters = []; c = [gr[0]]
for r in gr[1:]:
    if r[0] - c[-1][1] > 2_000_000: clusters.append(c); c = [r]
    else: c.append(r)
clusters.append(c)
cl = clusters[-1]
real = collections.defaultdict(lambda: [0, 0])
for x in cl:
    n = names.get(x[2], '')
    if 'CUDAFunctor_add' not in n: continue
    t = 'vec' if 'vectorized_elementwise_kernel' in n else 'elw'
    real[(t, x[4])][0] += 1; real[(t, x[4])][1] += x[1] - x[0]
print('REAL add kernels by type+grid:')
for k in sorted(real, key=lambda k: (k[0], k[1])):
    print('  ', k, real[k][0], round(real[k][1]/1e6, 3))

# ---- replica: attribute aten::add_ to enclosing backward node + shape ----
tr = json.load(open(r'target/profile_round10/replica_trace.json'))
evs = [e for e in tr.get('traceEvents', []) if e.get('ph') == 'X' and e.get('cat') in ('cpu_op', 'user_annotation')]
evs.sort(key=lambda e: e['ts'])
# enclosing backward node by time
back = [e for e in evs if e.get('name', '').startswith('autograd::engine::evaluate_function')]
import bisect
bstarts = [e['ts'] for e in back]
bends = [e['ts'] + e['dur'] for e in back]
def enclosing(e):
    ts, te = e['ts'], e['ts'] + e['dur']
    i = bisect.bisect_right(bstarts, ts) - 1
    while i >= 0:
        if bends[i] >= te:
            return back[i]['name'].split(':')[-1]
        i -= 1
    return 'FORWARD'
att = collections.defaultdict(lambda: collections.Counter())
for e in evs:
    if e.get('name') == 'aten::add_':
        sh = e.get('args', {}).get('Input Dims') or e.get('args', {}).get('input dims') or []
        sh = tuple(tuple(s) for s in sh)
        att[sh][enclosing(e)] += 1
print('\nREPLICA aten::add_ attribution (shape -> node -> count):')
for sh in sorted(att, key=lambda s: -sum(att[s].values())):
    print('  ', sh, dict(att[sh].most_common(5)))

# ---- replica: kernel name -> shape mapping via CUDA events correlation ----
# Use kernel launch order: each vectorized/elw add kernel corresponds to an add_ in order;
# instead, map by counting: for each shape group, kernel type and grid derived from numel.
print('\nSHAPE -> kernel type/grid/count -> real busy ms (proportional):')
out = collections.defaultdict(int)
for e in evs:
    if e.get('name') == 'aten::add_':
        sh = tuple(tuple(s) for s in (e.get('args', {}).get('Input Dims') or []))
        out[sh] += 1
for sh, c in sorted(out.items(), key=lambda kv: -kv[1]):
    if not sh: continue
    numel = 1
    for d in sh[0]: numel *= d
    # vectorized add grid = ceil(numel/1024) for 1D/large, else elw grid = ceil(numel/256)
    print('  ', sh[0], 'numel', numel, 'n', c)
