import json, collections
tr = json.load(open(r'target/profile_round10/replica_trace.json'))
vec = collections.Counter(); elw = collections.Counter()
for e in tr.get('traceEvents', []):
    if e.get('ph') != 'X' or e.get('cat') != 'kernel':
        continue
    n = e.get('name', '')
    g = e.get('args', {}).get('grid', [0])
    if 'vectorized_elementwise_kernel' in n and 'CUDAFunctor_add' in n:
        vec[g[0]] += 1
    elif 'elementwise_kernel' in n and 'CUDAFunctor_add' in n:
        elw[g[0]] += 1
print('VEC total', sum(vec.values()), sorted(vec.items()))
print('ELW total', sum(elw.values()), sorted(elw.items()))
real_vec = {1:3412,3:36,6:479,9:4,12:72,15:4,16:285,18:4,21:4,24:964,27:4,30:4,32:3,33:4,36:8,39:4,42:4,45:4,48:669,51:4,54:4,57:4,60:8,63:4,64:571,66:4,69:4,72:8,75:4,78:4,81:4,84:8,87:4,90:4,93:4,96:4,108:4,120:4,132:4,144:4,156:4,168:4,180:4,192:35}
for g in range(204, 757, 12): real_vec[g] = 4
real_vec[1536] = 63
real_elw = {1:1,12:928,24:64,48:3904,96:128,768:1,6144:1}
def diff(a, b):
    keys = set(a)|set(b)
    return {k:(a.get(k,0), b.get(k,0)) for k in sorted(keys) if a.get(k,0)!=b.get(k,0)}
print('VEC diff (replica, real):', diff(vec, real_vec))
print('ELW diff (replica, real):', diff(elw, real_elw))
