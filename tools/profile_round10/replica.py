"""Round 10 attribution replica: mirror torch_train.rs forward_train_fused + graph_loss
in Python torch so torch.profiler can attribute add kernels to aten ops by shape.
Custom autograd Functions stand in for PackScan (fused.cpp) and PairWrite (new.cpp).
No claim of numerical equivalence: only graph structure / op shapes matter."""
import torch, torch.nn.functional as F, collections, json, sys
torch.set_num_threads(2)
torch.manual_seed(0)
dev = 'cuda'
D, H, C, V = 128, 64, 16, 256
B_NAT, L_NAT = 12, 1024
B_BIND, L_BIND = 3, 512

def p(*shape):
    return torch.nn.Parameter(torch.randn(*shape, device=dev) * 0.02)

P = {}
P['emb.weight'] = p(V, D)
P['pos.weight'] = p(512, D)
P['n.weight'] = p(D); P['n.bias'] = p(D)
for j in range(3):
    for k, s in [('n1.weight',(D,)), ('n1.bias',(D,)), ('mix.weight',(3*D,D)), ('mix.bias',(3*D,)),
                 ('o.weight',(D,D)), ('o.bias',(D,)), ('n2.weight',(D,)), ('n2.bias',(D,)),
                 ('mlp.0.weight',(4*D,D)), ('mlp.0.bias',(4*D,)), ('mlp.2.weight',(D,4*D)), ('mlp.2.bias',(D,))]:
        P[f'blocks.{j}.{k}'] = p(*s)

def bn(v, j, k):
    return F.layer_norm(v, (D,), P[f'blocks.{j}.{k}.weight'], P[f'blocks.{j}.{k}.bias'], eps=1e-5)
def lin(v, j, k):
    return F.linear(v, P[f'blocks.{j}.{k}.weight'], P[f'blocks.{j}.{k}.bias'])
def query(v):
    return F.linear(bn(v, 2, 'n1'), P['blocks.2.mix.weight'].narrow(0, 0, H), P['blocks.2.mix.bias'].narrow(0, 0, H))

class PackScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p_in, h_in):
        ctx.set_materialize_grads(False)
        B = x.size(0)
        ctx.has_p = p_in is not None
        ctx.has_h = h_in is not None
        b = torch.empty(B, 16, 128, device=x.device)
        out = torch.empty_like(b); z = torch.empty_like(b)
        tail = torch.empty(B, 128, device=x.device)
        ctx.save_for_backward(x, p_in, b, z, h_in)
        return out, tail
    @staticmethod
    def backward(ctx, g_out, g_tail):
        x, p_in, b, z, h_in = ctx.saved_tensors
        dy = g_out.contiguous() if g_out is not None else torch.zeros_like(b)
        dt = g_tail.contiguous() if g_tail is not None else None
        dh = torch.empty_like(h_in) if ctx.has_h else None
        dx = torch.empty_like(x)
        dp = torch.empty_like(p_in) if ctx.has_p else None
        return dx, dp, dh

class PairWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b0, aa):
        ctx.set_materialize_grads(False)
        ctx.batch = b0.size(0)
        kp = torch.empty(b0.shape, device=b0.device)
        v = torch.empty_like(kp)
        return kp, v
    @staticmethod
    def backward(ctx, gk, gv):
        gk = gk.contiguous() if gk is not None else None
        gv = gv.contiguous() if gv is not None else None
        t = gk if gk is not None else gv
        B = ctx.batch
        db = torch.empty(B, 16, 64, device=t.device)
        da = torch.empty_like(db)
        return db, da

def forward_train_fused(i, ret, pos):
    n, ln = i.shape
    x = F.embedding(i, P['emb.weight']).add(F.embedding(pos, P['pos.weight']))
    keys = []; values = []; deep = []; tails = [None, None, None]
    pending = torch.zeros(n, 1, H, device=dev)
    last_r = None; last_w = None
    for lo in range(0, ln, C):
        hi = min(lo + C, ln)
        v = x.narrow(1, lo, hi - lo)
        chunk = hi - lo
        bank = (torch.cat(keys, 1).transpose(1, 2), torch.cat(values, 1)) if keys else None
        for j in range(3):
            qkr = lin(bn(v, j, 'n1'), j, 'mix')
            if bank is not None:
                key, val = bank
                w = query(v).matmul(key).mul(1.0 / 8.0).softmax(-1)
                rr = w.matmul(val)
                last_w = w
                rr_arg = rr
            else:
                rr_arg = None
            zz, tail = PackScan.apply(qkr, tails[j], rr_arg)
            tails[j] = tail
            v = v.add(lin(zz, j, 'o'))
            pp = F.gelu(lin(bn(v, j, 'n2'), j, 'mlp.0'))
            v = v.add(lin(pp, j, 'mlp.2'))
        if hi < ln:
            current = query(v)
            aa = torch.cat([pending, current.narrow(1, 0, chunk - 1)], 1)
            pending = current.narrow(1, chunk - 1, 1)
            b0 = v.narrow(2, 0, H)
            kp, val = PairWrite.apply(b0, aa)
            keys.append(F.layer_norm(kp, (H,)))
            values.append(val)
        deep.append(v)
    logits = F.linear(F.layer_norm(torch.cat(deep, 1), (D,), P['n.weight'], P['n.bias'], eps=1e-5), P['emb.weight'], None)
    if ret:
        return logits, None, last_r, last_w
    return logits, None, None, None

def graph_loss(x, b, y, j, pos, posb):
    ln = x.size(1) - 1
    z, _, _, _ = forward_train_fused(x.narrow(1, 0, ln), False, pos)
    ce = F.cross_entropy(z.reshape(-1, V), x.narrow(1, 1, ln).reshape(-1), reduction='mean')
    zz, _, _, w = forward_train_fused(b, True, posb)
    bc = F.cross_entropy(zz.select(1, b.size(1) - 1), y, reduction='mean')
    at = w.select(1, w.size(1) - 1).gather(1, j.reshape(-1, 1))
    ac = -torch.exp(torch.log(at.clamp_min(1e-30))).mean()
    return ce + bc * 0.03 + ac * 0.01

x = torch.randint(0, V, (B_NAT, L_NAT + 1), device=dev)
b = torch.randint(0, V, (B_BIND, L_BIND), device=dev)
y = torch.randint(0, V, (B_BIND,), device=dev)
j = torch.randint(0, 512, (B_BIND,), device=dev)
pos = (torch.arange(L_NAT, device=dev) % 512)
posb = (torch.arange(L_BIND, device=dev) % 512)

for prm in P.values():
    prm.grad = None
loss = graph_loss(x, b, y, j, pos, posb)
loss.backward()
torch.cuda.synchronize()
print('loss', float(loss), 'param grads defined', sum(1 for q in P.values() if q.grad is not None))

# profile one more step (fresh grads)
for prm in P.values():
    prm.grad = None
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=True) as prof:
    loss = graph_loss(x, b, y, j, pos, posb)
    loss.backward()
torch.cuda.synchronize()
out = 'target/profile_round10'
import os
os.makedirs(out, exist_ok=True)
prof.export_chrome_trace(os.path.join(out, 'replica_trace.json'))

evs = prof.events()
# CUDA kernels
kc = collections.Counter()
for e in evs:
    if e.device_type == torch.autograd.DeviceType.CUDA and 'add' in e.name.lower():
        kc[e.name[:80]] += 1
print('CUDA add kernels:', dict(kc))

# CPU aten ops: count by name and input shapes
by = collections.defaultdict(collections.Counter)
for e in evs:
    if e.device_type == torch.autograd.DeviceType.CPU and e.name.startswith('aten::'):
        shapes = tuple(tuple(s) for s in (e.input_shapes or []))
        by[e.name][shapes] += 1
for name in sorted(by):
    if 'add' in name or 'mm' in name or 'softmax' in name or 'layer_norm' in name or 'narrow' in name or 'cat' in name:
        tot = sum(by[name].values())
        print('OP', name, tot)
        for sh, c in sorted(by[name].items(), key=lambda kv: -kv[1])[:25]:
            print('   ', c, sh)
