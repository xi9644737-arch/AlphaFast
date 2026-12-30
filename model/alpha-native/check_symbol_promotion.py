import torch
from evidence_relation import EvidenceRelationAlpha
from shared_relation import migrate_promoted_symbols,migrate_optimizer_rows
torch.manual_seed(31)
old=EvidenceRelationAlpha(('五',)).double()
with torch.no_grad():old.code.normal_(std=.03)
new=EvidenceRelationAlpha(('五','六','梨')).double()
opt=torch.optim.AdamW(old.parameters(),lr=.001,weight_decay=0)
old.code.square().sum().backward();opt.step()
migrate_promoted_symbols(old,new)
h=torch.randn(2,old.d,dtype=torch.double)*.05
ids=torch.arange(old.vocab_size)
assert torch.equal(old.direction(ids),new.direction(ids))
assert torch.equal(old.read(h),new.read(h)[:,:old.vocab_size])
assert new.encode('六梨')==[old.vocab_size,old.vocab_size+1]
assert new.decode(new.encode('五六梨🙂'))=='五六梨🙂'
assert new.decode(old.encode('六梨'))=='六梨'
optn=torch.optim.AdamW(new.parameters(),lr=.1)
migrate_optimizer_rows(optn,opt.state_dict(),new,old.vocab_size)
for k in ('exp_avg','exp_avg_sq'):
 assert torch.equal(optn.state[new.code][k][:old.vocab_size],opt.state[old.code][k])
 assert torch.count_nonzero(optn.state[new.code][k][old.vocab_size:])==0
assert optn.param_groups[0]['lr']==opt.param_groups[0]['lr']
print('Append-only promotion preserves old row directions, logits and optimizer moments; Unicode fallback round trip.')
