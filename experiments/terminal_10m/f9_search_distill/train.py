import os, time, random, gzip, pickle, torch
from pathlib import Path
import collect as c

print("trainer", os.getpid(), torch.cuda.get_device_name())
c.init(*c.f7.preflight())
student=c.model.cuda()
head=student.policy_head.requires_grad_(True)
block=student.blocks[-1].requires_grad_(True)
opt=torch.optim.AdamW([dict(params=head.parameters(),lr=1e-5),
                       dict(params=block.parameters(),lr=3e-6)])
latest=Path("latest.pt")
step=0
if latest.exists():
    saved=torch.load(latest,map_location="cpu",weights_only=True)
    student.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    step=saved["updates"]
    del saved

def update(rows):
    global step
    batch=c.collate([x[0] for x in rows],"cuda")
    target=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(x[1]) for x in rows],batch_first=True).cuda()
    labels=torch.tensor([x[2] for x in rows],device="cuda")
    assert all(x[5] is not None and x[2]!=x[1].argmax() for x in rows[:128])
    assert batch["action"].mask.gather(1,labels[:,None]).all()
    old=head.weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    dist,_=student(batch)
    ce=-dist.log_prob(labels)[:128].mean()
    kl=(target*(target.clamp_min(1e-30).log()-dist.logits.masked_fill(~batch["action"].mask,0))).sum(1)
    loss=ce+.5*kl[128:256].mean()+.5*kl[256:].mean()
    if not torch.isfinite(loss):
        raise ArithmeticError("loss")
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    delta=(old-head.weight).abs().max().item()
    assert delta>0 and all(torch.isfinite(p).all() for p in student.parameters() if p.requires_grad)
    step+=1
    tmp=Path("writing.pt")
    torch.save(dict(model=student.state_dict(),optimizer=opt.state_dict(),updates=step,
                    parent=str(c.WEIGHT),input_version=3,arm="F9A",batch=512),tmp)
    tmp.replace(latest)
    if step==1:
        reload=torch.load(latest,map_location="cpu",weights_only=True)
        assert reload["optimizer"]["state"] and torch.equal(reload["model"]["policy_head.weight"],head.weight.cpu())
        os.link(latest,"step-001.pt")
    print("saved",step,"physical=512 changed=128 loss",loss.item(),"grad",norm.item(),"max_delta",delta,"example",rows[0][2:])

offset=0
for epoch in range(3):
    order=list(range(1024))
    rng=random.Random(819012+epoch)
    if epoch:
        rng.shuffle(order)
    pools=[[],[],[]]
    for k in order:
        path=Path(f"data/{k:04}.gz")
        while not path.exists():
            time.sleep(1)
        with gzip.open(path,"rb") as f:
            for pool,items in zip(pools,pickle.load(f),strict=True):
                pool.extend(items)
        while len(pools[0])>=128:
            rng.shuffle(pools[0])
            rows=pools[0][:128]+rng.sample(pools[1],128)+rng.sample(pools[2],256)
            offset+=1
            if offset>step:
                print("epoch",epoch+1,"shard",k)
                update(rows)
            pools=[pools[0][128:],pools[1][-400:],pools[2][-600:]]
    dest=Path(f"epoch-{epoch+1}.pt")
    if not dest.exists():
        os.link(latest,dest)
    print("epoch complete",epoch+1,"remainder",len(pools[0]))
