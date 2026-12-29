"""Pilot 6: bounded candidate-specific fusion with frozen Pilot 5 experts.
Validation exploration only. Top-100 fixed-fusion shortlist; never inject target.
All candidates outside shortlist stay below it. No final-test evaluation.
"""
import argparse,json,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import pilot as p
import pilot3 as p3
import pilot4 as p4
import pilot5 as p5

K=100
REF=.4
MODELS=['B_NARM','E_NewGate']

def features(x,s,t,m):
    # s,t are expert probabilities over the retained catalog.
    fixed=(1-REF)*s+REF*t
    _,ids=fixed.topk(K,dim=1)
    ps=s.gather(1,ids); pt=t.gather(1,ids)
    ls=ps.clamp_min(1e-12).log(); lt=pt.clamp_min(1e-12).log()
    score=torch.stack([ls,lt,ls-lt,ls-s.max(1,keepdim=True).values.clamp_min(1e-12).log(),lt-t.max(1,keepdim=True).values.clamp_min(1e-12).log()],-1)
    mask=x.ne(0); length=mask.sum(1); last=x.gather(1,(length-1)[:,None]); match=x[:,:,None]==ids[:,None,:]
    last_count=m.lookup(last*m.n+ids).log1p()
    all_count=m.lookup(x[:,:,None]*m.n+ids[:,None,:]).log1p()*mask[:,:,None]
    support=torch.stack([match.sum(1).float(),(ids==last).float(),last_count,all_count.max(1).values,all_count.sum(1)/length[:,None].clamp_min(1)],-1)
    ctx=p5.extra(x,s,t,m)
    feat=torch.cat([score,support,ctx[:,None,:].expand(-1,K,-1)],-1)
    return ids,ps,pt,feat

class Gate(nn.Module):
    def __init__(self,dim,kind):
        super().__init__(); self.kind=kind
        size=5 if kind=='score_only' else (dim-10 if kind=='session_only' else dim)
        self.net=nn.Sequential(nn.Linear(size,24),nn.LayerNorm(24),nn.GELU(),nn.Linear(24,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f,ps,pt,strength=1.):
        z=f[:,:,:5] if self.kind=='score_only' else (f[:,:,10:] if self.kind=='session_only' else f)
        alpha=REF+.4*strength*torch.tanh(self.net(z).squeeze(-1))
        scores=((1-alpha)*ps+alpha*pt).clamp_min(1e-12).log()
        return scores,alpha

def ranks(scores,target):
    present=target>=0
    value=scores.gather(1,target.clamp_min(0)[:,None])
    rank=(scores>value).sum(1)+1
    return torch.where(present,rank,K+1)

def smoke():
    x=torch.randn(3,K,28);s=torch.rand(3,K);t=torch.rand(3,K);y=torch.tensor([0,25,-1]);g=Gate(28,'candidate')
    q,a=g(x,s,t);assert torch.allclose(q,(.6*s+.4*t).log())
    assert ranks(q,y)[-1]==K+1
    F.cross_entropy(q[:2],y[:2]).backward();assert torch.isfinite(g.net[-1].weight.grad).all()
    print('PILOT6 SMOKE PASS',flush=True)

@torch.no_grad()
def collect(m,x,y,device):
    fs=[];ss=[];ts=[];ys=[]
    for j in range(0,len(y),256):
        xx=torch.as_tensor(x[j:j+256],device=device); yy=torch.as_tensor(y[j:j+256],device=device)
        _,(s,t,a)=m(xx); s=s.softmax(1);t=t.softmax(1)
        ids,ps,pt,f=features(xx,s,t,m); hit=ids==yy[:,None]; target=torch.where(hit.any(1),hit.long().argmax(1),-1)
        fs.append(f.cpu().numpy().astype(np.float16));ss.append(ps.cpu().numpy());ts.append(pt.cpu().numpy());ys.append(target.cpu().numpy())
    return tuple(np.concatenate(z) for z in (fs,ss,ts,ys))

def train(kind,objective,Ft,S,T,Y,fit,dev,device,mean,std):
    torch.manual_seed(42); model=Gate(Ft.shape[-1],kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng=np.random.default_rng(42); valid=fit[Y[fit]>=0]; history=[]; best=None
    def fetch(ix):
        f=torch.as_tensor(Ft[ix],device=device,dtype=torch.float32);f=((f-mean)/std).clamp(-10,10)
        return f,torch.as_tensor(S[ix],device=device),torch.as_tensor(T[ix],device=device),torch.as_tensor(Y[ix],device=device)
    @torch.no_grad()
    def evaluate(ix,strength):
        model.eval(); rr=[]
        for ids in np.array_split(ix,max(1,(len(ix)+511)//512)):
            f,s,t,y=fetch(ids);q,_=model(f,s,t,strength);rr.append(ranks(q,y).cpu().numpy())
        return np.concatenate(rr)
    # Strength and epoch selected only on dev, with clean degradation guard.
    fixed=np.concatenate([ranks((torch.from_numpy(.6*S[ix]+.4*T[ix])),torch.from_numpy(Y[ix])).numpy() for ix in np.array_split(dev,max(1,(len(dev)+511)//512))])
    clean_n=len(dev)//len(p4.CONDITIONS); floor=p4.rr(fixed[:clean_n]).mean()-.001
    for ep in range(1,13):
        model.train()
        for ids in np.array_split(rng.permutation(valid),max(1,(len(valid)+255)//256)):
            f,s,t,y=fetch(ids);q,a=model(f,s,t);ce=F.cross_entropy(q,y)
            if objective=='pairwise':
                pos=q.gather(1,y[:,None]); neg=q.masked_fill(F.one_hot(y,K).bool(),-1e9).topk(10,1).values
                ce=ce+.5*F.softplus(neg-pos).mean()
            loss=ce+.05*(a-REF).square().mean();opt.zero_grad();loss.backward();opt.step()
        for strength in [.25,.5,.75,1.]:
            r=evaluate(dev,strength);v=float(p4.rr(r).mean());cl=float(p4.rr(r[:clean_n]).mean());key=(cl>=floor,v,-strength)
            history.append(dict(epoch=ep,strength=strength,dev_mrr=v,clean_mrr=cl,clean_ok=bool(cl>=floor)))
            if best is None or key>best[0]:best=(key,ep,strength,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[3]);print('GATE',kind,objective,'epoch',best[1],'strength',best[2],'dev',best[0][1],flush=True)
    return model,best,evaluate,history

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--events',required=True);ap.add_argument('--out',required=True);ap.add_argument('--previous',required=True);args=ap.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True);old=Path(args.previous);ck=root/'checkpoints';ck.mkdir(exist_ok=True);device=torch.device('cuda');assert torch.cuda.is_available();torch.set_num_threads(2);smoke()
    a=SimpleNamespace(events=args.events,seed=42,dim=64,maxlen=20,catalog=6000,minfreq=5,train_cap=10**9,eval_cap=10**9,epochs=5,batch=256,lr=.001,dropout=.1,aux=.2,temperature=.5,augment=.30)
    p.seed_all(42);ds,n,pop,report=p.prepare(a.events,a);p.write_json(root/'data_report.json',report);stats=p3.transitions(ds[0],n,device)
    previous=(old/'data_report.json').exists() and json.loads((old/'data_report.json').read_text())==report and (old/'protocol.json').exists() and json.loads((old/'protocol.json').read_text()).get('protocol')=='pilot5-frozen-experts-validation-only'
    x,y=(v.numpy() for v in ds[1].tensors);perm=np.random.default_rng(4204).permutation(len(x));half=len(x)//2;cal,hold=perm[:half],perm[half:];cal=np.random.default_rng(5505).permutation(cal);fit,dev=cal[:int(.7*len(cal))],cal[int(.7*len(cal)):]
    cond=p4.CONDITIONS;assert cond[0]=='clean'; offsets=np.arange(len(cond))*len(x);ix=lambda ids:np.concatenate([ids+o for o in offsets]); fi,di,hi=ix(fit),ix(dev),ix(hold)
    inputs={c:p4.perturb(x,c,4242,n) for c in cond};prior=None
    if previous and (old/'ranks.npz').exists():
        prior=np.load(old/'ranks.npz');assert np.array_equal(prior['hold'],hold) and np.array_equal(prior['fit'],fit) and np.array_equal(prior['dev'],dev)
    print('DATA',report,'prior ranks',prior is not None,flush=True)
    p.write_json(root/'protocol.json',dict(protocol='pilot6-candidate-level-validation-only',seed=42,shortlist=K,fit_n=len(fit),dev_n=len(dev),hold_n=len(hold),conditions=cond,warning='Reuses exploratory validation sessions; no final test. Outside top100 cannot improve.'))
    rows=[]; allr={};hist=[];summ=[];lengths=(x!=0).sum(1)
    def report_r(k,tag,c,r):
        allr[k+'__'+tag+'__'+c]=r;changed=(inputs[c][hold]!=x[hold]).any(1)
        for group,mask in [('all',np.ones(len(hold),bool)),('long',lengths[hold]>3),('short',lengths[hold]<=3),('changed',changed),('changed_long',changed&(lengths[hold]>3))]:
            if mask.any():
                v=r[mask];rows.append(dict(model=k,gate=tag,condition=c,group=group,n=len(v),**{'MRR@20':float(p4.rr(v).mean()),'Recall@20':float((v<=20).mean()),'NDCG@20':float(np.where(v<=20,1/np.log2(v+1),0).mean())}))
    def by_condition(k,tag,r):
        for j,c in enumerate(cond):report_r(k,tag,c,r[j*len(hold):(j+1)*len(hold)])
    def save():
        pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False);pd.DataFrame(hist).to_csv(root/'gate_dev.csv',index=False);pd.DataFrame(summ).to_csv(root/'selection.csv',index=False);np.savez_compressed(root/'ranks.npz',fit=fit,dev=dev,hold=hold,**allr)
    def expert(k):
        source=old/'checkpoints'/f'{k}.pt';dest=ck/f'{k}.pt'
        if previous and source.exists():print('REUSE EXPERT',k,flush=True);shutil.copy2(source,dest)
        elif not dest.exists():print('TRAIN EXPERT',k,flush=True);p3.run_one(k,(ds[0],ds[1],ds[1]),n,a,device,stats,ck)
        m=p3.make(n,a,k,stats).to(device);m.load_state_dict(torch.load(dest,map_location=device,weights_only=True));return m.eval().requires_grad_(False)
    if prior is not None:
        for c in cond:report_r('SRGNN','native',c,prior['SRGNN__native__'+c])
    else:
        m=expert('SRGNN')
        for c in cond:report_r('SRGNN','native',c,p5.collect(m,inputs[c][hold],y[hold],device,False)['native'])
        del m
    for k in MODELS:
        m=expert(k);arr=[]
        for c in cond:
            print('COLLECT',k,c,flush=True);arr.append(collect(m,inputs[c],y,device))
        Ft,S,T,Y=[np.concatenate(z) for z in zip(*arr)];del arr,m;torch.cuda.empty_cache()
        rng=np.random.default_rng(606);sample=Ft[rng.choice(fi, min(2000,len(fi)),replace=False)].astype(np.float32);mean=torch.tensor(sample.mean((0,1)),device=device);std=torch.tensor(sample.std((0,1)),device=device).clamp_min(.05);del sample
        fixed=[];oracle=[]
        for ids in np.array_split(hi,max(1,(len(hi)+511)//512)):
            s=torch.from_numpy(S[ids]);t=torch.from_numpy(T[ids]);yy=torch.from_numpy(Y[ids]);fixed.append(ranks(.6*s+.4*t,yy).numpy());low=torch.minimum(s,.2*s+.8*t);high=torch.maximum(s,.2*s+.8*t);target=high.gather(1,yy.clamp_min(0)[:,None]);count=(low>target).sum(1)+1;oracle.append(torch.where(yy>=0,count,K+1).numpy())
        fixed=np.concatenate(fixed);by_condition(k,'fixed',fixed);by_condition(k,'oracle_candidate_bound',np.concatenate(oracle))
        print('SHORTLIST COVERAGE',k,float((Y[hi]>=0).mean()),flush=True)
        if prior is not None:
            for j,c in enumerate(cond):
                r=prior[k+'__Fixed_cal__'+c];assert abs(p4.rr(r).mean()-p4.rr(fixed[j*len(hold):(j+1)*len(hold)]).mean())<1e-4;report_r(k,'pilot5_selected',c,prior[k+'__Selected_dev__'+c]);report_r(k,'native',c,prior[k+'__native__'+c])
        choices=[]
        for tag,kind,obj in [('Candidate_CE','candidate','ce'),('Candidate_Pairwise','candidate','pairwise'),('Score_only','score_only','ce'),('Session_only','session_only','ce')]:
            model,best,evaluate,history=train(kind,obj,Ft,S,T,Y,fi,di,device,mean,std);r=evaluate(hi,best[2]);by_condition(k,tag,r);hist.extend(dict(model=k,gate=tag,**h) for h in history);choices.append((best[0],tag,r));torch.save(dict(state=model.state_dict(),mean=mean.cpu(),std=std.cpu(),kind=kind,strength=best[2]),root/f'{k}_{tag}.pt');summ.append(dict(model=k,gate=tag,epoch=best[1],strength=best[2],dev_mrr=best[0][1],clean_ok=best[0][0]));save()
        # Fixed fallback included using dev only; no diagnostic-selection leakage.
        rd=np.concatenate([ranks(torch.from_numpy(.6*S[ids]+.4*T[ids]),torch.from_numpy(Y[ids])).numpy() for ids in np.array_split(di,max(1,(len(di)+511)//512))]);choices.append(((True,float(p4.rr(rd).mean()),0.),'fixed',fixed));_,tag,r=max(choices,key=lambda z:z[0]);by_condition(k,'selected_dev',r)
        delta=(p4.rr(r)-p4.rr(fixed)).reshape(len(cond),len(hold)).mean(0);rng=np.random.default_rng(555);boot=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(1000)]);ci=np.quantile(boot,[.025,.975]).tolist();p.write_json(root/f'{k}_paired.json',dict(selected=tag,gain=float(delta.mean()),ci95=ci));print('SELECTED',k,tag,'PAIRED GAIN',float(delta.mean()),ci,flush=True);save();del Ft,S,T,Y;torch.cuda.empty_cache()
    df=pd.DataFrame(rows);print(df.query("group=='all'").pivot(index=['model','gate'],columns='condition',values='MRR@20').round(6).to_string(),flush=True);print('PILOT6 COMPLETE',len(df),'rows',flush=True)

if __name__=='__main__':main()
