"""Frozen-candidate validation: Pilot 7 (RetailRocket 3 seeds) and Pilot 8 (Diginetica).
Exploratory reduced-catalog protocol, not official full-catalog benchmark.
Gate configuration frozen from Pilot 6; test is reported separately, no test-time tuning.
RetailRocket test was inspected in earlier pilots, so not a pristine confirmatory split.
"""
import argparse, json, shutil, time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset
import pilot as p
import pilot3 as p3
import pilot4 as p4
import pilot5 as p5
import pilot6 as p6

KINDS={'candidate':'candidate','score_only':'score_only','session_only':'session_only'}
MODELS=['E_NewGate','SRGNN','NARM']
CONDITIONS=p4.CONDITIONS

def config(events,seed):
    return SimpleNamespace(events=events,seed=seed,dim=64,maxlen=20,catalog=6000,minfreq=5,train_cap=10**9,eval_cap=10**9,epochs=5,batch=256,lr=.001,dropout=.1,aux=.2,temperature=.5,augment=.30)

def diginetica(events,a):
    d=pd.read_csv(events,sep=';',usecols=['sessionId','itemId','timeframe','eventdate']);d=d.dropna();d['eventdate']=pd.to_datetime(d.eventdate).astype('int64')//10**6
    d=d.sort_values(['sessionId','timeframe','eventdate'],kind='stable');q1,q2=np.quantile(d.eventdate,[.8,.9]);g=d.groupby('sessionId',sort=False).agg(start=('eventdate','min'),end=('eventdate','max'),items=('itemId',list));g=g[g['items'].map(len)>=2]
    pools=[g[g.end<q1],g[(g.start>=q1)&(g.end<q2)],g[g.start>=q2]];freq=Counter(i for ss in pools[0]['items'] for i in ss);vocab={i:j+2 for j,(i,count) in enumerate([(i,c) for i,c in freq.most_common(a.catalog) if c>=a.minfreq])};n=len(vocab)+2;assert n>p6.K
    report=dict(dataset='Diginetica',events_view=len(d),sessions_eligible=len(g),sessions_crossing_cutoffs_dropped=int(len(g)-sum(map(len,pools))),catalog=n-2,cutoffs_ms=[float(q1),float(q2)],splits={});ds=[]
    for split,pool in zip(['train','val','test'],pools):
        X=[];Y=[];total=0;excluded=0
        for raw in pool['items']:
            seq=[vocab.get(i,1) for i in raw]
            for pos in (range(1,len(seq)) if split=='train' else [len(seq)-1]):
                total+=1
                if seq[pos]==1:excluded+=1;continue
                prefix=seq[max(0,pos-a.maxlen):pos];X.append(prefix+[0]*(a.maxlen-len(prefix)));Y.append(seq[pos])
        assert len(Y)>0;X=np.asarray(X,dtype=np.int64);Y=np.asarray(Y,dtype=np.int64);ds.append(TensorDataset(torch.from_numpy(X),torch.from_numpy(Y)));report['splits'][split]=dict(sessions=len(pool),targets_before_catalog_filter=total,oov_target_excluded=excluded,eligible=len(Y),used=len(Y),prefix_oov_rate=float((X==1).sum()/max(1,(X!=0).sum())))
    return ds,n,None,report

def train_gate(kind,Ft,S,T,Y,seed,device,mean,std):
    torch.manual_seed(seed);model=p6.Gate(Ft.shape[-1],kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);rng=np.random.default_rng(seed);valid=np.flatnonzero(Y>=0);assert len(valid)>0
    for ep in range(10):
        model.train();losses=[]
        for ids in np.array_split(rng.permutation(valid),max(1,(len(valid)+255)//256)):
            f=((torch.as_tensor(Ft[ids],dtype=torch.float32,device=device)-mean)/std).clamp(-10,10);s=torch.as_tensor(S[ids],device=device);t=torch.as_tensor(T[ids],device=device);yy=torch.as_tensor(Y[ids],device=device);q,alpha=model(f,s,t,1.);loss=F.cross_entropy(q,yy)+.05*(alpha-p6.REF).square().mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        if ep in (0,9):print('GATE',kind,'epoch',ep+1,'loss',round(np.mean(losses),5),flush=True)
    return model.eval()

@torch.no_grad()
def predict(m,f,s,t,y,mean,std,device):
    rr=[]
    for j in range(0,len(y),512):
        z=((torch.as_tensor(f[j:j+512],device=device,dtype=torch.float32)-mean)/std).clamp(-10,10);ps=torch.as_tensor(s[j:j+512],device=device);pt=torch.as_tensor(t[j:j+512],device=device);yy=torch.as_tensor(y[j:j+512],device=device);q,_=m(z,ps,pt,1.);rr.append(p6.ranks(q,yy).cpu().numpy())
    return np.concatenate(rr)

def run(args):
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True);a=config(args.events,args.seed);device=torch.device('cuda');assert torch.cuda.is_available();torch.set_num_threads(2);p6.smoke();p.seed_all(a.seed)
    ds,n,_,report=(p.prepare(a.events,a) if args.dataset=='retailrocket' else diginetica(a.events,a));p.write_json(root/'data_report.json',report);print('DATA',report,flush=True);stats=p3.transitions(ds[0],n,device)
    x,y=(v.numpy() for v in ds[1].tensors);tx,ty=(v.numpy() for v in ds[2].tensors);perm=np.random.default_rng(4204).permutation(len(x));half=len(x)//2;cal,hold=perm[:half],perm[half:];cal=np.random.default_rng(5505).permutation(cal);fit=cal[:int(.7*len(cal))];assert len(fit)>0 and len(set(fit)&set(hold))==0
    inputs={c:p4.perturb(x,c,4242,n) for c in CONDITIONS};tinputs={c:p4.perturb(tx,c,4242,n) for c in CONDITIONS};ck=root/'checkpoints';ck.mkdir(exist_ok=True)
    protocol=dict(dataset=args.dataset,seed=a.seed,fit_n=len(fit),diagnostic_n=len(hold),test_n=len(ty),catalog=n-2,models=MODELS,gate_epochs=10,gate_strength=1.,shortlist=100,conditions=CONDITIONS,warning='Exploratory; same RetailRocket validation/previously inspected test; Diginetica chronological native sessions with top6000 training catalog; not standard benchmark.')
    manifest=root/'protocol.json'
    if manifest.exists():assert json.loads(manifest.read_text())==json.loads(json.dumps(protocol)), 'Protocol mismatch, new output directory required'
    p.write_json(manifest,protocol);rows=[];rall={};old=Path(args.previous) if args.previous else None
    compatible=(args.dataset=='retailrocket' and a.seed==42 and old is not None and (old/'data_report.json').exists() and json.loads((old/'data_report.json').read_text())==report and (old/'protocol.json').exists() and json.loads((old/'protocol.json').read_text()).get('protocol')=='pilot5-frozen-experts-validation-only')
    def expert(k):
        dest=ck/f'{k}.pt';source=old/'checkpoints'/f'{k}.pt' if compatible else None
        if not dest.exists() and source is not None and source.exists():shutil.copy2(source,dest);print('REUSE',k,flush=True)
        if not dest.exists():print('TRAIN',k,'seed',a.seed,flush=True);p.seed_all(a.seed);p3.run_one(k,(ds[0],ds[1],ds[1]),n,a,device,stats,ck)
        m=p3.make(n,a,k,stats).to(device);m.load_state_dict(torch.load(dest,map_location=device,weights_only=True));return m.eval().requires_grad_(False)
    def record(split,k,tag,c,r,xx,base):
        rall['__'.join([split,k,tag,c])]=r;lengths=(base!=0).sum(1);changed=(xx!=base).any(1)
        for group,mask in [('all',np.ones(len(r),bool)),('long',lengths>3),('short',lengths<=3),('changed',changed)]:
            if not mask.any():continue
            v=r[mask];rec=dict(dataset=args.dataset,seed=a.seed,split=split,model=k,gate=tag,condition=c,group=group,n=len(v))
            for kcut in (10,20):rec.update({f'Recall@{kcut}':float((v<=kcut).mean()),f'MRR@{kcut}':float(np.where(v<=kcut,1/np.maximum(v,1),0).mean()),f'NDCG@{kcut}':float(np.where(v<=kcut,1/np.log2(v+1),0).mean())})
            rows.append(rec)
    def save():
        pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False);np.savez_compressed(root/'ranks.npz',fit=fit,hold=hold,**rall)
    for k in MODELS:
        m=expert(k);gates={}
        if k=='E_NewGate':
            arr=[p6.collect(m,inputs[c][fit],y[fit],device) for c in CONDITIONS];Ft,S,T,Y=[np.concatenate(z) for z in zip(*arr)];del arr;sample=Ft[np.random.default_rng(606).choice(len(Ft),min(2000,len(Ft)),replace=False)].astype(np.float32);mean=torch.tensor(sample.mean((0,1)),device=device);std=torch.tensor(sample.std((0,1)),device=device).clamp_min(.05);del sample
            for tag,kind in KINDS.items():
                gates[tag]=train_gate(kind,Ft,S,T,Y,a.seed,device,mean,std);torch.save(dict(state=gates[tag].state_dict(),kind=kind,mean=mean.cpu(),std=std.cpu(),strength=1.),root/f'{tag}.pt')
            del Ft,S,T,Y
        for split,xx,yy,base in [('diagnostic',inputs,y[hold],x[hold]),('test',tinputs,ty,tx)]:
            for c in CONDITIONS:
                data=xx[c][hold] if split=='diagnostic' else xx[c];native=p5.collect(m,data,yy,device,False)['native'];record(split,k,'native',c,native,data,base)
                if gates:
                    f,s,t,target=p6.collect(m,data,yy,device);fixed=p6.ranks(torch.from_numpy(.6*s+.4*t),torch.from_numpy(target)).numpy();record(split,k,'fixed',c,fixed,data,base)
                    for tag,g in gates.items():record(split,k,tag,c,predict(g,f,s,t,target,mean,std,device),data,base)
                    del f,s,t,target
            save();print('COMPLETE',args.dataset,a.seed,k,split,flush=True)
        del m,gates;torch.cuda.empty_cache()
    df=pd.DataFrame(rows);print(df.query("group=='all'").pivot(index=['split','model','gate'],columns='condition',values='MRR@20').round(6).to_string(),flush=True)
    pairs={}
    for split in ['diagnostic','test']:
        for base in ['E_NewGate__fixed','SRGNN__native','NARM__native']:
            dlt=np.stack([p4.rr(rall[split+'__E_NewGate__candidate__'+c])-p4.rr(rall[split+'__'+base+'__'+c]) for c in CONDITIONS]).mean(0);rng=np.random.default_rng(555);boot=np.array([dlt[rng.integers(0,len(dlt),len(dlt))].mean() for _ in range(1000)]);pairs[split+'__'+base]=dict(gain=float(dlt.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    p.write_json(root/'paired.json',pairs);print('PAIRED',pairs,flush=True);print('VALIDATION COMPLETE',args.dataset,a.seed,len(df),'rows',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--events',required=True);ap.add_argument('--dataset',choices=['retailrocket','diginetica'],required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--out',required=True);ap.add_argument('--previous',default='');run(ap.parse_args())
