"""ORA-SRec Pilot 4: exploratory branch complementarity and controlled stress.
Uses Pilot 3 protocol, seed 42, all eligible prefixes. No final test tuning.
Run: python pilot4.py --events /path/events.csv --out /content/pilot4
Optional: --checkpoints /content/ora_pilot3_seed42 (trusted matching local artifacts).
Validation halves are for gate fitting and diagnostic evaluation; model checkpoint
selection already used full validation, so neither half is a final holdout.
"""
import argparse, json, time, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pilot as p
import pilot3 as p3

MODELS=['SRGNN','B_NARM','E_NewGate','E_NoGateLoss','Seq_only','Set_only']
CONDITIONS=['clean','shuffle_protected','shuffle_all','noise10','noise30','noise_last']
WEIGHTS=np.linspace(0,1,11)

def perturb(x,kind,seed,n):
    # Deterministic shared inputs; shuffle preserves exact multiset and padding.
    rng=np.random.default_rng(seed); z=x.copy()
    for i,row in enumerate(x):
        L=int(np.count_nonzero(row)); stop=L-1 if kind=='shuffle_protected' else L
        if kind.startswith('shuffle') and stop>=2:
            a=row[:stop].copy()
            if len(np.unique(a))>1:
                for _ in range(8):
                    b=rng.permutation(a)
                    if not np.array_equal(a,b):break
                if np.array_equal(a,b): b=np.roll(a,1)
                z[i,:stop]=b
        elif kind.startswith('noise') and L:
            if kind=='noise_last': pos=[L-1]
            else:
                k=int(rng.binomial(L-1,.1 if kind=='noise10' else .3))
                pos=rng.choice(L-1,size=k,replace=False) if k else []
            for j in pos:
                v=int(rng.integers(2,n))
                if v==row[j]:v=2+(v-1)%(n-2)
                z[i,j]=v
    return z

def ranks(s,y):
    # Full retained catalog, deterministic lower-ID tie break; mask PAD/UNK.
    s=s[:,2:]; target=y-2; v=s.gather(1,target[:,None]); ids=torch.arange(s.shape[1],device=s.device)
    return 1+((s>v)|((s==v)&(ids[None,:]<target[:,None]))).sum(1)

def rr(r): return np.where(r<=20,1./r,0.)

def features(x,ps,pt):
    L=x.ne(0).sum(1).float(); same=(x[:,:,None]==x[:,None,:]) & x.ne(0)[:,:,None] & x.ne(0)[:,None,:]
    repeat=(same.sum(2)>1).sum(1)/L.clamp_min(1)
    ent=lambda q: -(q*q.clamp_min(1e-12).log()).sum(1)
    return torch.stack([L/x.shape[1],x.eq(1).sum(1)/L.clamp_min(1),repeat,ps.max(1).values,pt.max(1).values,ent(ps),ent(pt),.5*(ps-pt).abs().sum(1)],1)

@torch.no_grad()
def infer(model,x,y,device,hybrid=False):
    acc={}
    def add(k,v):acc.setdefault(k,[]).append(v.detach().cpu().numpy())
    for i in range(0,len(y),256):
        xb=torch.as_tensor(x[i:i+256],device=device); yb=torch.as_tensor(y[i:i+256],device=device)
        logits,aux=model(xb); add('native',ranks(logits,yb))
        if hybrid:
            s,t,alpha=aux; ps=s.softmax(1); pt=t.softmax(1)
            add('seq',ranks(ps,yb)); add('set',ranks(pt,yb)); add('alpha',alpha); add('features',features(xb,ps,pt))
            for w in WEIGHTS:add('mix'+str(round(float(w),2)),ranks((1-w)*ps+w*pt,yb))
            # Only 2 float32 branch matrices are needed during adaptive evaluation; recompute later.
    return {k:np.concatenate(v) for k,v in acc.items()}

@torch.no_grad()
def residual(model,x,y,device,scaler,gate):
    out=[]
    for i in range(0,len(y),256):
        xb=torch.as_tensor(x[i:i+256],device=device); yb=torch.as_tensor(y[i:i+256],device=device)
        _,(s,t,_)=model(xb); ps=s.softmax(1);pt=t.softmax(1)
        f=features(xb,ps,pt).cpu().numpy()
        w=torch.as_tensor(.5*gate.predict_proba(scaler.transform(f))[:,1],device=device,dtype=ps.dtype)[:,None]
        out.append(ranks((1-w)*ps+w*pt,yb).cpu().numpy())
    return np.concatenate(out)

def binary_bag(x,n):
    ii,jj=np.nonzero(x>=2); z=sparse.csr_matrix((np.ones(len(ii),np.float32),(ii,x[ii,jj])),shape=(len(x),n)); z.data[:]=1
    norm=np.sqrt(z.getnnz(axis=1)).clip(1); return z.multiply((1/norm)[:,None]).tocsr()

def cheap_baselines(train,inputs,y,n,seed):
    tx,ty=(v.numpy() for v in train.tensors); pop=np.bincount(ty,minlength=n).astype(np.float64); pop[:2]=-1
    u=np.concatenate([tx[:,:-1].ravel(),tx[np.arange(len(tx)),(tx!=0).sum(1)-1]]); v=np.concatenate([tx[:,1:].ravel(),ty]); ok=(u>=2)&(v>=2)
    trans=sparse.csr_matrix((np.ones(ok.sum(),np.float32),(u[ok],v[ok])),shape=(n,n))
    rng=np.random.default_rng(seed); ix=rng.choice(len(tx),min(30000,len(tx)),replace=False); ref=binary_bag(tx[ix],n); targets=ty[ix]
    result={}
    for name,x in inputs.items():
        values={k:[] for k in ['LastItem+Pop','Markov+Pop','SessionKNN30k']}; Q=binary_bag(x,n)
        for start in range(0,len(x),128):
            end=min(start+128,len(x)); xx=x[start:end]; yy=y[start:end]; last=xx[np.arange(len(xx)),(xx!=0).sum(1)-1]; rankpop=pop/max(1,pop.max())*1e-5
            s=np.broadcast_to(rankpop,(len(xx),n)).copy(); s[np.arange(len(xx)),last]+=2; s[:,:2]=-1
            values['LastItem+Pop'].extend(ranks(torch.as_tensor(s),torch.as_tensor(yy)).numpy())
            s=trans[last].toarray()+rankpop; s[:,:2]=-1
            values['Markov+Pop'].extend(ranks(torch.as_tensor(s),torch.as_tensor(yy)).numpy())
            sim=(Q[start:end]@ref.T).tocsr(); s=np.broadcast_to(rankpop,(len(xx),n)).copy()
            for j in range(len(xx)):
                lo,hi=sim.indptr[j:j+2]; a=sim.data[lo:hi]; ids=sim.indices[lo:hi]
                if len(a):
                    top=np.lexsort((ids,-a))[:100]; np.add.at(s[j],targets[ids[top]],a[top])
            s[:,:2]=-1; values['SessionKNN30k'].extend(ranks(torch.as_tensor(s),torch.as_tensor(yy)).numpy())
        result[name]={k:np.array(v) for k,v in values.items()}
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--events',required=True); ap.add_argument('--out',required=True); ap.add_argument('--checkpoints',default=''); args=ap.parse_args()
    a=SimpleNamespace(events=args.events,seed=42,dim=64,maxlen=20,catalog=6000,minfreq=5,train_cap=10**9,eval_cap=10**9,epochs=5,batch=256,lr=.001,dropout=.1,aux=.2,temperature=.5,augment=.30)
    root=Path(args.out); root.mkdir(parents=True,exist_ok=True); ck=root/'checkpoints'; ck.mkdir(exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); assert device.type=='cuda','GPU required'
    p3.smoke(); p.seed_all(a.seed); ds,n,pop,report=p.prepare(a.events,a); p.write_json(root/'data_report.json',report); stats=p3.transitions(ds[0],n,device)
    print('DATA',report,flush=True)
    # Reuse only matching protocol/config + data report and trusted local files.
    old=Path(args.checkpoints) if args.checkpoints else None
    if old and (old/'config.json').exists() and (old/'data_report.json').exists():
        config=json.loads((old/'config.json').read_text()); same=all(config.get(k)==v for k,v in vars(a).items() if k!='events') and config.get('protocol')=='v3-matched-catalog' and json.loads((old/'data_report.json').read_text())==report
        if same:
            for k in MODELS:
                if (old/f'{k}.pt').exists() and not (ck/f'{k}.pt').exists():shutil.copy2(old/f'{k}.pt',ck/f'{k}.pt')
            print('MATCHING CHECKPOINTS REUSED',flush=True)
    x,y=(v.numpy() for v in ds[1].tensors); rng=np.random.default_rng(4204); perm=rng.permutation(len(x)); cal=np.zeros(len(x),bool); cal[perm[:len(x)//2]]=True; hold=~cal
    inputs={k:perturb(x,k,4242,n) for k in CONDITIONS}; lengths=(x!=0).sum(1)
    assert np.array_equal(np.sort(inputs['shuffle_all'],axis=1),np.sort(x,axis=1))
    assert np.array_equal(inputs['shuffle_protected'][np.arange(len(x)),lengths-1],x[np.arange(len(x)),lengths-1])
    rows=[]; branches=[]; per_session={}; metadata={'protocol':'pilot4-exploratory-validation-only','seed':42,'calibration_n':int(cal.sum()),'diagnostic_n':int(hold.sum()),'models':MODELS,'conditions':CONDITIONS,'knn_train_cap':30000,'checkpoint_selection':'original entire validation; diagnostic split not independent model test'}; p.write_json(root/'protocol.json',metadata)
    def report_rank(model,kind,r):
        changed=(inputs[kind]!=x).any(1); positions=(inputs[kind]!=x).sum(1)
        masks={'all':hold,'changed':hold&changed,'unchanged':hold&~changed,'short':hold&(lengths<=3),'long':hold&(lengths>3),'changed_short':hold&changed&(lengths<=3),'changed_long':hold&changed&(lengths>3)}
        per_session[model+'__'+kind]=r
        for group,m in masks.items():
            if m.any():
                z=r[m]; rows.append(dict(model=model,condition=kind,group=group,n=int(m.sum()),changed_session_fraction=float(changed[m].mean()),changed_position_fraction=float(positions[m].sum()/lengths[m].sum()),**{'MRR@20':float(rr(z).mean()),'Recall@20':float((z<=20).mean()),'NDCG@20':float(np.where(z<=20,1/np.log2(z+1),0).mean())}))
    def save():
        pd.DataFrame(rows).to_csv(root/'diagnostics.csv',index=False); pd.DataFrame(branches).to_csv(root/'oracle.csv',index=False); np.savez_compressed(root/'ranks.npz',cal=cal,length=lengths,**{k+'_changed':(v!=x).any(1) for k,v in inputs.items()},**per_session)
    for k in MODELS:
        if not (ck/f'{k}.pt').exists():
            print('TRAIN',k,flush=True); p3.run_one(k,(ds[0],ds[1],ds[1]),n,a,device,stats,ck)  # legacy evaluator sees validation only, never final test
        else:print('LOAD',k,flush=True)
        model=p3.make(n,a,k,stats).to(device); model.load_state_dict(torch.load(ck/f'{k}.pt',map_location=device,weights_only=True)); model.eval(); hy=k in ('B_NARM','E_NewGate','E_NoGateLoss')
        z={c:infer(model,xx,y,device,hy) for c,xx in inputs.items()}
        for c,v in z.items():report_rank(k,c,v['native'])
        if hy:
            w=max(WEIGHTS,key=lambda w:np.mean([rr(v['mix'+str(round(float(w),2))][cal]).mean() for v in z.values()])); wk='mix'+str(round(float(w),2)); print('CALIBRATED SET WEIGHT',k,w,flush=True)
            ff=np.concatenate([v['features'][cal] for v in z.values()]); delta=np.concatenate([(rr(v['set'])-rr(v['seq']))[cal] for v in z.values()]); decisive=np.abs(delta)>1e-8
            gate=None
            if len(np.unique(delta[decisive]>0))==2:
                sc=StandardScaler().fit(ff[decisive]); gate=LogisticRegression(random_state=42,max_iter=300).fit(sc.transform(ff[decisive]),delta[decisive]>0,sample_weight=np.abs(delta[decisive]))
            for c,v in z.items():
                r1,r2=v['seq'],v['set']; oracle=np.minimum(r1,r2); changed=(inputs[c]!=x).any(1)
                for tag,r in [('seq',r1),('set',r2),('oracle_select',oracle),('fixed_cal',v[wk])]:report_rank(k+'/'+tag,c,r)
                if gate is not None:report_rank(k+'/bounded_residual',c,residual(model,inputs[c],y,device,sc,gate))
                for group,m in [('all',hold),('changed',hold&changed),('long',hold&(lengths>3))]:
                    if m.any():
                        d=(rr(r2)-rr(r1))[m]; branches.append(dict(model=k,condition=c,group=group,n=int(m.sum()),seq_mrr=float(rr(r1)[m].mean()),set_mrr=float(rr(r2)[m].mean()),oracle_mrr=float(rr(oracle)[m].mean()),native_mrr=float(rr(v['native'])[m].mean()),fixed_mrr=float(rr(v[wk])[m].mean()),set_weight=float(w),seq_wins=float((d<0).mean()),set_wins=float((d>0).mean()),ties=float((d==0).mean())))
        save(); print('DIAGNOSTIC COMPLETE',k,flush=True); del model,z; torch.cuda.empty_cache()
    for c,values in cheap_baselines(ds[0],inputs,y,n,42).items():
        for k,r in values.items():report_rank(k,c,r)
    save(); print(pd.DataFrame(rows).query("group=='all'").pivot(index='model',columns='condition',values='MRR@20').round(6).to_string(),flush=True); print(pd.DataFrame(branches).query("group=='all'").to_string(index=False),flush=True)
    print('PILOT4 COMPLETE',len(rows),'diagnostic rows',len(branches),'oracle rows',flush=True)

if __name__=='__main__':main()
