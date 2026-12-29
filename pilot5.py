"""Pilot 5: frozen-expert, ranking-utility-aware fusion. Exploratory validation only.
Reuses Pilot 4 perturbations and held-out validation half. Split the other half
into gate-fit and gate-selection folds, grouped by original session across views.
No test or corruption label is used as a gate feature. No novelty/SOTA claim.
Run: python pilot5.py --events /path/events.csv --out results5 --previous /content/ora_pilot4_seed42
"""
import argparse, json, shutil, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression
import joblib
import pilot as p
import pilot3 as p3
import pilot4 as p4

MODELS=['B_NARM','E_NewGate','SRGNN']
ACTIONS=np.linspace(0,1,11)  # set probability weight; index 4 = Pilot 4 fixed rule
REF=4

def extra(x,ps,pt,model):
    base=p4.features(x,ps,pt); m=x.ne(0); leng=m.sum(1); last=x.gather(1,(leng-1).unsqueeze(1))
    pair=(x[:,:-1]>=2)&(x[:,1:]>=2); den=pair.sum(1).clamp_min(1)
    f=model.lookup(x[:,:-1]*model.n+x[:,1:]).log1p(); r=model.lookup(x[:,1:]*model.n+x[:,:-1]).log1p()
    q1,i1=ps.topk(5,dim=1); q2,i2=pt.topk(5,dim=1); overlap=(i1[:,:,None]==i2[:,None,:]).any(2).float().mean(1)
    lastrep=((x==last)&m).sum(1)/leng.clamp_min(1)
    lastf=torch.where(leng>1,f.gather(1,(leng-2).clamp_min(0)[:,None]).squeeze(1),0.)
    cols=[(f*pair).sum(1)/den,((f-r)*pair).sum(1)/den,lastf,lastrep,q1[:,0]-q1[:,1],q2[:,0]-q2[:,1],q1.sum(1),q2.sum(1),overlap,(i1[:,0]==i2[:,0]).float()]
    return torch.cat([base,torch.stack(cols,1)],1)

@torch.no_grad()
def collect(model,x,y,device,hybrid):
    ns=[]; fs=[]; rs=[]; al=[]
    for j in range(0,len(y),256):
        xx=torch.as_tensor(x[j:j+256],device=device); yy=torch.as_tensor(y[j:j+256],device=device)
        native,aux=model(xx); ns.append(p4.ranks(native,yy).cpu().numpy())
        if hybrid:
            s,t,a=aux; ps=s.softmax(1); pt=t.softmax(1)
            fs.append(extra(xx,ps,pt,model).cpu().numpy()); al.append(a.cpu().numpy())
            rs.append(torch.stack([p4.ranks((1-float(w))*ps+float(w)*pt,yy) for w in ACTIONS],1).cpu().numpy())
    out={'native':np.concatenate(ns)}
    if hybrid:out.update(f=np.concatenate(fs),r=np.concatenate(rs),alpha=np.concatenate(al))
    return out

def take(r,index): return r[np.arange(len(r)),index]

def fit_mlp(x,y,hard):
    torch.manual_seed(42); model=nn.Sequential(nn.Linear(x.shape[1],32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,y.shape[1])); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    xt=torch.from_numpy(x.astype(np.float32)); yt=torch.from_numpy(y.astype(np.float32)); gap=yt.max(1).values-yt.min(1).values; weights=1+4*gap if hard else torch.ones(len(xt)); gen=torch.Generator().manual_seed(42)
    for _ in range(20):
        model.train()
        for idx in torch.randperm(len(xt),generator=gen).split(256):
            opt.zero_grad(); loss=((model(xt[idx])-yt[idx]).square().mean(1)*weights[idx]).mean(); loss.backward(); opt.step()
    return model.eval()

@torch.no_grad()
def mlp_predict(model,x):return model(torch.from_numpy(x.astype(np.float32))).numpy()

def choose(pred,penalty):
    # Shrink towards a calibrated conservative reference when predicted gains are small.
    return (pred-penalty*np.abs(ACTIONS[None,:]-ACTIONS[REF])).argmax(1)

def smoke():
    r=np.array([[1,2,3],[3,1,2]]); assert take(r,np.array([0,1])).tolist()==[1,1]
    pred=np.zeros((3,len(ACTIONS))); assert np.all(choose(pred,.01)==REF)
    print('PILOT5 SMOKE PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--events',required=True); ap.add_argument('--out',required=True); ap.add_argument('--previous',default=''); args=ap.parse_args()
    root=Path(args.out); root.mkdir(parents=True,exist_ok=True); ck=root/'checkpoints'; ck.mkdir(exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); assert device.type=='cuda','GPU required'; torch.set_num_threads(2)
    a=SimpleNamespace(events=args.events,seed=42,dim=64,maxlen=20,catalog=6000,minfreq=5,train_cap=10**9,eval_cap=10**9,epochs=5,batch=256,lr=.001,dropout=.1,aux=.2,temperature=.5,augment=.30)
    smoke(); p3.smoke(); p.seed_all(a.seed); ds,n,pop,report=p.prepare(a.events,a); p.write_json(root/'data_report.json',report); stats=p3.transitions(ds[0],n,device)
    print('DATA',report,flush=True)
    old=Path(args.previous) if args.previous else None
    if old and (old/'protocol.json').exists() and (old/'data_report.json').exists():
        protocol=json.loads((old/'protocol.json').read_text()); same=protocol.get('protocol')=='pilot4-exploratory-validation-only' and protocol.get('seed')==42 and json.loads((old/'data_report.json').read_text())==report
        if same:
            for k in MODELS:
                if all((old/'checkpoints'/f).exists() for f in [k+'.pt',k+'.json',k+'_curve.json']):
                    for f in [k+'.pt',k+'.json',k+'_curve.json']:
                        if not (ck/f).exists():shutil.copy2(old/'checkpoints'/f,ck/f)
    x,y=(v.numpy() for v in ds[1].tensors); perm=np.random.default_rng(4204).permutation(len(x)); half=len(x)//2; cal,hold=perm[:half],perm[half:]; cal=np.random.default_rng(5505).permutation(cal); fit,dev=cal[:int(.7*len(cal))],cal[int(.7*len(cal)):]
    assert len(set(fit)&set(dev))==0 and len(set(cal)&set(hold))==0
    conditions=p4.CONDITIONS; inputs={c:p4.perturb(x,c,4242,n) for c in conditions}; lengths=(x!=0).sum(1); rows=[]; selections=[]; result_ranks={}; cand_dev=[]
    p.write_json(root/'protocol.json',dict(protocol='pilot5-frozen-experts-validation-only',seed=42,fit_n=len(fit),selection_n=len(dev),diagnostic_n=len(hold),actions=ACTIONS.tolist(),conditions=conditions,models=MODELS,warning='Same validation sessions as Pilot 4; no independent final-test claims'))
    def save():
        pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False); pd.DataFrame(selections).to_csv(root/'gate_selection.csv',index=False); pd.DataFrame(cand_dev).to_csv(root/'gate_dev.csv',index=False); np.savez_compressed(root/'ranks.npz',fit=fit,dev=dev,hold=hold,**result_ranks)
    def report_rank(model,tag,c,r,weights=None):
        ch=(inputs[c]!=x).any(1); z=np.zeros(len(x),bool); z[hold]=True; result_ranks[model+'__'+tag+'__'+c]=r[hold]
        for group,m in [('all',z),('long',z&(lengths>3)),('short',z&(lengths<=3)),('changed',z&ch),('changed_long',z&ch&(lengths>3))]:
            if m.any():
                v=r[m]; rows.append(dict(model=model,gate=tag,condition=c,group=group,n=int(m.sum()),changed_fraction=float(ch[m].mean()),mean_set_weight=float(weights[m].mean()) if weights is not None else np.nan,**{'MRR@20':float(p4.rr(v).mean()),'Recall@20':float((v<=20).mean()),'NDCG@20':float(np.where(v<=20,1/np.log2(v+1),0).mean())}))
    for k in MODELS:
        if not all((ck/f).exists() for f in [k+'.pt',k+'.json',k+'_curve.json']):
            print('TRAIN EXPERT',k,flush=True); p3.run_one(k,(ds[0],ds[1],ds[1]),n,a,device,stats,ck)
        else:print('REUSE EXPERT',k,flush=True)
        mod=p3.make(n,a,k,stats).to(device); mod.load_state_dict(torch.load(ck/f'{k}.pt',map_location=device,weights_only=True)); mod.eval(); mod.requires_grad_(False)
        hy=k!='SRGNN'; data={c:collect(mod,inputs[c],y,device,hy) for c in conditions}
        for c,v in data.items():report_rank(k,'native',c,v['native'])
        if hy:
            X=np.concatenate([v['f'] for v in data.values()]); R=np.concatenate([v['r'] for v in data.values()]); U=p4.rr(R); Y=U-U[:,REF,None]; offsets=np.arange(len(conditions))*len(x); ix=lambda ids:np.concatenate([ids+o for o in offsets]); fi=ix(fit); di=ix(dev)
            fixed=int(np.argmax(U[di].mean(0))); candidates={}; artifacts={}; penalties=[0.,.002,.005,.01,.02,.04,.08]; print('FIT GATES',k,'fit',len(fi),'dev',len(di),'fixed',float(ACTIONS[fixed]),flush=True)
            # Explicit baseline: Pilot 4 feature set and utility target; logistic branch winner.
            d=U[:, -1]-U[:,0]; valid=fi[np.abs(d[fi])>1e-8]; sc=StandardScaler().fit(X[valid,:8]); lr=LogisticRegression(random_state=42,max_iter=300).fit(sc.transform(X[valid,:8]),d[valid]>0,sample_weight=np.abs(d[valid])); pr=lr.predict_proba(sc.transform(X[:,:8]))[:,1]; residual_idx=np.rint(.5*pr*10).astype(int); candidates['residual_discrete']=residual_idx; artifacts['residual_discrete']=(sc,lr)
            for tag,cols,kind,hard in [('Ridge_basic',8,'ridge',False),('Ridge_confidence',X.shape[1],'ridge',False),('MLP_utility',X.shape[1],'mlp',False),('MLP_hard',X.shape[1],'mlp',True),('MLP_base_features',8,'mlp',True)]:
                scaler=StandardScaler().fit(X[fi,:cols]); xx=np.clip(scaler.transform(X[:,:cols]),-10,10)
                if kind=='ridge':
                    gate=Ridge(alpha=10.).fit(xx[fi],Y[fi]); pred=gate.predict(xx)
                else:gate=fit_mlp(xx[fi],Y[fi],hard); pred=mlp_predict(gate,xx)
                # Select penalty using dev only, favor conservative clean behavior.
                opts=[]; clean_floor=U[dev,fixed].mean()-.001
                for pen in penalties:
                    ids=choose(pred,pen); val=U[di,ids[di]].mean(); clean=U[dev,ids[dev]].mean(); opts.append((bool(clean>=clean_floor),float(val),float(pen),ids))
                    cand_dev.append(dict(model=k,gate=tag,penalty=pen,macro_mrr=float(val),clean_mrr=float(clean),clean_ok=bool(clean>=clean_floor)))
                ok,val,pen,ids=max(opts,key=lambda t:(t[0],t[1],t[2])); candidates[tag]=ids; artifacts[tag]=(scaler,gate,pen,cols)
                selections.append(dict(model=k,gate=tag,penalty=pen,dev_macro_mrr=val,dev_clean_ok=ok))
                print('GATE',k,tag,'penalty',pen,'dev macro MRR',round(val,6),flush=True)
            candidates['Fixed_cal']=np.full(len(R),fixed,dtype=int); candidates['Fixed_0.4']=np.full(len(R),REF,dtype=int); candidates['Seq']=np.zeros(len(R),dtype=int); candidates['Set']=np.full(len(R),10,dtype=int)
            # Choose deployable policy once on dev, including fixed fallback; oracle excluded.
            valid_tags=[z for z in candidates if z not in ('Seq','Set') and U[dev,candidates[z][dev]].mean()>=U[dev,fixed].mean()-.001]
            best=max(valid_tags,key=lambda z:U[di,candidates[z][di]].mean()); candidates['Selected_dev']=candidates[best].copy(); print('SELECTED',k,best,flush=True)
            selections.append(dict(model=k,gate='Selected_dev',selected=best,dev_macro_mrr=float(U[di,candidates[best][di]].mean()),fixed_weight=float(ACTIONS[fixed])))
            joblib.dump(artifacts,root/f'{k}_gates.joblib'); p.write_json(root/f'{k}_policy.json',dict(selected=best,fixed_index=fixed,actions=ACTIONS.tolist(),feature_order='pilot4.features + transition_mean, direction, last_transition, last_repeat, margins2, top5_mass2, overlap, agreement'))
            for j,(c,v) in enumerate(data.items()):
                sl=slice(j*len(x),(j+1)*len(x)); rr=v['r']; report_rank(k,'Oracle_grid',c,rr.min(1)); report_rank(k,'Oracle_branch',c,np.minimum(rr[:,0],rr[:,-1]))
                for tag,ii in candidates.items():report_rank(k,tag,c,take(rr,ii[sl]),ACTIONS[ii[sl]])
            # Paired session-cluster bootstrap, macro across conditions, exploratory.
            ref=np.concatenate([np.full(len(x),fixed,dtype=int) for _ in conditions]); dlt=(U[np.arange(len(R)),candidates['Selected_dev']]-U[np.arange(len(R)),ref]).reshape(len(conditions),len(x))[:,hold].mean(0)
            rng=np.random.default_rng(555); boot=np.array([dlt[rng.integers(0,len(dlt),len(dlt))].mean() for _ in range(1000)]); p.write_json(root/f'{k}_paired.json',dict(mean=float(dlt.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),note='exploratory; same validation as prior pilot'))
            print('PAIRED GAIN',k,float(dlt.mean()),np.quantile(boot,[.025,.975]).tolist(),flush=True)
        save(); print('DIAGNOSTIC COMPLETE',k,flush=True); del mod,data; torch.cuda.empty_cache()
    df=pd.DataFrame(rows); print(df.query("group=='all'").pivot(index=['model','gate'],columns='condition',values='MRR@20').round(6).to_string(),flush=True); print(pd.DataFrame(selections).to_string(index=False),flush=True); print('PILOT5 COMPLETE',len(df),'rows',flush=True)

if __name__=='__main__':main()
