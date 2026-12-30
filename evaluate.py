"""Chapter 4 reproducibility runner. Frozen pilot78 protocol; no test-driven tuning.
Reuse complete compatible runs, train missing seeds, export all six metrics and
condition-level / macro summaries, validation-only calibration search, and GPU profile.
"""
import argparse, json, os, platform, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pilot as p
import pilot3 as p3
import pilot4 as p4
import pilot6 as p6
import pilot78 as v

SEEDS = (42, 123, 2026)
CONDS = tuple(p4.CONDITIONS)
PAIRS = [('E_NewGate', x) for x in ('candidate','fixed','native','score_only','session_only')] + [('SRGNN','native'),('NARM','native')]
METRICS = [f'{m}@{k}' for k in (10,20) for m in ('Recall','MRR','NDCG')]

def write(path, obj):
    p.write_json(path, obj)

def config(events, seed):
    return v.config(str(events), seed)

def prepare(dataset, events, seed):
    a = config(events, seed)
    ds, n, _, report = p.prepare(a.events, a) if dataset == 'retailrocket' else v.diginetica(a.events, a)
    assert all(x['eligible'] == x['used'] for x in report['splits'].values())
    return a, ds, n, report

def complete(out, dataset, seed):
    try:
        m = json.loads((out/'protocol.json').read_text())
        if m['dataset'] != dataset or m['seed'] != seed or m['catalog'] != 6000 or m['shortlist'] != 100 or m['gate_epochs'] != 10 or m['gate_strength'] != 1. or tuple(m['conditions']) != CONDS:
            return False
        df = pd.read_csv(out/'comparison.csv').query("group == 'all' and split == 'test'")
        expected = {(a,b,c) for a,b in PAIRS for c in CONDS}
        actual = set(zip(df.model,df.gate,df.condition))
        return actual == expected and len(df)==len(expected) and df[METRICS].notna().all().all() and all((out/f).is_file() for f in ('ranks.npz','paired.json','data_report.json','candidate.pt','checkpoints/E_NewGate.pt','checkpoints/SRGNN.pt','checkpoints/NARM.pt'))
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return False

def environment():
    prop = torch.cuda.get_device_properties(0)
    return dict(python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=prop.name,gpu_memory_bytes=prop.total_memory,numpy=np.__version__,pandas=pd.__version__,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),deterministic_warn_only=True)

def summarize(root, report):
    frames=[]; datasets=[]; paired=[]; hp=[]; profiles=[]; times=[]
    for ds in ('retailrocket','diginetica'):
        for seed in SEEDS:
            out=root/f'{ds}_{seed}'
            if not complete(out, ds, seed): continue
            df=pd.read_csv(out/'comparison.csv'); frames.append(df)
            data=json.loads((out/'data_report.json').read_text())
            for split,vals in data['splits'].items(): datasets.append(dict(dataset=ds,seed=seed,split=split,catalog=data['catalog'],events_view=data['events_view'],sessions_eligible=data['sessions_eligible'],crossing_dropped=data['sessions_crossing_cutoffs_dropped'],**vals))
            for contrast,vals in json.loads((out/'paired.json').read_text()).items(): paired.append(dict(dataset=ds,seed=seed,contrast=contrast,gain=vals['gain'],ci_low=vals['ci95'][0],ci_high=vals['ci95'][1]))
            for fn,arr in [('hpo.csv',hp),('complexity.csv',profiles)]:
                f=report/f'{ds}_{seed}'/fn
                if f.exists(): arr.append(pd.read_csv(f))
            for model in ('E_NewGate','SRGNN','NARM'):
                f=out/'checkpoints'/f'{model}.json'
                if f.exists():
                    data=json.loads(f.read_text()); times.append(dict(dataset=ds,seed=seed,model=model,train_seconds=data.get('train_seconds'),best_epoch=data.get('best_epoch'),params=data.get('params')))
    if not frames:return
    df=pd.concat(frames,ignore_index=True); df.to_csv(report/'all_results.csv',index=False)
    pd.DataFrame(datasets).to_csv(report/'datasets.csv',index=False); pd.DataFrame(paired).to_csv(report/'paired_bootstrap.csv',index=False); pd.DataFrame(times).to_csv(report/'expert_training.csv',index=False)
    test=df.query("split=='test' and group=='all'").copy()
    seed=test.groupby(['dataset','seed','model','gate'],as_index=False)[METRICS].mean(); seed.to_csv(report/'macro_by_seed.csv',index=False)
    def aggregate(x,keys,name):
        y=x.groupby(keys)[METRICS].agg(['mean','std','count']); y.columns=['_'.join(c) for c in y.columns]; y.reset_index().to_csv(report/name,index=False)
    aggregate(test,['dataset','model','gate','condition'],'condition_summary.csv')
    aggregate(test.query("condition=='clean'"),['dataset','model','gate'],'clean_summary.csv')
    aggregate(seed,['dataset','model','gate'],'macro_summary.csv')
    clean=test.query("condition=='clean'")[['dataset','seed','model','gate','MRR@20']].rename(columns={'MRR@20':'clean_mrr'})
    drop=test.merge(clean,on=['dataset','seed','model','gate']); drop['mrr_drop']=drop.clean_mrr-drop['MRR@20']; drop.to_csv(report/'robustness_by_seed.csv',index=False)
    for arr,name in [(hp,'hpo_all.csv'),(profiles,'complexity_all.csv')]:
        if arr:pd.concat(arr,ignore_index=True).to_csv(report/name,index=False)
    print('SUMMARY',seed.groupby(['dataset','model','gate'])['MRR@20'].agg(['mean','std','count']).to_string(),flush=True)

def load_expert(out, a, n, stats, name, device):
    model=p3.make(n,a,name,stats).to(device);model.load_state_dict(torch.load(out/'checkpoints'/f'{name}.pt',map_location=device,weights_only=True));return model.eval().requires_grad_(False)

@torch.no_grad()
def benchmark(out, dest, dataset, seed, a, ds, n, stats, device):
    rows=[]; x=ds[2].tensors[0]
    for name in ('NARM','SRGNN','E_NewGate'):
        model=load_expert(out,a,n,stats,name,device); gate=None
        modes=['native']
        if name=='E_NewGate':
            ck=torch.load(out/'candidate.pt',map_location=device,weights_only=True);mean,std=ck['mean'].to(device),ck['std'].to(device);gate=p6.Gate(int(mean.numel()),ck['kind']).to(device);gate.load_state_dict(ck['state']);gate.eval();modes+=['fixed','candidate']
        for mode in modes:
            def forward(xx):
                scores,aux=model(xx)
                if mode=='native':return scores.topk(20,1).indices
                s,t=aux[0].softmax(1),aux[1].softmax(1)
                if mode=='fixed':return (.6*s+.4*t).topk(20,1).indices
                ids,ps,pt,f=p6.features(xx,s,t,model);z=((f-mean)/std).clamp(-10,10);q,_=gate(z,ps,pt,ck['strength']);return ids.gather(1,q.topk(20,1).indices)
            for bs in (1,256):
                xx=x[:bs].to(device);assert len(xx)==bs
                for _ in range(5):forward(xx)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start_mem=torch.cuda.memory_allocated();dur=[]
                for _ in range(30):
                    torch.cuda.synchronize();t0=time.perf_counter();forward(xx);torch.cuda.synchronize();dur.append((time.perf_counter()-t0)*1000)
                params=sum(z.numel() for z in model.parameters());gp=sum(z.numel() for z in gate.parameters()) if mode=='candidate' else 0
                rows.append(dict(dataset=dataset,seed=seed,model=name,gate=mode,batch=bs,params=params+gp,extra_gate_params=gp,transition_bytes=sum(z.numel()*z.element_size() for z in stats) if name=='E_NewGate' else 0,median_batch_ms=float(np.median(dur)),p95_batch_ms=float(np.quantile(dur,.95)),median_ms_per_session=float(np.median(dur)/bs),sessions_per_sec=float(bs*1000/np.median(dur)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_increment_bytes=max(0,torch.cuda.max_memory_allocated()-start_mem),gpu=torch.cuda.get_device_name(0)))
        del model,gate;torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(dest/'complexity.csv',index=False)

def hpo(out,dest,dataset,seed,a,ds,n,stats,device):
    # Fit only the calibration fold; compare configurations on disjoint validation sessions.
    # The previously frozen main-test configuration remains unchanged. This is sensitivity/HPO evidence, not post-hoc retuning.
    model=load_expert(out,a,n,stats,'E_NewGate',device);x,y=(z.numpy() for z in ds[1].tensors)
    perm=np.random.default_rng(4204).permutation(len(x));cal=perm[:len(x)//2];cal=np.random.default_rng(5505).permutation(cal);cut=int(.7*len(cal));fit,dev=cal[:cut],cal[cut:];assert not np.intersect1d(fit,dev).size
    def collect(ix):
        arr=[p6.collect(model,p4.perturb(x,c,4242,n)[ix],y[ix],device) for c in CONDS]
        return tuple(np.concatenate(z) for z in zip(*arr))
    ft,s,t,yy=collect(fit);fd,sd,td,yd=collect(dev);del model;torch.cuda.empty_cache()
    sample=ft[np.random.default_rng(606).choice(len(ft),min(2000,len(ft)),replace=False)].astype(np.float32);mean=torch.tensor(sample.mean((0,1)),device=device);std=torch.tensor(sample.std((0,1)),device=device).clamp_min(.05);del sample
    valid=np.flatnonzero(yy>=0);assert len(valid)>0
    rows=[]
    for lr in (.001,.002,.004):
        for lam in (0.,.05,.1):
            torch.manual_seed(seed);g=p6.Gate(ft.shape[-1],'candidate').to(device);opt=torch.optim.AdamW(g.parameters(),lr=lr,weight_decay=.01);rng=np.random.default_rng(seed);start=time.perf_counter()
            for ep in range(1,11):
                g.train()
                for ix in np.array_split(rng.permutation(valid),max(1,(len(valid)+255)//256)):
                    f=((torch.as_tensor(ft[ix],device=device,dtype=torch.float32)-mean)/std).clamp(-10,10);ps=torch.as_tensor(s[ix],device=device);pt=torch.as_tensor(t[ix],device=device);target=torch.as_tensor(yy[ix],device=device);q,alpha=g(f,ps,pt,1.);loss=F.cross_entropy(q,target)+lam*(alpha-p6.REF).square().mean();opt.zero_grad();loss.backward();opt.step()
                if ep not in (5,10):continue
                g.eval()
                with torch.no_grad():
                    for strength in (.25,.5,1.):
                        ranks=[]
                        for ix in np.array_split(np.arange(len(yd)),max(1,(len(yd)+511)//512)):
                            z=((torch.as_tensor(fd[ix],device=device,dtype=torch.float32)-mean)/std).clamp(-10,10);q,_=g(z,torch.as_tensor(sd[ix],device=device),torch.as_tensor(td[ix],device=device),strength);ranks.append(p6.ranks(q,torch.as_tensor(yd[ix],device=device)).cpu().numpy())
                        rr=p4.rr(np.concatenate(ranks)).reshape(len(CONDS),len(dev));rows.append(dict(dataset=dataset,seed=seed,lr=lr,lambda_reg=lam,epochs=ep,strength=strength,macro_val_mrr20=float(rr.mean()),clean_val_mrr20=float(rr[0].mean()),seconds=time.perf_counter()-start,fit_sessions=len(fit),dev_sessions=len(dev)))
                pd.DataFrame(rows).to_csv(dest/'hpo_partial.csv',index=False)
    df=pd.DataFrame(rows);df['frozen_config']=(df.lr==.002)&(df.lambda_reg==.05)&(df.epochs==10)&(df.strength==1.);df['validation_best']=False;df.loc[df.macro_val_mrr20.idxmax(),'validation_best']=True;df.to_csv(dest/'hpo.csv',index=False);print('HPO COMPLETE',dataset,len(df),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--retailrocket',required=True);ap.add_argument('--diginetica',required=True);ap.add_argument('--root',required=True);ap.add_argument('--report',required=True);ap.add_argument('--previous',default='');ap.add_argument('--backup',default='');ap.add_argument('--skip-hpo',action='store_true');args=ap.parse_args()
    root=Path(args.root);root.mkdir(parents=True,exist_ok=True);report=Path(args.report);report.mkdir(parents=True,exist_ok=True);assert torch.cuda.is_available(),'GPU required';torch.set_num_threads(2);device=torch.device('cuda');write(report/'environment.json',environment());write(report/'plan.json',dict(seeds=list(SEEDS),datasets=['retailrocket','diginetica'],conditions=list(CONDS),metrics=METRICS,expert_config=vars(config(args.retailrocket,42)),gate=dict(lr=.002,regularizer=.05,epochs=10,hidden=24,shortlist=100,strength=1.,reference_weight=.4),note='Exploratory top-6000 protocol; RetailRocket test previously inspected. HPO validation sensitivity does not change frozen test configuration.'))
    jobs=[('diginetica',123),('diginetica',2026),('diginetica',42)]+[('retailrocket',s) for s in SEEDS]
    state=[]
    if args.backup:Path(args.backup).mkdir(parents=True,exist_ok=True)
    def checkpoint():
        summarize(root,report);write(report/'progress.json',state)
        if args.backup:
            b=Path(args.backup);b.mkdir(parents=True,exist_ok=True);shutil.copytree(report,b/'report',dirs_exist_ok=True)
    for dataset,seed in jobs:
        out=root/f'{dataset}_{seed}';dest=report/f'{dataset}_{seed}';dest.mkdir(exist_ok=True);events=getattr(args,dataset);t0=time.perf_counter()
        if not complete(out,dataset,seed):
            print('START',dataset,seed,flush=True);cmd=[sys.executable,'-u',str(Path(__file__).with_name('pilot78.py')),'--dataset',dataset,'--seed',str(seed),'--events',events,'--out',str(out),'--previous',args.previous];subprocess.run(cmd,check=True);assert complete(out,dataset,seed),'incomplete pilot78 artifacts';action='trained_or_resumed'
        else:print('REUSE COMPLETE',dataset,seed,flush=True);action='reused'
        state.append(dict(dataset=dataset,seed=seed,action=action,wall_seconds=time.perf_counter()-t0,status='ranking_complete'));shutil.make_archive(str(out),'zip',out)
        if args.backup:shutil.copy2(str(out)+'.zip',Path(args.backup)/Path(str(out)+'.zip').name)
        checkpoint()
        a,ds,n,data=prepare(dataset,events,seed);assert json.loads((out/'data_report.json').read_text())==data,'Dataset preprocessing mismatch';stats=p3.transitions(ds[0],n,device)
        if not (dest/'complexity.csv').exists():benchmark(out,dest,dataset,seed,a,ds,n,stats,device)
        if seed==42 and not args.skip_hpo and not (dest/'hpo.csv').exists():hpo(out,dest,dataset,seed,a,ds,n,stats,device)
        del ds,stats;torch.cuda.empty_cache();state[-1]['status']='complete';checkpoint();print('CH4 COMPLETE',dataset,seed,flush=True)
    print('CHAPTER4 COMPLETE',len(state),'dataset-seed jobs',flush=True)

if __name__=='__main__':main()
