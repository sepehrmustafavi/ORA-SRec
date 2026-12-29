"""ORA-SRec single-seed controlled pilot. No results are fabricated.
Run: python pilot.py --events /path/events.csv --out results
"""
import argparse, csv, json, os, random, time, hashlib
from pathlib import Path
from collections import Counter
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--events', required=True)
    p.add_argument('--out', default='results')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--dim',type=int,default=64)
    p.add_argument('--maxlen',type=int,default=20)
    p.add_argument('--catalog',type=int,default=6000)
    p.add_argument('--minfreq',type=int,default=5)
    p.add_argument('--train-cap',type=int,default=60000)
    p.add_argument('--eval-cap',type=int,default=4000)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--aux',type=float,default=.2)
    p.add_argument('--temperature',type=float,default=.5)
    p.add_argument('--augment',type=float,default=.30)
    p.add_argument('--models',default='POP,GRU, NARM,SRGNN,CORE_like,Transformer,DeepSets,DSET_like,ORA_fixed,ORA_noaux,ORA_noaug,ORA'.replace(' ',''))
    p.add_argument('--resume',action='store_true')
    return p.parse_args()

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def write_json(path,x):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)); tmp.replace(path)

def prepare(events,a):
    df=pd.read_csv(events,usecols=['timestamp','visitorid','event','itemid'])
    df=df[df.event.eq('view')].copy().sort_values(['visitorid','timestamp'],kind='stable')
    # Session boundaries use 30-minute gaps; discard visitor identifiers after sessionization.
    gap=df.groupby('visitorid',sort=False).timestamp.diff()
    df['sid']=(gap.isna() | gap.gt(30*60*1000)).cumsum()
    q1,q2=np.quantile(df.timestamp,[.8,.9])
    groups=df.groupby('sid',sort=False).agg(start=('timestamp','min'),end=('timestamp','max'),items=('itemid',list))
    groups=groups[groups['items'].map(len)>=2]
    pools=[groups[groups.end<q1],groups[(groups.start>=q1)&(groups.end<q2)],groups[groups.start>=q2]]
    freq=Counter(x for s in pools[0]['items'] for x in s)
    vocab={x:i+2 for i,(x,n) in enumerate([(x,n) for x,n in freq.most_common(a.catalog) if n>=a.minfreq])}
    n=len(vocab)+2
    if n<3: raise ValueError('Empty training catalog')
    rng=np.random.default_rng(a.seed)
    out=[]; report={'cutoffs_ms':[float(q1),float(q2)],'events_view':len(df),'sessions_eligible':len(groups),'sessions_crossing_cutoffs_dropped':int(len(groups)-sum(map(len,pools))), 'catalog':n-2,'splits':{}}
    for split,pool,cap in zip(['train','val','test'],pools,[a.train_cap,a.eval_cap,a.eval_cap]):
        examples=[]; skipped=0; total=0
        for seq in pool['items']:
            seq=[vocab.get(x,1) for x in seq]
            positions=range(1,len(seq)) if split=='train' else [len(seq)-1]
            for j in positions:
                total+=1
                if seq[j]==1: skipped+=1; continue
                prefix=seq[max(0,j-a.maxlen):j]
                examples.append((prefix+[0]*(a.maxlen-len(prefix)),seq[j]))
        eligible=len(examples)
        if eligible>cap:
            ix=rng.choice(eligible,cap,replace=False); examples=[examples[i] for i in ix]
        if not examples: raise ValueError(f'No eligible {split} examples')
        X=np.array([v[0] for v in examples],np.int64); y=np.array([v[1] for v in examples],np.int64)
        out.append(TensorDataset(torch.from_numpy(X),torch.from_numpy(y)))
        report['splits'][split]={'sessions':len(pool),'targets_before_catalog_filter':total,'oov_target_excluded':skipped,'eligible':eligible,'used':len(y),'prefix_oov_rate':float((X==1).sum()/max((X!=0).sum(),1))}
    popularity=torch.zeros(n)
    for k,i in vocab.items(): popularity[i]=freq[k]
    return out,n,popularity,report

def avg(x,m):
    return (x*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1)

def last(x,m):
    return x[torch.arange(x.shape[0],device=x.device),m.sum(1).clamp_min(1)-1]

class Model(nn.Module):
    def __init__(self,n,a,kind):
        super().__init__(); self.kind=kind; d=a.dim
        self.emb=nn.Embedding(n,d,padding_idx=0)
        self.drop=nn.Dropout(a.dropout)
        if kind in ('GRU','NARM','SRGNN'):
            self.gru=nn.GRU(d,d,batch_first=True) if kind!='SRGNN' else nn.GRUCell(d,d)
        if kind in ('NARM','CORE_like'):
            self.att=nn.Sequential(nn.Linear(2*d,d),nn.Tanh(),nn.Linear(d,1))
        if kind=='NARM': self.narm_proj=nn.Linear(2*d,d)
        if kind in ('Transformer','CORE_like','ORA','ORA_fixed','ORA_noaux','ORA_noaug'):
            self.pos=nn.Embedding(a.maxlen,d)
            self.trans=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,2,2*d,a.dropout,batch_first=True,norm_first=True),1,enable_nested_tensor=False)
        if kind in ('DeepSets','DSET_like','ORA','ORA_fixed','ORA_noaux','ORA_noaug'):
            self.phi=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
            self.rho=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        if kind.startswith('ORA') and kind!='ORA_fixed':
            self.gate=nn.Sequential(nn.Linear(3*d+2,d//2),nn.GELU(),nn.Linear(d//2,1))
        if kind=='SRGNN':
            self.edge_in=nn.Linear(d,d,bias=False); self.edge_out=nn.Linear(d,d,bias=False)
            self.graph_readout=nn.Sequential(nn.Linear(2*d,d),nn.Tanh(),nn.Linear(d,1))
            self.graph_proj=nn.Linear(2*d,d)
        self.norm=nn.LayerNorm(d)
    def score(self,h):
        y=self.norm(h) @ self.emb.weight.T / math.sqrt(self.emb.embedding_dim)
        y=y.clone(); y[:,:2]=-1e9
        return y
    def forward(self,x):
        m=x.ne(0); e=self.drop(self.emb(x)); b,L=x.shape
        def seq():
            z=self.trans(e+self.pos(torch.arange(L,device=x.device)),src_key_padding_mask=~m)
            return last(z,m),z
        def aset(): return self.rho(avg(self.phi(e),m))
        k=self.kind
        if k in ('ORA','ORA_fixed','ORA_noaux','ORA_noaug'):
            hs,_=seq(); ht=aset()
            cosine=F.cosine_similarity(e[:,1:],e[:,:-1],dim=-1)
            pair=m[:,1:] & m[:,:-1]
            coherence=(cosine*pair).sum(1)/pair.sum(1).clamp_min(1)
            length=m.sum(1)/L
            alpha=torch.full((b,),.5,device=x.device) if k=='ORA_fixed' else torch.sigmoid(self.gate(torch.cat([hs,ht,(hs-ht).abs(),coherence[:,None],length[:,None]],1)).squeeze(1))
            return self.score(alpha[:,None]*hs+(1-alpha[:,None])*ht),(self.score(hs),self.score(ht),alpha)
        if k in ('DeepSets','DSET_like'): return self.score(aset()),None
        if k in ('Transformer','CORE_like'):
            h,z=seq()
            if k=='CORE_like':
                w=self.att(torch.cat([z,h[:,None,:].expand_as(z)],dim=-1)).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
                # CORE-inspired consistent representation: weight original embeddings.
                h=(e*w[:,:,None]).sum(1)
            return self.score(h),None
        if k in ('GRU','NARM'):
            z,_=self.gru(e); h=last(z,m)
            if k=='NARM':
                w=self.att(torch.cat([z,h[:,None,:].expand_as(z)],dim=-1)).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
                h=self.narm_proj(torch.cat([h,(z*w[:,:,None]).sum(1)],dim=-1))
            return self.score(h),None
        if k=='SRGNN':
            # Session graph on occurrence positions, tied same-item nodes via equal-ID averaging.
            # Simplified gated message passing; explicitly not official SR-GNN replication.
            same=(x[:,:,None]==x[:,None,:]) & m[:,:,None] & m[:,None,:]
            same=same.float()/same.sum(-1,keepdim=True).clamp_min(1)
            h=e
            for _ in range(1):
                prev=torch.cat([torch.zeros_like(h[:,:1]),h[:,:-1]],1)
                nxt=torch.cat([h[:,1:],torch.zeros_like(h[:,:1])],1)
                msg=self.edge_in(prev)+self.edge_out(nxt)*m.roll(-1,1).unsqueeze(-1)
                msg=torch.bmm(same,msg)
                h=self.gru(msg.reshape(-1,h.shape[-1]),h.reshape(-1,h.shape[-1])).reshape_as(h)
                h=torch.bmm(same,h)
            hlast=last(h,m)
            w=self.graph_readout(torch.cat([h,hlast[:,None,:].expand_as(h)],-1)).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
            return self.score(self.graph_proj(torch.cat([hlast,(h*w[:,:,None]).sum(1)],1))),None
        raise ValueError(k)

def corrupt(x,g,mode,rate,n):
    # Random adjacent swaps among observed prefix positions, or replacements of non-last
    # context items. Targets remain untouched. No future information.
    x=x.clone(); b,L=x.shape; lens=x.ne(0).sum(1)
    rand=lambda shape: torch.rand(shape,device=x.device,generator=g)
    if mode=='shuffle':
        for j in range(L-2):
            pick=(lens>j+2)&(rand((b,))<rate)
            v=x[:,j].clone(); x[:,j]=torch.where(pick,x[:,j+1],x[:,j]); x[:,j+1]=torch.where(pick,v,x[:,j+1])
    elif mode=='noise':
        m=(torch.arange(L,device=x.device)[None,:]<lens[:,None]-1)&(rand((b,L))<rate)
        x=torch.where(m,torch.randint(2,n,(b,L),device=x.device,generator=g),x)
    return x

@torch.no_grad()
def evaluate(model,loader,device,n,seed,pop=None,mode='clean',rate=0):
    if model is not None: model.eval()
    g=torch.Generator(device=device).manual_seed(seed)
    sums={f'{m}@{k}':0. for k in (10,20) for m in ('Recall','MRR','NDCG')}
    count=0; alpha=[]; alpha_short=[]; alpha_long=[]; t0=time.perf_counter()
    for x,y in loader:
        x=x.to(device); y=y.to(device)
        if mode!='clean': x=corrupt(x,g,mode,rate,n)
        if model is None: logits=pop.to(device).expand(len(y),-1); aux=None
        else: logits,aux=model(x)
        pred=logits.topk(min(20,n-2),dim=1).indices
        hit=pred.eq(y[:,None]); ranks=torch.arange(1,pred.shape[1]+1,device=device).float()
        for k in (10,20):
            z=hit[:,:k].float(); r=ranks[:k]
            sums[f'Recall@{k}']+=z.sum().item()
            sums[f'MRR@{k}']+=(z/r).sum().item()
            sums[f'NDCG@{k}']+=(z/torch.log2(r+1)).sum().item()
        count+=len(y)
        if aux is not None:
            al=aux[2]; alpha.extend(al.tolist())
            lens=x.ne(0).sum(1); alpha_short.extend(al[lens<=3].tolist()); alpha_long.extend(al[lens>3].tolist())
    if device.type=='cuda': torch.cuda.synchronize()
    out={k:v/count for k,v in sums.items()}
    out.update(n=count,inference_seconds=time.perf_counter()-t0,mean_alpha=float(np.mean(alpha)) if alpha else None,
               alpha_short=float(np.mean(alpha_short)) if alpha_short else None,alpha_long=float(np.mean(alpha_long)) if alpha_long else None)
    return out

def train_one(kind,ds,n,pop,a,device,root):
    seed_all(a.seed)
    # Identical batches and deterministic stress samples for all models.
    train=DataLoader(ds[0],batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
    val=DataLoader(ds[1],batch_size=a.batch); test=DataLoader(ds[2],batch_size=a.batch)
    model=None if kind=='POP' else Model(n,a,kind).to(device)
    params=0 if model is None else sum(p.numel() for p in model.parameters())
    curve=[]; start=time.perf_counter(); best=-1.; best_epoch=0
    if model is not None:
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        g=torch.Generator(device=device).manual_seed(a.seed+14)
        for ep in range(1,a.epochs+1):
            model.train(); losses=[]
            for x,y in train:
                x=x.to(device); y=y.to(device)
                if kind!='ORA_noaug':
                    x_aug=corrupt(x,g,'shuffle',.5,n); choose=torch.rand(x.shape[0],device=device,generator=g)<a.augment
                    x=torch.where(choose[:,None],x_aug,x)
                opt.zero_grad(set_to_none=True)
                logits,aux=model(x); loss=F.cross_entropy(logits,y)
                if aux is not None and kind not in ('ORA_fixed','ORA_noaux'):
                    s,t,alpha=aux
                    ls=F.cross_entropy(s,y,reduction='none'); lt=F.cross_entropy(t,y,reduction='none')
                    # Soft supervision indicates relative predictive utility, not ground-truth order reliability.
                    teacher=torch.sigmoid((lt-ls).detach()/a.temperature)
                    loss=loss+.25*(ls.mean()+lt.mean())+a.aux*F.binary_cross_entropy(alpha.clamp(1e-6,1-1e-6),teacher)
                elif aux is not None:
                    s,t,_=aux; loss=loss+.25*(F.cross_entropy(s,y)+F.cross_entropy(t,y))
                if kind=='DSET_like':
                    # Set reconstruction auxiliary baseline, masks one nonfinal context event if possible.
                    L=x.ne(0).sum(1); rows=L>1
                    if rows.any():
                        masked=x[rows].clone()
                        pos=(torch.rand(len(masked),generator=g,device=device)*(L[rows]-1)).long()
                        rid=torch.arange(len(masked),device=device); target=masked[rid,pos]
                        masked[rid,pos]=1
                        valid=target>=2
                        if valid.any(): loss=loss+.2*F.cross_entropy(model(masked[valid])[0],target[valid])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); losses.append(loss.item())
            vm=evaluate(model,val,device,n,a.seed,pop)
            curve.append({'epoch':ep,'loss':float(np.mean(losses)),**vm})
            print(kind,ep,curve[-1],flush=True)
            if vm['MRR@20']>best:
                best=vm['MRR@20']; best_epoch=ep
                torch.save(model.state_dict(),root/f'{kind}.pt')
            write_json(root/f'{kind}_curve.json',curve)
        model.load_state_dict(torch.load(root/f'{kind}.pt',map_location=device,weights_only=True))
    out={'model':kind,'params':params,'best_epoch':best_epoch,'train_seconds':time.perf_counter()-start,'validation':evaluate(model,val,device,n,a.seed,pop),'tests':{}}
    for mode,rate in [('clean',0),('shuffle',.25),('shuffle',.5),('noise',.1),('noise',.3)]:
        out['tests'][f'{mode}_{rate}']=evaluate(model,test,device,n,a.seed+99,pop,mode,rate)
    write_json(root/f'{kind}.json',out)
    return out

def main():
    a=arguments(); seed_all(a.seed)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu': torch.set_num_threads(min(4,os.cpu_count() or 1))
    ds,n,pop,report=prepare(a.events,a)
    config={k:v for k,v in vars(a).items() if k not in ('resume','out')}
    config.update(device=str(device),torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None)
    if a.resume and (root/'config.json').exists():
        old=json.loads((root/'config.json').read_text())
        if old!=config: raise ValueError('Resume configuration differs; choose new output directory')
    write_json(root/'config.json',config); write_json(root/'data_report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    results=[]
    for kind in a.models.split(','):
        p=root/f'{kind}.json'
        if a.resume and p.exists(): r=json.loads(p.read_text())
        else: r=train_one(kind,ds,n,pop,a,device,root)
        results.append(r); write_json(root/'results.json',results)
        rows=[{'model':z['model'],'params':z['params'],'best_epoch':z['best_epoch'],'train_seconds':z['train_seconds'],'condition':cond,**metrics} for z in results for cond,metrics in z['tests'].items()]
        pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False)
        print('COMPLETED',kind,r['tests']['clean_0'],flush=True)
    print('ALL MODELS COMPLETED',flush=True)

if __name__=='__main__': main()
