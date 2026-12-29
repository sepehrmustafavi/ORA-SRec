"""ORA-SRec pilot 3: controlled architecture ladder, single seed.
Requires pilot.py from commit 50a92382f98f4fcac4209175097cfd6292fcdd83.
No claim of natural noise detection or official baseline reproduction.
"""
import pilot as p
import torch, math, time, json, os, numpy as np, pandas as pd
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from types import SimpleNamespace

BASE=p.Model
LADDER=['A_ORA','B_NARM','C_AttSet','D_Both','E_NewGate','F_Paired','E_NoGateLoss','E_Fixed','Seq_only','Set_only']
MODELS=['SRGNN','NARM','CORE_like','DSET_like','IMAM_like']+LADDER

# Sparse empirical transition evidence from training prefixes/targets only.
def transitions(ds,n,device):
    x,y=ds.tensors
    u=x[:,:-1].flatten(); v=x[:,1:].flatten()
    u=torch.cat((u,p.last(x,x.ne(0)))); v=torch.cat((v,y))
    ok=(u>=2)&(v>=2)
    keys,cnt=torch.unique(u[ok]*n+v[ok],return_counts=True)
    return keys.to(device),cnt.float().to(device)

class Hybrid(nn.Module):
    def __init__(self,n,a,kind,stats):
        super().__init__(); self.n=n; self.kind=kind; d=a.dim
        self.emb=nn.Embedding(n,d,padding_idx=0); self.drop=nn.Dropout(a.dropout)
        self.norm=nn.LayerNorm(d)
        self.seq_new=kind not in ('A_ORA','C_AttSet')
        self.set_new=kind not in ('A_ORA','B_NARM')
        self.newgate=kind in ('E_NewGate','F_Paired','E_NoGateLoss','E_Fixed')
        self.only_seq=kind=='Seq_only'; self.only_set=kind=='Set_only'
        self.register_buffer('keys',stats[0],persistent=False); self.register_buffer('counts',stats[1],persistent=False)
        if not self.only_set:
            if self.seq_new:
                self.gru=nn.GRU(d,d,batch_first=True)
                self.att=nn.Sequential(nn.Linear(2*d,d),nn.Tanh(),nn.Linear(d,1)); self.proj=nn.Linear(2*d,d)
            else:
                self.pos=nn.Embedding(a.maxlen,d)
                self.trans=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,2,2*d,a.dropout,batch_first=True,norm_first=True),1,enable_nested_tensor=False)
        if not self.only_seq:
            self.phi=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
            self.rho=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
            if self.set_new:
                self.set_att=nn.Sequential(nn.Linear(2*d,d),nn.Tanh(),nn.Linear(d,1)); self.set_proj=nn.Linear(2*d,d)
        if not (self.only_seq or self.only_set or kind=='E_Fixed'):
            self.gate=nn.Sequential(nn.Linear(3*d+(8 if self.newgate else 2),d//2),nn.GELU(),nn.Linear(d//2,1))
    def score(self,h):
        s=self.norm(h)@self.emb.weight.T/math.sqrt(self.emb.embedding_dim)
        return s.masked_fill(torch.arange(self.n,device=s.device)[None,:]<2,-1e9)
    def lookup(self,k):
        if len(self.keys)==0: return torch.zeros_like(k,dtype=torch.float)
        i=torch.searchsorted(self.keys,k.contiguous()).clamp(max=len(self.keys)-1)
        return torch.where(self.keys[i]==k,self.counts[i],0.)
    def forward(self,x):
        m=x.ne(0); e=self.drop(self.emb(x)); b,L=x.shape
        if not self.only_set:
            if self.seq_new:
                z,_=self.gru(e); h=p.last(z,m)
                w=self.att(torch.cat((z,h[:,None,:].expand_as(z)),-1)).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
                hs=self.proj(torch.cat((h,(z*w[:,:,None]).sum(1)),1))
            else:
                z=self.trans(e+self.pos(torch.arange(L,device=x.device)),src_key_padding_mask=~m); hs=p.last(z,m)
            s=self.score(hs)
            if self.only_seq:return s,None
        z=self.phi(e); mean=p.avg(z,m)
        if self.set_new:
            w=self.set_att(torch.cat((z,mean[:,None,:].expand_as(z)),-1)).squeeze(-1).masked_fill(~m,-1e9).softmax(1)
            ht=self.rho(self.set_proj(torch.cat((mean,(z*w[:,:,None]).sum(1)),1)))
        else: ht=self.rho(mean)
        t=self.score(ht)
        if self.only_set:return t,None
        pair=m[:,1:]&m[:,:-1]; leng=m.sum(1); co=(F.cosine_similarity(e[:,1:],e[:,:-1],dim=-1)*pair).sum(1)/pair.sum(1).clamp_min(1)
        features=[co,leng/L]
        if self.newgate:
            valid=(x[:,1:]>=2)&(x[:,:-1]>=2)
            f=self.lookup(x[:,:-1]*self.n+x[:,1:]).log1p(); r=self.lookup(x[:,1:]*self.n+x[:,:-1]).log1p()
            meanf=(f*valid).sum(1)/valid.sum(1).clamp_min(1); direction=((f-r)*valid).sum(1)/valid.sum(1).clamp_min(1)
            same=(x[:,:,None]==x[:,None,:])&m[:,:,None]&m[:,None,:]
            repeat=(same.sum(2).gt(1)&m).sum(1)/leng.clamp_min(1)
            unk=x.eq(1).sum(1)/leng.clamp_min(1)
            confs=s.detach().softmax(1).amax(1); conft=t.detach().softmax(1).amax(1)
            features += [meanf,direction,repeat,unk,confs,conft]
        if self.kind=='E_Fixed': alpha=torch.full((b,),.5,device=x.device)
        else: alpha=self.gate(torch.cat([hs,ht,(hs-ht).abs()]+[f[:,None] for f in features],1)).squeeze(1).sigmoid()
        if self.newgate:
            # Probability mixture, rather than mixing hidden vectors.
            q=alpha.clamp(1e-6,1-1e-6)[:,None]
            logits=torch.logaddexp(s.log_softmax(1)+q.log(),t.log_softmax(1)+torch.log1p(-q))
        else: logits=self.score(alpha[:,None]*hs+(1-alpha[:,None])*ht)
        return logits,(s,t,alpha)

class IMAMLike(nn.Module):
    def __init__(self,n,a):
        super().__init__(); d=a.dim; self.emb=nn.Embedding(n,d,padding_idx=0); self.pos=nn.Embedding(a.maxlen,d)
        self.q=nn.Parameter(torch.randn(d)/math.sqrt(d)); self.att=nn.MultiheadAttention(d,2,batch_first=True,dropout=a.dropout); self.norm=nn.LayerNorm(d)
    def forward(self,x):
        m=x.ne(0); c=self.emb(x)+self.pos((m.sum(1)[:,None]-1-torch.arange(x.shape[1],device=x.device)).clamp_min(0))
        w=(c@self.q).masked_fill(~m,-1e9).softmax(1); h=(c*w[:,:,None]).sum(1)
        hp=self.att(h[:,None,:],c,c,key_padding_mask=~m,need_weights=False)[0][:,0]; s=self.norm(h+hp)@self.emb.weight.T/math.sqrt(self.emb.embedding_dim)
        return s.masked_fill(torch.arange(s.shape[1],device=s.device)[None,:]<2,-1e9),None

def make(n,a,k,stats):
    if k=='A_ORA': return BASE(n,a,'ORA') # exact previous architecture
    if k=='IMAM_like': return IMAMLike(n,a)
    if k in LADDER:return Hybrid(n,a,k,stats)
    return BASE(n,a,k)

def loss_parts(model,x,y,a,k):
    s,aux=model(x); loss=F.cross_entropy(s,y)
    if aux is not None:
        ls=F.cross_entropy(aux[0],y,reduction='none'); lt=F.cross_entropy(aux[1],y,reduction='none'); alpha=aux[2]
        loss=loss+.25*(ls.mean()+lt.mean())
        if k not in ('E_NoGateLoss','E_Fixed'):
            q=((lt-ls).detach()/a.temperature).sigmoid()
            loss=loss+a.aux*F.binary_cross_entropy(alpha.clamp(1e-6,1-1e-6),q)
    return loss,aux

@torch.no_grad()
def eval3(model,loader,device,n,seed,mode='clean',rate=0):
    model.eval(); g=torch.Generator(device=device).manual_seed(seed); sums={f'{z}@{k}':0. for z in ('Recall','MRR','NDCG') for k in (10,20)}
    count=changed=positions=eligible=changed_rows=0; al=[]; diff=[]; lengths=[]; mrrs=[]
    for x,y in loader:
        x,y=x.to(device),y.to(device); orig=x
        if mode!='clean':x=p.corrupt(x,g,mode,rate,n)
        mask=orig.ne(0); ch=x.ne(orig)&mask; changed+=int(ch.sum()); positions+=int(mask.sum()); changed_rows+=int(ch.any(1).sum()); eligible+=int((mask.sum(1)>=(3 if mode=='shuffle' else 2)).sum())
        scores,aux=model(x); pred=scores.topk(min(20,n-2),dim=1).indices; hit=pred.eq(y[:,None]); ranks=torch.arange(1,pred.shape[1]+1,device=device).float()
        for k in (10,20):
            z=hit[:,:k].float(); r=ranks[:k]; sums[f'Recall@{k}']+=z.sum().item(); sums[f'MRR@{k}']+=(z/r).sum().item(); sums[f'NDCG@{k}']+=(z/torch.log2(r+1)).sum().item()
        count+=len(y); lengths.extend(mask.sum(1).tolist()); mrrs.extend((hit/ranks).sum(1).tolist())
        if aux is not None:
            al.extend(aux[2].tolist()); diff.extend((F.cross_entropy(aux[1],y,reduction='none')-F.cross_entropy(aux[0],y,reduction='none')).tolist())
    out={k:v/count for k,v in sums.items()}; l=np.array(lengths); rr=np.array(mrrs)
    out.update(n=count,changed_position_fraction=changed/max(positions,1),changed_session_fraction=changed_rows/count,eligible_fraction=eligible/count,MRR_short=float(rr[l<=3].mean()) if (l<=3).any() else None,MRR_long=float(rr[l>3].mean()) if (l>3).any() else None)
    if al:
        aa=np.array(al); dd=np.array(diff); out.update(mean_alpha=float(aa.mean()),std_alpha=float(aa.std()),gate_utility_corr=float(np.corrcoef(aa,dd)[0,1]) if aa.std()>1e-8 and dd.std()>1e-8 else None)
    return out

def run_one(k,ds,n,a,device,stats,root):
    p.seed_all(a.seed); model=make(n,a,k,stats).to(device); train=DataLoader(ds[0],batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed)); val=DataLoader(ds[1],batch_size=a.batch); test=DataLoader(ds[2],batch_size=a.batch)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); g=torch.Generator(device=device).manual_seed(a.seed+14); best=-1.; curve=[]; start=time.perf_counter()
    for ep in range(1,a.epochs+1):
        model.train(); losses=[]
        for x,y in train:
            x,y=x.to(device),y.to(device); aug=p.corrupt(x,g,'shuffle',.5,n); choose=torch.rand(x.shape[0],device=device,generator=g)<a.augment; obs=torch.where(choose[:,None],aug,x)
            opt.zero_grad(set_to_none=True); loss,aux=loss_parts(model,obs,y,a,k)
            if k=='DSET_like':
                l=obs.ne(0).sum(1); rows=l>1
                if rows.any():
                    masked=obs[rows].clone(); pos=(torch.rand(len(masked),generator=g,device=device)*(l[rows]-1)).long(); ids=torch.arange(len(masked),device=device); target=masked[ids,pos]; masked[ids,pos]=1; valid=target>=2
                    if valid.any():loss=loss+.2*F.cross_entropy(model(masked[valid])[0],target[valid])
            if k=='F_Paired':
                # Counterfactual supervision on examples with an actual order change.
                rows=choose & aug.ne(x).any(1)
                if rows.any():
                    clean_loss,ac=loss_parts(model,x[rows],y[rows],a,k); yc=y[rows]; sc,tc,alpha_c=ac; sa,ta,alpha_a=(v[rows] for v in aux)
                    dc=(F.cross_entropy(tc,yc,reduction='none')-F.cross_entropy(sc,yc,reduction='none')).detach(); da=(F.cross_entropy(ta,yc,reduction='none')-F.cross_entropy(sa,yc,reduction='none')).detach(); target=((da-dc)/a.temperature).sigmoid()
                    delta=torch.logit(alpha_a.clamp(1e-5,1-1e-5))-torch.logit(alpha_c.clamp(1e-5,1-1e-5))
                    loss=loss+.25*clean_loss+a.aux*F.binary_cross_entropy_with_logits(delta,target)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); losses.append(loss.item())
        vm=eval3(model,val,device,n,a.seed); curve.append(dict(epoch=ep,loss=float(np.mean(losses)),**vm)); print(k,ep,'val MRR20',round(vm['MRR@20'],5),flush=True); p.write_json(root/f'{k}_curve.json',curve)
        if vm['MRR@20']>best:best=vm['MRR@20']; best_epoch=ep; torch.save(model.state_dict(),root/f'{k}.pt')
    model.load_state_dict(torch.load(root/f'{k}.pt',map_location=device,weights_only=True)); result=dict(model=k,params=sum(v.numel() for v in model.parameters()),train_seconds=time.perf_counter()-start,best_epoch=best_epoch,validation=eval3(model,val,device,n,a.seed),tests={})
    for mode,r in [('clean',0)]+[(m,r) for m in ['shuffle','noise'] for r in [.1,.2,.3]]+ [('shuffle',.25),('shuffle',.5)]:result['tests'][f'{mode}_{r}']=eval3(model,test,device,n,a.seed+99,mode,r)
    p.write_json(root/f'{k}.json',result); return result

def smoke():
    a=SimpleNamespace(dim=16,maxlen=5,dropout=.1,temperature=.5,aux=.2); x=torch.tensor([[2,3,4,0,0],[4,2,3,5,0],[3,0,0,0,0]]); y=torch.tensor([5,6,2]); ds=TensorDataset(x,y); stats=transitions(ds,30,torch.device('cpu'))
    for k in MODELS:
        m=make(30,a,k,stats); loss,_=loss_parts(m,x,y,a,k); assert torch.isfinite(loss),k; loss.backward()
    m=make(30,a,'Set_only',stats).eval(); z=x.clone(); z[0,:3]=x[0,:3].flip(0); z[1,:4]=x[1,:4].flip(0); torch.testing.assert_close(m(x)[0],m(z)[0],atol=1e-5,rtol=1e-5); print('SMOKE PASS',len(MODELS),flush=True)

def main():
    a=p.arguments(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); assert device.type=='cuda','GPU required for pilot'; smoke(); p.seed_all(a.seed)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); ds,n,pop,report=p.prepare(a.events,a); stats=transitions(ds[0],n,device)
    config={k:v for k,v in vars(a).items() if k not in ('resume','out')}; config.update(gpu=torch.cuda.get_device_name(0),protocol='v3-matched-catalog',torch_version=str(torch.__version__))
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())==config,'Config mismatch'
    p.write_json(root/'config.json',config); p.write_json(root/'data_report.json',report); print(json.dumps(report),flush=True); results=[]
    for k in a.models.split(','):
        path=root/f'{k}.json'; r=json.loads(path.read_text()) if a.resume and path.exists() else run_one(k,ds,n,a,device,stats,root); results.append(r); p.write_json(root/'results.json',results)
        rows=[dict(model=z['model'],params=z['params'],train_seconds=z['train_seconds'],condition=c,**v) for z in results for c,v in z['tests'].items()]; pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False); print('COMPLETED',k,r['tests']['clean_0'],flush=True)
    print('ALL PILOT 3 MODELS COMPLETED',flush=True)

if __name__=='__main__':main()
