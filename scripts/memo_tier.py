import sys,json,os,numpy as np,pandas as pd
OUT={}
def run(P,sp,names,key='main'):
    res=OUT.setdefault(key,{})
    L=lambda n:(pd.read_csv(f'{P}/{n}.meta.csv').class_id.to_numpy(), (lambda e:e/np.linalg.norm(e,axis=1,keepdims=True))(np.load(f'{P}/{n}__ssl_s0.emb.npy').astype(np.float32)))
    tier=pd.read_csv(sp).set_index('class_id').tier_v1
    yt,et=L('real_train'); idx={c:np.where(yt==c)[0] for c in tier.index}
    D={}
    for n in names:
        y,e=L(n); d=np.full(len(y),np.nan); nn=np.full(len(y),-1); div={}
        for c in np.unique(y):
            m=np.where(y==c)[0]
            if len(idx[c])==0: continue
            S=e[m]@et[idx[c]].T; d[m]=1-S.max(1); nn[m]=idx[c][S.argmax(1)]
            if len(m)>=5:
                G=e[m]@e[m].T; div[c]=1-(G.sum()-len(m))/(len(m)*(len(m)-1))
        D[n]=(tier.reindex(y).to_numpy(),d,div,y,nn)
    rt,rd=D['real_validation'][:2]
    for t in ['T1','T2','T3','T4']:
        r=rd[rt==t]; q1,q5=np.nanpercentile(r,[1,5])
        print(f'{t}: real val own-class NN median {np.nanmedian(r):.4f} p5 {q5:.4f}')
        res.setdefault('real_validation',{})[t]={'median':float(np.nanmedian(r)),'diversity':float(np.mean([v for c,v in D[names[0]][2].items() if tier[c]==t]))}
        for n in names[1:]:
            tt,d,div,y,nn=D[n]; x=d[tt==t]
            dv=np.mean([v for c,v in div.items() if tier[c]==t])
            u=np.mean([len(np.unique(nn[y==c]))/(y==c).sum() for c in np.unique(y) if tier[c]==t])
            res.setdefault(n,{})[t]={'median':float(np.nanmedian(x)),'share_p1':float(np.mean(x<q1)),'share_p5':float(np.mean(x<q5)),'diversity':float(dv),'distinct_nn':float(u)}
            print(f'   {n:28s} median {np.nanmedian(x):.4f}  share<real p1 {np.mean(x<q1):.4f} <real p5 {np.mean(x<q5):.4f}  within-class diversity {dv:.4f}  distinct NN share {u:.2f}')
print('== INSECTSET'); run('results/v2/per_sample','data/v2/species.csv',['real_validation','syn_otcfm_s0_k0','syn_diffusion_s0_k0','syn_x2_diffusion_s0_k0','syn_long_diffusion_s0_k0','syn_long_diffusion_s1_k0','syn_long_diffusion_s2_k0','syn_bala05_diffusion_s0_k0','syn_bala05_diffusion_s1_k0','syn_bala05_diffusion_s2_k0','syn_bala0_diffusion_s0_k0','syn_bala0_diffusion_s1_k0','syn_bala0_diffusion_s2_k0'])
print('== ECO'); run('results/h_eco/per_sample','data/h_eco/species.csv',['real_validation','syn_diffusion_s0_k0','syn_diffusion_s1_k0'],key='h')
os.makedirs('results/v2/analysis',exist_ok=True); json.dump(OUT,open('results/v2/analysis/memo_tier.json','w'),indent=1)
