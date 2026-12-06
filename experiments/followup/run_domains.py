"""Stage-specific stress tests; no claim of continuous-theory guarantees.

C2 uses the existing edge-g joint estimate and a unique minimum-TV selector,
conditional on the correct target. It is not the bootstrap-gated full pipeline.
"""
from common import *
from module2_end_to_end import build_teleop
from ctf_intervention import query_ctf
from ctf_intervention import regime_graph
from soft_policy import find_replay_policy_context
from scipy.stats import norm

def categorical_tables(d, model_seed):
    rng=np.random.default_rng([SEED,4,d,model_seed])
    pz=.3/d+.7*rng.dirichlet(np.ones(d)*3)
    px=.35*rng.dirichlet(np.ones(d)*3,size=d)+.65*np.eye(d)
    pw=np.empty((d,d,d));py=np.empty((d,d,d,d)); yy=np.arange(d)/(d-1)
    for z,x in product(range(d),repeat=2):
        pw[z,x]=.45*rng.dirichlet(np.ones(d)*3);pw[z,x,(z+x)%d]+=.55
        for w in range(d):
            center=.1+.35*x/(d-1)+.35*w/(d-1)+.1*z/(d-1)
            weights=np.exp(-8*(yy-center)**2+rng.normal(0,.15,d));py[z,x,w]=weights/weights.sum()
    return pz,px,pw,py

def categorical(models=10,repeats=20):
    order=('Z','X','W','Y');graph=tabular_graph();parents=parents_from_graph(graph,order)
    compiled=CompiledC1(graph,order,(('X','W'),));rows=[]
    for d in (2,4,8):
        for model in range(models):
            pz,px,pw,py=categorical_tables(d,model)
            natural=table_joint(pz,px,pw,py);expertlaw=table_joint(pz,px,pw,py,d-1)
            rewards=np.arange(d)/(d-1);expert=float(margin(expertlaw,(3,)).dot(rewards))
            pymean=py@rewards
            kernels=[pz[:,None]*np.sum(pw[:,a,None,:]*pymean,axis=-1) for a in range(d)]
            for n in (500,2000,10000):
                for trial in range(repeats):
                    rng=np.random.default_rng([SEED,5,d,model,n,trial])
                    nat=draw_counts(natural,n,rng);reg=draw_counts(expertlaw,n,rng)
                    start=time.perf_counter();ehat,p,status=compiled.estimate(reg)
                    c1_seconds=time.perf_counter()-start
                    start=time.perf_counter();ahat,distances=recover_value(nat,reg,parents,(1,2));seconds=time.perf_counter()-start
                    pi=conditional(reg,1,(0,));gap=abs(float(np.sum(kernels[ahat]*pi))-expert) if ahat is not None else None
                    rows.append(dict(domain=d,model=model,n=n,trial=trial,joint_cells=d**4,value_candidates=d,
                        c1_correct=int(ehat==frozenset({('X','W')})),c1_false_commit=int(ehat is not None and ehat!=frozenset({('X','W')})),
                        c1_abstain=int(ehat is None),c1_status=status,c2_correct_given_target=int(ahat==d-1),
                        selected_value=ahat,c2_min_tv=min(distances),policy_gap_given_target=gap,
                        c1_seconds=c1_seconds,c2_seconds=seconds,**compiled.errors(p,expertlaw)))
        write_csv('categorical_trials',rows);print('categorical domain',d,'complete',flush=True)
    summary=aggregate(rows,['domain','n'],binary=['c1_correct','c1_false_commit','c1_abstain','c2_correct_given_target'],
                      means=['policy_gap_given_target','c1_seconds','c2_seconds'])
    # Between-model standard errors, rather than pretending 200 trials are
    # 200 independent environments.
    for r in summary:
        rr=[t for t in rows if t['domain']==r['domain'] and t['n']==r['n']]
        for key in ('c1_correct','c2_correct_given_target','policy_gap_given_target'):
            vals=[np.mean([t[key] for t in rr if t['model']==m and t[key] is not None]) for m in range(models)]
            r[key+'_between_model_se']=float(np.std(vals,ddof=1)/np.sqrt(models))
        r['models']=models;r['repeats_per_model']=repeats
    write_csv('categorical_summary',summary)

def misspec(trials=200):
    scm=build_teleop();order=('Z','X','W','Y');domains={v:(0,1) for v in order}
    natural=tensor(query_ctf(scm,order),order,domains)
    expertlaw=tensor(query_ctf(scm,order,ctf_intervention={('X','W'):1}),order,domains)
    expert=float(margin(expertlaw,(3,))[1]);kernels=[policy_reward_kernel(scm,('Z',),{('X','W'):a}) for a in (0,1)]
    context_kernels={(context,a):policy_reward_kernel(scm,context,{('X','W'):a}) for context in ((),('Z',)) for a in (0,1)}
    edges=set(scm.G.edges)
    variants={'correct_graph':edges,'delete_ZW':edges-{('Z','W')},'delete_ZY':edges-{('Z','Y')},
              'delete_XY':edges-{('X','Y')},'reverse_ZX':(edges-{('Z','X')})|{('X','Z')},
              'reverse_WY':(edges-{('W','Y')})|{('Y','W')}}
    rows=[]
    for name,assumed in variants.items():
        graph=CausalDiagram(order,directed_edges=sorted(assumed));parents=parents_from_graph(graph,order)
        compiled=CompiledC1(graph,order,(('X','W'),))
        # Respect the input graph's admissibility check while keeping actual
        # available predecision observations fixed to Z. Wrong graph directions
        # can lead to a policy that is admissible only in the assumed graph.
        available={'Z'}-regime_graph(graph,[('X','W')]).de('X')
        context=find_replay_policy_context(graph,[('X','W')],'X','Y',candidate_Z=available,observed=order)
        context=None if context is None else tuple(sorted(context))
        for n in (1000,5000,20000):
            for trial in range(trials):
                # Identical datasets across all graph assumptions.
                rng=np.random.default_rng([SEED,6,n,trial]);nat=draw_counts(natural,n,rng);reg=draw_counts(expertlaw,n,rng)
                ehat,p,status=compiled.estimate(reg);ahat,distances=recover_value(nat,reg,parents,(1,2))
                pi=conditional(reg,1,(0,))
                assumed_gap=None
                if ahat is not None and context is not None:
                    assumed_pi=conditional(reg,1,tuple(order.index(v) for v in context))
                    assumed_gap=abs(float(np.sum(context_kernels[(context,ahat)]*assumed_pi))-expert)
                rows.append(dict(graph=name,n=n,trial=trial,c1_correct=int(ehat==frozenset({('X','W')})),
                    c1_false_commit=int(ehat is not None and ehat!=frozenset({('X','W')})),c1_abstain=int(ehat is None),
                    c1_status=status,c2_correct_given_target=int(ahat==1),selected_value=ahat,min_fit_tv=min(distances),
                    fixed_Z_policy_gap_given_target=abs(float(np.sum(kernels[ahat]*pi))-expert) if ahat is not None else None,
                    assumed_graph_c3_context='|'.join(context) if context is not None else 'UNRESOLVED',
                    assumed_graph_c3_gap_given_target=assumed_gap))
        print('graph misspecification',name,'complete',flush=True);write_csv('misspecification_trials',rows)
    write_csv('misspecification_summary',aggregate(rows,['graph','n'],
        binary=['c1_correct','c1_false_commit','c1_abstain','c2_correct_given_target'],
        means=['min_fit_tv','fixed_Z_policy_gap_given_target','assumed_graph_c3_gap_given_target']))

def continuous(trials=200):
    order=('Z','X','W','Y');graph=tabular_graph();parents=parents_from_graph(graph,order)
    compiled=CompiledC1(graph,order,(('X','W'),));rows=[]
    # Continuous SCM: Z=N(0,1), X=.8Z+Ux, W=.7X+.4Z+Uw,
    # Y=.5X+.8W+.3Z+Uy. All noises independent standard normal.
    # Expert overrides X->W with 1; E[Y]=.56. Every grid includes 1.
    for bins in (3,5,9):
        centers=np.linspace(-3,5,bins);boundaries=(centers[:-1]+centers[1:])/2
        pz=np.diff(norm.cdf(np.r_[-np.inf,boundaries,np.inf]))
        true_index=int(np.flatnonzero(np.isclose(centers,1))[0])
        for n in (500,2000,10000):
            for trial in range(trials):
                rng=np.random.default_rng([SEED,7,n,trial]) # paired raw data across bin counts
                datasets=[]
                for expert in (False,True):
                    z,ux,uw,uy=rng.normal(size=(4,n));x=.8*z+ux
                    w=.7*(np.ones(n) if expert else x)+.4*z+uw;y=.5*x+.8*w+.3*z+uy
                    coded=np.digitize(np.column_stack((z,x,w,y)),boundaries)
                    datasets.append(np.bincount(np.ravel_multi_index(coded.T,(bins,)*4),minlength=bins**4).reshape((bins,)*4))
                nat,reg=datasets;ehat,p,status=compiled.estimate(reg)
                ahat,distances=recover_value(nat,reg,parents,(1,2))
                pi=conditional(reg,1,(0,));policy_mean_x=float(pz@(pi@centers))
                # Score on the original continuous SCM, not its discretized fit.
                deployed_mean=.5*policy_mean_x+.56*centers[ahat] if ahat is not None else None
                rows.append(dict(bins=bins,n=n,trial=trial,c1_correct=int(ehat==frozenset({('X','W')})),
                    c1_false_commit=int(ehat is not None and ehat!=frozenset({('X','W')})),c1_abstain=int(ehat is None),
                    c1_status=status,c2_correct_given_target=int(ahat==true_index),
                    selected_value=float(centers[ahat]) if ahat is not None else None,
                    policy_gap_given_target=abs(deployed_mean-.56) if deployed_mean is not None else None,
                    direct_binned_policy_gap=abs(1.06*policy_mean_x-.56),min_fit_tv=min(distances)))
        write_csv('continuous_trials',rows);print('continuous bins',bins,'complete',flush=True)
    write_csv('continuous_summary',aggregate(rows,['bins','n'],
        binary=['c1_correct','c1_false_commit','c1_abstain','c2_correct_given_target'],
        means=['policy_gap_given_target','direct_binned_policy_gap','min_fit_tv']))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['all','categorical','misspec','continuous'],default='all');p.add_argument('--trials',type=int,default=200);a=p.parse_args()
    if a.part in ('all','categorical'):categorical()
    if a.part in ('all','misspec'):misspec(a.trials)
    if a.part in ('all','continuous'):continuous(a.trials)
