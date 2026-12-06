"""Independent numerical checks for all accelerated experiment primitives."""
from common import *
from diagnostic import _g2_statistic, diagnose_or_abstain, oracle_from_samples
from regime_recovery import edge_g_formula_distribution
from module2_end_to_end import POINT_CASES, build_teleop
from module2_driving import build_driving, ORDER, EDGE, cpt_from_counts, finite_sample_run
from ctf_intervention import query_ctf, sample_ctf
from soft_policy import Policy, query_with_policy
from run_calibration import cases
from run_existing import driving_value

def main():
    rng=np.random.default_rng(SEED)
    errors=[]
    for shape in ((2,2,2,2),(3,4,2,3),(8,8,2,2)):
        for n in (5,100,1000):
            data=np.column_stack([rng.integers(d,size=n) for d in shape])
            counts=np.bincount(np.ravel_multi_index(data.T,shape),minlength=np.prod(shape)).reshape(shape)
            for cond in ((),(2,),(2,3)):
                p,df,s=g2(counts,0,1,cond)
                orig_s,orig_df=_g2_statistic(data,0,1,list(cond),{i:tuple(range(d)) for i,d in enumerate(shape)})
                errors.append(abs(s-orig_s));assert abs(s-orig_s)<1e-9 and df==orig_df
    print('G2 count/data equivalence: 27 checks, max statistic error',max(errors))
    for case in POINT_CASES:
        scm=case.builder();order=case.observed;shape=(2,)*len(order)
        compiled=CompiledC1(scm.G,order,case.candidates)
        for n in (10,200,1000):
            # Deliberately include inconsistent/sparse distributions, not just
            # faithful examples on which the answer is already known.
            data=rng.integers(0,2,size=(n,len(order)))
            counts=np.bincount(np.ravel_multi_index(data.T,shape),minlength=2**len(order)).reshape(shape)
            answer,p,status=compiled.estimate(counts)
            oracle=oracle_from_samples(data,list(order),{v:(0,1) for v in order},alpha=.05/len(compiled.basis))
            original=diagnose_or_abstain(scm.G,order,case.candidates,oracle)
            assert original['E_hat']==answer
            assert (status=='untestable')==(original['status']=='ci_untestable')
    print('Compiled C1 agrees with unchanged diagnose(): 9 cases')
    for case in POINT_CASES:
        scm=case.builder();order=case.observed;domains={v:(0,1) for v in order}
        law=tensor(query_ctf(scm,order,ctf_intervention=case.truth),order,domains)
        compiled=CompiledC1(scm.G,order,case.candidates)
        for n in (500,10000):
            assignments=np.array(list(product((0,1),repeat=len(order))))
            data=assignments[rng.choice(len(assignments),size=n,p=law.ravel())]
            counts=np.bincount(np.ravel_multi_index(data.T,law.shape),minlength=law.size).reshape(law.shape)
            answer,p,status=compiled.estimate(counts)
            oracle=oracle_from_samples(data,list(order),domains,alpha=.05/len(compiled.basis))
            original=diagnose_or_abstain(scm.G,order,case.candidates,oracle)
            assert original['E_hat']==answer
    print('Compiled C1 also matches original on 6 actual regime samples')
    graph=tabular_graph();order=('Z','X','W','Y');parents=parents_from_graph(graph,order)
    for shape in ((2,2,2,2),(2,4,3,2),(3,3,3,3)):
        counts=rng.integers(0,100,size=shape)
        mass=counts+.5;mass/=mass.sum()
        dist=dict(zip(product(*[range(d) for d in shape]),mass.ravel()))
        domains={v:tuple(range(d)) for v,d in zip(order,shape)}
        for a in range(shape[1]):
            orig=edge_g_formula_distribution(graph,dist,order,domains,{('X','W'):a})
            fast=edge_g_from_counts(counts,parents,{(1,2):a})
            expected=tensor(orig,order,domains)
            assert np.max(abs(fast-expected))<1e-12
    print('Vectorized C2 equals original edge g-formula: 9 candidates')
    scm=build_driving();context=('R','T');shape=(2,)*len(ORDER)
    law=tensor(query_ctf(scm,ORDER),ORDER,{v:(0,1) for v in ORDER})
    data=np.array(list(product((0,1),repeat=len(ORDER))))[rng.choice(256,size=300,p=law.ravel())]
    counts=np.bincount(np.ravel_multi_index(data.T,shape),minlength=256).reshape(shape)
    ours=conditional(counts,4,(0,1));orig=cpt_from_counts(data,'X',context)
    assert all(abs(ours[z+(x,)]-orig.cpt[z][x])<1e-12 for z in product((0,1),repeat=2) for x in (0,1))
    for a in (None,0,1):
        override=None if a is None else {EDGE:a}
        kernel=policy_reward_kernel(scm,context,override)
        fast=float(np.sum(kernel*ours))
        slow=query_with_policy(scm,('Y',),ctf_intervention=override,policies=[orig])[(1,)]
        assert abs(fast-slow)<1e-12
    print('Driving policy estimation and exact reward-kernel score agree')
    exp_law=tensor(query_ctf(scm,ORDER,ctf_intervention={EDGE:1}),ORDER,{v:(0,1) for v in ORDER})
    expert=float(margin(exp_law,(7,))[1])
    ks={a:policy_reward_kernel(scm,context,{EDGE:a}) for a in (0,1)}
    for n in (2000,20000):
        prior=finite_sample_run(scm,4,n,987654,expert)
        gaps=[];hits=0
        for t in range(4):
            r=np.random.default_rng([987654,t])
            natural=sample_ctf(scm,n,user_order=ORDER,rng=r).astype(int)
            regime=sample_ctf(scm,n,ctf_intervention={EDGE:1},user_order=ORDER,rng=r).astype(int)
            nc=np.bincount(np.ravel_multi_index(natural.T,shape),minlength=256).reshape(shape)
            rc=np.bincount(np.ravel_multi_index(regime.T,shape),minlength=256).reshape(shape)
            p0,df0,_=g2(rc,2,5);p1,df1,_=g2(rc,4,7,(0,1))
            deploy=bool(df0 and df1 and p0>=.025 and p1<.025)
            a,_=driving_value(nc,rc)
            if deploy and a is not None:
                hits+=int(a==1)
                gaps.append(abs(float(np.sum(ks[a]*conditional(rc,4,(0,1))))-expert))
        assert prior['deployment_count']==len(gaps)
        assert prior['c1_c2_success_rate']==hits/4
        if gaps: assert abs(prior['deployed_reward_gap_mean']-np.mean(gaps))<1e-12
    print('Full driving estimator agrees on 8 identical original sample draws')
    for name,delta,laws,kernels in cases():
        for law,k in zip(laws,kernels):
            observed=margin(law,(0,1,2));pi=margin(observed,(0,1));pi/=pi.sum(axis=-1,keepdims=True)
            reward=margin(law,(3,))[1]
            assert abs(float(np.sum(k*pi))-reward)<1e-12
    print('Calibration population regime/policy preservation: 11 cases')
    print('ALL AUDITS PASSED')

if __name__=='__main__':main()
