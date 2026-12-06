"""Fresh seeded finite-sample CI, driving baselines, and sensor-noise runs."""
from common import *
from module2_driving import build_driving, ORDER, EDGE, INJECTED, unique_driving_value
from module2_end_to_end import POINT_CASES
from ctf_intervention import query_ctf
from soft_policy import find_regime_pi_backdoor

def driving_value(natural, regime):
    # Exactly the original driving estimator: conditional .5 pseudo-counts,
    # TV weighted by the expert sample's (R,P) frequencies.
    n = margin(natural,(4,0,3,5)).astype(float)+0.5
    n /= n.sum(axis=-1,keepdims=True)
    r = margin(regime,(0,3,5)).astype(float)+0.5
    r /= r.sum(axis=-1,keepdims=True)
    weight=margin(regime,(0,3))/regime.sum()
    tv=0.5*(np.abs(n-r[None,...]).sum(axis=-1)*weight[None,...]).sum(axis=(1,2))
    return unique_driving_value(tv)

def driving(trials=200):
    scm=build_driving(); domains={v:scm.D[v] for v in ORDER}
    natural=tensor(query_ctf(scm,ORDER),ORDER,domains)
    expertlaw=tensor(query_ctf(scm,ORDER,ctf_intervention={EDGE:INJECTED}),ORDER,domains)
    expert=float(margin(expertlaw,(7,))[1])
    direct_context=tuple(sorted(find_regime_pi_backdoor(scm.G,[], 'X','Y',candidate_Z=('R','T','V','P'),observed=ORDER)))
    replay_context=('R','T'); bc_context=('R','T','V','P')
    contexts={'direct':direct_context,'replay':replay_context,'bc':bc_context}
    kernels={'direct':policy_reward_kernel(scm,direct_context), 'bc':policy_reward_kernel(scm,bc_context),
             'replay0':policy_reward_kernel(scm,replay_context,{EDGE:0}),
             'replay1':policy_reward_kernel(scm,replay_context,{EDGE:1})}
    configs=[(n,0.0) for n in (1000,5000,20000)]+[(n,q) for n in (5000,20000) for q in (.01,.05,.10,.20)]
    rows=[]
    for n,q in configs:
        observed_nat=flip_law(natural,q); observed_exp=flip_law(expertlaw,q)
        null_true=independent(observed_exp,2,5,())
        residual_null=independent(observed_exp,4,7,(0,1))
        for trial in range(trials):
            rng=np.random.default_rng([SEED,1,n,int(q*1000),trial])
            nat=draw_counts(observed_nat,n,rng);reg=draw_counts(observed_exp,n,rng)
            p0,df0,_=g2(reg,2,5);p1,df1,_=g2(reg,4,7,(0,1))
            testable=bool(df0 and df1); deploy=bool(testable and p0>=.025 and p1<.025)
            ahat,margin_tv=driving_value(nat,reg)
            tie=ahat is None
            deploy=deploy and not tie
            pols={key:conditional(reg,4,tuple(ORDER.index(z) for z in context)) for key,context in contexts.items()}
            reward={key:float(np.sum(kernels[key]*pols[key])) for key in ('bc','direct')}
            replay_reward=None if tie else float(np.sum(kernels['replay'+str(ahat)]*pols['replay']))
            # A separate, explicitly stated extension deploys the direct
            # pi-backdoor comparator on C1 abstentions; no free failure reward.
            fallback_reward=replay_reward if deploy else reward['direct']
            sensed={key:flip_law(pol,q,range(pol.ndim-1)) for key,pol in pols.items()}
            sensed_direct=float(np.sum(kernels['direct']*sensed['direct']))
            sensed_replay=None if tie else float(np.sum(kernels['replay'+str(ahat)]*sensed['replay']))
            rows.append(dict(n=n,noise=q,trial=trial,expert_reward=expert,direct_context='|'.join(direct_context),
                robust_population_null=int(null_true),residual_population_null=int(residual_null),
                robust_p=p0,residual_p=p1,untestable=int(not testable),
                type_i=int(p0<.025) if null_true and df0 else None,
                type_ii=int(p1>=.025) if not residual_null and df1 else None,
                deploy=int(deploy),value_correct=int(ahat==INJECTED),value_tie=int(tie),c2_tv_margin=margin_tv,
                selected_wrong=int(deploy and ahat!=INJECTED),
                replay_gap=abs(replay_reward-expert) if deploy else None,
                direct_gap=abs(reward['direct']-expert),bc_gap=abs(reward['bc']-expert),
                direct_gap_on_deployed=abs(reward['direct']-expert) if deploy else None,
                paired_improvement_on_deployed=(abs(reward['direct']-expert)-abs(replay_reward-expert)) if deploy else None,
                direct_fallback_gap=abs(fallback_reward-expert),
                sensed_replay_gap=abs(sensed_replay-expert) if deploy else None,
                sensed_direct_gap=abs(sensed_direct-expert),
                sensed_direct_fallback_gap=abs((sensed_replay if deploy else sensed_direct)-expert)))
        print(f'driving n={n}, noise={q}: {sum(r["deploy"] for r in rows[-trials:])}/{trials} deployed',flush=True)
        write_csv('driving_trials',rows)
    summary=aggregate(rows,['n','noise'],binary=['type_i','type_ii','deploy','selected_wrong','untestable','value_tie'],
        means=['replay_gap','direct_gap','bc_gap','direct_gap_on_deployed','paired_improvement_on_deployed','direct_fallback_gap',
               'sensed_replay_gap','sensed_direct_gap','sensed_direct_fallback_gap'])
    write_csv('driving_summary',summary)

def ci_points(trials=200):
    rows=[]
    for case_no,case in enumerate(POINT_CASES):
        scm=case.builder(); domains={v:scm.D[v] for v in case.observed}
        population=tensor(query_ctf(scm,case.observed,ctf_intervention=case.truth),case.observed,domains)
        compiled=CompiledC1(scm.G,case.observed,case.candidates)
        for n in (500,2000,10000):
            for trial in range(trials):
                rng=np.random.default_rng([SEED,2,case_no,n,trial])
                counts=draw_counts(population,n,rng)
                estimate,p,status=compiled.estimate(counts)
                rows.append(dict(case=case.name,n=n,trial=trial,correct=int(estimate==frozenset(case.truth)),
                    false_commit=int(estimate is not None and estimate!=frozenset(case.truth)),
                    abstain=int(estimate is None),status=status,**compiled.errors(p,population)))
            print(f'CI {case.name}, n={n} complete',flush=True)
            write_csv('ci_point_trials',rows)
    out=aggregate(rows,['case','n'],binary=['correct','false_commit','abstain','family_type_i'],means=['untestable_tests'])
    for row in out:
        subset=[r for r in rows if r['case']==row['case'] and r['n']==row['n']]
        for kind,den in [('type_i','null_testable'),('type_ii','alternative_testable')]:
            row[kind+'_pooled_rate']=sum(r[kind+'_count'] for r in subset)/max(1,sum(r[den] for r in subset))
            # Test statements within a trial are dependent; use trial as the
            # uncertainty unit, not a binomial CI over all statements.
            vals=[r[kind+'_count']/r[den] for r in subset if r[den]]
            row[kind+'_trial_mean']=float(np.mean(vals))
            row[kind+'_trial_se']=float(np.std(vals,ddof=1)/np.sqrt(len(vals)))
    write_csv('ci_point_summary',out)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=200);p.add_argument('--part',choices=['all','driving','ci'],default='all');a=p.parse_args()
    if a.part in ('all','driving'):driving(a.trials)
    if a.part in ('all','ci'):ci_points(a.trials)
