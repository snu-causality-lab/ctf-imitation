"""Prop.11 -> Prop.13, without passing reward/true labels to the estimator."""
from common import *
from module2_end_to_end import build_teleop
from ctf_intervention import query_ctf, regime_pi_backdoor_admissible

def cases():
    scm=build_teleop();order=('Z','X','W','Y');domains={v:scm.D[v] for v in order}
    laws=[tensor(query_ctf(scm,order,ctf_intervention={('X','W'):a}),order,domains) for a in (0,1)]
    kernels=[policy_reward_kernel(scm,('Z',),{('X','W'):a}) for a in (0,1)]
    assert regime_pi_backdoor_admissible(scm.G,[('X','W')],'X','Y',{'Z'})
    yield 'submitted_teleop',0.0,laws,kernels
    for delta in (.05,.20,.50):
        # X has three values. The X->W channel treats values 1 and 2
        # identically; X's other mechanisms are unchanged. Y is unconfounded,
        # all its parents Z,X,W are observed, and no target enters Y.
        pz=np.array([.4,.6]);px=np.array([[.6,.25,.15],[.2,.35,.45]])
        pw=np.empty((2,3,2));py=np.empty((2,3,2,2))
        for z,x in product(range(2),range(3)):
            p=.25+.10*z+delta*(x>0);pw[z,x]=[1-p,p]
            for w in range(2):
                q=.10+.10*z+.15*x+.30*w;py[z,x,w]=[1-q,q]
        laws=[table_joint(pz,px,pw,py,a) for a in range(3)]
        kernels=[pz[:,None]*np.sum(pw[:,a,None,:]*py[:,:,:,1],axis=-1) for a in range(3)]
        assert np.allclose(laws[1],laws[2])
        assert not np.allclose(laws[0],laws[1])
        yield 'ambiguous_three_values',delta,laws,kernels

def run(trials=200):
    rows=[]
    for ci,(name,delta,laws,kernels) in enumerate(cases()):
        observed=[margin(law,(0,1,2)) for law in laws]
        expertlaw=observed[1]; expert=float(margin(laws[1],(3,))[1])
        poptv=[float(.5*np.abs(q-expertlaw).sum()) for q in observed]
        for n in (20,100,1000):
            for trial in range(trials):
                rng=np.random.default_rng([SEED,3,ci,n,trial])
                expert_counts=draw_counts(expertlaw,n,rng)
                # Randomize physical candidate identifiers every trial.
                permutation=rng.permutation(len(laws))
                candidate_counts=[draw_counts(observed[a],n,rng) for a in permutation]
                distances=np.array([.5*np.abs(c-expert_counts).sum()/n for c in candidate_counts])
                tied=np.flatnonzero(np.abs(distances-distances.min())<1e-12)
                selected=int(rng.choice(tied))
                chosen=int(permutation[selected]) # scoring only
                pi=conditional(expert_counts,1,(0,))
                deployed=float(np.sum(kernels[chosen]*pi))
                selected_reward=float(margin(laws[chosen],(3,))[1])
                oracle_deployed=float(np.sum(kernels[1]*pi))
                random_gap=np.mean([abs(np.sum(k*pi)-expert) for k in kernels])
                rows.append(dict(case=name,separation=delta,n_per_law=n,trial=trial,
                    intervention_samples=len(laws)*n,expert_samples=n,candidates=len(laws),
                    candidate_population_tv_min_positive=min(x for x in poptv if x>1e-12),
                    effect_correct=int(poptv[chosen]<1e-12),value_label_correct=int(chosen==1),
                    empirical_tie=int(len(tied)>1),selected_value=chosen,population_observed_tv=poptv[chosen],
                    selected_regime_gap=abs(selected_reward-expert),policy_gap=abs(deployed-expert),
                    correct_regime_policy_gap=abs(oracle_deployed-expert),uniform_candidate_gap=float(random_gap)))
            print(f'calibration {name}, separation={delta}, n={n} complete',flush=True)
            write_csv('calibration_trials',rows)
    write_csv('calibration_summary',aggregate(rows,['case','separation','n_per_law'],
        binary=['effect_correct','value_label_correct','empirical_tie'],
        means=['population_observed_tv','selected_regime_gap','policy_gap','correct_regime_policy_gap','uniform_candidate_gap']))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=200);a=p.parse_args();run(a.trials)
