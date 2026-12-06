"""Unchanged global algorithm benchmark + explicitly separate DAG local variant."""
from common import *
import signal, subprocess, os
from scipy.special import expit
from diagnostic import diagnose, is_robust
from ctf_intervention import regime_graph

def make_graph(n,seed,candidate_count=6):
    rng=np.random.default_rng([SEED,8,n,seed]);nodes=tuple(f'V{i:02d}' for i in range(n));edges=[]
    parents=[]
    for j in range(n):
        count=min(j,1+int(rng.integers(2)))
        pa=sorted(map(int,rng.choice(j,size=count,replace=False))) if j else []
        parents.append(pa);edges.extend((nodes[i],nodes[j]) for i in pa)
    graph=CausalDiagram(nodes,directed_edges=edges)
    choice=rng.choice(len(edges),size=len(edges) if candidate_count is None else min(candidate_count,len(edges)),replace=False)
    candidates=tuple(sorted(edges[i] for i in choice))
    truth=frozenset(candidates[::2])
    return graph,nodes,parents,candidates,truth

def original_worker(n,seed,limit):
    graph,nodes,parents,all_candidates,all_truth=make_graph(n,seed)
    candidates=all_candidates[:min(4,len(all_candidates))];truth=frozenset(candidates[::2])
    true_graph=regime_graph(graph,truth)
    counters={'graph_separation_calls':0,'data_ci_calls':0,'candidate_signatures_checked':0}
    original=CausalDiagram.independent
    def wrapped(self,*args,**kwargs):
        counters['graph_separation_calls']+=1
        return original(self,*args,**kwargs)
    CausalDiagram.independent=wrapped
    import diagnostic
    orig_signature=diagnostic.graph_ci_signature
    def counted_signature(*args,**kwargs):
        counters['candidate_signatures_checked']+=1
        return orig_signature(*args,**kwargs)
    diagnostic.graph_ci_signature=counted_signature
    def oracle(a,b,s):
        counters['data_ci_calls']+=1
        return original(true_graph,{a},{b},s)
    def timeout(*args):raise TimeoutError('predeclared wall-time limit')
    signal.signal(signal.SIGALRM,timeout)
    start=time.perf_counter();signal.setitimer(signal.ITIMER_REAL,limit)
    status='completed';correct=None;family=None
    try:
        result=diagnose(graph,nodes,candidates,oracle)
        correct=int(result['E_hat']==truth);family=len(result['K'])
    except TimeoutError:status='timeout'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(nodes=n,seed=seed,candidate_edges=len(candidates),directed_edges=len(graph.edges),
        status=status,correct=correct,compatible_sets=family,seconds=time.perf_counter()-start,time_limit=limit,
        theoretical_complete_basis=n*(n-1)//2*2**(n-2),**counters)),flush=True)

def original_benchmark():
    rows=[]
    for n in (6,8,10,12,15,20,30,50):
        limit=15
        for seed in range(3):
            cmd=[sys.executable,'-B',__file__,'--worker',str(n),str(seed),str(limit)]
            proc=subprocess.run(cmd,capture_output=True,text=True,timeout=limit+30)
            if proc.returncode:raise RuntimeError(proc.stderr)
            row=json.loads(proc.stdout.strip().splitlines()[-1]);rows.append(row)
            print('original',n,seed,row['status'],round(row['seconds'],3),flush=True)
            write_csv('scalability_original',rows)

def local_variant(models=10,repeats=10,scope='six',prior=None):
    """Only for fully observed DAGs and the declared regime-faithful class.

    For A->B, test A ⟂ B | Pa_G(B)\{A}. In G-e this is a valid local
    Markov statement. In G with other candidate edges removed the retained
    direct A->B path remains open, so the test is robust. This does NOT run
    the original algorithm's full CI consistency check and has different
    finite-sample behavior. No C2/C3 scalability claim is made.
    """
    rows=[] if prior is None else prior
    for n_nodes in (10,20,30,50):
        for model in range(models):
            graph,nodes,parents,candidates,truth=make_graph(n_nodes,model,6 if scope=='six' else None)
            indices={v:i for i,v in enumerate(nodes)}
            tests=[]
            for a,b in candidates:
                s=frozenset(graph.pa(b)-{a})
                assert regime_graph(graph,[(a,b)]).independent({a},{b},s)
                assert is_robust(graph,candidates,(a,b),(a,b,s),nodes)
                tests.append((indices[a],indices[b],tuple(indices[v] for v in sorted(s))))
            rng=np.random.default_rng([SEED,9,n_nodes,model])
            biases=rng.uniform(-.6,.6,n_nodes)
            weights=[rng.uniform(.6,1.4,len(pa))*rng.choice([-1,1],len(pa)) for pa in parents]
            for n in (1000,5000,20000):
                for trial in range(repeats):
                    rng=np.random.default_rng([SEED,10,n_nodes,model,n,trial]);data=np.empty((n,n_nodes),dtype=np.int8)
                    sample_start=time.perf_counter()
                    for j,pa in enumerate(parents):
                        eta=np.full(n,biases[j])
                        for w,i in zip(weights[j],pa):
                            values=np.ones(n) if (nodes[i],nodes[j]) in truth else data[:,i]
                            eta+=w*(2*values-1)
                        data[:,j]=rng.random(n)<expit(eta)
                    sample_seconds=time.perf_counter()-sample_start
                    start=time.perf_counter();chosen=[];type_i=type_ii=0;untestable=0
                    for edge,(i,j,s) in zip(candidates,tests):
                        columns=(i,j)+s;local=data[:,columns];shape=(2,)*len(columns)
                        counts=np.bincount(np.ravel_multi_index(local.T,shape),minlength=2**len(columns)).reshape(shape)
                        p,df,_=g2(counts,0,1,tuple(range(2,len(columns))))
                        if not df:untestable+=1;continue
                        inferred=p>.05/len(tests)
                        if inferred:chosen.append(edge)
                        if edge in truth and not inferred:type_i+=1
                        if edge not in truth and inferred:type_ii+=1
                    seconds=time.perf_counter()-start
                    rows.append(dict(candidate_scope=scope,nodes=n_nodes,model=model,n=n,trial=trial,candidate_edges=len(candidates),
                        ci_tests=len(tests),max_conditioning_size=max(len(s) for _,_,s in tests),
                        correct=int(not untestable and frozenset(chosen)==truth),family_type_i=int(type_i>0),
                        type_i_rate=type_i/len(truth),type_ii_rate=type_ii/(len(tests)-len(truth)),
                        untestable=int(untestable>0),diagnosis_seconds=seconds,sampling_seconds=sample_seconds))
        write_csv('scalability_local_trials',rows);print('DAG local variant',scope,n_nodes,'complete',flush=True)
    write_csv('scalability_local_summary',aggregate(rows,['candidate_scope','nodes','n'],binary=['correct','family_type_i','untestable'],
        means=['candidate_edges','type_i_rate','type_ii_rate','diagnosis_seconds','sampling_seconds']))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=3);p.add_argument('--part',choices=['all','original','local'],default='all');a=p.parse_args()
    if a.worker:original_worker(int(a.worker[0]),int(a.worker[1]),float(a.worker[2]))
    else:
        if a.part in ('all','original'):original_benchmark()
        if a.part in ('all','local'):local_variant(scope='all',prior=local_variant())
