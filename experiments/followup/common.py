"""Count-based estimators and scoring helpers for the follow-up experiments."""
from pathlib import Path
import sys, csv, json, math, time
from itertools import product, combinations
import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'experiments')]
from diagnostic import all_ci_statements, graph_ci_signature
from model import CausalDiagram

SEED = 2026102701

def write_csv(name, rows):
    path = CODE / 'experiments' / 'outputs' / 'followup' / (name + '.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open('w') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
    return path

def tensor(joint, order, domains):
    out = np.zeros(tuple(len(domains[v]) for v in order))
    for row, mass in joint.items(): out[tuple(map(int, row))] += mass
    assert np.isclose(out.sum(), 1)
    return out / out.sum()

def draw_counts(law, n, rng):
    return rng.multinomial(n, np.asarray(law).ravel()).reshape(law.shape)

def margin(arr, keep):
    keep = tuple(keep)
    axes = tuple(i for i in range(arr.ndim) if i not in keep)
    out = arr.sum(axis=axes)
    sorted_keep = sorted(keep)
    return np.transpose(out, [sorted_keep.index(i) for i in keep]) if keep else out

def g2(arr, i, j, cond=()):
    """Same effective-df G² statistic as src.diagnostic, using cell counts."""
    c = margin(arr, tuple(cond) + (i,j)).reshape(-1, arr.shape[i], arr.shape[j])
    a, b = c.sum(axis=2), c.sum(axis=1)
    total = c.sum(axis=(1,2))
    df = int(np.maximum((a>0).sum(axis=1)-1,0).dot(
             np.maximum((b>0).sum(axis=1)-1,0)))
    expected = a[:,:,None] * b[:,None,:] / np.maximum(total[:,None,None],1)
    mask = c > 0
    statistic = float(2*np.sum(c[mask]*np.log(c[mask]/expected[mask])))
    return (float(chi2.sf(max(statistic,0),df)) if df else float('nan'), df, statistic)

def independent(law, i, j, cond=(), tol=1e-10):
    c = margin(law, tuple(cond)+(i,j)).reshape(-1,law.shape[i],law.shape[j])
    residual = c*c.sum(axis=(1,2))[:,None,None] - c.sum(axis=2)[:,:,None]*c.sum(axis=1)[:,None,:]
    return bool(np.max(np.abs(residual)) <= tol)

class CompiledC1:
    """Cache only graph calculations, exactly enumerate candidate CI signatures.

    No true regime, true values or rewards are inputs. Full-signature matching
    implies the robust-test decisions; caching avoids repeating graph work.
    audit.py cross-checks this against the unchanged diagnose() implementation.
    """
    def __init__(self, graph, order, candidates):
        self.order, self.candidates = tuple(order), tuple(candidates)
        self.basis = all_ci_statements(order)
        self.tests = [(order.index(a),order.index(b),tuple(order.index(x) for x in sorted(s)))
                      for a,b,s in self.basis]
        self.family = []
        for n in range(len(candidates)+1):
            for edges in combinations(candidates,n):
                sig = graph_ci_signature(graph,order,edges,self.basis)
                self.family.append((frozenset(edges),frozenset(i for i,t in enumerate(self.basis) if t in sig)))

    def estimate(self, counts):
        p = np.array([g2(counts,*t)[0] for t in self.tests])
        if np.isnan(p).any(): return None,p,'untestable'
        sig = frozenset(np.flatnonzero(p>0.05/len(p)))
        feasible = [e for e,s in self.family if s==sig]
        return (feasible[0] if len(feasible)==1 else None),p,('unique' if len(feasible)==1 else 'empty' if not feasible else 'multiple')

    def errors(self, p, population):
        null = np.array([independent(population,*t) for t in self.tests])
        valid = np.isfinite(p); rejected = p <= 0.05/len(p)
        return dict(null_tests=int(null.sum()), alternative_tests=int((~null).sum()),
                    type_i_count=int((null&valid&rejected).sum()),
                    type_ii_count=int((~null&valid&~rejected).sum()),
                    null_testable=int((null&valid).sum()), alternative_testable=int((~null&valid).sum()),
                    family_type_i=int((null&valid&rejected).any()), untestable_tests=int((~valid).sum()))

def conditional(counts, target, context, smoothing=0.5):
    c = margin(counts,tuple(context)+(target,)).astype(float)+smoothing
    return c / c.sum(axis=-1,keepdims=True)

def parents_from_graph(graph, order):
    return [tuple(sorted(order.index(p) for p in graph.pa(v))) for v in order]

def edge_g_from_counts(counts, parents, overrides):
    """Vectorized exact edge g-formula, with the existing full-cell .5 prior."""
    law = counts.astype(float)+0.5
    grid = np.indices(counts.shape).reshape(counts.ndim,-1)
    out = np.ones(grid.shape[1])
    for v,pa in enumerate(parents):
        c = margin(law,pa+(v,)); c /= c.sum(axis=-1,keepdims=True)
        args = [np.full(grid.shape[1],overrides[(p,v)],dtype=int) if (p,v) in overrides else grid[p] for p in pa]
        out *= c[tuple(args+[grid[v]])]
    out = out.reshape(counts.shape)
    return out/out.sum()

def recover_value(natural_counts, regime_counts, parents, edge):
    qreg = (regime_counts+0.5)/(regime_counts.sum()+0.5*regime_counts.size)
    distances = [float(0.5*np.abs(edge_g_from_counts(natural_counts,parents,{edge:a})-qreg).sum())
                 for a in range(natural_counts.shape[edge[0]])]
    rank = np.argsort(distances)
    a = int(rank[0]) if len(rank)==1 or distances[rank[1]]-distances[rank[0]]>1e-12 else None
    return a,distances

def policy_reward_kernel(scm, context, edge_values=None, X='X', Y='Y'):
    from ctf_intervention import query_ctf
    out = np.zeros(tuple(len(scm.D[v]) for v in context)+(len(scm.D[X]),))
    for x in scm.D[X]:
        joint = query_ctf(scm,tuple(context)+(Y,),intervention={X:x},ctf_intervention=edge_values)
        for row,p in joint.items():
            out[tuple(map(int,row[:-1]))+(int(x),)] += float(row[-1])*p
    return out

def flip_law(law, probability, axes=None):
    result = law.copy()
    for axis in (range(law.ndim) if axes is None else axes):
        result = (1-probability)*result + probability*np.flip(result,axis=axis)
    return result

def tabular_graph():
    order = ('Z','X','W','Y')
    return CausalDiagram(order,directed_edges=[('Z','X'),('Z','W'),('X','W'),('Z','Y'),('X','Y'),('W','Y')])

def table_joint(pz, px, pw, py, injected=None, policy=None):
    dZ,dX,dW,dY = len(pz),px.shape[-1],pw.shape[-1],py.shape[-1]
    out=np.empty((dZ,dX,dW,dY))
    for z,x,w,y in product(range(dZ),range(dX),range(dW),range(dY)):
        out[z,x,w,y]=pz[z]*(px if policy is None else policy)[z,x]*pw[z,x if injected is None else injected,w]*py[z,x,w,y]
    assert np.isclose(out.sum(),1)
    return out

def wilson(success, total):
    if not total: return [None,None]
    z=1.959963984540054; p=success/total; den=1+z*z/total
    center=(p+z*z/(2*total))/den
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [center-half,center+half]

def aggregate(rows, groups, binary=(), means=()):
    buckets={}
    for row in rows: buckets.setdefault(tuple(row[k] for k in groups),[]).append(row)
    out=[]
    for key,rr in buckets.items():
        r=dict(zip(groups,key)); r['trials']=len(rr)
        for k in binary:
            vals=[int(t[k]) for t in rr if t.get(k) is not None]
            r[k+'_rate']=sum(vals)/len(vals) if vals else None
            lo,hi=wilson(sum(vals),len(vals));r[k+'_ci95_low']=lo;r[k+'_ci95_high']=hi
        for k in means:
            vals=np.array([t[k] for t in rr if t.get(k) is not None and np.isfinite(t[k])])
            r[k+'_count']=len(vals);r[k+'_mean']=float(vals.mean()) if len(vals) else None
            r[k+'_se']=float(vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None
        out.append(r)
    return out
