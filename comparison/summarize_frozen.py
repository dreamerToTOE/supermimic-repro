"""Pair D-PPO and D-BPTT at identical policy updates using published local CPU results."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from matched_stats import read_csv, stats, write_csv

METHODS = ('D-PPO', 'D-BPTT')
MODELS = ('wm_eval_reward', 'wm_eval_bootstrap', 'wm_eval_objective')
PHYSICAL = ('normalized_return', 'complete', 'actual_control_steps')


def summarize(out, roots):
    samples, speeds, scored, model = [], [], [], []
    pools, sources = set(), set()
    runtime = None
    for seed, root in enumerate(roots):
        proof = json.loads((root / 'validation.json').read_bytes())
        assert proof['seed'] == seed and proof['status'] == 'PASS'
        runtime = runtime or proof['runtime']
        assert runtime == proof['runtime'] and runtime['native_candidate_capacity'] == 35
        assert runtime['eval_seed'] == 0 and runtime['eval_device'] == 'cpu'
        pools.add(proof['pool_sha256'])
        sources.add(proof['source_sha256']['world_model.pt'])
        assert len(pools) == len(sources) == seed + 1
        timed = {row['method']:row for row in read_csv(root / 'timing.csv')}
        phys = read_csv(root / 'eval-checkpoints.csv')
        motion = read_csv(root / 'eval-per-clip.csv')
        assert len(phys) == proof['physical_checkpoint_count'] and len(motion) == 3*len(phys) == proof['physical_clip_count']
        by_key = {}
        for row in phys:
            key = row['method'], int(row['policy_updates'])
            clips = [m for m in motion if (m['run'], m['checkpoint']) == (row['run'], row['checkpoint'])]
            assert len(clips) == len({m['clip'] for m in clips}) == 3
            assert key not in by_key and int(row['train_seed']) == seed and row['status'] == 'PASS'
            assert int(row['reference_control_steps']) == sum(int(m['expected_control_steps']) for m in clips) == 38613
            assert int(row['actual_control_steps']) == sum(int(m['actual_control_steps']) for m in clips)
            assert int(row['complete']) == sum(m['outcome']=='complete' for m in clips)
            assert math.isclose(float(row['normalized_return']), mean(float(m['normalized_return']) for m in clips), abs_tol=1e-12)
            by_key[key] = row
            if key[0] in METHODS:
                scored.append(row)
        fixed = read_csv(root / 'fixed-observations.csv')
        fixed_by_key = {(p['method'], int(p['policy_updates'])):p for p in fixed}
        assert len(fixed) == len(fixed_by_key)
        (source,) = [row for row in phys if row['method']=='C']
        indices = {}
        for method in METHODS:
            timing = timed[method]
            evidence = proof['runs'][method]
            raw = root / method.lower() if seed else root.parents[1] / 'S2/runs' / timing['run']
            log = raw / 'frozen-wm.jsonl'
            assert hashlib.sha256(log.read_bytes()).hexdigest() == evidence['frozen_log_sha256']
            events = [json.loads(line) for line in log.read_text().splitlines()]
            assert events[0]['source_sha256'] == proof['source_sha256']
            assert events[0]['pool_sha256'] == proof['pool_sha256']
            assert events[-1]['wm_before_sha256'] == events[-1]['wm_after_sha256'] == events[0]['wm_sha256']
            assert by_key[method,0]['actor_sha256'] == source['actor_sha256']
            assert all(by_key[method,0][k] == source[k] for k in PHYSICAL)
            updates = [e for e in events if e['event']=='policy_update']
            indices[method] = [u['start_indices_sha256'] for u in updates]
            assert len(updates) == int(timing['policy_updates']) == evidence['final']['policy_updates']
            assert [e['policy_updates'] for e in updates] == list(range(1,len(updates)+1))
            assert all(e['imagined_control_steps']==131072*e['policy_updates'] and not e['training_physical_steps'] for e in updates)
            assert {j for m,j in by_key if m==method} == set(range(0,len(updates)+1,200)) | {len(updates)}
            assert {j for m,j in fixed_by_key if m==method} == set(range(0,len(updates)+1,50)) | {len(updates)}
            steady = median(u['learner_seconds'] for u in updates if u['graph_replays']>1)
            assert math.isclose(steady, float(timing['steady_learner_median_s']), abs_tol=1e-12)
            total = 0.0
            for e in events:
                if e['event']=='policy_update':
                    total += e['learner_seconds']
                if e['event']!='checkpoint':
                    continue
                n = e['policy_updates']
                q = fixed_by_key[method,n]
                assert all(float(q[k])==e[k] and math.isfinite(e[k]) for k in MODELS)
                assert e['imagined_control_steps']==131072*n
                values = dict(train_seed=seed, method=method, policy_updates=n, train_imagined_steps=n*131072,
                              policy_learner_wall_s=total, training_wall_s=e['wall_seconds'], **{k:e[k] for k in MODELS})
                model.append(values)
                p = by_key.get((method,n))
                if p:
                    assert math.isclose(total,float(p['policy_learner_wall_s']),abs_tol=1e-8)
                    assert int(p['train_imagined_steps'])==n*131072
                    values.update({k:float(p[k]) for k in PHYSICAL})
            assert math.isclose(total,float(timing['policy_learner_total_s']),abs_tol=1e-8)
        a,b = (timed[m] for m in METHODS)
        common = int(proof['shared_indices_count'])
        assert common == min(map(len,indices.values())) and indices[METHODS[0]][:common]==indices[METHODS[1]][:common]
        assert all(fixed_by_key[METHODS[0],0][k]==fixed_by_key[METHODS[1],0][k] for k in MODELS)
        speeds.append(dict(train_seed=seed, matched_updates=common, source_wall_s=timed['C']['wall_seconds'],
            pool_wall_s=timed['D-pool']['wall_seconds'], ppo_wall_s=a['wall_seconds'], bptt_wall_s=b['wall_seconds'],
            ppo_steady_s=a['steady_learner_median_s'], bptt_steady_s=b['steady_learner_median_s'],
            steady_ratio=float(a['steady_learner_median_s'])/float(b['steady_learner_median_s']),
            command_ratio=float(a['wall_seconds'])/float(b['wall_seconds']) if a['policy_updates']==b['policy_updates'] else None))
    pairs = defaultdict(dict)
    for row in model:
        pairs[row['train_seed'],row['policy_updates']][row['method']] = row
    for (seed,n), branches in sorted(pairs.items()):
        if set(branches) != set(METHODS):
            continue
        a,b = (branches[m] for m in METHODS)
        for metric in (*MODELS,*PHYSICAL,'policy_learner_wall_s','training_wall_s'):
            if metric in a and metric in b:
                samples.append(dict(train_seed=seed,policy_updates=n,train_imagined_steps=n*131072,
                    metric=metric,ppo=a[metric],bptt=b[metric],bptt_minus_ppo=b[metric]-a[metric]))
    groups = defaultdict(list)
    for row in samples:
        groups[row['policy_updates'],row['metric']].append(row)
    summary = []
    for (n,metric), rows in groups.items():
        for series in ('ppo','bptt','bptt_minus_ppo'):
            summary.append(dict(policy_updates=n, train_imagined_steps=n*131072, metric=metric, series=series,
                n=len(rows), seeds='|'.join(str(r['train_seed']) for r in rows), **stats([r[series] for r in rows])))
    out.mkdir()
    for name, rows in [('frozen-timing',speeds),('within-seed',samples),('paired-summary',summary)]:
        write_csv(out / (name+'.csv'),rows,list(rows[0]))
    proof = dict(status='PASS', seeds=list(range(len(roots))), unique_pools=len(pools), unique_sources=len(sources),
                 policy_physical_checkpoints=len(scored), fixed_model_checkpoints=len(model),
                 source_physical_checkpoints=len(roots), physical_clip_scores_including_sources=3*(len(scored)+len(roots)))
    (out/'validation.json').write_text(json.dumps(proof,indent=2)+'\n')
    from plot_results import plot_checkpoints, FROZEN_METRICS
    axes = ('train_imagined_steps','policy_learner_wall_s')
    names = {r['run']:int(r['train_seed']) for r in scored}
    labels = {(r['method'],int(r['train_seed'])):r['run'] for r in scored}
    for name, data, metrics, title in [
        ('physical',scored,(('normalized_return','Physical normalized return'),),'Independent CPU tracking'),
        ('model',model,FROZEN_METRICS,'Deterministic scores in the frozen world model')]:
        items = {(labels[r['method'],int(r['train_seed'])],int(r['policy_updates'])):r for r in data}
        assert len(items)==len(data)
        plot_checkpoints(items,metrics,axes,names,'R1 D  |  '+title,out/(name+'.png'))
    print(proof)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',required=True,type=Path)
    ap.add_argument('--through-seed',type=int,choices=[0,1,2],default=2)
    args = ap.parse_args()
    results = Path(__file__).resolve().parent / 'results/S4'
    summarize(args.out_dir,[results / f'd-seed{i}' for i in range(args.through_seed+1)])
