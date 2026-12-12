"""Recheck the full-library endpoints against the published R1 evidence, then pool matched observations only."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
import hashlib, json, math
from matched_stats import read_csv, write_csv, index_rows, collect_summary, load_grids
from observed_scores import point_from, threshold_rows


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-12)


def check_scores(root, seed, proof, actions):
    base = root / 'evidence/verified-scores'
    for file, digest in proof['aggregate_score_inputs_sha256'].items():
        assert hashlib.sha256((base / file).read_bytes()).hexdigest() == digest, file
    scores = index_rows(read_csv(base / 'eval-checkpoints.csv'))
    grid = index_rows(read_csv(root / 'evidence/all-checkpoints.csv'))
    clips = read_csv(base / 'eval-per-clip.csv')
    assert scores.keys() == grid.keys() and len(scores) == proof['validated_score_checkpoints']
    assert len(clips) == proof['validated_score_clip_rows'] == 40 * len(scores)
    groups, summaries, endpoints = {}, [], []
    for key, row in scores.items():
        run, step = key
        method = row['method']
        detail = proof['runs'][method]
        assert detail['name'] == run and int(row['train_seed']) == seed
        point = point_from(grid[key], row)
        assert point['score'] is not None and point['seed'] == seed
        groups.setdefault(run, []).append(point)
        motion = [m for m in clips if (m['run'], m['checkpoint']) == key]
        assert len(motion) == len({m['clip'] for m in motion}) == 40
        assert {(m['clip'], m['motion_sha256']) for m in motion} == actions
        coverage, rewards = [], []
        for m in motion:
            assert m['actor_sha256'] == row['actor_sha256'] and (int(m['train_seed']), int(m['seed'])) == (seed, 0)
            actual, expected = int(m['actual_control_steps']), int(m['expected_control_steps'])
            assert 0 < actual <= expected and int(m['last_scored_reference_frame']) + 1 == actual
            assert same(m['normalized_return'], float(m['cumulative_reward']) / (0.1 * expected))
            assert m['outcome'] in ('complete', 'failed')
            if m['outcome'] == 'complete':
                assert actual == expected and not m['failure_reason']
            else:
                assert int(m['failure_step']) == actual and m['failure_reason']
            coverage.append(actual / expected)
            rewards.append(float(m['normalized_return']) / coverage[-1])
        assert sum(int(m['expected_control_steps']) for m in motion) == int(row['reference_control_steps']) == 441140
        assert sum(int(m['actual_control_steps']) for m in motion) == int(row['actual_control_steps'])
        assert sum(m['outcome'] == 'complete' for m in motion) == int(row['complete'])
        assert same(mean(float(m['normalized_return']) for m in motion), row['normalized_return'])
        if step != detail['final_checkpoint']:
            continue
        sub = root / (method.lower() + '-training')
        tr = read(sub / 'tracking-summary.json')
        assert (tr['status'], tr['exact_frozen_scores'], tr['candidate_capacity'], tr['seed']) == ('PASS', 40, 35, 0)
        assert tr['actor_sha256'] == row['actor_sha256'] == detail['endpoint_checkpoint_sha256']['actor.pt']
        assert tr['runner_config_sha256'] == row['runner_config_sha256']
        assert tr['evaluator_sha256'] == proof['scorer_runtime']['evaluator_sha256']
        mt = read_csv(sub / 'tracking-errors.csv')
        assert len(mt) == len({m['clip'] for m in mt}) == 40
        errors = {m['clip']: m for m in mt}
        variables = ('mean_joint_angle_rms_rad', 'mean_abs_pelvis_height_error_m',
                     'mean_global_body_mpjpe_m', 'mean_aligned_body_mpjpe_m')
        for m, cov, reward in zip(motion, coverage, rewards):
            e = errors[m['clip']]
            assert e['frozen_score_exact'] == 'True' and all(e[k] == m[k] for k in (
                'actor_sha256', 'motion_sha256', 'actual_control_steps', 'outcome', 'failure_step', 'failure_reason'))
            assert same(e['normalized_return'], m['normalized_return'])
            assert all(math.isfinite(float(e[k])) for k in variables)
            endpoints.append(dict(train_seed=seed, method=method, run=run, checkpoint=step,
                **{k:m[k] for k in ('clip', 'normalized_return', 'outcome', 'actual_control_steps', 'expected_control_steps',
                                     'failure_step', 'failure_reason')}, coverage=cov, executed_interval_reward=reward,
                **{k:e[k] for k in variables}))
        assert int(row['train_physical_steps']) == detail['actual_physical_steps']
        assert int(row['train_imagined_steps']) == detail['imagined_control_steps']
        assert int(row['policy_updates']) == detail['policy_updates']
        graphs = detail['graph_replays_including_first']
        assert len(graphs) == (0 if method == 'A' else 2)
        summaries.append(dict(train_seed=seed, method=method, run=run, checkpoint=step, **{k:row[k] for k in (
            'train_physical_steps', 'train_imagined_steps', 'policy_updates', 'training_wall_s', 'normalized_return',
            'complete', 'actual_control_steps', 'eval_process_wall_s', 'broadphase_overflow', 'linesearch_limit')},
            **{k:detail[k] for k in ('wm_optimizer_steps', 'actor_optimizer_steps', 'critic_optimizer_steps', 'process_wall_s',
                'collection_wall_s', 'policy_learner_wall_s', 'device_peak_sampled_mib', 'process_peak_sampled_mib',
                'mean_sampled_device_utilization_percent', 'start_utc', 'end_utc')},
            wm_learner_wall_s=detail.get('wm_learner_wall_s', 0),
            wm_predicted_transitions=detail['wm_optimizer_steps']*2048*7,
            wm_replays=graphs.get('WorldModelLearner', 0),
            policy_replays=sum(v for k,v in graphs.items() if k != 'WorldModelLearner'),
            mean_clip_coverage=mean(coverage), mean_executed_interval_reward=mean(rewards),
            **{k:mean(float(m[k]) for m in mt) for k in variables}))
    assert len(summaries) == 3
    starts = {r['method']:r['actor_sha256'] for r in scores.values() if r['checkpoint'] == 'step-000000'}
    assert starts['A'] != starts['B'] == starts['C']
    thresholds = list(threshold_rows(groups))
    assert len(thresholds) == 12 and all(not p['first_unscored_checkpoint'] for p in thresholds)
    return summaries, endpoints, thresholds


def plot_matched(out, rows, n):
    """Show only targets where every required method has each of the same n seeds."""
    from plot_results import METHODS, plt
    axes = (("physical", 1e6, "Physical steps (M)"), ("wall", 60, "Training time (min)"),
            ("imagined", 1e6, "Imagined steps (M)"))
    metrics = (("normalized_return", "Normalized return"), ("complete_clips", "Completed clips (of 40)"))
    fig, panels = plt.subplots(2, 3, figsize=(14, 7.5), sharey="row", sharex="col")
    fig.subplots_adjust(left=.07, right=.99, top=.80, bottom=.12, hspace=.15, wspace=.09)
    for col, (axis, scale, label) in enumerate(axes):
        for row, (metric, ylabel) in enumerate(metrics):
            panel = panels[row, col]
            for method, marker in zip("ABC", "os^"):
                data = [p for p in rows if p["axis"] == axis and p["n"] == n and p["method"] == method
                        and p["cohort"] == "all_methods_observed_on_grid" and p["metric"] == metric]
                if not data:
                    assert axis == "imagined" and method == "A"
                    continue
                name, color = METHODS[method]
                x = [p["target"] / scale for p in data]
                panel.errorbar(x, [p["mean"] for p in data], yerr=[p["sample_sd"] for p in data],
                               label=name, color=color, marker=marker, lw=1.8, ms=6, capsize=4, elinewidth=1.2)
            if not col:
                panel.set_ylabel(ylabel, fontsize=11)
            if row:
                panel.set_xlabel(label, fontsize=11)
            panel.set_xticks(x, [f"{v:g}" for v in x])
            panel.margins(x=.08, y=.11)
            panel.grid(axis="y", alpha=.35)
            panel.spines[["top", "right"]].set_visible(False)
    fig.suptitle("R1   /   Tracking at shared training budgets", y=.972, fontsize=17, fontweight="bold")
    fig.text(.5, .90, f"40 motions   •   Mean ± sample SD across {n} paired seeds   •   Only fully paired targets",
             ha="center", color="#394a5b", fontsize=11)
    fig.legend(*panels[0,0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.887),
               ncol=3, frameon=False, fontsize=11)
    fig.savefig(out / "matched.png", dpi=150)
    plt.close(fig)


def endpoint_comparison(out, rows, seeds):
    """Describe coverage and pose at the actual endpoints. No choice of a best checkpoint."""
    from itertools import combinations
    from plot_results import METHODS, plt
    clips = sorted({m['clip'] for m in rows})
    points = {(r['method'], int(r['train_seed']), r['clip']):r for r in rows}
    assert len(points) == len(rows) == 3*len(seeds)*len(clips) and len(clips) == 40
    paired = []
    for seed in seeds:
        for ref, other in combinations('ABC', 2):
            ab = [(points[ref,seed,k], points[other,seed,k]) for k in clips]
            both = [(a,b) for a,b in ab if a['outcome'] == b['outcome'] == 'complete']
            def delta(k, sample):
                return mean(float(b[k])-float(a[k]) for a,b in sample) if sample else None
            def part(x,y):
                return mean((float(b[x])-float(a[x]))*(float(b[y])+float(a[y]))/2 for a,b in ab)
            coverage = part('coverage','executed_interval_reward')
            reward = part('executed_interval_reward','coverage')
            nr = delta('normalized_return', ab)
            assert same(nr, coverage+reward)
            paired.append(dict(train_seed=seed, method_reference=ref, method_minus=other,
                               delta_return=nr, coverage_component=coverage, reward_component=reward,
                               both_complete=len(both), both_complete_delta_nr=delta('normalized_return',both),
                               both_complete_delta_joint_rms_rad=delta('mean_joint_angle_rms_rad',both),
                               both_complete_delta_aligned_mpjpe_m=delta('mean_aligned_body_mpjpe_m',both)))
    write_csv(out/'endpoint-pairs.csv', paired, list(paired[0]))
    fig, panels = plt.subplots(1,3,figsize=(10,12))
    fig.subplots_adjust(left=.245, right=.975, top=.883, bottom=.075, wspace=.12)
    for ax, method in zip(panels, 'ABC'):
        data = [[points[method,s,k] for s in seeds] for k in clips]
        values = [[float(p['normalized_return']) for p in line] for line in data]
        im = ax.imshow(values, vmin=0, vmax=1, aspect='auto', cmap='Blues', interpolation='nearest')
        for i,line in enumerate(data):
            for j,p in enumerate(line):
                value = values[i][j]
                mark = ' •' if p['outcome']=='complete' else ''
                ax.text(j, i, f'{value:.3f}'+mark, color='white' if value >= .57 else '#152b40',
                        ha='center', va='center', fontsize=8.5)
        ax.set_title(METHODS[method][0], fontsize=11, fontweight='bold', pad=12)
        ax.set_xticks(range(len(seeds)), [f'Seed {s}' for s in seeds])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(clips)), clips, fontsize=9)
        ax.tick_params(axis='both', length=0, labelleft=method=='A', pad=6)
        for i in range(1,len(clips)):
            if clips[i].split('_')[0] != clips[i-1].split('_')[0]:
                ax.axhline(i-.5,color='white',lw=.85)
        ax.spines[:].set_visible(False)
    fig.suptitle('R1   /   Independent physical tracking at the final checkpoints',
                 fontsize=16, fontweight='bold', y=.981)
    fig.text(.5, .945, 'Normalized return by motion   •   A dot after the score means the entire motion was tracked',
             ha='center', fontsize=10, color='#314961')
    bar = fig.colorbar(im, cax=fig.add_axes([.30,.042,.60,.009]), orientation='horizontal')
    bar.ax.tick_params(labelsize=9, length=2)
    fig.savefig(out/'endpoint-motions.png',dpi=150)
    plt.close(fig)


def summarize(out, roots):
    seeds = list(range(len(roots)))
    runs = load_grids([r / 'evidence' for r in roots],
                      [r / 'evidence/verified-scores/eval-checkpoints.csv' for r in roots], seeds)
    grid, matched, paired, _ = collect_summary(runs, seeds)
    assert not any(row['status'] in ('SAVED_BUT_UNSCORED', 'NO_RUN_IN_INPUT', 'NO_MATCHING_CHECKPOINT_IN_PREFIX') for row in grid)
    summary, all_clips, thresholds, proof_list = [], [], [], []
    first = read_csv(roots[0] / 'evidence/verified-scores/eval-per-clip.csv')
    actions = {(m['clip'], m['motion_sha256']) for m in first}
    assert len(actions) == 40
    for seed, root in enumerate(roots):
        proof = read(root / ('strict-validation' if seed else 'evidence') / 'validation.json')
        assert proof['status'] == proof['training_validation'] == 'PASS'
        assert not proof['missing_priority_scores'] and not proof['interpolated_points']
        if proof_list:
            for key in ('manifest_sha256', 'scorer_runtime'):
                assert proof[key] == proof_list[0][key]
        proof_list.append(proof)
        rows, clips, brackets = check_scores(root, seed, proof, actions)
        summary.extend(rows)
        all_clips.extend(clips)
        thresholds.extend(brackets)
    by_clip = []
    for method in 'ABC':
        for clip, _ in sorted(actions):
            rows = [r for r in all_clips if r['method'] == method and r['clip'] == clip]
            assert len(rows) == len(seeds)
            returns = [float(r['normalized_return']) for r in rows]
            by_clip.append(dict(method=method, clip=clip, n=len(rows), completed_seeds=sum(r['outcome']=='complete' for r in rows),
                                nr_mean=mean(returns), nr_sample_sd=stdev(returns), mean_coverage=mean(r['coverage'] for r in rows),
                                mean_aligned_body_mpjpe_m=mean(float(r['mean_aligned_body_mpjpe_m']) for r in rows),
                                mean_global_body_mpjpe_m=mean(float(r['mean_global_body_mpjpe_m']) for r in rows)))
    out.mkdir()
    for name, rows in [('endpoints', summary), ('endpoint-motions', all_clips), ('motion-summary', by_clip), ('thresholds', thresholds)]:
        write_csv(out / (name + '.csv'), rows, list(rows[0]))
    plot_matched(out, matched, len(seeds))
    endpoint_comparison(out, all_clips, seeds)
    checks = dict(status='PASS', seeds=seeds, checkpoints=sum(d['validated_score_checkpoints'] for d in proof_list),
                  physical_clip_scores=sum(d['validated_score_clip_rows'] for d in proof_list), repeated_endpoint_clips=len(all_clips),
                  threshold_observations=len(thresholds), threshold_status=dict(Counter(r['status'] for r in thresholds)),
                  paired_observations=len(paired), manifest_sha256=proof_list[0]['manifest_sha256'],
                  scorer_runtime=proof_list[0]['scorer_runtime'])
    (out / 'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('PASS', checks['seeds'], checks['checkpoints'], checks['physical_clip_scores'], checks['repeated_endpoint_clips'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--through-seed', type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    results = Path(__file__).resolve().parent / 'results'
    summarize(args.out_dir, [results / s for s in ('S3', 'S4/seed1', 'S4/seed2')[:args.through_seed+1]])
