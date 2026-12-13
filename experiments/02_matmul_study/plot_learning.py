#!/usr/bin/env python3
"""Plot the saved MatMul training history; never load models or run benchmarks."""
import json
import math
from pathlib import Path
import re
import statistics

HERE = Path(__file__).resolve().parent
TRAIN = HERE/'results/train'


def read_iterations(paths, epochs, batch_size):
    records = []
    for path in paths:
        text = re.sub(r'\x1b\[[0-9;]*m','',path.read_text())
        starts = list(re.finditer(r'Main Loop (\d+)/(\d+)',text))
        for index, match in enumerate(starts):
            iteration = int(match[1])
            end = starts[index+1].start() if index+1<len(starts) else len(text)
            block = text[match.end():end]
            if not re.search(rf'Iteration {iteration} complete:',block):
                continue
            sizes = re.findall(r'Updated (\d+) attributes',block)
            if len(sizes) != 1:
                raise ValueError(f'Cannot identify trajectory length: {path}, iteration {iteration}')
            transitions = int(sizes[0])
            records.append(dict(iteration=iteration,transitions=transitions,
                                updates=epochs*(transitions//batch_size),session=path.name))
    if [r['iteration'] for r in records] != list(range(1,len(records)+1)):
        raise ValueError('Completed iteration logs must cover one contiguous history starting at 1')
    return records


def aggregate(records, metrics, benchmarks):
    expected = dict(speedup=len(records)*benchmarks,reward=sum(r['transitions'] for r in records))
    expected.update({name:sum(r['updates'] for r in records)
                     for name in ('entropy_loss','value_loss','approx_kl','clip_frac')})
    for name, count in expected.items():
        values = metrics.get(name,[])
        if len(values) != count or any(not math.isfinite(v) for v in values):
            raise ValueError(f'{name}: expected {count} finite samples, found {len(values)}')
    if any(v<=0 for v in metrics['speedup']):
        raise ValueError('Nonpositive speedup cannot have a geometric mean')
    rows, reward_offset, update_offset = [], 0, 0
    for index, record in enumerate(records):
        row = dict(record)
        speedups = metrics['speedup'][index*benchmarks:(index+1)*benchmarks]
        row['speedup'] = math.exp(statistics.fmean(math.log(v) for v in speedups))
        rewards = metrics['reward'][reward_offset:reward_offset+record['transitions']]
        row['return'] = math.fsum(rewards)/benchmarks
        for name in ('entropy_loss','value_loss','approx_kl','clip_frac'):
            row[name] = statistics.fmean(metrics[name][update_offset:update_offset+record['updates']])
        row['entropy'] = -row['entropy_loss']
        rows.append(row)
        reward_offset += record['transitions']
        update_offset += record['updates']
    return rows


def plot(rows, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    fig, axes = plt.subplots(2,3,figsize=(13,7.5),layout='constrained',sharex=True)
    panels = [('speedup','(a) Training speedup','Geometric mean speedup (×)', '#009E73'),
              ('return','(b) Episode return','Mean sum of rewards / benchmark','#0072B2'),
              ('entropy','(c) Policy entropy','Mean PPO entropy (nats)','#E69F00'),
              ('value_loss','(d) Value loss','Mean PPO value loss','#CC79A7'),
              ('approx_kl','(e) PPO policy-change proxy','Mean squared-log-probability KL proxy','#D55E00'),
              ('clip_frac','(f) PPO clipping','Mean clipped fraction','#56B4E9')]
    steps = np.array([r['iteration'] for r in rows])
    resumes = [rows[i]['iteration'] for i in range(1,len(rows)) if rows[i]['session']!=rows[i-1]['session']]
    for ax,(key,title,ylabel,color) in zip(axes.flat,panels):
        values = np.array([r[key] for r in rows])
        source = np.log(values) if key=='speedup' else values
        smooth = np.array([np.mean(source[max(0,i-window+1):i+1]) for i in range(len(source))])
        if key=='speedup': smooth = np.exp(smooth)
        ax.plot(steps,values,color=color,alpha=.22,lw=.65)
        ax.plot(steps,smooth,color=color,lw=1.8)
        if key in ('entropy','approx_kl'):
            ax.set_yscale('symlog',linthresh=1e-10 if key=='entropy' else 1e-6)
        ax.set(title=title,ylabel=ylabel,xlim=(1,len(rows)),xlabel='Completed training iteration')
        ax.grid(alpha=.18)
        for iteration in resumes:
            ax.axvline(iteration,color='.45',ls=':',lw=1)
    fig.suptitle(f'MatMul RL learning curves — {len(rows):,} completed iterations\n'
                 f'Historical sampled training batches; trailing {window}-iteration smoothing',fontsize=13)
    handles = [Line2D([0],[0],color='.5',alpha=.35,lw=1,label='Per iteration'),
               Line2D([0],[0],color='.2',lw=1.8,label=f'Trailing {window} iterations'),
               Line2D([0],[0],color='.45',ls=':',label='Resume at iteration '+','.join(map(str,resumes)))]
    axes[0,0].legend(handles=handles,frameon=False,fontsize=8,loc='lower right')
    fig.savefig(TRAIN/'learning_curve.png',dpi=300,facecolor='white')
    plt.close(fig)


def write_summary(rows, metrics, config, window):
    import numpy as np
    entropy = np.array([r['entropy'] for r in rows])
    above = np.flatnonzero(entropy>=.001)
    below_since = int(above[-1]+2) if len(above) else 1
    nonzero = [r['iteration'] for r in rows if r['approx_kl']>0]
    def gm(a,b):
        return math.exp(statistics.fmean(math.log(r['speedup']) for r in rows[a-1:b]))
    recent, previous = gm(901,1000), gm(801,900)
    lines = ['# MatMul learning curves', '',
             '![Training learning curves](learning_curve.png)', '',
             '**Assessment: training performance has plateaued and the sampled policy has become '
             'effectively deterministic. The logs are consistent with convergence to its current '
             'strategy, including possible premature convergence; they do not establish an optimal '
             'schedule or convergence of held-out performance.**', '',
             f'The learning curve rises rapidly during approximately the first 80–100 iterations. '
             f'Geometric mean training speedup is {previous:.3f}× over iterations 801–900 and '
             f'{recent:.3f}× over 901–1000 ({100*(recent/previous-1):+.2f}%). '
             'There is no sustained late improvement in these windows.', '',
             f'Mean logged PPO entropy remains below **0.001 nats from iteration {below_since}** '
             f'onward and is around {statistics.fmean(entropy[-100:]):.2g} over the final 100 iterations. '
             f'The logged policy-change proxy is exactly zero after iteration {max(nonzero)}. '
             'Low entropy plus a flat performance curve suggests the policy has settled on its '
             'choices; low entropy alone does not show that those choices are good. Value loss '
             'can keep declining as the critic fits returns while action probabilities barely change.', '',
             '## Window summaries — geometric means saved in Markdown', '',
             '| Iterations | Training geometric mean speedup | Mean episode return | Mean PPO entropy (nats) | Mean value loss |',
             '| --- | ---: | ---: | ---: | ---: |']
    for a,b in [(1,50),(51,100),(101,200),(201,400),(401,600),(601,800),(801,900),(901,1000)]:
        group = rows[a-1:b]
        mean = lambda key: statistics.fmean(r[key] for r in group)
        lines.append(f'| {a}–{b} | {gm(a,b):.4f}× | {mean("return"):.4f} | {mean("entropy"):.4g} | {mean("value_loss"):.4f} |')
    lines += ['', '## Reading and reproducing the figure', '',
              f'- {len(rows)} completed PPO iterations, {config["bench_count"]} sampled training benchmarks '
              f'per iteration; {len(metrics["speedup"]):,} speedup entries, '
              f'{len(metrics["reward"]):,} transition rewards, '
              f'{len(metrics["value_loss"]):,} PPO minibatch updates.',
              '- Raw lines summarize one iteration. Thick lines use a trailing '
              f'{window}-iteration window, with partial windows at the beginning. Speedup smoothing '
              'uses geometric means; other signals use arithmetic means. Entropy and KL-proxy axes '
              'use symmetric-log scales so very small values and exact zeros remain visible.',
              '- Reward is the sum of all transition rewards divided by the 64 sampled benchmarks, '
              'rather than mean reward per action. Successful terminal reward is log10(speedup); '
              'transformation/execution penalties remain included. PPO entropy and losses are '
              'averaged across the minibatches in that iteration.',
              '- Iteration boundaries and variable trajectory lengths come from the two saved Slurm '
              'stdout logs. The loader uses drop_last=True: updates = epochs × floor(trajectory length / batch size). '
              'Every metric count is checked against those boundaries. Iteration 992 was interrupted '
              'during its first collection; resumed iterations 992–1000 finish the history. '
              'The raw train/entropy file contains 320 extra entries from that abandoned rollout, '
              'so the figure uses the correctly aligned PPO entropy_loss stream instead.',
              '- These are exploratory training measurements on varying sampled batches, possibly '
              'using cached timings. Training scalar logs alone do not certify numerical correctness; '
              'failed execution may be logged as speedup 1.0 (none of these 64,000 entries equals 1). '
              'These training timings are not the paired oracle measurements or a fixed held-out learning curve.',
              '- Only model_1000 has the completed held-out campaign here. Establishing generalization '
              'convergence requires evaluating several saved checkpoints on the same fixed evaluation '
              'benchmarks under the same timing/correctness protocol. No such evaluations were launched.', '',
              'From the repository root:', '', '```bash', 'conda activate mlir',
              'python experiments/02_matmul_study/plot_learning.py', '```', '',
              'Inputs: `results/train/agent/logs/train/{final_speedup,reward}`, '
              '`results/train/agent/logs/train_ppo/{entropy_loss,value_loss,approx_kl,clip_frac}`, '
              '`results/train/config.json`, and `logs/train_*.out`. No checkpoints or source logs are modified.', '']
    (TRAIN/'LEARNING_CURVE.md').write_text('\n'.join(lines))


def main():
    import numpy as np
    config = json.loads((TRAIN/'config.json').read_text())
    if config['reuse_experience'] != 'none':
        raise ValueError('This plot expects the saved no-replay training configuration')
    records = read_iterations(sorted((HERE/'logs').glob('train_*.out')),config['ppo_epochs'],config['ppo_batch_size'])
    if len(records) != 1000:
        raise ValueError('Expected the completed model_1000 history')
    paths = dict(speedup='train/final_speedup',reward='train/reward',entropy_loss='train_ppo/entropy_loss',
                 value_loss='train_ppo/value_loss',approx_kl='train_ppo/approx_kl',clip_frac='train_ppo/clip_frac')
    metrics = {name:np.loadtxt(TRAIN/'agent/logs'/path,ndmin=1).tolist() for name,path in paths.items()}
    rows = aggregate(records,metrics,config['bench_count'])
    plot(rows,25)
    write_summary(rows,metrics,config,25)
    print(f'Plotted {len(rows)} completed iterations: {TRAIN/"learning_curve.png"}')
    print(TRAIN/'LEARNING_CURVE.md')


if __name__ == '__main__':
    main()
