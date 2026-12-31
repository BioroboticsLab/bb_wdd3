"""Figure and LaTeX table of the simulation scripts/simulate_added_runs.py (numbers copied from its log, job 27070555).
Writes sbatch/figures/added_runs_simulation.{png,pdf,tex}."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N = [0, 25, 50, 100, 200, 500, 1000, 2216]
TOP = dict(map=[.397, .421, .437, .459, .490, .535, .575, .636], rec=[.757, .760, .763, .769, .781, .809, .843, .891],
           prec=[.293, .298, .304, .314, .336, .401, .509, .773])
RAND_MAP = [.397, .398, .399, .403, .411, .430, .480, .636]        # random choice of the candidates (seed 0)
X = list(range(len(N)))
BLUE, ORANGE, INK, GREY, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True)
for ax in (a1, a2):
    ax.set_xticks(X); ax.set_xticklabels([str(n) for n in N]); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel('candidates added to the labels as real runs')

a1.plot(X, TOP['map'], color=BLUE, lw=2, marker='o', ms=6, mec='white', mew=1.5)
a1.plot(X, RAND_MAP, color=ORANGE, lw=2, marker='o', ms=6, mec='white', mew=1.5)
a1.text(X[-3] - 0.1, TOP['map'][-3] + 0.025, 'most confident first', color=INK, ha='right', fontsize=9.5)
a1.text(X[4] + 0.1, 0.372, 'random choice', color=INK, ha='left', fontsize=9.5)
a1.scatter([X[0]], [TOP['map'][0]], s=70, color=INK, zorder=5)
a1.annotate('now 0.397', (X[0], TOP['map'][0]), xytext=(0.2, 0.43), fontsize=9.5, color=INK)
a1.set_ylabel('whole-video mAP'); a1.set_ylim(0.35, 0.66)

a2.plot(X, TOP['prec'], color=BLUE, lw=2, marker='o', ms=6, mec='white', mew=1.5)
a2.text(X[-3], TOP['prec'][-3] + 0.07, 'same for any choice', color=INK, ha='right', fontsize=9.5)
a2.set_ylabel('precision'); a2.set_ylim(0.2, 0.82)
for ax, d, k in ((a1, TOP['map'], 'map'), (a2, TOP['prec'], 'prec')):
    ax.annotate(f'{d[-1]:.2f}', (X[-1], d[-1]), xytext=(-4, 8), textcoords='offset points', ha='right', fontsize=9.5, color=INK)

fig.suptitle('Simulated: what if the model\'s unmatched whole-video runs were real waggle runs?', x=0.01, ha='left', fontsize=11.5, color=INK, fontweight='bold')
fig.text(0.01, 0.855, 'Candidates are added to the labels exactly as predicted (upper bound). 123 validation recordings, full frame, whole video,\n'
         'runs of at least 0.2 s with confidence of at least 0.5. Recall rises from 0.76 to 0.89.', fontsize=8.5, color=GREY, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.84))
os.makedirs('sbatch/figures', exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(f'sbatch/figures/added_runs_simulation.{ext}', dpi=200, facecolor='white')

rows = []
for i, n in enumerate(N):
    rows.append(f"{n} & {TOP['map'][i]:.3f} & {RAND_MAP[i]:.3f} & {TOP['rec'][i]:.3f} & {TOP['prec'][i]:.3f} \\\\")
tex = ("\\begin{table}[h]\n\\centering\n\\caption{Simulated effect of adding model-suggested runs to the validation labels (whole-video full-frame evaluation, "
       "123 recordings, runs of at least 0.2\\,s with confidence of at least 0.5). Candidates are added exactly as predicted, so the numbers are an upper bound. "
       "Recall and precision are the same for both choices.}\n\\begin{tabular}{rcccc}\n\\hline\n"
       "added runs & mAP (most confident) & mAP (random) & recall & precision \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
open('sbatch/figures/added_runs_simulation.tex', 'w').write(tex)
print('written')
