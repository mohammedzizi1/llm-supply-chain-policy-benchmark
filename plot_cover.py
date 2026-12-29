"""Render a benchmark results figure from classification.csv and comparison.csv."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parent


def all_rows(filename):
    with (ROOT / filename).open(newline='', encoding='utf-8') as stream:
        return [r for r in csv.DictReader(stream) if r['model'] == 'ALL']


classification = next(r for r in all_rows('classification.csv') if r['arm'] == 'all')
N = int(classification['n'])
labels = ['PFA', 'CFA', 'VFA', 'DLA', 'Hybrid', 'Other, unclear\nor disputed']
counts = [int(classification[key]) for key in ['PFA', 'CFA', 'VFA', 'DLA', 'HYBRID']]
counts += [sum(int(classification[key]) for key in ['OTHER', 'UNCLEAR', 'DISAGREE'])]
assert sum(counts) == N
freq = [100 * c / N for c in counts]

comparison = {r['arm']: r for r in all_rows('comparison.csv')}
conditions = ['hidden', 'shown', 'numbers']
correct = [int(comparison[k]['correct']) for k in conditions]
trials = [int(comparison[k]['n']) for k in conditions]
accuracy = [100 * c / n for c, n in zip(correct, trials)]

# Shared presentation: white ground, limited palette, aligned panels.
ink = '#223340'
blue = '#386C8A'
muted = '#70818B'
grid = '#DBE4E8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'text.color': ink, 'axes.labelcolor': ink,
                     'xtick.color': muted, 'ytick.color': ink})
fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor='white')
fig.text(.055, .904, 'Language models and decision policies', fontsize=26, weight='bold', ha='left')
fig.text(.055, .850, 'Open-weight models  |  Synthetic supply chain decisions  |  Powell’s four policy classes',
         fontsize=13, color='#50616B', ha='left')
fig.add_artist(plt.Line2D([.055, .945], [.808, .808], color=grid, lw=1.2, transform=fig.transFigure))
fig.text(.055, .753, 'A   Open proposal classification', fontsize=16, weight='bold')
fig.text(.055, .713, f'{N} longer responses, no policy-class guidance', fontsize=12, color=muted)
fig.text(.555, .753, 'B   Policy selection accuracy', fontsize=16, weight='bold')
fig.text(.555, .713, f'{trials[0]} choices per condition; four candidate rules', fontsize=12, color=muted)


def format_axis(ax, maximum, step):
    ax.set_xlim(0, maximum)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=grid, linewidth=0.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', length=0, pad=7, labelsize=11)
    ax.axvline(0, color=grid, linewidth=1)


left = fig.add_axes([.193, .235, .282, .420])
ys = list(range(len(labels)))
left.barh(ys, freq, color=[blue] * 5 + ['#9BAAB3'], height=.60)
left.set_yticks(ys, labels)
left.invert_yaxis()
format_axis(left, 65, 20)
for y, value, count in zip(ys, freq, counts):
    left.text(value + 1.3, y, f'{value:.1f}%  ({count})', va='center', fontsize=11, color=ink)

fig.add_artist(plt.Line2D([.522, .522], [.185, .770], color=grid, lw=1.0, transform=fig.transFigure))
right = fig.add_axes([.715, .235, .24, .420])
right_labels = ['Descriptions only', 'Descriptions\n+ exact costs', 'Costs only']
ry = list(range(len(conditions)))
right.barh(ry, accuracy, color=blue, height=.52)
right.set_yticks(ry, right_labels)
right.invert_yaxis()
format_axis(right, 47, 10)
right.axvline(25, color='#98592B', linewidth=1.8, linestyle=(0, (4, 3)))
for y, value, count, n in zip(ry, accuracy, correct, trials):
    right.text(max(accuracy) + 1.5, y, f'{value:.1f}%  ({count}/{n})', va='center', fontsize=10.5, color=ink)
fig.text(.715, .157, '– –  25% uniform-choice baseline', fontsize=11, color='#98592B')
fig.add_artist(plt.Line2D([.055, .945], [.125, .125], color=grid, lw=1, transform=fig.transFigure))
fig.text(.055, .079, 'Classification uses two blinded AI reviewers; repeated evaluations share scenarios.',
         fontsize=10.5, color='#50616B')
fig.text(.055, .046, 'Source: classification.csv and comparison.csv. Frequencies and accuracies calculated from counts.',
         fontsize=10.5, color='#50616B')
fig.savefig(ROOT / 'benchmark-results.jpg', dpi=100, facecolor='white',
            pil_kwargs={'quality': 95, 'subsampling': 0})
print(f'Classification counts: {counts}; total {N}')
print(f'Correct choices: {list(zip(conditions, correct, trials))}')
