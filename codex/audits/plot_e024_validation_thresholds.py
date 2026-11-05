"""Publication-style figure from the frozen validation threshold CSV; no rescoring."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/E024/oracle-threshold-study'


def main():
    source = STUDY / 'validation-thresholds.csv'
    original = source.read_bytes()
    with source.open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['split'] == 'dev' and r['variant'] == 'raw']
    x = np.array([float(r['threshold']) for r in rows])
    assert np.array_equal(x, np.arange(11) / 10)
    locked = json.loads((STUDY / 'threshold_locked.json').read_text(encoding='utf-8'))
    chosen = locked['threshold']
    selected = list(x).index(chosen)
    r1 = np.array([100 * float(r['rouge1_f1']) for r in rows])
    assert int(np.argmax(r1)) == selected
    fraction = np.array([100 * float(r['one_sentence_fraction']) for r in rows])
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.labelsize': 10, 'axes.edgecolor': '#CBD2DA', 'axes.linewidth': .8,
        'text.color': '#172B40', 'axes.labelcolor': '#34465A',
        'xtick.color': '#526275', 'ytick.color': '#526275',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    fig = plt.figure(figsize=(12.6, 8.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], left=.075, right=.97,
                           bottom=.17, top=.79, hspace=.72, wspace=.29)
    fig.text(.075, .955, 'E024 | Pengaruh threshold pada validation', fontsize=20, weight='bold')
    fig.text(.075, .916, '10.972 dokumen  •  Raw macro ROUGE F1 × 100  •  Checkpoint epoch 8, tanpa retraining',
             fontsize=10.5, color='#526275')
    fig.text(.075, .872, f'Garis putus-putus: threshold terpilih {chosen:.1f}, berdasarkan ROUGE-1 F1 tertinggi.',
             fontsize=10, color='#526275')

    def style(ax):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E8ECF1', linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=.6)
        ax.set_xlim(-.025, 1.025)
        ax.set_xticks(np.arange(0, 1.01, .2))
        ax.xaxis.set_minor_locator(MultipleLocator(.1))
        ax.axvline(chosen, color='#78899B', linestyle=(0, (4, 4)), linewidth=1.1, zorder=1)
        ax.set_xlabel('Threshold sigmoid')

    colors = ['#176B9A', '#138776', '#B25C1D']
    for col, (key, label, color) in enumerate(zip(
            ['rouge1_f1', 'rouge2_f1', 'rougeL_f1'], ['ROUGE-1', 'ROUGE-2', 'ROUGE-L'], colors)):
        ax = fig.add_subplot(grid[0, col])
        values = np.array([100 * float(r[key]) for r in rows])
        best = int(np.argmax(values))
        style(ax)
        ax.plot(x, values, color=color, linewidth=2.1, marker='o', markersize=4,
                markeredgecolor='white', markeredgewidth=.6, zorder=3)
        ax.scatter([chosen], [values[selected]], marker='D', s=55, color=color,
                   edgecolor='white', linewidth=1, zorder=4)
        ax.set_title(f'{chr(65 + col)}  {label}', loc='left', weight='bold', pad=29)
        ax.text(0, 1.065, f'Maksimum {values[best]:.4f} pada t = {x[best]:.1f}',
                transform=ax.transAxes, fontsize=9, color='#526275')
        ax.set_ylabel('F1 × 100')
        span = float(values.max() - values.min())
        ax.set_ylim(values.min() - .12 * span, values.max() + .18 * span)

    ax = fig.add_subplot(grid[1, :])
    style(ax)
    ax.plot(x, fraction, color='#6851A2', linewidth=2.1, marker='o', markersize=4.5,
            markeredgecolor='white', markeredgewidth=.6, zorder=3)
    ax.fill_between(x, 0, fraction, color='#6851A2', alpha=.065)
    ax.scatter([chosen], [fraction[selected]], marker='D', s=58, color='#6851A2',
               edgecolor='white', linewidth=1, zorder=4)
    ax.annotate(f'{fraction[selected]:.2f}% pada t = {chosen:.1f}',
                xy=(chosen, fraction[selected]), xytext=(.29, 33),
                fontsize=10, color='#6851A2', weight='bold',
                arrowprops={'arrowstyle': '-', 'color': '#A196BA', 'lw': 1})
    ax.set_title('D  Proporsi ringkasan satu kalimat', loc='left', weight='bold', pad=12)
    ax.set_ylabel('Dokumen validation')
    ax.set_ylim(-3, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xticks(x)
    fig.text(.075, .10, f'Pada t = {chosen:.1f}: ROUGE-1 naik {r1[selected] - r1[0]:.4f} poin dari baseline; '
             f'{fraction[selected]:.2f}% ringkasan berisi satu kalimat.', fontsize=10, weight='bold')
    fig.text(.075, .067, 'Minimal 1, maksimal 2 kalimat; trigram blocking tetap. Sumbu ROUGE memakai rentang berbeda dan tidak dimulai dari nol.',
             fontsize=8.5, color='#657386')
    fig.text(.075, .043, 'Eksperimen eksploratif satu seed; garis menghubungkan titik grid yang diuji. Tidak ada interval ketidakpastian.',
             fontsize=8.5, color='#657386')
    folder = STUDY / 'figures'
    folder.mkdir(exist_ok=True)
    outputs = []
    for ext in ('png', 'pdf', 'svg'):
        path = folder / f'e024-validation-thresholds.{ext}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.18)
        outputs.append(path)
    plt.close(fig)
    assert source.read_bytes() == original, 'Frozen metric CSV changed'
    receipt = {'source': str(source.relative_to(ROOT)), 'source_sha256': hashlib.sha256(original).hexdigest(),
               'selected_threshold': chosen, 'matplotlib_version': matplotlib.__version__,
               'outputs_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}}
    (folder / 'figure-provenance.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'outputs': [str(p) for p in outputs], 'selected_threshold': chosen}, indent=2))


if __name__ == '__main__':
    main()
