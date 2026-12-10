"""Extra report figures and diagnostic tables for the Guzheng glove paper.

Run from the repository root after the main analysis:
    python3 analysis/paper_figures.py data results paper/figures

Writes vector PDFs to the figure directory and diagnostic CSV files to the
results directory. Uses the same detector, filter, window and least-squares
scores as guzheng_analysis.py, so the counts match results/metrics.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import guzheng_analysis as g

FINGERS = ['Thumb', 'Index', 'Middle', 'Ring']
FCOL = ['#0072B2', '#D55E00', '#009E73', '#95559B']   # same order as the signals figure
INK, SOFT, GRID = '#222222', '#6b6b6b', '#d9d9d9'
SETS = [('Pressure', 0, 16), ('IMU', 16, 40), ('Combined', 0, 40)]
SET_COL = ['#c9d6e3', '#5b8db8', '#1f4e79']           # one hue, light to dark
CH = ['P$_T$', 'P$_I$', 'P$_M$', 'P$_R$', 'a$_x$', 'a$_y$', 'a$_z$', 'ω$_x$', 'ω$_y$', 'ω$_z$']
STYLE = {'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
         'ytick.labelsize': 7, 'legend.fontsize': 7, 'pdf.fonttype': 42,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .5,
         'xtick.major.size': 2, 'ytick.major.size': 2, 'axes.edgecolor': SOFT,
         'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.labelcolor': INK, 'text.color': INK}
COL_W = 3.45


def median3(raw):
    v = np.asarray(raw)
    p = np.pad(v, ((1, 1), (0, 0)), mode='edge')
    return np.median(np.stack([p[k:k + len(v)] for k in range(3)]), axis=0)


def describe(w):
    return np.stack([w.max(0), w.min(0), w.mean(0), w.std(0)], axis=1).ravel()


def load_events(data):
    """Retained windows with the same rules as guzheng_analysis.analyze."""
    out = []
    for take, order in g.TRIALS.items():
        t, raw = g.load_trial(data / (take + '.csv'))
        v = median3(raw)
        groups = []
        for i in g.detect(t, raw):
            if not groups or t[i] - t[groups[-1][-1]] > 3.8:
                groups.append([])
            groups[-1].append(i)
        for b, grp in enumerate(groups):
            if len(groups) != 4 or len(grp) != 10:
                continue
            for i in grp:
                if 30 <= i < len(v) - 30:
                    w = v[i - 30:i + 31]
                    out.append(dict(take=take, finger=int(order[b]), window=w, x=describe(w)))
    return out


def fit_ols(a, b):
    mean, sd = a.mean(0), a.std(0)
    sd[sd < 1e-10] = 1
    z = (a - mean) / sd
    beta = np.linalg.lstsq(np.column_stack([z, np.ones(len(z))]), np.eye(4)[b], rcond=None)[0]
    return mean, sd, beta


def predict(model, a):
    mean, sd, beta = model
    return (np.column_stack([(a - mean) / sd, np.ones(len(a))]) @ beta).argmax(1)


def write_csv(path, header, rows):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fig_smoothing(data, out):
    """Raw vs smoothed signals around one training pluck."""
    t, raw = g.load_trial(data / 'pluck_train_04.csv')
    t, raw = np.asarray(t), np.asarray(raw)
    speed = np.hypot.reduce(raw[:, 7:], axis=1) if hasattr(np.hypot, 'reduce') else None
    speed = np.sqrt((raw[:, 7:] ** 2).sum(1))
    smooth = np.asarray(g.angular_speed(raw))
    med = median3(raw)
    # Pick the training pluck whose scheduled-finger channel has the largest isolated spike.
    peaks = g.detect(t, raw)
    best, best_i = -1, peaks[0]
    for i in peaks[5:35]:
        seg = raw[i - 30:i + 31, 0:4]
        spike = (seg - median3(raw)[i - 30:i + 31, 0:4]).max()
        if spike > best:
            best, best_i = spike, i
    i = best_i
    sl = slice(i - 60, i + 61)
    tt = t[sl] - t[i]
    ch = int(np.argmax((raw[i - 30:i + 31, :4] - med[i - 30:i + 31, :4]).max(0)))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(2, 1, figsize=(COL_W, 2.45), sharex=True, layout='constrained')
        ax[0].plot(tt, speed[sl], color='#9fb7cc', lw=.8, label='Raw |ω|')
        ax[0].plot(tt, smooth[sl], color='#1f4e79', lw=1.4, label='5-sample mean')
        ax[0].axhline(80, color=SOFT, ls='--', lw=.7)
        ax[0].text(tt[0], 84, '80 °/s threshold', color=SOFT, fontsize=7, va='bottom')
        ax[0].set_ylabel('Angular speed\n(°/s)')
        ax[0].legend(frameon=False, loc='upper right', handlelength=1.4)
        ax[1].plot(tt, raw[sl, ch], color='#e2b49a', lw=.8, label='Raw ADC')
        ax[1].plot(tt, med[sl, ch], color='#9b4528', lw=1.4, label='3-sample median')
        ax[1].set_ylabel(f'{FINGERS[ch]} pad\n(ADC counts)')
        ax[1].set_xlabel('Time from motion peak (s)')
        ax[1].legend(frameon=False, loc='upper right', handlelength=1.4)
        for a in ax:
            a.grid(axis='y', color=GRID, lw=.4)
            a.axvline(0, color=INK, lw=.5, alpha=.4)
        ax[0].set_title('(a) Gyroscope magnitude', loc='left')
        ax[1].set_title('(b) One finger-pad channel', loc='left')
        fig.savefig(out / 'smoothing.pdf')
        plt.close(fig)
    return dict(spike_ch=FINGERS[ch], t_peak=float(t[i]))


def fig_window(data, out):
    """How one candidate is grouped, centred and cut into a 61-sample window."""
    t, raw = g.load_trial(data / 'pluck_train_04.csv')
    t = np.asarray(t)
    smooth = np.asarray(g.angular_speed(raw))
    peaks = g.detect(t, raw)
    c = peaks[12]
    lo, hi = c - 140, c + 160
    tt = t[lo:hi]
    s = smooth[lo:hi]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COL_W, 1.75), layout='constrained')
        ax.axvspan(t[c - 30], t[c + 30], color='#d7e3ee', lw=0, zorder=0)
        ax.plot(tt, s, color='#1f4e79', lw=1.1, zorder=2)
        above = s >= 80
        ax.scatter(tt[above], s[above], s=5, color='#9b4528', zorder=3, lw=0, label='≥ 80 °/s')
        ax.axhline(80, color=SOFT, ls='--', lw=.7)
        for p in peaks:
            if lo <= p < hi:
                ax.plot(t[p], smooth[p], marker='v', ms=5, color=INK, zorder=4)
        ax.annotate('centre = highest\nsmoothed speed', xy=(t[c], smooth[c]), xytext=(t[c] + .45, smooth[c] - 10),
                    fontsize=7, arrowprops=dict(arrowstyle='-', lw=.5, color=INK), va='top')
        ax.text(t[c - 30] - .03, max(s) * 1.05, '61-sample\nwindow', ha='right', va='top', fontsize=7, color='#1f4e79')
        ax.set(xlim=(tt[0], tt[-1]), ylim=(0, max(s) * 1.12), xlabel='Time in training take 04 (s)',
               ylabel='Smoothed speed (°/s)')
        ax.grid(axis='y', color=GRID, lw=.4)
        ax.legend(frameon=False, loc='center right', handletextpad=.2)
        fig.savefig(out / 'event_window.pdf')
        plt.close(fig)


def fig_weights(model, out):
    w = np.asarray(model[2][:-1]).T          # 4 x 40 standardised weights
    cmap = LinearSegmentedColormap.from_list('div', ['#1f4e79', '#f2f2f2', '#9b4528'])
    lim = np.abs(w).max()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COL_W, 1.55), layout='constrained')
        im = ax.imshow(w, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto', interpolation='nearest')
        ax.set_yticks(range(4), FINGERS)
        ax.set_xticks([1.5 + 4 * k for k in range(10)], CH)
        for k in range(1, 10):
            ax.axvline(4 * k - .5, color='white', lw=1.2)
        ax.axvline(15.5, color=INK, lw=.8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.015)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6, length=1.5)
        cb.set_label('Weight', fontsize=7)
        fig.savefig(out / 'weights.pdf')
        plt.close(fig)


def accuracy_tables(ev):
    X = np.array([e['x'] for e in ev])
    y = np.array([e['finger'] for e in ev])
    take = np.array([e['take'] for e in ev])
    train = np.char.startswith(take, 'pluck_train')
    trains = sorted(set(take[train]))
    tests = sorted(set(take[~train]))
    cv, test, conf = {}, {}, {}
    for name, a, b in SETS:
        z = X[:, a:b]
        cv[name] = []
        for tk in trains:
            hold = take == tk
            m = fit_ols(z[train & ~hold], y[train & ~hold])
            p = predict(m, z[hold])
            cv[name].append((int((p == y[hold]).sum()), int(hold.sum())))
        m = fit_ols(z[train], y[train])
        p = predict(m, z[~train])
        test[name] = [(int((p[take[~train] == tk] == y[~train][take[~train] == tk]).sum()),
                       int((take[~train] == tk).sum())) for tk in tests]
        mat = np.zeros((4, 4), int)
        np.add.at(mat, (y[~train], p), 1)
        conf[name] = mat
        if name == 'Combined':
            final = m
    return cv, test, conf, final, trains, tests


def fig_accuracy(cv, test, out):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True, layout='constrained')
        for ax, res, title in [(axes[0], cv, '(a) Held-out training take'), (axes[1], test, '(b) Separate test take')]:
            for j, (name, _, _) in enumerate(SETS):
                acc = [100 * c / n for c, n in res[name]]
                ax.bar(np.arange(4) + (j - 1) * .26, acc, width=.24, color=SET_COL[j], label=name, lw=0)
            ax.axhline(25, color=SOFT, ls='--', lw=.7)
            ax.set_xticks(range(4), ['01', '02', '03', '04'])
            ax.set_title(title, loc='left')
            ax.set_xlabel('Take')
            ax.grid(axis='y', color=GRID, lw=.4)
            ax.set_axisbelow(True)
        axes[0].set_ylabel('Correct (%)')
        axes[0].set_ylim(0, 85)
        axes[0].text(-.45, 26, 'chance', fontsize=6.5, color=SOFT, ha='left', va='bottom')
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='outside upper center', ncol=3,
                   handlelength=1)
        fig.savefig(out / 'accuracy_by_take.pdf')
        plt.close(fig)


def fig_confusion(mat, out):
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f7fa', '#1f4e79'])
    rec = mat / mat.sum(1, keepdims=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(1.85, 1.65), layout='constrained')
        ax.imshow(rec, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{mat[i, j]}', ha='center', va='center', fontsize=8,
                        color='white' if rec[i, j] > .45 else INK)
        ax.set_xticks(range(4), [f[0] for f in FINGERS])
        ax.set_yticks(range(4), [f[0] for f in FINGERS])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Scheduled')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.savefig(out / 'confusion.pdf')
        plt.close(fig)


def eta2(X, lab):
    tot = ((X - X.mean(0)) ** 2).sum(0)
    between = sum((lab == u).sum() * (X[lab == u].mean(0) - X.mean(0)) ** 2 for u in np.unique(lab))
    return between / np.maximum(tot, 1e-12)


def fig_diagnostics(ev, data, out, res):
    X = np.array([e['x'] for e in ev])
    y = np.array([e['finger'] for e in ev])
    take = np.array([e['take'] for e in ev])
    rng = np.array([np.ptp(e['window'][:, :4], axis=0) for e in ev])
    own = rng[np.arange(len(y)), y]
    mean_rng = np.array([[rng[y == f, c].mean() for c in range(4)] for f in range(4)])
    rest_sd = []
    for r in ['rest_start', 'rest_end']:
        _, a = g.load_trial(data / (r + '.csv'))
        rest_sd.append(np.asarray(a)[:, :4].std(0))
    rest_sd = np.mean(rest_sd, axis=0)
    et, ef = eta2(X, take), eta2(X, y)
    keep = X.std(0) > 1e-9                     # pressure minima are always zero
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f7fa', '#9b4528'])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.85), layout='constrained',
                               gridspec_kw={'width_ratios': [1, 1.25]})
        im = ax[0].imshow(mean_rng, cmap=cmap, vmin=0, vmax=12)
        for i in range(4):
            for j in range(4):
                ax[0].text(j, i, f'{mean_rng[i, j]:.1f}', ha='center', va='center', fontsize=6.5)
        ax[0].set_xticks(range(4), ['T', 'I', 'M', 'R'])
        ax[0].set_yticks(range(4), ['T', 'I', 'M', 'R'])
        ax[0].set_xlabel('Pressure channel')
        ax[0].set_ylabel('Scheduled finger')
        ax[0].tick_params(length=0)
        for s in ax[0].spines.values():
            s.set_visible(False)
        ax[0].set_title('(a) Mean range (ADC)', loc='left')
        p = np.arange(40) < 16
        ax[1].plot([0, .6], [0, .6], color=SOFT, lw=.6, ls='--')
        ax[1].scatter(et[p & keep], ef[p & keep], s=14, marker='s', color='#9b4528', lw=0, label='Pressure feature')
        ax[1].scatter(et[~p], ef[~p], s=14, marker='o', color='#1f4e79', lw=0, label='IMU feature')
        ax[1].set(xlim=(0, .6), ylim=(0, .6), xlabel='Share explained by take',
                  ylabel='Share explained by finger')
        ax[1].legend(frameon=False, loc='upper right', handletextpad=.1, borderaxespad=0)
        ax[1].set_title('(b) Between-group variance', loc='left')
        fig.savefig(out / 'diagnostics.pdf')
        plt.close(fig)
    rows = [('own_channel_largest_range_pct', round(100 * np.mean(rng.argmax(1) == y), 1)),
            ('own_channel_mean_range_adc', round(own.mean(), 2)),
            ('all_channel_mean_range_adc', round(rng.mean(), 2)),
            ('rest_noise_sd_adc_mean', round(rest_sd.mean(), 2)),
            ('imu_median_eta2_finger', round(float(np.median(ef[~p])), 3)),
            ('imu_median_eta2_take', round(float(np.median(et[~p])), 3)),
            ('pressure_median_eta2_finger', round(float(np.median(ef[p & keep])), 3)),
            ('pressure_median_eta2_take', round(float(np.median(et[p & keep])), 3)),
            ('imu_features_take_gt_finger', int((et[~p] > ef[~p]).sum())),
            ('pressure_features_take_gt_finger', int((et[p & keep] > ef[p & keep]).sum())),
            ('pressure_features_nonconstant', int((p & keep).sum()))]
    write_csv(res / 'diagnostics.csv', ['quantity', 'value'], rows)
    return dict(rows)


def inventory(data, res):
    rows = []
    for path in sorted(data.glob('*.csv')):
        t, raw = g.load_trial(path)
        n = len(t)
        rows.append((path.stem, n, round(t[-1], 1), round((n - 1) / t[-1], 2)))
    write_csv(res / 'data_inventory.csv', ['recording', 'rows', 'duration_s', 'rate_hz'], rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', type=Path)
    ap.add_argument('results', type=Path)
    ap.add_argument('figures', type=Path)
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    a.figures.mkdir(parents=True, exist_ok=True)
    ev = load_events(a.data)
    cv, test, conf, final, trains, tests = accuracy_tables(ev)
    rows = []
    for name, _, _ in SETS:
        for tk, (c, n) in zip(trains, cv[name]):
            rows.append(('cv', name, tk, c, n))
        for tk, (c, n) in zip(tests, test[name]):
            rows.append(('test', name, tk, c, n))
    write_csv(a.results / 'ols_by_take.csv', ['split', 'inputs', 'take', 'correct', 'evaluated'], rows)
    for name, _, _ in SETS:
        print(name, 'CV', sum(c for c, _ in cv[name]), 'test', sum(c for c, _ in test[name]))
    print(fig_smoothing(a.data, a.figures))
    fig_window(a.data, a.figures)
    fig_weights(final, a.figures)
    fig_accuracy(cv, test, a.figures)
    fig_confusion(conf['Combined'], a.figures)
    print(fig_diagnostics(ev, a.data, a.figures, a.results))
    for r in inventory(a.data, a.results):
        print(r)


if __name__ == '__main__':
    main()
