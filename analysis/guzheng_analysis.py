"""Guzheng pluck analysis (Python 3; install dependencies from requirements.txt).
Single recording: python3 analysis/guzheng_analysis.py data/pluck_test_01.csv results
Eight protocol files: python3 analysis/guzheng_analysis.py data results
Training audit figures: python3 analysis/guzheng_analysis.py data paper/figures --audit-rest data/rest_start.csv --rest-end data/rest_end.csv
Each input is an original recorder CSV with t_us and the ten CHANNELS below.
The file mode exports candidate times and all ten raw channels for full windows.
The directory mode fits the four-finger least-squares scores (with a logistic comparison) and exports the dashboard.
"""
import argparse
import csv
import math
import statistics as st
from pathlib import Path

NAMES = ('thumb', 'index', 'middle', 'ring')
CHANNELS = ('thumb_adc', 'index_adc', 'middle_adc', 'ring_adc',
            'ax_g', 'ay_g', 'az_g', 'gx_dps', 'gy_dps', 'gz_dps')
TRIALS = {
    'pluck_train_01_v3': '0123', 'pluck_train_02': '1032',
    'pluck_train_03_v2': '2103', 'pluck_train_04': '3210',
    'pluck_test_01': '0321', 'pluck_test_02': '1032',
    'pluck_test_03': '2103', 'pluck_test_04': '3210',
}


def load_trial(path):
    times, values = [], []
    last = None
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            stamp = int(row['t_us'])
            times.append(0 if last is None else times[-1] + ((stamp-last) % 2**32)/1e6)
            last = stamp
            values.append(tuple(float(row[c]) for c in CHANNELS))
    if not all(math.isfinite(v) for r in values for v in r):
        raise ValueError(f'Invalid values in {path}')
    return times, values


def angular_speed(values):
    speed = [math.hypot(*row[7:]) for row in values]
    return [st.mean(speed[max(0, i-2):i+3]) for i in range(len(speed))]


def detect(times, values):
    smooth = angular_speed(values)
    bursts = []
    for i, v in enumerate(smooth):
        if v < 80:
            continue
        if not bursts or times[i] - times[bursts[-1][-1]] > .45:
            bursts.append([])
        bursts[-1].append(i)
    return [max(group, key=smooth.__getitem__) for group in bursts if len(group) >= 4]


def export_windows(path, output):
    """Write a candidate index and the raw samples for each complete window."""
    times, values = load_trial(path)
    peaks = detect(times, values)
    events, windows = [], []
    for event_id, center in enumerate(peaks, 1):
        start, end = center - 30, center + 30
        complete = start >= 0 and end < len(times)
        events.append((event_id, center, round(times[center], 6),
                       'complete' if complete else 'incomplete_edge'))
        if complete:
            for i in range(start, end + 1):
                windows.append((event_id, i - center, round(times[i], 6),
                                round(times[i] - times[center], 6), *values[i]))
    write_csv(output / (path.stem + '_candidates.csv'),
              ['event_id', 'peak_row_zero_based', 'peak_time_s', 'window_status'], events)
    write_csv(output / (path.stem + '_windows.csv'),
              ['event_id', 'offset_samples', 'time_s', 'relative_time_s', *CHANNELS], windows)
    print(f'{path.name}: {len(peaks)} candidates, {len(windows) // 61} complete windows.')


def features(values, center):
    window = values[center-30:center+31]
    if len(window) != 61:
        raise ValueError('Incomplete event window')
    out = []
    for channel in zip(*window):
        out.extend((max(channel), min(channel), st.mean(channel), st.pstdev(channel)))
    return out


def write_csv(path, columns, rows):
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def audit_training(directory, output, rest_path, end_path=None):
    """Plot complete recordings and compare their low-motion intervals with dedicated rest."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    trials = [key for key in TRIALS if key.startswith('pluck_train')]
    rows, recordings = [], []
    for trial in trials:
        t, v = load_trial(directory / (trial + '.csv'))
        speed = angular_speed(v)
        peaks = detect(t, v)
        group, previous = -1, -100
        for i in peaks:
            if t[i] - previous > 3.8:
                group += 1
                ordinal = 0
            previous = t[i]
            ordinal += 1
            schedule = TRIALS[trial]
            rows.append([trial, group+1, ordinal, round(t[i],3), round(speed[i],2),
                         NAMES[int(schedule[group])] if group < 4 else 'unknown'])
        recordings.append((t, np.asarray(v), speed, peaks))
    write_csv(output/'training_audit.csv', ['trial','block','candidate_in_block','peak_s','speed_dps','scheduled_finger'],rows)
    if end_path is None:
        raise ValueError('Supply --rest-end for the second dedicated rest recording.')
    from bisect import bisect_left, bisect_right
    window = 50  # 0.50 s at the recorded 100 Hz
    valleys = []
    for t, v, speed, peaks in recordings:
        means = []
        for left, right in zip(peaks, peaks[1:]):
            if t[right] - t[left] > 3.8:
                continue
            lo = bisect_left(t, t[left] + .30)
            hi = bisect_right(t, t[right] - .30)
            if hi - lo >= window:
                rolling = np.convolve(speed[lo:hi], np.ones(window)/window, mode='valid')
                means.append(float(min(rolling)))
        valleys.append(means)
    groups = []
    for path in (rest_path, end_path):
        t, v = load_trial(path)
        speed = np.asarray(angular_speed(v))
        n = len(speed)//window
        groups.append(speed[:n*window].reshape(n, window).mean(axis=1))
    groups.extend(valleys)
    labels = ['Rest start','Rest end','01','02','03','04']
    print('Angular speed (deg/s): condition, windows, Q1, median, Q3')
    for label, group in zip(labels,groups):
        print(label, len(group), np.round(np.percentile(group,[25,50,75]),2))
    colors = ['#0072B2','#D55E00','#009E73','#95559B']
    with plt.rc_context({'font.size':8, 'xtick.labelsize':7, 'ytick.labelsize':7,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.5,
                         'xtick.major.size':2,'ytick.major.size':2,'pdf.fonttype':42}):
        fig, axes = plt.subplots(9,1,figsize=(3.48,3.25), sharex=True,
            gridspec_kw={'height_ratios':[1,1,1,1,.83,1,1,1,1]})
        fig.subplots_adjust(left=.115,right=.986,top=.92,bottom=.104,hspace=.13)
        axes[4].axis('off')
        for row,(t,v,speed,peaks) in enumerate(recordings):
            left,right=axes[row],axes[row+5]
            for ch,color in enumerate(colors):
                left.plot(t,v[:,ch],color=color,lw=.31,alpha=.8,label=NAMES[ch].title(),rasterized=True)
            right.plot(t,speed,color='#28708b',lw=.43,rasterized=True)
            right.scatter([t[i] for i in peaks],[speed[i] for i in peaks],s=1.25,c='black',linewidths=0)
            for ax,limit,tick in [(left,max(r[1][:,:4].max() for r in recordings),100),
                                  (right,max(max(r[2]) for r in recordings),200)]:
                ax.set_ylim(-limit*.04,limit*1.03)
                ax.set_yticks([tick])
                ax.set_ylabel(labels[row+2],rotation=0,ha='right',va='center',labelpad=1,fontsize=7)
        axes[0].set_title('(a) Finger-pad pressure (ADC counts)',loc='left',fontsize=8,pad=2)
        axes[5].set_title('(b) Hand angular speed (°/s)',loc='left',fontsize=8,pad=2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',
                   bbox_to_anchor=(.54,1.04),ncol=4,frameon=False,fontsize=7,columnspacing=.8,handlelength=1)
        axes[-1].set(xlim=(0,max(r[0][-1] for r in recordings)),xlabel='Time in recording (s)')
        axes[-1].set_xticks([0,20,40,60,80,100])
        fig.savefig(output/'signals.pdf',dpi=350,bbox_inches='tight',pad_inches=.02)
        plt.close(fig)
        fig, ax=plt.subplots(figsize=(3.48,1.58))
        for i, group in enumerate(groups):
            ordered=np.sort(group)
            ax.step(ordered,np.arange(1,len(group)+1)/len(group),where='post',lw=1,
                    label=['Start','End','01','02','03','04'][i],
                    linestyle='--' if i<2 else '-',color=(['#222222','#777777']+colors)[i])
        ax.set_xscale('log')
        ax.set_xticks([3,5,10,20,40],['3','5','10','20','40'])
        ax.tick_params(axis='x',which='minor',labelbottom=False)
        ax.set_xlabel('Window-mean angular speed (deg/s, log scale)',fontsize=8)
        ax.set_yticks([0,.5,1],['0','50','100'])
        ax.set_title('Windows at or below each speed (%)',loc='left',fontsize=8)
        ax.legend(frameon=False,ncol=3,fontsize=6.5,columnspacing=.65,handlelength=1)
        fig.subplots_adjust(left=.095,right=.985,bottom=.29,top=.85)
        fig.savefig(output/'rest.pdf')
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit-rest', type=Path, help='Plot all four raw training takes and check provisional finger orders.')
    parser.add_argument('--rest-end', type=Path, help='Dedicated end-of-session rest CSV for the baseline comparison.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.audit_rest:
        audit_training(args.data, args.output, args.audit_rest, args.rest_end)
        return
    if args.data.is_file():
        export_windows(args.data, args.output)
        return
    analyze(args.data, args.output)


def analyze(directory, output):
    import numpy as np

    def filtered(raw):
        values = np.asarray(raw)
        padded = np.pad(values, ((1, 1), (0, 0)), mode='edge')
        return np.median(np.stack([padded[k:k + len(values)] for k in range(3)]), axis=0)

    def describe(window):
        return np.stack([window.max(0), window.min(0), window.mean(0), window.std(0)], axis=1).ravel()

    events, blocks, vectors, labels, takes, details = [], [], [], [], [], []
    for take, order in TRIALS.items():
        times, raw = load_trial(directory / (take + '.csv'))
        values = filtered(raw)
        groups = []
        for i in detect(times, raw):
            if not groups or times[i] - times[groups[-1][-1]] > 3.8:
                groups.append([])
            groups[-1].append(i)
        for block, group in enumerate(groups):
            finger = int(order[block]) if len(groups) == 4 else None
            kept = 0
            for i in group:
                use = finger is not None and len(group) == 10 and 30 <= i < len(values)-30
                events.append((take, block+1, times[i], NAMES[finger] if finger is not None else '', int(use)))
                if use:
                    window = values[i-30:i+31]
                    vectors.append(describe(window))
                    labels.append(finger)
                    takes.append(take)
                    details.append((np.ptp(window[:, finger]), np.linalg.norm(window[:, 7:], axis=1).max()))
                    kept += 1
            blocks.append((take, block+1, len(group), kept))
    write_csv(output/'blocks.csv', ['take','block','candidates','retained'], blocks)
    write_csv(output/'events.csv', ['take','block','peak_s','scheduled_finger','retained'], events)
    x, y, file_ids = np.asarray(vectors), np.asarray(labels), np.asarray(takes)
    train = np.char.startswith(file_ids, 'pluck_train')
    test = ~train
    stats = []
    for finger, name in enumerate(NAMES):
        v = np.asarray(details)[train & (y == finger)]
        stats.append((name, len(v), *np.percentile(v,[25,50,75],axis=0).T.ravel()))
    write_csv(output/'descriptive.csv',['finger','n','pressure_q1','pressure_median','pressure_q3','speed_q1','speed_median','speed_q3'],stats)

    import json
    from sklearn.linear_model import LogisticRegression

    def fit(a, b, method):
        mean, sd = a.mean(0), a.std(0)
        sd[sd < 1e-10] = 1
        z = (a-mean)/sd
        if method == 'OLS':
            beta = np.linalg.lstsq(np.column_stack([z,np.ones(len(z))]), np.eye(4)[b], rcond=None)[0]
            weights,bias = beta[:-1].T,beta[-1]
        else:
            reg = LogisticRegression(solver='lbfgs', max_iter=1000).fit(z,b)
            weights,bias = reg.coef_,reg.intercept_
        return dict(mean=mean.tolist(),scale=sd.tolist(),weights=weights.tolist(),bias=bias.tolist())

    def predict(model, z):
        scaled=(z-model['mean'])/model['scale']
        return (scaled @ np.asarray(model['weights']).T + model['bias']).argmax(axis=-1)

    metrics, confusion, per_file, predicted = [], [], [], []
    models, validation = {}, {}
    for method in ['OLS','Logistic']:
        for name,start,stop in [('pressure',0,16),('imu',16,40),('combined',0,40)]:
            z=x[:,start:stop]
            correct=0
            for take in np.unique(file_ids[train]):
                hold=file_ids==take
                build=train & ~hold
                fold=fit(z[build],y[build],method)
                correct+=int(sum(predict(fold,z[hold])==y[hold]))
            model=fit(z[train],y[train],method)
            model.update(method=method,inputs=name,start=start,stop=stop,labels=list(NAMES))
            models[method,name]=model
            validation[method,name]=correct
            pred=predict(model,z[test])
            matrix=np.zeros((4,4),int)
            np.add.at(matrix,(y[test],pred),1)
            metrics.append((method,name,sum(train),correct,len(pred),int(matrix.trace()),np.mean(matrix.diagonal()/matrix.sum(1))))
            confusion.extend((method,name,NAMES[i],*row) for i,row in enumerate(matrix))
            for take in np.unique(file_ids[test]):
                mask=file_ids[test]==take
                per_file.append((method,name,take,int(sum(pred[mask]==y[test][mask])),int(sum(mask))))
            test_events=(e for e in events if e[-1] and e[0].startswith('pluck_test'))
            predicted.extend((method,name,e[0],e[2],e[3],NAMES[p]) for e,p in zip(test_events,pred))
    model=models[max(validation,key=validation.get)]
    (output/'model.json').write_text(json.dumps(model,indent=2))
    template=Path(__file__).resolve().parent.parent/'dashboard'/'dashboard_template.html'
    if template.is_file():
        (output/'dashboard.html').write_text(template.read_text().replace('__MODEL_JSON__',json.dumps(model)))
    songs=[]
    for path in sorted(directory.glob('song_*.csv')):
        t,raw=load_trial(path)
        v=filtered(raw)
        for i in detect(t,raw):
            if 30<=i<len(v)-30:
                f=describe(v[i-30:i+31])[model['start']:model['stop']]
                songs.append((path.stem,t[i],NAMES[predict(model,f)]))
    write_csv(output/'song_predictions.csv',['take','motion_peak_s','predicted_finger'],songs)
    write_csv(output/'metrics.csv',['model','inputs','cv_n','cv_correct','test_n','test_correct','balanced_accuracy'],metrics)
    write_csv(output/'confusion.csv',['model','inputs','scheduled',*NAMES],confusion)
    write_csv(output/'per_file.csv',['model','inputs','take','correct','evaluated'],per_file)
    write_csv(output/'predictions.csv',['model','inputs','take','peak_s','scheduled','predicted'],predicted)

    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(3.48,1.65),layout='constrained')
    for ax,k,title in zip(axes,(0,1),('Pressure range (ADC)','Peak speed (deg/s)')):
        for j in range(4):
            vals=np.asarray(details)[train & (y==j),k]
            offsets=np.random.default_rng(j).uniform(-.19,.19,len(vals))
            ax.scatter(j+offsets,vals,s=5,color='#28728b',alpha=.55,linewidth=0)
            ax.hlines(np.median(vals),j-.23,j+.23,color='black',lw=1)
        ax.set_xticks(range(4),['T','I','M','R'])
        ax.set_title(title,fontsize=8)
        ax.tick_params(labelsize=7,length=2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(output/'event_spread.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(3.48,2.7),sharex=True,layout='constrained')
    for ax,take in zip(axes,sorted(set(e[0] for e in songs))):
        selected=[e for e in songs if e[0]==take]
        ax.scatter([e[1] for e in selected],[NAMES.index(e[2]) for e in selected],s=7,color='#206f82')
        ax.set(yticks=range(4),yticklabels=['T','I','M','R'],ylim=(-.5,3.5),ylabel=take[-2:])
        ax.tick_params(labelsize=7,length=2)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].set_xlabel('Time in recording (s)',fontsize=8)
    fig.savefig(output/'song_timeline.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
