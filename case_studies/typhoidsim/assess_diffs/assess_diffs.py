"""
Compare the performance of the different migrations
"""

import numpy as np
import sciris as sc
import matplotlib.pyplot as plt
import project

# Set folders
original = sc.path('original')
final = sc.path('final')
orig_folders = [
    'migrated_new1',
    'migrated_new2',
    'migrated_new_tests',
    'migrated_new_tests2',
]
folders = [sc.path(f) for f in orig_folders]
all_folders = [original, final] + folders
# files = sc.getfilelist(folder=original, nopath=True)
# files = [f for f in files if f] # Removes ''

# Use explicit for debugging
files = [
    'demographics.py',
    'environment.py',
    'interventions.py',
    'monitors.py',
    'networks.py',
    'patterns.py',
    'typhoid.py',
    'utils.py',
]


def find_diffs(dir1, dir2, files, verbose=True):
    diffs = []
    for file in files:
        if verbose: print(f'Working on {file}...')
        f1 = dir1 / file
        f2 = dir2 / file
        diff = project.Diff(f1, f2, label=file)
        for entry in diff.diffs:
            d = dict(
                label = file,
                start1 = entry.lines[0],
                start2 = entry.other_line_start,
                v1 = entry['from'],
                v2 = entry['to'],
            )
            diffs.append(d)

    # Convert from list of dicts to dict of lists
    keys = diffs[0].keys()  # Get all keys from the first dict
    out = sc.objdict({key: [d[key] for d in diffs] for key in keys})
    out.uids = [(l,s) for l,s in zip(out.label, out.start1)]

    return out


#%% Build up index of changes
if __name__ == '__main__':

    T = sc.timer()

    human = find_diffs(original, final, files)
    print(f'Found {len(human[0])} target diffs')

    sc.heading('Finding all diffs ...')
    diffs = sc.objdict()
    for f1 in all_folders:
        for f2 in all_folders:
            if f1 != f2:
                fn1 = str(f1)
                fn2 = str(f2)
                key = (fn1, fn2)
                print(f'Working on {key}')
                diffs[key] = find_diffs(f1, f2, files, verbose=False)

    print('Found these numbers of diffs:')
    for key,d in diffs.items():
        print(key, len(d[0]))


    sc.heading('Quantifying performance...')
    loc = sc.objdict()
    loc_remaining = sc.dcp(human.uids)
    loc.n_changes = len(loc_remaining)
    for key in orig_folders:
        diff = diffs[('original', key)]
        for uid in diff.uids:
            if uid in loc_remaining:
                loc_remaining.remove(uid)
        loc[key] = loc.n_changes - len(loc_remaining)
    print('Location performance:')
    print(loc)

    acc = sc.objdict()
    acc_remaining = sc.dcp(human.v2)
    acc.n_changes = len(acc_remaining)
    for key in orig_folders:
        diff = diffs[('original', key)]
        for v2 in diff.v2:
            if v2 in acc_remaining:
                acc_remaining.remove(v2)
        acc[key] = loc.n_changes - len(acc_remaining)
    print('Accuracy performance:')
    print(acc)


    # TODO: use fuzzy string matching to calculate distance

    # from thefuzz import fuzz as fz # For string distance
    # import jellyfish as jf

    # def strdist(s1, s2):
    #     return 1.0 - fz.ratio(s1, s2)/100

    # def strdist(s1, s2):
    #     return 1.0 - jf.damerau_levenshtein_distance(s1, s2)/100

    # dist = sc.objdict()
    # dist_remaining = [strdist(s1,s2) for s1,s2 in zip(human.v1, human.v2)]
    # dist.tot_dist = sum(dist_remaining)
    # for key in orig_folders:
    #     diff = diffs[('original', key)]
    #     for v2 in diff.v2:
    #         if v2 in dist_remaining:
    #             dist_remaining.remove(v2)
    #     acc[key] = loc.n_changes - len(acc_remaining)
    # print('Distance performance:')
    # print(dist)


    #%% Plotting
    sc.options(dpi=200, font='Rosario')
    plt.figure(figsize=(4,5))
    ax = plt.axes()
    h = 0.4
    loc_data = loc[1:]/loc[0]*100
    acc_data = acc[1:]/acc[0]*100
    y = np.arange(len(loc_data))+1

    kw = dict(alpha=0.75)
    plt.bar(y-h/2, loc_data, width=h, label='Location accuracy', **kw)#facecolor='#377eb8')
    plt.bar(y+h/2, acc_data, width=h, label='Content accuracy', **kw)#facecolor='#ff7f00')
    plt.ylim(0,100)
    plt.xticks(y)
    plt.xlabel('Number of runs (cumulative)')
    plt.ylabel('Accuracy (%)')
    ax.set_axisbelow(True)
    plt.grid(True, axis='y')
    plt.legend(frameon=False, loc='upper left')
    sc.boxoff()
    sc.figlayout()
    sc.savefig('typhoidsim_assessment.png')

    T.toc()

