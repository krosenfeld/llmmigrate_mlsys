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
    out.uid = [(l,s) for l,s in zip(out.label, out.start1)]

    return out


#%% Build up index of changes
if __name__ == '__main__':


    target_diffs = find_diffs(original, final, files)
    print(f'Found {len(target_diffs[0])} target diffs')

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
    verbose = True
    old_perf = sc.objdict()
    new_perf = sc.objdict()
    for key,odiff in diffs.items():
        f1,f2 = key
        if f2 != 'original':
            old = [entry['old'] for entry in diffs[('original', 'final')]]
            new = [entry['new'] for entry in diffs[('original', 'final')]]
            old_count = 0
            new_count = 0
            n_target = len(target_diffs)
            for i,entry in enumerate(odiff):
                is_old = entry['old'] in old
                is_new = entry['new'] in new
                if is_old:
                    old_count += 1
                if is_new:
                    new_count += 1

                # debug
                if f2 == 'migrated_new1':
                    if is_old and is_new:
                        sc.printgreen(f'{i} {old_count} {new_count} Matched both: {entry["new"]}')
                    elif is_old:
                        sc.printblue(f'{i} {old_count} {new_count} Matched old, not new: {entry["new"]}')
                    elif is_new:
                        sc.printred(f'{i} {old_count} {new_count} Matched NEW, not old: {entry["new"]}')
                    else:
                        print(f'{i} {old_count} {new_count} Did not match: {entry["old"]}')
            old_perf[key] = old_count/len(odiff)
            new_perf[key] = new_count/len(odiff)

    sc.heading('Performance on finding change location')
    sc.pp(old_perf)

    sc.heading('Performance on finding correct change')
    sc.pp(new_perf)

    #%% Plotting
    sc.options(dpi=200, font='Rosario')
    plt.figure()
    labels = ['Human', 'LLM (code diffs 1)', 'LLM (code diffs 2)', 'LLM (test diffs 1)', 'LLM (test diffs 2)']
    location = old_perf[:]*100
    correct = new_perf[:]*100
    y = -np.arange(len(labels))
    h = 0.4

    plt.barh(y+h/2, location, height=h, label='Location')
    plt.barh(y-h/2, correct, height=h, label='Content')
    plt.yticks(y, labels)
    plt.xlabel('Accuracy (%)')
    plt.legend()
    sc.boxoff()
    sc.figlayout()
    sc.savefig('typhoidsim_assessment.png')

