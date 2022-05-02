import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels import robust
import os
import re

# dependency conda install -c conda-forge matplotlib-venn
from matplotlib_venn import venn2, venn2_circles


def compound_V(a, b, set_labels=['', ''], title=''):

    fig, ax = plt.subplots(1, 1, figsize=(8, 6), facecolor='white')
    venn_sets = [set(a), set(b)]
    vennfill = venn2(venn_sets, set_labels=set_labels,
                     set_colors=('blue', '#F39C12'))
    venn2_circles(venn_sets, linewidth=1.0)

    for text in vennfill.set_labels:
        text.set_fontsize(20)
    for text in vennfill.subset_labels:
        text.set_fontsize(14)
    ax.set_title(title, fontsize=20, fontname='Helvetica')
    return fig, ax


def justify(series_string):
    max_len = 20
    lines = series_string.split('\n')
    lengths = np.array([len(re.sub(r'\s{2,}', '', line)) for line in lines])
    if any(lengths > max_len):
        for val in np.argwhere(lengths > max_len)[0]:
            offender = lines[val]
            lines[val] = offender[:max_len -
                                  len(re.sub(r'\s{2,}', '', offender))] + '...'
            lengths[val] = max_len+3
    spaces = lengths.max()+4-lengths
    return '\n'.join([re.sub(r'\s{2,}', ' '*spaces[i], line) for i, line in enumerate(lines)])


def inspector(location, files, screen):
    iterables = files.columns[~files.columns.isin(['IRF', 'Lifetime', 'Spectral',
                                                   'Basis', 'Notes'])].values
    fileloc = (files[list(iterables)] == (
        screen.loc[location, list(iterables)])).all(axis=1).idxmax()
    index = screen.loc[location, 'index']
    lt_file = files.loc[fileloc, 'Lifetime'].split('.')[0]
    lt_file = os.path.join('data', 'processed', lt_file+'.npz')
    spec_file = files.loc[fileloc, 'Spectral'].split('.')[0]
    spec_file = os.path.join('data', 'processed', spec_file+'.npz')
    paths = [lt_file, spec_file]
    exists = np.where([os.path.exists(path) for path in paths])[0]
    xlabels = ['Delta Lifetime (ns)', 'Wavelength (nm)']
    titles = ['Lifetime Fit', 'Spectral Fit']
    tables = [['Compound', 'Construct', 'Delta Lifetime', '3SD Lifetime', '4SD Lifetime',
               '5SD Lifetime', 'Lifetime FC', 'nRMSD', 'Residual'],
              ['Compound', 'Construct', 'Delta SpectralR', '3SD SpectralR',
               '4SD SpectralR', '5SD SpectralR', 'Spectral FC']]
    offset = [[0, 0], [-40, -100]]
    if len(exists) == 2:
        fig, axs = plt.subplots(1, 2, figsize=(16, 8))
        for i, path in enumerate(paths):
            data = np.load(path)
            axs[i].plot(data['abcissa'], data['ordinate']
                        [:, index], label='Data')
            axs[i].plot(data['abcissa'], data['fit'][:, index], label='Fit')
            axs[i].set_xlim(*(data['fit_range']+offset[i]))
            axs[i].tick_params(axis='both', which='major', labelsize=14)
            axs[i].set_xlabel(xlabels[i], fontsize=20, fontname='Helvetica')
            axs[i].legend(prop={'size': 14, 'family': 'Helvetica'})
            axs[i].set_title(titles[i], fontsize=20, fontname='Helvetica')

            my_string = screen.loc[location, tables[i]].to_string(
                float_format=lambda x: "{:.3f}".format(x))
            my_string = justify(my_string)
            axs[i].text(.62, .12, my_string, transform=axs[i].transAxes, ha='left',
                        linespacing=1.4, fontdict={'family': 'monospace'},
                        bbox=dict(boxstyle="square,pad=0.5", fc='white', ec="k", lw=.1))

    else:
        data = np.load(paths[exists[0]])
        offset = offset[exists[0]]
        fig, axs = plt.subplots(1, 1, figsize=(8, 8))
        axs.plot(data['abcissa'], data['ordinate'][:, index], label='Data')
        axs.plot(data['abcissa'], data['fit'][:, index], label='Fit')
        axs.set_xlim(*(data['fit_range']+offset))
        axs.tick_params(axis='both', which='major', labelsize=14)
        axs.set_xlabel(xlabels[exists[0]], fontsize=20, fontname='Helvetica')
        axs.legend(prop={'size': 14, 'family': 'Helvetica'})
        axs.set_title(titles[exists[0]], fontsize=20, fontname='Helvetica')

        my_string = screen.loc[location, tables[exists[0]]].to_string(
            float_format=lambda x: "{:.3f}".format(x))
        my_string = justify(my_string)
        axs.text(.62, .12, my_string, transform=axs.transAxes, ha='left',
                 linespacing=1.4, fontdict={'family': 'monospace'},
                 bbox=dict(boxstyle="square,pad=0.5", fc='white', ec="k", lw=.1))


def quad_plot(df, hit_sd=3, metric='Lifetime', flagging='Ch1/Ch2', xlim=[-1, 1], ylim=[0, .002*1.1], title=''):
    cutoff = df[df.Residual == 0]['Delta RMSD'].max()

    total_exclude = df[df.Residual == 1].Compound.shape[0]

    hit_sd = str(hit_sd)
    flag = {'Ch1/Ch2': 'Lifetime', 'SI': 'Spectral'}
    flag = flag[flagging]

    ul = df[(df[hit_sd + 'SD ' + metric] == 1) & (df[flag + ' FC'] != 1)]
    ur = df[(df[hit_sd + 'SD ' + metric] == 1) & (df[flag + ' FC'] == 1)]
    ll = df[(df[hit_sd + 'SD ' + metric] != 1) & (df[flag + ' FC'] != 1)]
    lr = df[(df[hit_sd + 'SD ' + metric] != 1) & (df[flag + ' FC'] == 1)]

    subsets = [[ul, ur], [ll, lr]]
    labels = [['+ Hit, - Flagged', '+ Hit, + Flagged'],
              ['- Hit, - Flagged', '- Hit, + Flagged']]

    def subset(i, j, res):
        frame = subsets[i][j]
        return frame[frame.Residual == res]

    cmap = plt.get_cmap("tab20")
    zone_colors = cmap([0, 6, 2, 3])

    fig, axs = plt.subplots(2, 4, figsize=(30, 10), sharex=False, sharey=True)

    for (i, j), ax in np.ndenumerate(axs[:, :-2]):

        exclude = subset(i, j, 1)
        keep = subset(i, j, 0)

        ax.plot(exclude['Delta Lifetime'], exclude['Delta RMSD'],
                'o', color=zone_colors.reshape(2, 2, 4)[i][j], alpha=0.6)
        ax.plot(keep['Delta Lifetime'], keep['Delta RMSD'],
                'o', color='gray', alpha=0.6)
        ax.set_xlim(*xlim)

        ax.set_ylim(*ylim)
        ax.axhline(cutoff, linestyle='--', color='k',
                   lw=.7)  # horizontal lines

        ax.text(0.95, 0.95, labels[i][j], ha="right", va="top",
                transform=ax.transAxes, fontsize=20, fontname='Helvetica')
        ax.text(0.05, 0.95, 'n = ' + str(subset(i, j, 1).Compound.shape[0]), ha="left", va="top",
                transform=ax.transAxes, fontsize=24, fontname='Helvetica', color=zone_colors.reshape(2, 2, 4)[i][j])
        ax.text(0.05, 0.12, 'n = ' + str(subset(i, j, 0).Compound.shape[0]), ha="left",
                va="top", transform=ax.transAxes, fontsize=24, fontname='Helvetica', color='gray')
        ax.tick_params(axis='both', which='major', labelsize=20)
        ax.set_ylabel('', fontsize=24, fontname='Helvetica')
        ax.set_xlabel('', fontsize=24, fontname='Helvetica')

    plt.setp(axs[-1, :], xlabel='Delta Lifetime (ns)')
    plt.setp(axs[:, 0], ylabel='RMSD')
    fig.suptitle(title, fontsize=30, x=0.29, y=.92, fontname='Helvetica')

    for (i, j), ax in np.ndenumerate(axs[:, -2:]):
        ax.axis('off')

    gs = axs[0, 2].get_gridspec()

    ax1 = fig.add_subplot(gs[:, 2:])

    sizes = np.array([np.round(subset(i, j, 1).Compound.shape[0] /
                               total_exclude*100) for i in range(2) for j in range(2)])
    # only draw pie chart slices that have values
    mask = np.where(sizes != 0)[0]
    sizes = sizes[mask]
    pie_labels = np.array([labels[i][j] for i in range(2)
                           for j in range(2)])[mask]

    explode = np.array([0.1, 0.01, 0.01, 0.01])[mask]

    ax1.pie(sizes, explode=explode, labels=pie_labels, autopct='%d%%',
            shadow=False, startangle=220, frame=False, colors=zone_colors[mask], textprops={'fontsize': 20})
    # Equal aspect ratio ensures that pie is drawn as a circle.
    ax1.axis('equal')
    for patch in ax1.patches:
        patch.set_alpha(0.6)

    return fig


def screen_plot(dataframe, metric='Delta Lifetime', title=None, sort=True):

    colormap = plt.cm.get_cmap('tab20')
    c = {'darkblue': colormap(0), 'lightblue': colormap(
        1), 'darkred': colormap(6), 'lightred': colormap(7)}
    screendf = dataframe
    cols = screendf.Col.max()

    if cols == 48:
        platesize = 1536
    elif cols == 24:
        platesize = 384
    #metric = 'Delta Lifetime'
    if metric == 'Delta Lifetime':
        measure = 'Lifetime'
        fpmeasure = 'Lifetime FC'
    elif metric == 'Delta SpectralR':
        measure = 'SpectralR'
        fpmeasure = 'Spectral FC'
    elif metric == 'Delta Spectralr':
        measure = 'Spectralr'
        fpmeasure = 'Spectral FC'
    elif metric == 'Delta Moment':
        measure = 'Moment'
        fpmeasure = 'Lifetime FC'

    styling = {0: {'s': 9, 'facecolor': c['lightblue'], 'alpha': .5},
               1: {'s': 9, 'facecolor': c['darkblue'], 'alpha': .5},
               2: {'s': 9, 'facecolor': c['lightred'], 'alpha': .5, 'edgecolors': 'gray'},
               3: {'s': 18, 'facecolor': c['darkred'], 'alpha': 1, 'edgecolors': 'gray'},
               4: {'s': 36, 'facecolor': 'black', 'marker': 'x', 'alpha': .5}}

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for plate in screendf.Plate.drop_duplicates().values:
        if sort:
            indexsort = screendf[(screendf.Plate == plate) & (screendf.Compound == 'DMSO')].index.append(
                screendf[(screendf.Plate == plate) & (screendf.Compound != 'DMSO')].index)
            platedf = screendf.iloc[indexsort].set_index(
                pd.RangeIndex((plate-1)*platesize, plate*platesize))
        else:
            platedf = screendf

        filters = [platedf.Compound != 'DMSO',
                   platedf.Compound == 'DMSO',
                   platedf['4SD '+measure] == 1,
                   platedf['5SD '+measure] == 1,
                   (platedf[fpmeasure] == 1) & (platedf['4SD '+measure] == 1)]

        for idx, filtr in enumerate(filters):
            x = platedf[filtr][metric].index
            y = platedf[filtr][metric].values
            ax.scatter(x, y, **styling[idx])

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_ylim(-.2, .2)
    ax.set_ylabel('$\Delta$ '+measure+' (ns)', fontsize=20, fontname='Arial')
    # ax.set_ylabel('$\Delta$Moment (ns)',fontsize=20,fontname='Arial')
    ax.legend(['Compounds', 'DMSO', '4SD Hits', '5SD Hits', 'Interfering Compounds'],
              loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=14)
    if title is not None:
        ax.set_title(title, fontsize=20, fontname='Arial')
    return fig, ax


def histo_plot(dataset, xlabel='', threshold=3.5, show_cutoff=True):

    def gaussian(x, mu, sig, amp):
        return (amp/(np.sqrt(2*np.pi*sig**2)))*np.e**((-(x - mu)**2)/(2*sig**2))

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    counts, edges = np.histogram(dataset, bins='auto')
    centers = edges[:-1]+(edges[1:]-edges[0:-1])/2

    line = np.linspace(0, np.max(counts))
    ax.scatter(centers, counts, marker='.', color='r')

    if all(centers > 0):

        try:
            fit, __ = optimize.curve_fit(gaussian, centers, counts, p0=[
                                         np.median(dataset), robust.mad(dataset), np.max(counts)])
        except RuntimeError:
            folded_centers = np.append(
                centers, (centers-centers[-1])[::-1][:-1])
            folded_counts = np.append(counts, counts[1:])
            fit, __ = optimize.curve_fit(gaussian,
                                         folded_centers,
                                         folded_counts,
                                         p0=[np.median(dataset), robust.mad(dataset), np.max(counts)])

            if np.argmax(centers) != 0:
                print(
                    'Warning! Folding dataset to determine threshold may be innapropriate here!')

        cutoff = fit[0]+threshold*np.abs(fit[1])

        cutoff_pt = np.abs((centers-cutoff)).argmin()
        ax.plot(centers, gaussian(centers, *fit))
        if show_cutoff:
            ax.plot([centers[cutoff_pt]]*len(line), line)
        ax.set_xlim(0, cutoff*1.5)

    else:

        fit, __ = optimize.curve_fit(gaussian, centers, counts, p0=[np.round(
            np.median(dataset)), robust.mad(dataset), np.max(counts)])

        cutoff = fit[0]+threshold*np.abs(fit[1])
        cutoff_pt2 = np.abs((centers-cutoff)).argmin()
        cutoff_pt1 = np.abs((centers+cutoff)).argmin()

        ax.plot(centers, gaussian(centers, *fit))
        if show_cutoff:
            ax.plot([centers[cutoff_pt1]]*len(line),
                    line, marker='|', color='orange')
            ax.plot([centers[cutoff_pt2]]*len(line),
                    line, marker='|', color='orange')
        ax.set_xlim(-cutoff*1.5, cutoff*1.5)
    ax.set_xlabel(xlabel, fontsize=20, fontname='Helvetica')
    ax.set_ylabel('Counts', fontsize=20, fontname='Helvetica')
    ax.tick_params(axis='both', which='major', labelsize=14)

    return fig, ax, cutoff


def ranges(nums):
    nums = sorted(set(nums))
    gaps = [[s, e] for s, e in zip(nums, nums[1:]) if s+1 < e]
    edges = iter(nums[:1] + sum(gaps, []) + nums[-1:])
    return list(zip(edges, edges))


def plate_plot(dataframe, metric, label, fitresults=None, zoverride=None):

    compounds = dataframe.Compound.drop_duplicates().values
    platesize = dataframe.shape[0]

    if platesize == 384:
        plateformat = [16, 24]
    elif platesize == 1536:
        plateformat = [32, 48]

    data = dataframe[metric].values.reshape(plateformat)

    # fig, ax = plt.subplots(figsize=[plateformat[1]/2,plateformat[0]/2
    if zoverride is not None:
        zrange = zoverride
    else:
        zrange = [np.median(data)-3*np.std(data),
                  np.median(data)+3*np.std(data)]

    myfigsize = [2*5.81, 2*5.81*2/3]
    fig, ax = plt.subplots(figsize=myfigsize)
    im = ax.imshow(data, interpolation='None', aspect='auto',
                   vmin=zrange[0], vmax=zrange[1])

    # Minor ticks
    ax.set_xticks(np.arange(-.5, plateformat[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, plateformat[0], 1), minor=True)
    ax.tick_params(axis='both', which='minor', length=0)

    # Gridlines based on minor ticks
    ax.grid(which='minor', color='k', linestyle='-', linewidth=.5)

    ax.set_yticklabels([int(tick) for tick in ax.get_yticks()],
                       fontsize=12, fontweight='bold')
    ax.set_xticklabels([int(tick) for tick in ax.get_xticks()],
                       fontsize=12, fontweight='bold')

    # Now adding the colorbar
    cbar = fig.colorbar(im, pad=0)

    for l in cbar.ax.yaxis.get_ticklabels():
        l.set_weight("bold")
        l.set_fontsize(16)

    cbar.ax.set_ylabel(label, rotation=-90, va='bottom',
                       size=20, weight='bold')

    return fig, ax, zrange


def comp_plot(subdf, metrics, title='', xlabel='', ylabel='', axes=(-1, 1), highlight=None):
    """
    Expectcs a subdf of filtered hits from two different means (e.g Lifetime vs spectral) and a metrics dict of the form
    metrics = {
           'flag': 'Spectral FC',
           'x': 'Delta Lifetime',
           'y': 'Delta Spectralr',
           'Threshold': '4SD'}

    Generic version is best suited to comparison above but code can be modified to compare constructs, dates etc for comparison.
    Returns fig, axs and hitlists (dict of x-y hits)
    """

    colors = {'x': '#F39C12',
              'y': 'blue'}
    z_order = {'x': 1,
               'y': 2}

    res = subdf.groupby(['Compound'])['Residual'].agg('sum').reset_index()
    bad_fit_compounds = res[res.Residual >=
                            2].Compound.drop_duplicates().values

    masks = [~subdf.Compound.isin(['DMSO', 'H2O', 'EMPTY', '0']),
             ~subdf.Compound.isin(bad_fit_compounds)]

    mask = np.logical_and.reduce(masks)

    hitlists = {}
    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    for axis in ['x', 'y']:

        hitlist = subdf[(subdf[(metrics['Threshold']+' '+metrics[axis].split()[1])] == 1)
                        & (subdf[metrics['flag']] == 0)].Compound.drop_duplicates().values

        hitlists[axis] = hitlist

        agg = subdf[subdf.Compound.isin(hitlist)].groupby(
            ['Compound'])[[metrics['x'], metrics['y']]].agg(['mean', 'std'])
        agg = agg.fillna(0).reset_index()

        axs[0].errorbar(x=agg[metrics['x']]['mean'].values,
                        y=agg[metrics['y']]['mean'].values,
                        xerr=agg[metrics['x']]['std'].values,
                        yerr=agg[metrics['y']]['std'].values,

                        color=colors[axis], marker='o', linestyle='', alpha=0.4, zorder=z_order[axis], label=metrics[axis]+' hits')

    axs[0].errorbar(x=[], y=[], xerr=[], yerr=[], color='#836ab8',
                    marker='o', linestyle='', alpha=0.8, label='Overlapping hit')

    if highlight is not None:
        items = highlight[list(highlight)[0]]
        overlap = np.union1d(np.intersect1d(hitlists['x'], items),
                             np.intersect1d(hitlists['y'], items))

        if len(overlap) > 0:
            agg = subdf[subdf.Compound.isin(overlap)].groupby(['Compound', metrics['metric']])[
                metrics['measure']].agg(['mean']).reset_index()

            axs[0].plot(agg[agg[metrics['metric']] == metrics['x']]['mean'].values,
                        agg[agg[metrics['metric']] ==
                            metrics['y']]['mean'].values,

                        color='red', marker='*', linestyle='', alpha=1, zorder=10, label=list(highlight)[0])

    # Venn Plot
    venn_tally = [set(hitlists['x']), set(hitlists['y'])]
    vennfill = venn2(venn_tally, set_labels=(
        metrics['x'], metrics['y']), set_colors=('#F39C12', 'blue'))
    venn2_circles(venn_tally, linewidth=1.0)
    for text in vennfill.set_labels:
        text.set_fontsize(20)
    for x in range(len(vennfill.subset_labels)):
        if vennfill.subset_labels[x] is not None:
            vennfill.subset_labels[x].set_fontsize(14)

    axs[1].set_title('Hit Overlap', fontsize=20, fontname='Helvetica')
    ########

    diagonal = np.linspace(*axes)
    axs[0].plot(diagonal, diagonal, 'k--', linewidth=0.2, zorder=0)
    axs[0].plot(diagonal, -diagonal, 'k--', linewidth=0.2, zorder=0)
    axs[0].plot(diagonal*0, diagonal, 'k', linewidth=0.3, zorder=0)
    axs[0].plot(diagonal, diagonal*0, 'k', linewidth=0.3, zorder=0)

    axs[0].tick_params(axis='both', which='major', labelsize=14)
    axs[0].set_xlabel(xlabel, fontsize=20, fontname='Helvetica')
    axs[0].set_ylabel(ylabel, fontsize=20, fontname='Helvetica')
    axs[0].set_title(title, fontsize=20, fontname='Helvetica')
    axs[0].legend()
    axs[0].legend(prop={'size': 14})
    axs[0].set_xlim(*axes)
    axs[0].set_ylim(*axes)
    axs[0].set_aspect('equal')
    return fig, axs, hitlists


def radial_annotation(x, y, offset=0.05, x_trans=1, y_trans=1):
    """
    Comptutes text coridnates for radial annotation of points given an offset and translation to 0,0 origin 
    """
    # Translate to 0,0 origin, if needed
    trans_x = x - x_trans
    trans_y = y - y_trans
    # Compute radius to text labeling with offset
    radius = np.sqrt(trans_x**2+trans_y**2)
    if isinstance(offset, tuple):
        radius = radius + np.random.uniform(*offset)
    else:
        radius = radius + offset

    theta = np.arctan2(trans_y, trans_x)
    # text coordinates
    text_y = radius * np.sin(theta)
    text_x = radius * np.cos(theta)
    # translate back to original origin
    text_x = text_x + x_trans
    text_y = text_y + y_trans

    return (text_x, text_y)
