import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels import robust
import os
import re

# from matplotlib_venn import venn2, venn2_circles


def justify(series_string):
    max_len = 20
    lines = series_string.split('\n')
    lengths = np.array([len(re.sub(r'\s{2,}', '', line)) for line in lines])
    if any(lengths > max_len):
        for val in np.argwhere(lengths > max_len)[0]:
            offender = lines[val]
            lines[val] = (
                offender[: max_len - len(re.sub(r'\s{2,}', '', offender))] + '...'
            )
            lengths[val] = max_len + 3
    spaces = lengths.max() + 4 - lengths
    return '\n'.join(
        [re.sub(r'\s{2,}', ' ' * spaces[i], line) for i, line in enumerate(lines)]
    )


def inspector(location, files, screen):
    iterables = files.columns[
        ~files.columns.isin(['IRF', 'Lifetime', 'Spectral', 'Basis', 'Notes'])
    ].values
    fileloc = (
        (files[list(iterables)] == (screen.loc[location, list(iterables)]))
        .all(axis=1)
        .idxmax()
    )
    index = screen.loc[location, 'index']
    lt_file = files.loc[fileloc, 'Lifetime'].split('.')[0]
    lt_file = os.path.join('data', 'processed', lt_file + '.npz')
    spec_file = files.loc[fileloc, 'Spectral'].split('.')[0]
    spec_file = os.path.join('data', 'processed', spec_file + '.npz')
    paths = [lt_file, spec_file]
    exists = np.where([os.path.exists(path) for path in paths])[0]
    xlabels = ['Delta Lifetime (ns)', 'Wavelength (nm)']
    titles = ['Lifetime Fit', 'Spectral Fit']
    tables = [
        [
            'Compound',
            'Construct',
            'Delta Lifetime',
            'Delta Lifetime Z',
            'Ch1/Ch2 Z',
            '%CV',
            'nRMSD',
            'Residual',
        ],
        [
            'Compound',
            'Construct',
            'Delta SpectralR',
            'Delta SpectralR Z',
            'SI Z',
            '%CV',
        ],
    ]

    # filter out unavailable columns
    tables = [list(screen.columns[screen.columns.isin(table)]) for table in tables]

    offset = [[0, 0], [-40, -100]]
    if len(exists) == 2:
        fig, axs = plt.subplots(1, 2, figsize=(16, 8))
        for i, path in enumerate(paths):
            data = np.load(path)
            axs[i].plot(data['x'], data['y'][:, index], label='Data')
            axs[i].plot(data['x'], data['fit'][:, index], label='Fit')
            # axs[i].set_xlim(*(data['fit_range']+offset[i]))
            axs[i].tick_params(axis='both', which='major', labelsize=14)
            axs[i].set_xlabel(xlabels[i], fontsize=20, fontname='Helvetica')
            axs[i].legend(prop={'size': 14, 'family': 'Helvetica'})
            axs[i].set_title(titles[i], fontsize=20, fontname='Helvetica')

            my_string = screen.loc[location, tables[i]].to_string(
                float_format=lambda x: "{:.3f}".format(x)
            )
            my_string = justify(my_string)
            axs[i].text(
                0.62,
                0.12,
                my_string,
                transform=axs[i].transAxes,
                ha='left',
                linespacing=1.4,
                fontdict={'family': 'monospace'},
                bbox=dict(boxstyle="square,pad=0.5", fc='white', ec="k", lw=0.1),
            )

    else:
        data = np.load(paths[exists[0]])
        offset = offset[exists[0]]
        fig, axs = plt.subplots(1, 1, figsize=(8, 8))
        axs.plot(data['x'], data['y'][:, index], label='Data')
        axs.plot(data['x'], data['fit'][:, index], label='Fit')
        # axs.set_xlim(*(data['fit_range']+offset))
        axs.tick_params(axis='both', which='major', labelsize=14)
        axs.set_xlabel(xlabels[exists[0]], fontsize=20, fontname='Helvetica')
        axs.legend(prop={'size': 14, 'family': 'Helvetica'})
        axs.set_title(titles[exists[0]], fontsize=20, fontname='Helvetica')

        my_string = screen.loc[location, tables[exists[0]]].to_string(
            float_format=lambda x: "{:.3f}".format(x)
        )
        my_string = justify(my_string)
        axs.text(
            0.62,
            0.12,
            my_string,
            transform=axs.transAxes,
            ha='left',
            linespacing=1.4,
            fontdict={'family': 'monospace'},
            bbox=dict(boxstyle="square,pad=0.5", fc='white', ec="k", lw=0.1),
        )
    return fig, axs


def quad_plot(
    df,
    hit_sd=3,
    metric='Lifetime',
    flagging='Ch1/Ch2',
    xlim=[-1, 1],
    ylim=[0, 0.002 * 1.1],
    title='',
):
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
    labels = [
        ['+ Hit, - Flagged', '+ Hit, + Flagged'],
        ['- Hit, - Flagged', '- Hit, + Flagged'],
    ]

    def subset(i, j, res):
        frame = subsets[i][j]
        return frame[frame.Residual == res]

    cmap = plt.get_cmap("tab20")
    zone_colors = cmap([0, 6, 2, 3])

    fig, axs = plt.subplots(2, 4, figsize=(30, 10), sharex=False, sharey=True)

    for (i, j), ax in np.ndenumerate(axs[:, :-2]):

        exclude = subset(i, j, 1)
        keep = subset(i, j, 0)

        ax.plot(
            exclude['Delta Lifetime'],
            exclude['Delta RMSD'],
            'o',
            color=zone_colors.reshape(2, 2, 4)[i][j],
            alpha=0.6,
        )
        ax.plot(
            keep['Delta Lifetime'], keep['Delta RMSD'], 'o', color='gray', alpha=0.6
        )
        ax.set_xlim(*xlim)

        ax.set_ylim(*ylim)
        ax.axhline(cutoff, linestyle='--', color='k', lw=0.7)  # horizontal lines

        ax.text(
            0.95,
            0.95,
            labels[i][j],
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=20,
            fontname='Helvetica',
        )
        ax.text(
            0.05,
            0.95,
            'n = ' + str(subset(i, j, 1).Compound.shape[0]),
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=24,
            fontname='Helvetica',
            color=zone_colors.reshape(2, 2, 4)[i][j],
        )
        ax.text(
            0.05,
            0.12,
            'n = ' + str(subset(i, j, 0).Compound.shape[0]),
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=24,
            fontname='Helvetica',
            color='gray',
        )
        ax.tick_params(axis='both', which='major', labelsize=20)
        ax.set_ylabel('', fontsize=24, fontname='Helvetica')
        ax.set_xlabel('', fontsize=24, fontname='Helvetica')

    plt.setp(axs[-1, :], xlabel='Delta Lifetime (ns)')
    plt.setp(axs[:, 0], ylabel='RMSD')
    fig.suptitle(title, fontsize=30, x=0.29, y=0.92, fontname='Helvetica')

    for (i, j), ax in np.ndenumerate(axs[:, -2:]):
        ax.axis('off')

    gs = axs[0, 2].get_gridspec()

    ax1 = fig.add_subplot(gs[:, 2:])

    sizes = np.array(
        [
            np.round(subset(i, j, 1).Compound.shape[0] / total_exclude * 100)
            for i in range(2)
            for j in range(2)
        ]
    )
    # only draw pie chart slices that have values
    mask = np.where(sizes != 0)[0]
    sizes = sizes[mask]
    pie_labels = np.array([labels[i][j] for i in range(2) for j in range(2)])[mask]

    explode = np.array([0.1, 0.01, 0.01, 0.01])[mask]

    ax1.pie(
        sizes,
        explode=explode,
        labels=pie_labels,
        autopct='%d%%',
        shadow=False,
        startangle=220,
        frame=False,
        colors=zone_colors[mask],
        textprops={'fontsize': 20},
    )
    # Equal aspect ratio ensures that pie is drawn as a circle.
    ax1.axis('equal')
    for patch in ax1.patches:
        patch.set_alpha(0.6)

    return fig


def screen_plot(dataframe, metric='Delta Lifetime', title=None, sort=True):

    colormap = plt.cm.get_cmap('tab20')
    c = {
        'darkblue': colormap(0),
        'lightblue': colormap(1),
        'darkred': colormap(6),
        'lightred': colormap(7),
    }
    screendf = dataframe
    cols = screendf.Col.max()

    if cols == 48:
        platesize = 1536
    elif cols == 24:
        platesize = 384

    if metric == 'Delta Lifetime':
        fpmeasure = 'Ch1/Ch2 Z'
    elif metric == 'Delta SpectralR':
        fpmeasure = 'SI Z'
    elif metric == 'Delta Spectralr':
        fpmeasure = 'SI Z'
    elif metric == 'Delta Moment':
        fpmeasure = 'Ch1/Ch2 Z'

    styling = {
        0: {'s': 9, 'facecolor': c['lightblue'], 'alpha': 0.5},
        1: {'s': 9, 'facecolor': c['darkblue'], 'alpha': 0.5},
        2: {'s': 9, 'facecolor': c['lightred'], 'alpha': 0.5, 'edgecolors': 'gray'},
        3: {'s': 18, 'facecolor': c['darkred'], 'alpha': 1, 'edgecolors': 'gray'},
        4: {'s': 36, 'facecolor': 'black', 'marker': 'x', 'alpha': 0.5},
    }

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for plate in screendf.Plate.drop_duplicates().values:
        if sort:
            indexsort = screendf[
                (screendf.Plate == plate) & (screendf.Compound == 'DMSO')
            ].index.append(
                screendf[
                    (screendf.Plate == plate) & (screendf.Compound != 'DMSO')
                ].index
            )
            platedf = screendf.iloc[indexsort].set_index(
                pd.RangeIndex((plate - 1) * platesize, plate * platesize)
            )
        else:
            platedf = screendf

        filters = [
            platedf.Compound != 'DMSO',
            platedf.Compound == 'DMSO',
            platedf[metric + ' Z'].abs() > 4,
            platedf[metric + ' Z'].abs() > 5,
            (platedf[fpmeasure].abs() > 5) & (platedf[metric + ' Z'].abs() > 4),
        ]

        for idx, filtr in enumerate(filters):
            x = platedf[filtr][metric].index
            y = platedf[filtr][metric].values
            ax.scatter(x, y, **styling[idx])

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_ylim(-0.2, 0.2)
    ax.set_ylabel(metric, fontsize=20, fontname='Arial')
    # ax.set_ylabel('$\Delta$Moment (ns)',fontsize=20,fontname='Arial')
    ax.legend(
        ['Compounds', 'DMSO', '4SD Hits', '5SD Hits', 'Interfering Compounds'],
        loc='upper center',
        bbox_to_anchor=(0.5, -0.1),
        ncol=3,
        fontsize=14,
    )
    if title is not None:
        ax.set_title(title, fontsize=20, fontname='Arial')
    return fig, ax


def histo_plot(dataset, xlabel='', threshold=3.5, show_cutoff=True):

    def gaussian(x, mu, sig, amp):
        return (amp / (np.sqrt(2 * np.pi * sig**2))) * np.e ** (
            (-((x - mu) ** 2)) / (2 * sig**2)
        )

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    counts, edges = np.histogram(dataset, bins='auto')
    centers = edges[:-1] + (edges[1:] - edges[0:-1]) / 2

    line = np.linspace(0, np.max(counts))
    ax.scatter(centers, counts, marker='.', color='r')

    if all(centers > 0):

        try:
            fit, __ = optimize.curve_fit(
                gaussian,
                centers,
                counts,
                p0=[np.median(dataset), robust.mad(dataset), np.max(counts)],
            )
        except RuntimeError:
            folded_centers = np.append(centers, (centers - centers[-1])[::-1][:-1])
            folded_counts = np.append(counts, counts[1:])
            fit, __ = optimize.curve_fit(
                gaussian,
                folded_centers,
                folded_counts,
                p0=[np.median(dataset), robust.mad(dataset), np.max(counts)],
            )

            if np.argmax(centers) != 0:
                print(
                    'Warning! Folding dataset to determine threshold may be innapropriate here!'
                )

        cutoff = fit[0] + threshold * np.abs(fit[1])

        cutoff_pt = np.abs((centers - cutoff)).argmin()
        ax.plot(centers, gaussian(centers, *fit))
        if show_cutoff:
            ax.plot([centers[cutoff_pt]] * len(line), line)
        ax.set_xlim(0, cutoff * 1.5)

    else:

        fit, __ = optimize.curve_fit(
            gaussian,
            centers,
            counts,
            p0=[np.round(np.median(dataset)), robust.mad(dataset), np.max(counts)],
        )

        cutoff = fit[0] + threshold * np.abs(fit[1])
        cutoff_pt2 = np.abs((centers - cutoff)).argmin()
        cutoff_pt1 = np.abs((centers + cutoff)).argmin()

        ax.plot(centers, gaussian(centers, *fit))
        if show_cutoff:
            ax.plot([centers[cutoff_pt1]] * len(line), line, marker='|', color='orange')
            ax.plot([centers[cutoff_pt2]] * len(line), line, marker='|', color='orange')
        ax.set_xlim(-cutoff * 1.5, cutoff * 1.5)
    ax.set_xlabel(xlabel, fontsize=20, fontname='Helvetica')
    ax.set_ylabel('Counts', fontsize=20, fontname='Helvetica')
    ax.tick_params(axis='both', which='major', labelsize=14)

    return fig, ax, cutoff


def ranges(nums):
    nums = sorted(set(nums))
    gaps = [[s, e] for s, e in zip(nums, nums[1:]) if s + 1 < e]
    edges = iter(nums[:1] + sum(gaps, []) + nums[-1:])
    return list(zip(edges, edges))


def plate_plot(dataframe, metric, label, fitresults=None, zoverride=None):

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
        zrange = [
            np.median(data) - 3 * np.std(data),
            np.median(data) + 3 * np.std(data),
        ]

    myfigsize = [2 * 5.81, 2 * 5.81 * 2 / 3]
    fig, ax = plt.subplots(figsize=myfigsize)
    im = ax.imshow(
        data, interpolation='None', aspect='auto', vmin=zrange[0], vmax=zrange[1]
    )

    # Minor ticks
    ax.set_xticks(np.arange(-0.5, plateformat[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, plateformat[0], 1), minor=True)
    ax.tick_params(axis='both', which='minor', length=0)

    # Gridlines based on minor ticks
    ax.grid(which='minor', color='k', linestyle='-', linewidth=0.5)

    ax.set_yticklabels(
        [int(tick) for tick in ax.get_yticks()], fontsize=12, fontweight='bold'
    )
    ax.set_xticklabels(
        [int(tick) for tick in ax.get_xticks()], fontsize=12, fontweight='bold'
    )

    # Now adding the colorbar
    cbar = fig.colorbar(im, pad=0)

    for ticklabel in cbar.ax.yaxis.get_ticklabels():
        ticklabel.set_weight("bold")
        ticklabel.set_fontsize(16)

    cbar.ax.set_ylabel(label, rotation=-90, va='bottom', size=20, weight='bold')

    return fig, ax, zrange


def radial_annotation(x, y, offset=0.05, x_trans=1, y_trans=1):
    """
    Comptutes text coridnates for radial annotation of points given
    an offset and translation to 0,0 origin
    """
    # Translate to 0,0 origin, if needed
    trans_x = x - x_trans
    trans_y = y - y_trans
    # Compute radius to text labeling with offset
    radius = np.sqrt(trans_x**2 + trans_y**2)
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


def get_cutoffs(df, plot_specs, use_raw=False, miss_maxima=False):
    """Compute cutoffs for each dimension based on the specified threshold in plot_specs
    Note: Even when using raw data cutoffs may appear bigger than the hits would suggest
    but hits are often computed on plate- or screen-wide thresholds and this computes based on all data.
    In this case, set miss_maxima to True.

    Future development: get rid of use_raw and miss_maxima in favor of a method parameter
    with defined methods for computing cutoffs.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing the data to be analyzed.
    plot_specs : dict
        Dictionary containing plot specifications, including masks for filtering df, metric to plot, thresholds and labels
    use_raw : bool, optional
        Use unaggregated data, by default False. Be sure to pass unaggregated df!
    miss_maxima : bool, optional
        Compute cutoffs based on maxima of compounds that are not hits. Requires use_raw=True, by default False

    Returns
    -------
    dict
        returns plot_specs with cutoffs added to each dimension
    """
    if use_raw:
        mask = 'mask_raw'
        metric = 'metric_raw'
    else:
        mask = 'mask'
        metric = 'metric'
    # Warn if miss_maxima is set to True but use_raw is not
    if miss_maxima and not use_raw:
        print(
            'Warning! miss_maxima is set to True but use_raw is False. Must set use_raw=True.'
        )

    for dim in [key for key in plot_specs.keys() if 'y' in key or 'x' in key]:
        try:
            if use_raw and miss_maxima:
                values = df.loc[
                    plot_specs[dim][mask]
                    & (
                        df[plot_specs[dim][metric] + ' Z'].abs()
                        <= plot_specs[dim]['threshold']
                    ),
                    plot_specs[dim][metric],
                ].values
                low = -np.abs(values[values < 0]).max()
                high = values[values > 0].max()
                plot_specs[dim]['cutoffs'] = [low, high]
            else:
                stats = df.loc[
                    plot_specs[dim][mask] & (df.Compound != 'EMPTY'),
                    plot_specs[dim][metric],
                ].agg([np.median, robust.mad])

                plot_specs[dim]['cutoffs'] = [
                    stats['median'] - plot_specs[dim]['threshold'] * stats['mad'],
                    stats['median'] + plot_specs[dim]['threshold'] * stats['mad'],
                ]
        except KeyError:
            print(
                'plot_specs missing required keys (mask, metric, threshold) for x and or y(s) OR using wrong df'
            )
    return plot_specs


def assign_sectors(df, plot_specs):
    """Assigns sectors to compounds based on cutoffs in plot_specs for use in sector_plot
    Sector notation:
    8  |1|  2
    ---------
    7  |0|  3
    ---------
    6  |5|  4

    Prerequisites:
    ----------
    plot_specs must contain cutoffs key (either hand assigned or via get_cutoffs)
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe either of raw data or reduced (median,mad)
    plot_specs : dict
        Dictionary containing plot specifications, including masks for filtering df, metric to plot, thresholds and labels
    """
    sector_code = {
        '==': 0,
        '=+': 1,
        '++': 2,
        '+=': 3,
        '+-': 4,
        '=-': 5,
        '--': 6,
        '-=': 7,
        '-+': 8,
    }
    for dim in ['x', 'y']:
        metric = plot_specs[dim]['metric']
        cutoffs = plot_specs[dim]['cutoffs']
        mask = plot_specs[dim]['mask']
        df.loc[
            mask & (df[metric].between(*cutoffs)),
            'Sector',
        ] = '='
        df.loc[
            mask & (df[metric] < cutoffs[0]),
            'Sector',
        ] = '-'
        df.loc[
            mask & (df[metric] > cutoffs[1]),
            'Sector',
        ] = '+'
    # join sector values from each dim with a comma
    sectors = [
        list(df.loc[plot_specs[dim]['mask'], 'Sector'].values) for dim in ['x', 'y']
    ]
    sectors = [''.join(sector) for sector in zip(*sectors)]
    sectors = [sector_code[sector] for sector in sectors]
    for dim in ['x', 'y']:

        df.loc[plot_specs[dim]['mask'], 'Sector'] = sectors

    return df


def sector_plot(
    df, plot_specs, axes_lim=(-1, 1), hits=[], interfering=[], errorbars=False
):
    """Sector plot for HTS data
    Sector notation:
    8  |1|  2
    ---------
    7  |0|  3
    ---------
    6  |5|  4

    Prerequisites:
    ----------
    df must contain Sector column from assign_sectors
    plot_specs must contain cutoffs key (either hand assigned or via get_cutoffs)

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe either of raw data or reduced (median,mad)
    plot_specs : dict
        Dictionary containing plot specifications, including masks for filtering df, metric to plot, thresholds and labels
    axes_lim : tuple, optional
        axes limints, by default (-1, 1)
    hits : list or np.array, optional
        list of compounds to highlight if picking hits by means other than cutoff determined boundaries
    interfering : list or np.array, optional
        list of compounds to mark as interfering (e.g., fluorescent)
    errorbars : bool, optional
        enable error bars (when available), by default False

    Returns
    -------
    matplotlib figure and axis

    """
    # TODO: add error handling for missing keys in plot_specs, namely cutoffs
    # TODO: add helper function for building plot_specs
    # TODO: add error handling for missing Sector column in df
    colors = plot_specs['colors']
    facecolors = plot_specs['facecolors']
    labels = plot_specs['labels']
    x_metric = plot_specs['x']['metric']
    y_metric = plot_specs['y']['metric']

    x_df = df.loc[plot_specs['x']['mask']]
    y_df = df.loc[plot_specs['y']['mask']]

    if len(hits) > 0:
        x_df = x_df[x_df.Compound.isin(hits)]
        y_df = y_df[y_df.Compound.isin(hits)]

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    for idx, zones in enumerate([[3, 7], [1, 5], [2, 4, 6, 8], [0]]):
        if zones == [0]:
            zorder = 0
        else:
            zorder = 1

        x = x_df.loc[x_df.Sector.isin(zones), x_metric]
        y = y_df.loc[y_df.Sector.isin(zones), y_metric]
        # assume (safely?) that if one axis contains median/mad, the other will too
        # hard coding this for robust statistics (for now?)
        if isinstance(x_metric, tuple) and errorbars:
            xerr = x_df.loc[x_df.Sector.isin(zones), (x_metric[0], 'mad')]
            yerr = y_df.loc[y_df.Sector.isin(zones), (y_metric[0], 'mad')]
        else:
            xerr = 0
            yerr = 0
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            marker='o',
            color=colors[idx],
            markerfacecolor=facecolors[idx],
            markeredgewidth=0.2,
            linestyle='',
            alpha=1 if colors[idx] == 'k' else colors[idx][-1],
            zorder=zorder,
        )

    if len(interfering) > 0:
        # plot interfering
        x = x_df.loc[x_df.Compound.isin(interfering), x_metric]
        y = y_df.loc[y_df.Compound.isin(interfering), y_metric]
        ax.plot(x, y, marker='x', color='k', linestyle='')

    ####
    # dummy plots for legend
    for color, facecolor, label in zip(colors, facecolors, labels):
        ax.plot(
            [],
            [],
            marker='o',
            linestyle='',
            color=color,
            markerfacecolor=facecolor,
            label=label,
        )
    ax.plot([], [], marker='x', color='k', linestyle='', label='Interfering')
    ####
    ax.axhline(y=0, color='k', ls='--', linewidth=0.3, zorder=0)
    ax.axvline(x=0, color='k', ls='--', linewidth=0.3, zorder=0)

    for axis in ['x', 'y']:
        for value in plot_specs[axis]['cutoffs']:
            if axis == 'y':
                ax.axhline(y=value, color='k', linewidth=0.6, zorder=0)
            else:
                ax.axvline(x=value, color='k', linewidth=0.6, zorder=0)

    ax.set_xlim(*axes_lim)
    ax.set_ylim(*axes_lim)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlabel(plot_specs['x']['axis_label'], fontsize=20, fontname='Helvetica')
    ax.set_ylabel(plot_specs['y']['axis_label'], fontsize=20, fontname='Helvetica')
    ax.set_title(
        plot_specs['title'],
        fontsize=20,
        fontname='Helvetica',
    )
    ax.legend(prop={'size': 14}, loc='upper left')
    ax.set_aspect('equal')
    return fig, ax


def hitbar_plot(
    df, plot_specs, compounds=['DMSO'], axis_lim=None, df_raw=None, bar_width=0.2
):
    '''
    Bar chart of hit compounds
    '''
    colors = plot_specs['colors']
    facecolors = plot_specs['facecolors']
    labels = plot_specs['labels']
    markers = {1: 'x', 2: 'o', 3: '*', 4: '+'}

    dims = [key for key in plot_specs.keys() if 'y' in key]
    nbars = len(dims)

    fig, ax = plt.subplots(1, 1, figsize=(16, 8))

    if nbars % 2 == 0:
        offsets = [2 * i + 1 for i in range(-nbars // 2, nbars // 2)]
    else:

        offsets = [2 * i for i in range(-(nbars // 2), nbars // 2 + 1)]

    offsets = np.array(offsets) * (bar_width / 2)
    # orginally added padding as below but that only pads about center
    # offsets = np.array(offsets) * (bar_width / 2) + padding * np.sign(offsets)
    translations = [
        Affine2D().translate(offset, 0.0) + ax.transData for offset in offsets
    ]
    for idx, dim in enumerate(dims):
        data = df.loc[plot_specs[dim]['mask'] & (df.Compound.isin(compounds))]
        ax.bar(
            data.Compound,
            data[plot_specs[dim]['metric']],
            color=facecolors[idx],
            edgecolor=colors[idx],
            width=bar_width,
            transform=translations[idx],
            label=labels[idx],
        )
        ax.errorbar(
            data.Compound,
            data[plot_specs[dim]['metric']],
            yerr=data[(plot_specs[dim]['metric'][0], 'mad')],
            fmt='+',
            color='k',
            ecolor='k',
            elinewidth=1,
            capsize=5,
            transform=translations[idx],
        )
        if df_raw is not None:
            data_raw = df_raw.loc[
                plot_specs[dim]['mask_raw'] & (df_raw.Compound.isin(compounds))
            ]
            # Hi! You are going to find yourself here someday debugging this becuase
            # someone didnt name their repeat Columns Repeat. I'm sorry.
            # No one could have predicted this...
            try:
                for repeat in data_raw.Repeat.unique():
                    points = data_raw[data_raw.Repeat == repeat]
                    ax.scatter(
                        points.Compound,
                        points[plot_specs[dim]['metric_raw']],
                        color='k',
                        marker=markers[repeat],
                        s=20,
                        transform=translations[idx],
                    )
            except AttributeError:
                print(
                    'Warning! Repeat column not found in df_raw. Assuming all repeats on plate.'
                )
                ax.scatter(
                    data_raw.Compound,
                    data_raw[plot_specs[dim]['metric_raw']],
                    color='k',
                    marker=markers[1],
                    s=20,
                    transform=translations[idx],
                )

    xlabels = ax.get_xticklabels()
    ax.set_xticklabels(xlabels, rotation=40, ha='right')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ylabels = np.unique([plot_specs[dim]['axis_label'] for dim in dims])
    if len(ylabels) > 1:
        print('Warning! Multiple ylabels detected. Using first in plot_specs.')

    ax.set_ylabel(ylabels[0], fontsize=20, fontname='Helvetica')
    ax.axhline(y=0, color='k', ls='-', linewidth=0.3, zorder=0)
    if axis_lim is not None:
        ax.set_ylim(*axis_lim)
    first_legend = ax.legend(prop={'size': 14}, loc='upper left')
    ax.add_artist(first_legend)
    if df_raw is not None:
        scatters = []
        try:
            for repeat in df_raw.Repeat.unique():
                scatters.append(
                    ax.scatter(
                        [],
                        [],
                        marker=markers[repeat],
                        color='k',
                        s=20,
                        label='Repeat ' + str(repeat),
                    )
                )
        except AttributeError:
            scatters.append(
                ax.scatter(
                    [],
                    [],
                    marker=markers[1],
                    color='k',
                    s=20,
                    label='Repeat ' + str(1),
                )
            )
        ax.legend(handles=scatters, prop={'size': 14}, loc='upper center')
    ax.set_title(
        plot_specs['title'],
        fontsize=20,
        fontname='Helvetica',
    )
    return fig, ax
