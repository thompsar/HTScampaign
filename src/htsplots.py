import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels import robust

#dependency conda install -c conda-forge matplotlib-venn
from matplotlib_venn import venn2, venn3, venn3_circles,venn2_circles

def compound_V(a, b, set_labels = ['',''], title = ''):
    
    fig, ax = plt.subplots(1,1,figsize=(8,6),facecolor = 'white')
    # fig = plt.figure(figsize = (6,6),facecolor='white')
    venn_tally = (a.shape[0],b.shape[0],np.intersect1d(a,b).shape[0])
    vennfill = venn2(venn_tally, set_labels = set_labels,set_colors = ('blue','#F39C12'))
    venn2_circles(venn_tally,linewidth=1.0)

    for text in vennfill.set_labels:
        text.set_fontsize(20)
    for text in vennfill.subset_labels:
        text.set_fontsize(14)
    ax.set_title(title,fontsize=20,fontname='Helvetica')
    
    
    return fig, ax

def screen_plot(dataframe,metric='Delta Lifetime',title=None,sort=True):

    colormap = plt.cm.get_cmap('tab20')
    c = {'darkblue': colormap(0),'lightblue': colormap(1),'darkred': colormap(6),'lightred':colormap(7)}
    screendf = dataframe
    platesize = screendf[(screendf.Plate == 1)].shape[0]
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

     
    styling = {0: {'s': 9, 'facecolor': c['lightblue'],'alpha': .5},
               1: {'s': 9, 'facecolor': c['darkblue'], 'alpha': .5},
               2: {'s': 9, 'facecolor': c['lightred'], 'alpha': .5, 'edgecolors': 'gray'},
               3: {'s': 18, 'facecolor': c['darkred'], 'alpha': 1, 'edgecolors': 'gray'},
               4: {'s': 36, 'facecolor': 'black', 'marker': 'x', 'alpha': .5}}

    fig, ax = plt.subplots(1,1,figsize=(8,6))

    for plate in screendf.Plate.drop_duplicates().values:
        if sort:
            indexsort = screendf[(screendf.Plate == plate) & (screendf.Compound == 'DMSO')].index.append(screendf[(screendf.Plate == plate) & (screendf.Compound != 'DMSO')].index)
            platedf = screendf.iloc[indexsort].set_index(pd.RangeIndex((plate-1)*platesize,plate*platesize))
        else:
            platedf = screendf
        
        filters = [platedf.Compound != 'DMSO',
                   platedf.Compound == 'DMSO',
                   platedf['4SD '+measure] == 1,
                   platedf['5SD '+measure] == 1,
                   (platedf[fpmeasure] == 1) & (platedf['4SD '+measure] == 1)]
        
        for idx,filtr in enumerate(filters):
            x = platedf[filtr][metric].index
            y = platedf[filtr][metric].values
            ax.scatter(x,y,**styling[idx])

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_ylim(-.2,.2)
    ax.set_ylabel('$\Delta$ '+measure+' (ns)',fontsize=20,fontname='Arial')
    #ax.set_ylabel('$\Delta$Moment (ns)',fontsize=20,fontname='Arial')
    ax.legend(['Compounds','DMSO','4SD Hits','5SD Hits','Interfering Compounds'],loc='upper center', bbox_to_anchor=(0.5, -0.1),ncol=3,fontsize=14)
    if title is not None:
        ax.set_title(title,fontsize=20, fontname = 'Arial')
    return fig,ax


def histo_plot(dataset,threshold = .0025, determine = False):
    
    def gaussian(x,mu,sig,amp):
        return (amp/(np.sqrt(2*np.pi*sig**2)))*np.e**((-(x - mu)**2)/(2*sig**2))
    

    fig = plt.figure()
    counts,edges = np.histogram(dataset,bins = 'auto')
    centers = edges[:-1]+(edges[1:]-edges[0:-1])/2

    line = np.linspace(0,np.max(counts))
    plt.scatter(centers,counts,marker ='.',color = 'r')
    
    if all(centers>0):

        cutoff = np.abs((centers-threshold)).argmin()
        fit,__ = optimize.curve_fit(gaussian,centers,counts,p0 = [np.median(dataset),robust.mad(dataset),np.max(counts)])
        if determine:
            threshold = fit[0]+3.5*np.abs(fit[1])

            cutoff = np.abs((centers-threshold)).argmin()
        plt.plot(centers,gaussian(centers,*fit))
        plt.plot([centers[cutoff]]*len(line),line)
        plt.xlim(0,threshold*1.5)
        
    else:
        cutoff2 = np.abs((centers-threshold)).argmin()
        cutoff1 = np.abs((centers+threshold)).argmin()
        fit,__ = optimize.curve_fit(gaussian,centers,counts,p0 = [np.median(dataset),robust.mad(dataset),np.max(counts)])
        if determine:
            threshold = fit[0]+3.5*np.abs(fit[1])
            cutoff2 = np.abs((centers-threshold)).argmin()
            cutoff1 = np.abs((centers+threshold)).argmin()
            
        plt.plot(centers,gaussian(centers,*fit))
        plt.plot([centers[cutoff1]]*len(line),line,marker='|',color='orange')
        plt.plot([centers[cutoff2]]*len(line),line,marker='|',color='orange')
        plt.xlim(-threshold*1.5,threshold*1.5)


   
    return threshold, fig


def ranges(nums):
    nums = sorted(set(nums))
    gaps = [[s, e] for s, e in zip(nums, nums[1:]) if s+1 < e]
    edges = iter(nums[:1] + sum(gaps, []) + nums[-1:])
    return list(zip(edges, edges))

def plate_plot(dataframe,metric,label,fitresults = None, zoverride=None):
    
    compounds = dataframe.Compound.drop_duplicates().values
    platesize = dataframe.shape[0]
    
    if platesize == 384:
        plateformat = [16,24]
    elif platesize == 1536:
        plateformat = [32,48]
        
    data = dataframe[metric].values.reshape(plateformat)
    
    
    #fig, ax = plt.subplots(figsize=[plateformat[1]/2,plateformat[0]/2
    if zoverride is not None:
        zrange = zoverride 
    else:
        zrange = [np.median(data)-3*np.std(data) , np.median(data)+3*np.std(data)]
    
    myfigsize = [2*5.81,2*5.81*2/3]
    fig, ax = plt.subplots(figsize=myfigsize)
    im = ax.imshow(data,interpolation='None',aspect='auto',vmin = zrange[0] , vmax = zrange[1] )
    
    # Minor ticks
    ax.set_xticks(np.arange(-.5, plateformat[1], 1), minor=True);
    ax.set_yticks(np.arange(-.5, plateformat[0], 1), minor=True);
    ax.tick_params(axis='both',which='minor', length=0)

    # Gridlines based on minor ticks
    ax.grid(which='minor', color='k', linestyle='-', linewidth=.5)

    ax.set_yticklabels([int(tick) for tick in ax.get_yticks()],fontsize = 12,fontweight='bold')
    ax.set_xticklabels([int(tick) for tick in ax.get_xticks()],fontsize = 12,fontweight='bold')
    

    # Now adding the colorbar
    cbar = fig.colorbar(im,pad=0)
    
    for l in cbar.ax.yaxis.get_ticklabels():
        l.set_weight("bold")
        l.set_fontsize(16)
    
   
    cbar.ax.set_ylabel(label,rotation = -90, va = 'bottom', size = 20, weight = 'bold')
    
    
    return fig,ax,zrange