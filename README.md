# HTScampaign

## Getting Started

1. Download a copy of **HTScampaign** by clicking the **Clone or download** button and selecting "Download ZIP"
    - It is highly recommended you always re-download the code from the repository ***every time you want to analyze new screen data***. Each screen should have its own copy of the code to ensure reproducibility.
    - At this point in development, HTScampaign is intended to be run using [Jupyter](https://jupyter.org) or [VS Code](https://code.visualstudio.com).
    - The easiest way to **install** Jupyter and other python dependancies is using [Anaconda](https://www.anaconda.com/products/individual).
    - Once Anaconda is installed, launch it and select Jupyter to create a new notebook instance, which will launch in your default browser.
    
 
2. The following **dependancies must be installed** prior to running HTScampaign (do this by launching the `CMD.exe Prompt` from the Anaconda launcher, type the following commands and follow the prompts):
    - For Matplotlib-venn type: `conda install -c conda-forge matplotlib-venn`
    - For tqdm type: `conda install -c conda-forge tqdm`
    - For ipywidgets type: `conda install -c conda-forge ipywidgets`
    - For bokeh type: `conda install -c conda-forge bokeh`
    - This may also be required for widgets: `jupyter nbextension enable --py widgetsnbextension --sys-prefix`
    

3. Within Jupyter's file browser, navigate to the HTScampaign folder. The file structure is as follows:  

```
HTScampaign
|
+--- data
|   +--- platemaps
|   +--- processed         (storage of analyzed data, i.e. fits)
|   +--- raw               (place .mvm files in corresponding folder below)  
|       +--- irf 
|       +--- lifetime
|       +--- spectral
|       +--- filemap.xlsx   (program reads this to load data and metadata)
|
+---results                 (results csv files and plots stored here)
|
|
+--- src
|   
|
+--- Screen_Analysis.ipynb  (main program to be opened in Jupyter notebooks or similar)
```

4. Deposit raw .mvm files into their corresponding directory in the `raw` folder and edit the `filemap.xlsx` template, adding metadata columns as appropriate.

5. Open `Screen-Analysis.ipynb` in Jupyter and excecute code cells one by one (by pressing `Shift-Enter`) or by using the run buttons at the top of the notebook interface.
    - Running code cells one by one is beneficial as you can spot check that you've entered the correct file names and other meta-data in `filemap.xlsx` before commiting to a full analysis.  
    

6. The primary results will be stored in `results/My_Screen.csv`, with My_Screen being whatever you named the screen within `filemap.xlsx`. This can be loaded into Excel if desired for filtereing etc. 
    - For the adventerous, the results that are stored are a direct copy of a [pandas](https://pandas.pydata.org/pandas-docs/stable/index.html) dataframe called `screen`, that can be quickly queried within the Jupyter notebook.
