import numpy as np
import pandas as pd

from bokeh.io import push_notebook, show, output_notebook
from bokeh.plotting import figure, ColumnDataSource
from bokeh.layouts import column, row, gridplot,layout
from bokeh.palettes import Category10_10 as palette
from bokeh.transform import linear_cmap
from bokeh.models import BoxAnnotation, DataTable, TableColumn, PointDrawTool, HTMLTemplateFormatter,LinearAxis, Range1d


import ipywidgets as widgets
from ipywidgets import VBox,HBox, Layout, interact, interactive, fixed, interact_manual, FloatSlider, IntSlider


        
class comparison_ui():
    def __init__(self,left_df,right_df,conditions):
        self.left_df = left_df
        self.right_df = right_df
        self.platenumber = left_df.Plate.drop_duplicates().values[0]
        
        self.pickers = {condition: self.condition_picker(condition) for condition in list(conditions[conditions != 'Plate'])}
        options = np.array(['Delta Lifetime','Delta Moment','Delta Spectralr','Delta SpectralR'])
        options = options[np.isin(options,left_df.columns)]
        self.pickers.update({'Metric': widgets.Dropdown(options = options )})
        for key,picker in self.pickers.items():
            picker.observe(self.picker_change)
        
        
        
        self.comparison_plots()
        


    def bokeh_screen(self,df):
        self.metric = self.pickers['Metric'].value
        subdf = self.sub_df(df)
        sources = self.plot_data(subdf)
        
        tooltips = [
            ("Location", "@location"),
            ('Compound', '@compound'),
            (self.metric, '@y')
            
        ]
        
        plot = figure(y_range = (-.5,.5),plot_height = 400, tooltips = tooltips)
        plot.circle(x = 'x', y = 'y', source = sources[0], fill_color = 'lightblue', line_color = None, fill_alpha = 0.6,legend_label = 'Miss')
        plot.circle(x = 'x', y = 'y', source = sources[1], fill_color = 'blue', line_color = None, fill_alpha = 0.6,legend_label = 'DMSO')
        plot.circle(x = 'x', y = 'y', source = sources[2], fill_color = 'red', line_color = None, fill_alpha = 0.6,legend_label = '5SD Hit')
        plot.xaxis.axis_label = 'Well #'
        plot.yaxis.axis_label = self.metric
    
        #axis prefs
        for axis in [plot.xaxis,plot.yaxis]:
            axis.axis_label_text_font_style='normal'
            axis.axis_label_text_font_size='16pt'
            axis.major_label_text_font_size='11pt'
        

        return plot

    def plot_data(self,subdf):
        self.metric = self.pickers['Metric'].value
        subdf1 = subdf
        subdf2 = subdf[subdf['Compound'] == 'DMSO']
        subdf3 = subdf[(~subdf.Compound.isin(['DMSO','0','EMPTY','H20'])) & (subdf['5SD '+self.metric.split()[1]] == 1)]
        
        source1,source2,source3 = [ColumnDataSource(data=dict(x=view['index'],
                                                              y=view[self.metric],
                                                              location = view.index,
                                                              compound = view.Compound)) 
                                   for view in [subdf1,subdf2,subdf3]]
        
        return [source1,source2,source3]
    
    def sub_df(self,df):
        
        masks = [(df[key] == value.value) for key,value in self.pickers.items() if 'Metric' not in key]
        masks = masks + [df['Plate'] == self.platenumber] 
        mask = np.logical_and.reduce(masks)
        subdf = df[mask]
        return subdf
        

    def comparison_plots(self):
        leftplot = self.bokeh_screen(self.left_df)
        rightplot = self.bokeh_screen(self.right_df)
        #link zoom/scroll behavior
        leftplot.x_range = rightplot.x_range
        leftplot.y_range = rightplot.y_range


        self.leftplot = leftplot
        self.leftplot.title = 'Raw Data'
        self.rightplot = rightplot
        self.rightplot.title = 'Gradient Corrected Data'

        
        
        self.comparisonplots = show(gridplot([[leftplot,rightplot]],merge_tools = False),notebook_handle=True)
        
        #Plate number slider
        plate_nos = self.left_df.Plate.drop_duplicates().values
        self.plateno_Slider = widgets.SelectionSlider(description = 'Plate Number:',
                                                      value = plate_nos[0],
                                                      options = plate_nos)
        
        
        
    
    def update_comparisonplots(self,value):
        self.platenumber = value
        left_subdf = self.sub_df(self.left_df)
        right_subdf = self.sub_df(self.right_df)
        
        left_sources = self.plot_data(left_subdf)
        right_sources = self.plot_data(right_subdf)
        

        tooltips = [
            ("Location", "@location"),
            ('Compound', '@compound'),
            (self.metric, '@y')
            
        ]
        
        for idx,[l_renderer,r_renderer] in enumerate(zip(self.leftplot.renderers,self.rightplot.renderers)):
            l_renderer.data_source.data = dict(left_sources[idx].data)
            r_renderer.data_source.data = dict(right_sources[idx].data)
            
    
        for idx,plot in enumerate([self.leftplot,self.rightplot]):    
            plot.yaxis.axis_label = self.metric
            plot.tools[-1].tooltips = tooltips
            
        

        push_notebook(handle = self.comparisonplots)
        

        
    
    def condition_picker(self,condition):
        options = self.left_df[condition].drop_duplicates().values
        return widgets.Dropdown(options = options)
        
        
    def picker_change(self,change):
        if change['type'] == 'change' and change['name'] == 'value':
            self.update_comparisonplots(self.platenumber)
            
                

                
            
            
   
    
        
    
   




