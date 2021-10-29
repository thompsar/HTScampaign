"""
Bokeh UI for comparing screen df pre- and post- gradient correction

"""
import numpy as np

from bokeh.io import show, save
from bokeh.plotting import figure
from bokeh.layouts import column, gridplot, row
from bokeh.models import Select, Slider, CustomJS, ColumnDataSource, CDSView, IndexFilter


class ComparisonUI():
    def __init__(self, left_df, right_df, exp_conditions):
        # Look for Delta metrics (e.g. Delta Lifetime)
        metrics = list(
            np.sort(left_df.columns[left_df.columns.str.contains('Delta')]))
        hit_flags = ['5SD ' + metric.split()[-1] for metric in metrics]
        # Pass only columns needed for plotting
        df_cols = ['index', 'Compound'] + \
            list(exp_conditions) + metrics + hit_flags

        self.left_df = left_df[df_cols]
        self.right_df = right_df[df_cols]

        # Initialize plot widgets
        # Create dropdowns for experimental conditions found in dataframe (construct, date, etc.)
        self.pickers = {condition: self.condition_picker(condition)
                        for condition in list(exp_conditions[exp_conditions != 'Plate'])}
        # Add metric picker to pickers
        self.pickers.update(
            {'Metric': Select(title='Metric:', value=metrics[0], options=metrics)})

        # Plate number slider
        plate_nos = self.left_df.Plate.drop_duplicates().values
        self.plateno_Slider = Slider(title='Plate Number', start=plate_nos[0],
                                     value=plate_nos[0], end=plate_nos[-1], width=300)

        self.comparison_plots()

    def bokeh_screen(self, df):
        """
        Bokeh plot of screen dataframe on plate by plate basis
        """
        metric = self.pickers['Metric'].value
        source = ColumnDataSource(df)

        masks = [(df[key] == picker.value)
                 for key, picker in self.pickers.items() if 'Metric' not in key]
        masks = masks + [df['Plate'] == self.plateno_Slider.value]
        plate_mask = np.logical_and.reduce(masks)

        hit_threshold = '5SD '+metric.split()[-1]
        dmso_mask = df.Compound == 'DMSO'
        miss_mask = ((df[hit_threshold] != 1) |
                     (df.Compound.isin(['0', 'EMPTY', 'H2O'])))
        hit_mask = ((df[hit_threshold] == 1) &
                    (~df.Compound.isin(['DMSO', '0', 'EMPTY', 'H2O'])))

        filters = dict()
        filters['plate'] = IndexFilter(indices=df[plate_mask].index)
        filters['dmso'] = IndexFilter(indices=df[dmso_mask].index)
        filters['miss'] = IndexFilter(indices=df[miss_mask].index)
        filters['hit'] = IndexFilter(indices=df[hit_mask].index)

        views = [CDSView(source=source, filters=[filters['plate'], filters[value]])
                 for value in ['miss', 'dmso', 'hit']]

        colors = ['lightblue', 'blue', 'red']
        labels = ['Miss', 'DMSO', '5SD Hit']

        tooltips = {metric: [
            ("Location", '$index'),
            ('Compound', '@Compound'),
            (metric, '@{'+metric+'}')] for metric in self.pickers['Metric'].options}

        plot = figure(y_range=(-.5, .5), plot_height=400,
                      tooltips=tooltips[self.pickers['Metric'].value])
        glyphs = {label: plot.circle(x='index', y=metric, fill_color=color, line_color=None,
                                     fill_alpha=0.6, legend_label=label, source=source, view=view)
                  for view, color, label in zip(views, colors, labels)}

        plot.xaxis.axis_label = 'Well #'
        plot.yaxis.axis_label = metric

        for axis in [plot.xaxis, plot.yaxis]:
            axis.axis_label_text_font_style = 'normal'
            axis.axis_label_text_font_size = '16pt'
            axis.major_label_text_font_size = '11pt'

        args = dict(axis=plot.yaxis[0], slider=self.plateno_Slider, source=source, glyphs=glyphs,
                    filters=filters, metric=self.pickers['Metric'],
                    tt=plot.hover[0], tt_opts=tooltips)

        plate_slider_code = '(source.data[\'Plate\'][i] == slider.value)'
        extra_conditionals = (' && ').join(['(source.data[\''+key+'\'][i] == '+key+'.value)'
                                            for key in self.pickers.keys() if 'Metric' not in key])

        code = '''
            const plate_indices = []
            const miss_indices = []
            const hit_indices = []
            const thresh = '5SD '+metric.value.split(' ')[1]

            for (var i = 0; i < source.get_length(); i++) {
                if (%s) {
                    plate_indices.push(i)
                }
                if ((source.data[thresh][i] != 1) ||
                    (source.data['Compound'][i] == 'EMPTY' ) ||
                    (source.data['Compound'][i] == '0' ) ||
                    (source.data['Compound'][i] == 'H2O' )) {
                    miss_indices.push(i)
                }
                if ((source.data[thresh][i] == 1) &&
                    (source.data['Compound'][i] != 'DMSO' ) &&
                    (source.data['Compound'][i] != 'EMPTY' ) &&
                    (source.data['Compound'][i] != '0' ) &&
                    (source.data['Compound'][i] != 'H2O' )) {
                    hit_indices.push(i)
                }
            }
            //console.log(plate_indices.filter(value => hit_indices.includes(value)))
            //console.log(plate_indices.filter(value => miss_indices.includes(value)))

            filters['plate'].indices = plate_indices
            filters['miss'].indices = miss_indices
            filters['hit'].indices = hit_indices
            source.change.emit()

            // tell the glyph which field of the source y should refer to
            glyphs['Miss'].glyph.y.field = metric.value
            glyphs['DMSO'].glyph.y.field = metric.value
            glyphs['5SD Hit'].glyph.y.field = metric.value

            // manually trigger change event to re-render
            glyphs['Miss'].glyph.change.emit()
            glyphs['DMSO'].glyph.change.emit()
            glyphs['5SD Hit'].glyph.change.emit()

            // update label/legend for metric change
            axis.axis_label = metric.value
            tt.tooltips=tt_opts[metric.value]
            ''' % (plate_slider_code+' && '+extra_conditionals)

        callback = CustomJS(args=args, code=code)
        self.callback = callback
        for key, widget in self.pickers.items():
            callback.args[key] = widget

        for widget in self.pickers.values():
            widget.js_on_change('value', callback)
        self.plateno_Slider.js_on_change('value', callback)

        return plot

    def comparison_plots(self):
        left_plot = self.bokeh_screen(self.left_df)
        right_plot = self.bokeh_screen(self.right_df)
        # link zoom/scroll behavior
        left_plot.x_range = right_plot.x_range
        left_plot.y_range = right_plot.y_range
        left_plot.title = 'Raw Data'
        right_plot.title = 'Gradient Corrected Data'

        p = column(row(*self.pickers.values()),
                   gridplot([[left_plot, right_plot]], merge_tools=False),
                   self.plateno_Slider)

        show(p)

        save(p, 'test.html')

    def condition_picker(self, condition):
        options = list(self.left_df[condition].drop_duplicates().values)
        return Select(title=condition, value=options[0], options=options)
