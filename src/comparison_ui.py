"""
Bokeh UI for comparing screen df pre- and post- gradient correction

"""

import numpy as np

from bokeh.io import show, save
from bokeh.plotting import figure
from bokeh.layouts import column, gridplot, row
from bokeh.models import (
    Select,
    Slider,
    CustomJS,
    ColumnDataSource,
    CDSView,
    IndexFilter,
)


class ComparisonUI:
    def __init__(self, left_df, right_df, exp_conditions, CVcutoff=20):
        """
        Plots plate before and after rolling median correction
            Parameters:
                left_df: df before rolling median
                right_df: df after rolling median
                exp_conditions (list): conditions that the plates can be sorted in
                                       (called iterables elsewhere)
        """
        # Look for Delta metrics (e.g. Delta Lifetime)
        deltas = list(np.sort(left_df.columns[left_df.columns.str.contains("Delta")]))
        metrics = [value for value in deltas if "Z" not in value]
        hit_metrics = [value for value in deltas if "Z" in value]

        # Pass only columns needed for plotting
        df_cols = (
            ["index", "Compound"]
            + list(exp_conditions)
            + metrics
            + hit_metrics
            + ["%CV"]
        )

        self.left_df = left_df[df_cols]
        self.right_df = right_df[df_cols]
        self.CVcutoff = CVcutoff

        # Initialize plot widgets
        # Create dropdown for experimental conditions found in dataframe (construct, date, etc.)
        self.conditions = list(exp_conditions[exp_conditions != "Plate"])
        plate_subsets = list(left_df.groupby(self.conditions).indices.keys())
        # convert tuple of subset values to comma separated string (needed for widget)
        # plate_subsets = [','.join(subset) for subset in plate_subsets]
        # TODO: Make it possible to scroll through plates with multiple constructs on a single plate
        # NOTE: Below fixes the case where if there is only one subset type,
        #       so it doesnt split that sting
        plate_subsets = [
            ",".join(map(str, subset)) if isinstance(subset, tuple) else subset
            for subset in plate_subsets
        ]
        self.subset_Select = Select(
            title="Experimental Subset:", value=plate_subsets[0], options=plate_subsets
        )
        # Dropdown for selecting experimenal metric (e.g. Lifetime)
        self.metric_Select = Select(title="Metric:", value=metrics[0], options=metrics)

        # Plate number slider
        plate_nos = self.left_df.Plate.drop_duplicates().values
        self.plateno_Slider = Slider(
            title="Plate Number",
            start=plate_nos[0],
            value=plate_nos[0],
            end=plate_nos[-1],
            width=300,
        )

        self.comparison_plots()

    def bokeh_screen(self, df):
        """
        Bokeh plot of screen dataframe on plate by plate basis
        """
        metric = self.metric_Select.value
        source = ColumnDataSource(df)
        source.data["CVcutoff"] = np.ones(df.shape[0]) * self.CVcutoff

        masks = [
            (df[condition] == value)
            for condition, value in zip(
                self.conditions, self.subset_Select.value.split(",")
            )
        ]
        masks = masks + [df["Plate"] == self.plateno_Slider.value]
        plate_mask = np.logical_and.reduce(masks)

        dmso_mask = df.Compound == "DMSO"
        miss_mask = (df[metric + " Z"].abs() <= 5) | (
            df.Compound.isin(["0", "EMPTY", "H2O"])
        ) & (df["%CV"] > self.CVcutoff)
        hit_mask = (
            (df[metric + " Z"].abs() > 5)
            & (~df.Compound.isin(["DMSO", "0", "EMPTY", "H2O"]))
            & (df["%CV"] < self.CVcutoff)
        )

        filters = dict()
        filters["plate"] = IndexFilter(indices=df[plate_mask].index)
        filters["dmso"] = IndexFilter(indices=df[dmso_mask].index)
        filters["miss"] = IndexFilter(indices=df[miss_mask].index)
        filters["hit"] = IndexFilter(indices=df[hit_mask].index)

        views = [
            CDSView(filter=filters["plate"] & filters[value])
            for value in ["miss", "dmso", "hit"]
        ]

        colors = ["lightblue", "blue", "red"]
        labels = ["Miss", "DMSO", "Hit"]

        tooltips = {
            metric: [
                ("Location", "$index"),
                ("Compound", "@Compound"),
                (metric, "@{" + metric + "}"),
            ]
            for metric in self.metric_Select.options
        }

        plot = figure(
            y_range=(-0.5, 0.5), height=400, tooltips=tooltips[self.metric_Select.value]
        )
        glyphs = {
            label: plot.circle(
                x="index",
                y=metric,
                size=6,
                fill_color=color,
                line_color=None,
                fill_alpha=0.6,
                legend_label=label,
                source=source,
                view=view,
            )
            for view, color, label in zip(views, colors, labels)
        }

        plot.xaxis.axis_label = "Well #"
        plot.yaxis.axis_label = metric

        for axis in [plot.xaxis, plot.yaxis]:
            axis.axis_label_text_font_style = "normal"
            axis.axis_label_text_font_size = "16pt"
            axis.major_label_text_font_size = "11pt"

        args = dict(
            axis=plot.yaxis[0],
            slider=self.plateno_Slider,
            source=source,
            glyphs=glyphs,
            filters=filters,
            metric=self.metric_Select,
            subset=self.subset_Select,
            tt=plot.hover[0],
            tt_opts=tooltips,
        )

        plate_slider_code = "(source.data['Plate'][i] == slider.value)"
        extra_conditionals = (" && ").join(
            [
                "(source.data['"
                + condition
                + "'][i] =="
                + "subset.value.split(',')["
                + str(idx)
                + "])"
                for idx, condition in enumerate(self.conditions)
            ]
        )

        code = """
            const plate_indices = []
            const miss_indices = []
            const hit_indices = []
            const thresh = metric.value + ' Z'

            for (var i = 0; i < source.get_length(); i++) {
                if (%s) {
                    plate_indices.push(i)
                }
                if ((Math.abs(source.data[thresh][i]) <= 5) ||
                    (source.data['Compound'][i] == 'EMPTY' ) ||
                    (source.data['Compound'][i] == '0' ) ||
                    (source.data['Compound'][i] == 'H2O' ) ||
                    (source.data['%%CV'][i] > source.data['CVcutoff'][i])) {
                    miss_indices.push(i)
                }
                if ((Math.abs(source.data[thresh][i]) >= 5) &&
                    (source.data['Compound'][i] != 'DMSO' ) &&
                    (source.data['Compound'][i] != 'EMPTY' ) &&
                    (source.data['Compound'][i] != '0' ) &&
                    (source.data['Compound'][i] != 'H2O' ) &&
                    (source.data['%%CV'][i] <= source.data['CVcutoff'][i])) {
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
            glyphs['Hit'].glyph.y.field = metric.value

            // manually trigger change event to re-render
            glyphs['Miss'].glyph.change.emit()
            glyphs['DMSO'].glyph.change.emit()
            glyphs['Hit'].glyph.change.emit()

            // update label/legend for metric change
            axis.axis_label = metric.value
            tt.tooltips=tt_opts[metric.value]
            """ % (plate_slider_code + " && " + extra_conditionals)

        callback = CustomJS(args=args, code=code)
        self.callback = callback

        self.subset_Select.js_on_change("value", callback)
        self.metric_Select.js_on_change("value", callback)
        self.plateno_Slider.js_on_change("value", callback)

        return plot

    def comparison_plots(self):
        left_plot = self.bokeh_screen(self.left_df)
        right_plot = self.bokeh_screen(self.right_df)
        # link zoom/scroll behavior
        left_plot.x_range = right_plot.x_range
        left_plot.y_range = right_plot.y_range
        left_plot.title = "Raw Data"
        right_plot.title = "Gradient Corrected Data"

        p = column(
            row(self.subset_Select, self.metric_Select),
            gridplot([[left_plot, right_plot]], merge_tools=False),
            self.plateno_Slider,
        )

        show(p)

        save(p, "screen_overview.html")
