from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def plot_data(self, x_data, y_data, plot_type="line", x_label="Angle (deg)", y_label="Value"):
        self.axes.clear()
        if not y_data:
            self.draw()
            return

        if plot_type == "line":
            self.axes.plot(x_data, y_data, marker="o", linestyle="-", color="#1f77b4")
        elif plot_type == "bar":
            self.axes.bar(x_data, y_data, width=4.0, color="#2ca02c")
        elif plot_type == "scatter":
            self.axes.scatter(x_data, y_data, color="#d62728")

        self.axes.set_title(f"{plot_type.capitalize()} Plot (24 Steps Across 180°)")
        self.axes.set_xlabel(x_label)
        self.axes.set_ylabel(y_label)
        self.axes.grid(True, linestyle="--", alpha=0.6)
        self.fig.tight_layout()
        self.draw()

