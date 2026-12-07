from PyQt5.QtWidgets import QMenu, QAction, QMessageBox


class PlotMenu(QMenu):
    def __init__(self, main_window):
        super().__init__("&Plot", main_window)
        self.main_window = main_window

        line_action = QAction("Line Plot", self)
        line_action.triggered.connect(lambda: self.draw_plot("line"))
        self.addAction(line_action)

        bar_action = QAction("Bar Chart", self)
        bar_action.triggered.connect(lambda: self.draw_plot("bar"))
        self.addAction(bar_action)

        scatter_action = QAction("Scatter Plot", self)
        scatter_action.triggered.connect(lambda: self.draw_plot("scatter"))
        self.addAction(scatter_action)

        self.addSeparator()

        clear_action = QAction("Clear Plot", self)
        clear_action.triggered.connect(self.clear_plot)
        self.addAction(clear_action)

    def draw_plot(self, plot_type):
        if not self.main_window.y_data:
            QMessageBox.information(
                self.main_window, "No Data", "Please input or load data before plotting."
            )
            return
        self.main_window.canvas.plot_data(
            self.main_window.x_data, self.main_window.y_data, plot_type=plot_type
        )
        self.main_window.log(f"Rendered {plot_type} plot.")

    def clear_plot(self):
        self.main_window.canvas.axes.clear()
        self.main_window.canvas.draw()
        self.main_window.log("Plot cleared.")

