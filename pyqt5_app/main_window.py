from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QSplitter, QTextEdit
from PyQt5.QtCore import Qt

from plot_canvas import PlotCanvas
from input_menu import InputMenu
from output_menu import OutputMenu
from plot_menu import PlotMenu


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt5 Modular Menu App")
        self.resize(900, 650)

        self.x_data = []
        self.y_data = []

        self._init_ui()
        self._create_menus()

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        splitter = QSplitter(Qt.Vertical)

        self.canvas = PlotCanvas(self, width=8, height=4)
        splitter.addWidget(self.canvas)

        self.output_console = QTextEdit()
        self.output_console.setReadOnly(True)
        self.output_console.setPlaceholderText("Output and logs will appear here...")
        splitter.addWidget(self.output_console)

        splitter.setSizes([400, 250])
        layout.addWidget(splitter)

    def _create_menus(self):
        menubar = self.menuBar()

        self.output_menu = OutputMenu(self)
        self.input_menu = InputMenu(self, self.output_menu)
        self.plot_menu = PlotMenu(self)

        menubar.addMenu(self.input_menu)
        menubar.addMenu(self.output_menu)
        menubar.addMenu(self.plot_menu)

    def log(self, message):
        self.output_console.append(message)

