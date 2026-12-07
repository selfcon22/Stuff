import csv
from PyQt5.QtWidgets import QMenu, QAction, QDialog, QFileDialog, QMessageBox
from input_dialog import InputDialog


class InputMenu(QMenu):
    def __init__(self, main_window, output_menu):
        super().__init__("&Input", main_window)
        self.main_window = main_window
        self.output_menu = output_menu

        form_action = QAction("Open Parameter Input Form...", self)
        form_action.setShortcut("Ctrl+I")
        form_action.triggered.connect(self.open_input_dialog)
        self.addAction(form_action)

        load_csv_action = QAction("Load from CSV...", self)
        load_csv_action.setShortcut("Ctrl+O")
        load_csv_action.triggered.connect(self.load_csv)
        self.addAction(load_csv_action)

        self.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.main_window.close)
        self.addAction(exit_action)

    def open_input_dialog(self):
        dialog = InputDialog(self.main_window)
        if dialog.exec_() == QDialog.Accepted and dialog.parsed_data:
            collected_data = dialog.parsed_data
            self.output_menu.receive_data(collected_data)

    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self.main_window, "Open CSV File", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            try:
                x_vals, y_vals = [], []
                with open(file_path, newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if not row:
                            continue
                        try:
                            if len(row) >= 2:
                                x_vals.append(float(row[0]))
                                y_vals.append(float(row[1]))
                            elif len(row) == 1:
                                y_vals.append(float(row[0]))
                        except ValueError:
                            continue

                if not y_vals:
                    raise ValueError("No valid numeric data found in CSV.")

                x_final = x_vals if len(x_vals) == len(y_vals) else list(range(1, len(y_vals) + 1))
                self.output_menu.receive_csv_data(x_final, y_vals, file_path)
            except Exception as e:
                QMessageBox.critical(self.main_window, "Error Loading CSV", str(e))

