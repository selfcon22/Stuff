import json
import math
import statistics
from PyQt5.QtWidgets import QMenu, QAction, QFileDialog, QMessageBox


class OutputMenu(QMenu):
    NUM_STEPS = 24
    TOTAL_DEGREES = 180.0

    def __init__(self, main_window):
        super().__init__("&Output", main_window)
        self.main_window = main_window

        # Stored data owned by the Output class
        self.input_data = None
        self.angle_steps = []
        self.step_results = []
        self.x_data = []
        self.y_data = []

        full_report_action = QAction("Print Full Parameter & Step Report", self)
        full_report_action.setShortcut("Ctrl+R")
        full_report_action.triggered.connect(self.print_full_report)
        self.addAction(full_report_action)

        summary_action = QAction("Show Data Summary", self)
        summary_action.setShortcut("Ctrl+D")
        summary_action.triggered.connect(self.show_summary)
        self.addAction(summary_action)

        export_json_action = QAction("Export Collected & Step Data (JSON)...", self)
        export_json_action.setShortcut("Ctrl+J")
        export_json_action.triggered.connect(self.export_json)
        self.addAction(export_json_action)

        save_log_action = QAction("Save Output Log to File...", self)
        save_log_action.setShortcut("Ctrl+S")
        save_log_action.triggered.connect(self.save_output)
        self.addAction(save_log_action)

        self.addSeparator()

        clear_output_action = QAction("Clear Output", self)
        clear_output_action.setShortcut("Ctrl+L")
        clear_output_action.triggered.connect(self.main_window.output_console.clear)
        self.addAction(clear_output_action)

    def generate_angle_steps(self, num_steps: int = 24, span_deg: float = 180.0) -> list:
        """Creates consistent angular steps spanning 0 to span_deg (inclusive)."""
        if num_steps <= 1:
            return [0.0]
        step_size = span_deg / (num_steps - 1)
        return [round(i * step_size, 4) for i in range(num_steps)]

    def receive_data(self, data: dict):
        """Receives collected parameter dictionary from InputMenu, generates 24 steps, and passes to processor."""
        self.input_data = data
        self.angle_steps = self.generate_angle_steps(self.NUM_STEPS, self.TOTAL_DEGREES)

        # Pass collected data and 24 angular steps to internal processing method
        self.process_angular_steps(self.input_data, self.angle_steps)

    def process_angular_steps(self, data: dict, angles: list):
        """Internal Output method that processes collected parameters across the 24 angular steps."""
        f1, f2, f3, f4, f5, f6 = data["floats"]
        temp_c = data["temp_c"]
        n_order = data["int_gt_3"]
        is_symmetric = data["symmetry"]
        hw_as_enabled = data["hw_as"]
        base_int_mean = statistics.mean(data["int_list"])

        self.step_results = []
        for idx, deg in enumerate(angles):
            # Mirror angles past 90° if symmetry is active
            effective_deg = (180.0 - deg) if (is_symmetric and deg > 90.0) else deg
            rad = math.radians(effective_deg)

            # Placeholder calculation combining inputs across the 24 steps
            val = (
                (f1 * math.cos(rad))
                + (f2 * math.sin(rad))
                + (f3 * (effective_deg / 180.0))
                + (f4 * (temp_c / 100.0))
                + (f5 / n_order)
                + (f6 if hw_as_enabled else 0.0)
                + base_int_mean
            )

            self.step_results.append({
                "step": idx + 1,
                "angle_deg": deg,
                "effective_deg": effective_deg,
                "value": round(val, 6),
            })

        self.x_data = [row["angle_deg"] for row in self.step_results]
        self.y_data = [row["value"] for row in self.step_results]

        # Sync with MainWindow for PlotMenu
        self.main_window.x_data = self.x_data
        self.main_window.y_data = self.y_data

        self.print_full_report()
        self.main_window.plot_menu.draw_plot("line")

    def receive_csv_data(self, x_vals: list, y_vals: list, source_path: str):
        """Receives parsed CSV columns from InputMenu."""
        self.input_data = {"source": source_path, "csv_count": len(y_vals)}
        self.step_results = []
        self.x_data = x_vals
        self.y_data = y_vals

        self.main_window.x_data = self.x_data
        self.main_window.y_data = self.y_data

        self.main_window.log(f"OutputMenu received {len(y_vals)} points from '{source_path}'.")
        self.main_window.plot_menu.draw_plot("line")

    def print_full_report(self):
        if not self.input_data:
            QMessageBox.information(self.main_window, "No Input Data", "Please enter input data first.")
            return

        if "floats" in self.input_data and self.step_results:
            d = self.input_data
            step_delta = self.TOTAL_DEGREES / (self.NUM_STEPS - 1)
            lines = [
                "=== Output Report (Collected Parameters) ===",
                f"symmetry       : {d['symmetry']}",
                f"HW /AS         : {d['hw_as']}",
                f"Int List       : {d['int_list']}",
                f"Temp (°C)      : {d['temp_c']}",
                f"Int (> 3)      : {d['int_gt_3']}",
                f"Floats (1-6)   : {d['floats']}",
                f"Angular Grid   : {self.NUM_STEPS} steps across {self.TOTAL_DEGREES}° (Δ = {step_delta:.4f}°)",
                "--- 24-Step Results ---",
            ]
            for row in self.step_results:
                lines.append(
                    f"Step {row['step']:02d} | Angle: {row['angle_deg']:8.4f}° "
                    f"(Eff: {row['effective_deg']:8.4f}°) | Value: {row['value']:10.4f}"
                )
            lines.append("============================================")
            self.main_window.log("\n".join(lines))
        else:
            self.show_summary()

    def show_summary(self):
        if not self.y_data:
            QMessageBox.information(self.main_window, "No Data", "Please input or load data first.")
            return

        summary = (
            "--- Active Series Summary ---\n"
            f"Count : {len(self.y_data)}\n"
            f"Min   : {min(self.y_data):.4f}\n"
            f"Max   : {max(self.y_data):.4f}\n"
            f"Mean  : {statistics.mean(self.y_data):.4f}\n"
            "-----------------------------"
        )
        self.main_window.log(summary)

    def export_json(self):
        if not self.input_data:
            QMessageBox.information(self.main_window, "No Data", "No collected input data to export.")
            return

        payload = {
            "collected_inputs": self.input_data,
            "angular_steps": self.step_results,
        }
        file_path, _ = QFileDialog.getSaveFileName(
            self.main_window, "Export Collected Data", "output_steps.json", "JSON Files (*.json);;All Files (*)"
        )
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=4)
                self.main_window.log(f"Collected & 24-step data exported to '{file_path}'.")
            except Exception as e:
                QMessageBox.critical(self.main_window, "Export Error", str(e))

    def save_output(self):
        content = self.main_window.output_console.toPlainText()
        if not content.strip():
            QMessageBox.information(self.main_window, "Empty Output", "There is no output text to save.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self.main_window, "Save Output Log", "output.txt", "Text Files (*.txt);;All Files (*)"
        )
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(content)
                self.main_window.log(f"Output saved to '{file_path}'.")
            except Exception as e:
                QMessageBox.critical(self.main_window, "Save Error", str(e))

