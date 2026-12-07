import re
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QLineEdit, QRadioButton, QCheckBox, QDialogButtonBox, QMessageBox
)
from PyQt5.QtGui import QIntValidator, QDoubleValidator, QRegExpValidator
from PyQt5.QtCore import QRegExp


class InputDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Parameter Input")
        self.resize(460, 560)
        self.parsed_data = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)

        # --- Options Group (Radio & Check Buttons) ---
        options_group = QGroupBox("Options")
        options_layout = QHBoxLayout()

        self.symmetry_radio = QRadioButton("symmetry")
        self.symmetry_radio.setAutoExclusive(False)

        self.hw_as_check = QCheckBox("HW /AS")

        options_layout.addWidget(self.symmetry_radio)
        options_layout.addWidget(self.hw_as_check)
        options_group.setLayout(options_layout)
        main_layout.addWidget(options_group)

        # --- 9 Line Edits Group ---
        fields_group = QGroupBox("Numeric Inputs")
        form_layout = QFormLayout()

        # 1. Comma or forward slash separated integers
        self.int_list_edit = QLineEdit()
        self.int_list_edit.setPlaceholderText("e.g., 10, 20, 30 or 10/20/30")
        list_regex = QRegExp(r"^\s*-?\d+(\s*[,/]\s*-?\d+)*\s*$")
        self.int_list_edit.setValidator(QRegExpValidator(list_regex, self))
        form_layout.addRow("1. Int List (, or /):", self.int_list_edit)

        # 2. Integer ranging from -50 to 120 deg C
        self.temp_edit = QLineEdit()
        self.temp_edit.setPlaceholderText("-50 to 120")
        self.temp_edit.setValidator(QIntValidator(-50, 120, self))
        form_layout.addRow("2. Temp (-50 to 120 °C):", self.temp_edit)

        # 3. Integer > 3
        self.gt_three_edit = QLineEdit()
        self.gt_three_edit.setPlaceholderText("Integer > 3 (min 4)")
        self.gt_three_edit.setValidator(QIntValidator(4, 2147483647, self))
        form_layout.addRow("3. Integer (> 3):", self.gt_three_edit)

        # 4–9. Six line edits for any float only
        self.float_edits = []
        float_validator = QDoubleValidator(self)
        float_validator.setNotation(QDoubleValidator.StandardNotation)

        for i in range(1, 7):
            edit = QLineEdit()
            edit.setPlaceholderText(f"Float value {i}")
            edit.setValidator(float_validator)
            self.float_edits.append(edit)
            form_layout.addRow(f"{i + 3}. Float {i}:", edit)

        fields_group.setLayout(form_layout)
        main_layout.addWidget(fields_group)

        # --- Dialog Buttons ---
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.validate_and_accept)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

    def validate_and_accept(self):
        try:
            # 1. Parse comma or forward slash separated integers
            raw_list = self.int_list_edit.text().strip()
            if not raw_list:
                raise ValueError("Field 1 (Int List) cannot be empty.")
            tokens = [t.strip() for t in re.split(r"[,/]", raw_list) if t.strip()]
            if not tokens:
                raise ValueError("Field 1 must contain at least one integer.")
            int_list = [int(t) for t in tokens]

            # 2. Validate integer from -50 to 120
            temp_text = self.temp_edit.text().strip()
            if not temp_text:
                raise ValueError("Field 2 (Temperature) cannot be empty.")
            temp_val = int(temp_text)
            if not (-50 <= temp_val <= 120):
                raise ValueError("Field 2 (Temperature) must be between -50 and 120 °C.")

            # 3. Validate integer > 3
            gt3_text = self.gt_three_edit.text().strip()
            if not gt3_text:
                raise ValueError("Field 3 (Integer > 3) cannot be empty.")
            gt3_val = int(gt3_text)
            if gt3_val <= 3:
                raise ValueError("Field 3 must be an integer strictly greater than 3.")

            # 4–9. Validate 6 float-only inputs
            float_vals = []
            for idx, edit in enumerate(self.float_edits, start=1):
                txt = edit.text().strip()
                if not txt:
                    raise ValueError(f"Float {idx} (Field {idx + 3}) cannot be empty.")
                float_vals.append(float(txt))

            self.parsed_data = {
                "symmetry": self.symmetry_radio.isChecked(),
                "hw_as": self.hw_as_check.isChecked(),
                "int_list": int_list,
                "temp_c": temp_val,
                "int_gt_3": gt3_val,
                "floats": float_vals,
            }
            self.accept()

        except ValueError as err:
            QMessageBox.warning(self, "Invalid Input", str(err))

