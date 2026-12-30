# -*- coding: utf-8 -*-
# @Author  : LG

import os

from PyQt5 import QtCore, QtGui, QtWidgets

from ISAT.configs import *
from ISAT.ui.category_setting_dialog import Ui_Dialog


CATEGORY_COLOR_PALETTE = [
    "#d93651",  # red
    "#00aaff",  # sky blue
    "#ff9f1a",  # orange
    "#4e6ef2",  # blue
    "#8acc47",  # green
    "#c77dff",  # violet
    "#ffd500",  # yellow
    "#30bfbf",  # teal
    "#ff6b9d",  # pink
    "#2f9e44",  # forest green
    "#8f7ee6",  # purple
    "#c08457",  # brown
    "#47cc8a",  # mint
    "#e64980",  # deep pink
    "#98aab3",  # gray blue
    "#00897b",  # deep teal
]


class CategorySettingDialog(QtWidgets.QDialog, Ui_Dialog):
    def __init__(self, parent, mainwindow):
        super(CategorySettingDialog, self).__init__(parent)
        self.mainwindow = mainwindow
        self.setupUi(self)
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)

        self.init_connect()
        self.update_next_color_preview()

    @staticmethod
    def color_name(color: str) -> str:
        """Normalize a color to Qt's lowercase #rrggbb form."""
        qcolor = QtGui.QColor(color)
        return qcolor.name() if qcolor.isValid() else "#6F737A"

    @classmethod
    def set_button_color(cls, button: QtWidgets.QAbstractButton, color: str):
        """Store the color on the button and update its visual style."""
        color = cls.color_name(color)
        button.setProperty("color", color)
        button.setStyleSheet("QWidget {background-color: %s}" % color)

    @classmethod
    def get_button_color(cls, button: QtWidgets.QAbstractButton) -> str:
        """Read the color stored on the button."""
        color = button.property("color")
        if not color:
            color = button.palette().button().color().name()
        return cls.color_name(color)

    def next_palette_color(self) -> str:
        """Return the next palette color not used by any current category."""
        used_colors = set()
        for index in range(self.category_list_widget.count()):
            item = self.category_list_widget.item(index)
            widget = self.category_list_widget.itemWidget(item)
            color_button = widget.findChild(QtWidgets.QPushButton, "color")
            used_colors.add(self.get_button_color(color_button))

        for color in CATEGORY_COLOR_PALETTE:
            if color not in used_colors:
                return color

        return CATEGORY_COLOR_PALETTE[
            self.category_list_widget.count() % len(CATEGORY_COLOR_PALETTE)
        ]

    def update_next_color_preview(self):
        """Show the color that will be assigned to the next new category."""
        self.set_button_color(self.color_button, self.next_palette_color())

    def get_item_and_widget(
        self, category: str, color: str
    ) -> (QtWidgets.QListWidgetItem, QtWidgets.QWidget):
        """
        Return item and item widget for given category and color.

        Arguments:
            category: category name
            color: color name

        Returns:
            The item of category list widget and the widget of the item.
        """
        item = QtWidgets.QListWidgetItem()

        widget = QtWidgets.QWidget()
        # Keep the row's metrics in sync with the dialog font before it is
        # attached to the list viewport (and inherits that font).
        widget.setFont(self.font())
        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(11, 4, 11, 4)
        category_label = QtWidgets.QLabel()
        category_label.setFont(self.font())
        category_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        category_label.setText(category)
        category_label.setObjectName("category")
        # 颜色
        color_button = QtWidgets.QPushButton()
        color_button.setFont(self.font())
        self.set_button_color(color_button, color)
        color_button.setFixedWidth(50)
        color_button.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding
        )
        color_button.clicked.connect(self.choice_color)
        color_button.setObjectName("color")
        # 删除
        delete_button = QtWidgets.QPushButton()
        delete_button.setFont(self.font())
        delete_button.setText("delete")
        delete_button.setFixedWidth(max(80, delete_button.sizeHint().width()))
        delete_button.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding
        )
        delete_button.clicked.connect(self.remove_category_item)

        if category == "__background__":
            color_button.setEnabled(False)
            delete_button.setEnabled(False)

        layout.addWidget(category_label)
        layout.addWidget(color_button)
        layout.addWidget(delete_button)
        widget.setLayout(layout)
        widget.ensurePolished()
        layout.activate()
        # Let the row grow with the font instead of squeezing the buttons
        # into a fixed-height item when the system text scale changes.
        size_hint = widget.sizeHint()
        item.setSizeHint(
            QtCore.QSize(
                max(200, size_hint.width()),
                max(40, size_hint.height()),
            )
        )
        return item, widget

    def remove_category_item(self):
        """Remove category item."""
        button = self.sender()
        row = self.category_list_widget.indexAt(button.parent().pos()).row()
        self.category_list_widget.takeItem(row)

    def load_cfg(self):
        """Load the cfg and update the interface."""
        self.label_config_file.setText(self.mainwindow.config_file)
        self.category_list_widget.clear()

        for name, color in self.mainwindow.category_color_dict.items():
            item, item_widget = self.get_item_and_widget(name, color=color)
            self.category_list_widget.addItem(item)
            self.category_list_widget.setItemWidget(item, item_widget)
        self.update_next_color_preview()

    def add_new_category(self):
        """Add a new category item."""
        category = self.category_input.text()
        color = self.get_button_color(self.color_button)
        if category:
            item, item_widget = self.get_item_and_widget(category, color)
            self.category_list_widget.addItem(item)
            self.category_list_widget.setItemWidget(item, item_widget)
            self.update_next_color_preview()
        self.category_input.clear()

    def choice_color(self):
        """Triggered by color button. Select a new color for the category."""
        button = self.sender()
        color = QtWidgets.QColorDialog.getColor()
        if color.isValid():
            self.set_button_color(button, color.name())

    def import_cfg(self):
        """Import cfg from yaml file."""
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, filter="Yaml File(*.yaml)"
        )
        if file:
            self.mainwindow.config_file = file
            self.mainwindow.actionSetting.setStatusTip("Config yaml: {}".format(file))
            self.mainwindow.reload_cfg()
        self.load_cfg()

    def export_cfg(self):
        """Export cfg to yaml file."""
        file, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, filter="Yaml File(*.yaml)"
        )
        if not file.endswith(".yaml"):
            file += ".yaml"
        if file:
            self.mainwindow.save_cfg(file)
        self.load_cfg()

    def apply(self):
        """Apply setting of categories."""
        cfg = load_config(self.mainwindow.config_file)
        cfg["label"] = []
        for index in range(self.category_list_widget.count()):
            item = self.category_list_widget.item(index)
            widget = self.category_list_widget.itemWidget(item)
            category_label = widget.findChild(QtWidgets.QLabel, "category")
            color_button = widget.findChild(QtWidgets.QPushButton, "color")
            cfg["label"].append(
                {
                    "name": category_label.text(),
                    "color": self.get_button_color(color_button),
                }
            )

        save_config(cfg, self.mainwindow.config_file)
        self.mainwindow.reload_cfg()
        self.close()

    def cancel(self):
        self.close()

    def init_connect(self):
        self.pushButton_add.clicked.connect(self.add_new_category)
        self.pushButton_apply.clicked.connect(self.apply)
        self.pushButton_close.clicked.connect(self.cancel)
        self.color_button.clicked.connect(self.choice_color)
        self.pushButton_import.clicked.connect(self.import_cfg)
        self.pushButton_export.clicked.connect(self.export_cfg)
