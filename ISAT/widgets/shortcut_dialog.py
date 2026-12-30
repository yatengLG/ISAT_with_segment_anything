# -*- coding: utf-8 -*-
# @Author  : LG

from PyQt5 import QtCore, QtGui, QtWidgets

from ISAT.ui.shortcut_dialog import Ui_Dialog


_translate = QtCore.QCoreApplication.translate


def _format(text, *args):
    for index, arg in enumerate(args, 1):
        text = text.replace("%{}".format(index), str(arg))
    return text


class ShortcutDialog(QtWidgets.QDialog, Ui_Dialog):
    # 0-9 are reserved by CategoryDockWidget for quick category selection
    RESERVED_KEYS = [str(i) for i in range(10)]
    CONFLICT_BASE_COLOR = "#f8d7da"
    FONT_FAMILY = "Times New Roman"
    FONT_SIZE = 12

    @classmethod
    def _font(cls, bold=False):
        font = QtGui.QFont(cls.FONT_FAMILY)
        font.setPointSize(cls.FONT_SIZE)
        font.setBold(bold)
        return font

    def __init__(self, parent, mainwindow):
        super(ShortcutDialog, self).__init__(parent)
        self.mainwindow = mainwindow
        self.setupUi(self)
        self.setFont(self._font())

        self.rows = []
        self._static_labels = []
        self._group_title_labels = []
        self._name_labels = []
        self._key_edit_widgets = {}
        self._changing = False

        self.action_groups = [
            (QtCore.QT_TRANSLATE_NOOP("Dialog", "File / Navigation"), [
                "actionImages_dir", "actionLabel_dir", "actionPrev_image", "actionNext_image",
                "actionSave", "actionSetting", "actionExit",
            ]),
            (QtCore.QT_TRANSLATE_NOOP("Dialog", "Draw / Segment"), [
                "actionSegment_anything_point", "actionPolygon", "actionObb", "actionRepaint",
                "actionVideo_segment_once", "actionVideo_segment_five_times", "actionVideo_segment",
            ]),
            (QtCore.QT_TRANSLATE_NOOP("Dialog", "Annotation Edit"), [
                "actionBackspace", "actionFinish", "actionCancel", "actionEdit", "actionCopy",
                "actionDelete", "actionUndo", "actionRedo", "actionTo_top", "actionTo_bottom",
                "actionUnion", "actionSubtract", "actionIntersect", "actionExclude",
            ]),
            (QtCore.QT_TRANSLATE_NOOP("Dialog", "View"), [
                "actionPrev_group", "actionNext_group", "actionVisible", "actionBit_map",
                "actionZoom_in", "actionZoom_out", "actionFit_window", "actionScene_shot",
                "actionWindow_shot",
            ]),
        ]

        self._build_rows()

        self.lineEdit_search.textChanged.connect(self.apply_filter)
        self.comboBox_filter.currentIndexChanged.connect(self.apply_filter)
        self.pushButton_reset.clicked.connect(self.reset_shortcut)
        self.pushButton_close.clicked.connect(self.close)

        # MainWindow creates this dialog in init_ui() before reload_cfg() loads `cfg`.
        # The dialog is refreshed again by MainWindow.shortcut() before it is shown.
        if hasattr(self.mainwindow, "cfg"):
            self.update_ui()

    # ------------------------------------------------------------------ build
    def _build_rows(self):
        self.gridLayout.setColumnStretch(1, 1)

        label_action = QtWidgets.QLabel(self.scrollAreaWidgetContents)
        label_action.setText(_translate("Dialog", "Action"))
        label_shortcut = QtWidgets.QLabel(self.scrollAreaWidgetContents)
        label_shortcut.setText(_translate("Dialog", "Shortcut"))
        for label in (label_action, label_shortcut):
            label.setFont(self._font(bold=True))
        self.gridLayout.addWidget(label_action, 0, 0, 1, 2)
        self.gridLayout.addWidget(label_shortcut, 0, 2, 1, 1)
        self._static_labels = [(label_action, "Action"), (label_shortcut, "Shortcut")]

        row = 1
        for group_title, action_names in self.action_groups:
            title_label = QtWidgets.QLabel(self.scrollAreaWidgetContents)
            title_label.setObjectName("label_group_title")
            title_label.setText(_translate("Dialog", group_title))
            title_label.setFont(self._font(bold=True))
            title_label.setStyleSheet("font-weight: bold; padding-top: 10px; padding-bottom: 2px;")
            self.gridLayout.addWidget(title_label, row, 0, 1, 5)
            self._group_title_labels.append((title_label, group_title))
            row += 1

            for action_name in action_names:
                action = getattr(self.mainwindow, action_name)
                self._add_action_row(row, action, title_label)
                row += 1

        # Push all rows to the top when the viewport is taller than the content
        self.verticalLayout_content.addStretch(1)

    def _add_action_row(self, row, action, group_title_label):
        content = self.scrollAreaWidgetContents

        icon_label = QtWidgets.QLabel(content)
        icon_label.setFixedSize(30, 30)
        icon_label.setPixmap(action.icon().pixmap(QtCore.QSize(24, 24)))

        name_label = QtWidgets.QLabel(content)
        name_label.setText(action.text())
        name_label.setToolTip(action.text())
        name_label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        name_label.setFont(self._font())

        key_edit = QtWidgets.QKeySequenceEdit(content)
        key_edit.setFocusPolicy(QtCore.Qt.ClickFocus)
        key_edit.setFixedSize(190, 30)
        key_edit.setKeySequence(action.shortcut())
        key_edit.setFont(self._font())
        inner_edit = key_edit.findChild(QtWidgets.QLineEdit)
        if inner_edit is not None:
            inner_edit.setFont(self._font())
            self._key_edit_widgets[id(key_edit)] = (inner_edit, QtGui.QPalette(inner_edit.palette()))

        clear_btn = QtWidgets.QPushButton(content)
        clear_btn.setText(_translate("Dialog", "Clear"))
        clear_btn.setToolTip(_translate("Dialog", "Clear shortcut"))
        clear_btn.setFixedSize(64, 28)
        clear_btn.setProperty("row_button", True)
        clear_btn.setFont(self._font())

        default_btn = QtWidgets.QPushButton(content)
        default_btn.setText(_translate("Dialog", "Default"))
        default_btn.setToolTip(_translate("Dialog", "Restore default shortcut"))
        default_btn.setFixedSize(76, 28)
        default_btn.setProperty("row_button", True)
        default_btn.setFont(self._font())

        key_edit.keySequenceChanged.connect(
            lambda ks, a=action, e=key_edit: self._on_key_sequence_changed(a, e)
        )
        key_edit.editingFinished.connect(
            lambda a=action, e=key_edit: self.shortcut_change_finish(a, e)
        )
        clear_btn.clicked.connect(lambda checked=False, a=action: self.clear_shortcut(a))
        default_btn.clicked.connect(lambda checked=False, a=action: self.reset_action_shortcut(a))

        self.gridLayout.addWidget(icon_label, row, 0, 1, 1)
        self.gridLayout.addWidget(name_label, row, 1, 1, 1)
        self.gridLayout.addWidget(key_edit, row, 2, 1, 1)
        self.gridLayout.addWidget(clear_btn, row, 3, 1, 1)
        self.gridLayout.addWidget(default_btn, row, 4, 1, 1)

        self.rows.append({
            "action": action,
            "icon": icon_label,
            "name": name_label,
            "key_edit": key_edit,
            "clear": clear_btn,
            "default": default_btn,
            "group_title": group_title_label,
        })
        self._name_labels.append((action, name_label))

    # ------------------------------------------------------------- config utils
    def _get_default_key(self, action):
        entry = self.mainwindow.cfg.get("shortcut", {}).get(action.objectName())
        if isinstance(entry, dict):
            return entry.get("default_key") or ""
        return ""

    def _set_action_shortcut(self, action, key_sequence):
        action.setShortcut(key_sequence)

        shortcut_cfg = self.mainwindow.cfg.setdefault("shortcut", {})
        action_name = action.objectName()
        entry = shortcut_cfg.get(action_name)
        if not isinstance(entry, dict):
            entry = {"default_key": "", "key": ""}
            shortcut_cfg[action_name] = entry
        entry["key"] = key_sequence.toString()

        self.mainwindow.save_software_cfg()

    # ------------------------------------------------------------------ editing
    def _find_conflict(self, action, key_str):
        if not key_str:
            return None
        for row in self.rows:
            other = row["action"]
            if other is action:
                continue
            if other.shortcut().toString() == key_str:
                return other
        return None

    def _set_conflict_highlight(self, key_edit, enabled):
        entry = self._key_edit_widgets.get(id(key_edit))
        if entry is None:
            return
        inner_edit, base_palette = entry
        if enabled:
            palette = QtGui.QPalette(base_palette)
            palette.setColor(QtGui.QPalette.Base, QtGui.QColor(self.CONFLICT_BASE_COLOR))
            inner_edit.setPalette(palette)
        else:
            inner_edit.setPalette(base_palette)

    def _on_key_sequence_changed(self, action, key_edit):
        key_str = key_edit.keySequence().toString()
        if key_str == "Backspace":
            key_str = ""

        if key_str and key_str in self.RESERVED_KEYS:
            self._set_conflict_highlight(key_edit, True)
            self._show_error(_translate("Dialog", "Keys 0-9 are reserved for category selection."))
            return

        conflict_action = self._find_conflict(action, key_str)
        if conflict_action is not None:
            self._set_conflict_highlight(key_edit, True)
            self._show_error(
                _format(_translate("Dialog", "Conflict: %1 is already used by %2"), key_str, conflict_action.text())
            )
            return

        self._set_conflict_highlight(key_edit, False)
        self._update_status()

    def _revert_key_edit(self, action, key_edit):
        key_edit.blockSignals(True)
        key_edit.setKeySequence(action.shortcut())
        key_edit.blockSignals(False)
        self._set_conflict_highlight(key_edit, False)

    def shortcut_change_finish(self, action, key_edit):
        if self._changing:
            return
        self._changing = True
        try:
            key_sequence = key_edit.keySequence()
            key_str = key_sequence.toString()
            if key_str == "Backspace":
                key_sequence = QtGui.QKeySequence(0)
                key_str = ""

            old_str = action.shortcut().toString()
            if key_str == old_str:
                self._set_conflict_highlight(key_edit, False)
                self._update_status()
                return

            if key_str in self.RESERVED_KEYS:
                self._revert_key_edit(action, key_edit)
                self._show_error(_translate("Dialog", "Keys 0-9 are reserved for category selection."))
                return

            conflict_action = self._find_conflict(action, key_str)
            if conflict_action is not None:
                self._revert_key_edit(action, key_edit)
                self._show_error(
                    _format(_translate("Dialog", "Conflict: %1 is already used by %2"), key_str, conflict_action.text())
                )
                return

            self._set_action_shortcut(action, key_sequence)
            key_edit.blockSignals(True)
            key_edit.setKeySequence(action.shortcut())
            key_edit.blockSignals(False)
            self._set_conflict_highlight(key_edit, False)
            key_edit.clearFocus()
            self._refresh_row_states()
            self.apply_filter()
            self._update_status()
        finally:
            self._changing = False

    def clear_shortcut(self, action):
        self._set_action_shortcut(action, QtGui.QKeySequence(0))
        self.update_ui()

    def reset_action_shortcut(self, action):
        entry = self.mainwindow.cfg.get("shortcut", {}).get(action.objectName())
        if not isinstance(entry, dict):
            return
        default_key = entry.get("default_key") or ""
        entry["key"] = default_key
        action.setShortcut(QtGui.QKeySequence(default_key))
        self.mainwindow.save_software_cfg()
        self.update_ui()

    def reset_shortcut(self):
        reply = QtWidgets.QMessageBox.question(
            self,
            _translate("Dialog", "Reset All"),
            _translate("Dialog", "Reset all shortcuts to their default values?"),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        self.mainwindow.load_actions_shortcut(default=True)
        self.mainwindow.save_software_cfg()
        self.update_ui()

    # -------------------------------------------------------------- refresh/filter
    def _refresh_row_states(self):
        for row in self.rows:
            action = row["action"]
            current = action.shortcut().toString()
            default = self._get_default_key(action)
            row["clear"].setEnabled(bool(current))
            row["default"].setEnabled(current != default)

    def _update_status(self):
        total = len(self.rows)
        customized = sum(
            1 for row in self.rows
            if row["action"].shortcut().toString() != self._get_default_key(row["action"])
        )
        self.label_status.setStyleSheet("")
        self.label_status.setText(_format(_translate("Dialog", "%1 actions, %2 customized"), total, customized))

    def _show_error(self, message):
        self.label_status.setStyleSheet("color: #d9534f;")
        self.label_status.setText(message)

    def apply_filter(self):
        text = self.lineEdit_search.text().strip().lower()
        mode = self.comboBox_filter.currentIndex()

        visible_groups = set()
        for row in self.rows:
            action = row["action"]
            current = action.shortcut().toString()
            default = self._get_default_key(action)

            visible = True
            if text:
                haystack = " ".join((action.text(), action.objectName(), current)).lower()
                visible = text in haystack
            if visible and mode == 1:
                visible = current != default
            elif visible and mode == 2:
                visible = current == ""

            for widget in (row["icon"], row["name"], row["key_edit"], row["clear"], row["default"]):
                widget.setVisible(visible)
            if visible:
                visible_groups.add(id(row["group_title"]))

        for title_label, _ in self._group_title_labels:
            title_label.setVisible(id(title_label) in visible_groups)

    def update_ui(self):
        for row in self.rows:
            action = row["action"]
            key_edit = row["key_edit"]
            key_edit.blockSignals(True)
            key_edit.setKeySequence(action.shortcut())
            key_edit.blockSignals(False)
            self._set_conflict_highlight(key_edit, False)
            row["name"].setText(action.text())
            row["name"].setToolTip(action.text())
        self._refresh_row_states()
        self.apply_filter()
        self._update_status()

    # ------------------------------------------------------------------ i18n
    def retranslateUi(self, Dialog):
        super(ShortcutDialog, self).retranslateUi(Dialog)
        for label, source in getattr(self, "_static_labels", []):
            label.setText(_translate("Dialog", source))
        for label, source in getattr(self, "_group_title_labels", []):
            label.setText(_translate("Dialog", source))
        for action, name_label in getattr(self, "_name_labels", []):
            name_label.setText(action.text())
            name_label.setToolTip(action.text())
        for row in getattr(self, "rows", []):
            row["clear"].setText(_translate("Dialog", "Clear"))
            row["clear"].setToolTip(_translate("Dialog", "Clear shortcut"))
            row["default"].setText(_translate("Dialog", "Default"))
            row["default"].setToolTip(_translate("Dialog", "Restore default shortcut"))
        if getattr(self, "rows", None):
            self._update_status()
