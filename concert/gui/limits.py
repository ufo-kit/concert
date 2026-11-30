"""Collapsible user-limit editing, independent of actual-value editors."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton

from concert.gui.controller import UNREAD
from concert.gui.editors import QuantityEditor


class LimitsWidget(QWidget):
    def __init__(self, param, apply, parent=None):
        super().__init__(parent)
        self.param = param
        self.dirty = set()
        self.bounds = {}
        self.editors = {}
        self.buttons = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton()
        self.toggle.setText('Limits')
        self.toggle.setCheckable(True)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setAccessibleName(f'Expand limits: {param.name}')
        layout.addWidget(self.toggle)
        self.panel = QWidget()
        details = QVBoxLayout(self.panel)
        details.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setObjectName('concertTarget')
        self.label.setWordWrap(True)
        details.addWidget(self.label)
        for name in ('lower', 'upper'):
            editor = QuantityEditor(param)
            if not isinstance(editor.widget, QLineEdit):
                editor.widget = QLineEdit()
            editor.widget.setObjectName('concertEditor')
            editor.widget.setAccessibleName(f'User {name} limit: {param.name}')
            editor.widget.textChanged.connect(lambda _text, name=name: self.dirty.add(name))
            button = QPushButton('Apply')
            button.setObjectName('concertAction')
            button.setAccessibleName(f'Apply {name} limit: {param.name}')
            button.clicked.connect(lambda _checked=False, name=name: apply(name))
            line = QHBoxLayout()
            line.addWidget(QLabel(f'User {name}'))
            line.addWidget(editor.widget, 1)
            line.addWidget(QLabel(format(param.unit, '~')))
            line.addWidget(button)
            details.addLayout(line)
            self.editors[name] = editor
            self.buttons[name] = button
        note = QLabel('Empty removes the user bound. External limits remain enforced.')
        note.setObjectName('concertTarget')
        note.setWordWrap(True)
        details.addWidget(note)
        reset = QPushButton('Reset limit edits')
        reset.setObjectName('concertAction')
        reset.clicked.connect(self.reset)
        details.addWidget(reset)
        layout.addWidget(self.panel)
        self.panel.hide()
        self.toggle.toggled.connect(self._toggle)

    def _toggle(self, expanded):
        self.panel.setVisible(expanded)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def reset(self):
        self.dirty.clear()
        self.display(self.bounds)

    def display(self, bounds):
        self.bounds = bounds

        def bound(value):
            return ('Unavailable' if value is UNREAD else 'Unbounded' if value is None
                    else format(value, '~'))
        lines = [f'{title}: {bound(bounds.get("lower" + suffix, UNREAD))} … '
                 f'{bound(bounds.get("upper" + suffix, UNREAD))}'
                 for title, suffix in (('Effective limits', ''), ('User limits', '_user'),
                                       ('External limits', '_external'))]
        lines.append('Limits locked' if self.param.limits_locked else 'Limits unlocked')
        self.label.setText('\n'.join(lines))
        for name, editor in self.editors.items():
            if name in self.dirty:
                continue
            value = bounds.get(name + '_user', UNREAD)
            editor.widget.setPlaceholderText(
                'Unavailable — enter a bound' if value is UNREAD else 'Unbounded (empty)')
            blocked = editor.widget.blockSignals(True)
            try:
                editor.widget.setText('' if value is UNREAD or value is None else
                                      str(value.to(self.param.unit).magnitude))
            finally:
                editor.widget.blockSignals(blocked)

    def update_controls(self, enabled):
        enabled = enabled and not self.param.limits_locked
        for name, editor in self.editors.items():
            editor.widget.setEnabled(enabled)
            known = name + '_user' in self.bounds
            self.buttons[name].setEnabled(enabled and (known or name in self.dirty))
            self.buttons[name].setToolTip(
                'Limits are locked' if self.param.limits_locked else
                'Set user limit (does not move the device)')

    def parse(self, name):
        if name + '_user' not in self.bounds and name not in self.dirty:
            raise ValueError('Limit unavailable; enter a bound before applying')
        editor = self.editors[name]
        return editor.parse() if editor.widget.text().strip() else None
