"""Native, optional Windows radio desk. No hardware is opened until a user starts it."""

import argparse
import asyncio
import logging
import os
import subprocess
import sys
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QLockFile, QSignalBlocker, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QFont,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from race_engineer.application.control import LiveControl
from race_engineer.build_identity import read_build_identity
from race_engineer.components import Artifact
from race_engineer.config import AppConfig, PttBindingConfig, load_config
from race_engineer.core.contracts import PreferenceCommand
from race_engineer.core.enums import PreferenceScope, PreferenceSource
from race_engineer.core.speech_input import SpeechInputError
from race_engineer.installation import Installation
from race_engineer.memory import (
    CommunicationPreferences,
    DriverMemoryError,
    DriverProfile,
    SqliteDriverProfileRepository,
)
from race_engineer.observability import JsonFormatter
from race_engineer.stt.buttons import (
    JoystickBindingDetector,
    JoystickButtonInput,
    compact_binding_label,
    mouse_binding,
)
from race_engineer.stt.capture import input_devices
from race_engineer.tts.devices import output_devices
from race_engineer.ui import icons as qta
from race_engineer.ui.branding import (
    PRODUCT_NAME,
    application_icon,
    panel_logo,
    set_windows_app_id,
)
from race_engineer.ui.runtime import (
    run_engineer,
    run_until_stopped,
    test_microphone,
    test_voice,
)
from race_engineer.ui.settings import PanelSettings, load_settings_state, save_settings
from race_engineer.ui.updates import UpdateWorker
from race_engineer.updates import RELEASES_URL, AvailableUpdate, installer_command
from race_engineer.version import __version__

_ACCENT = "#2dc9c0"
_MUTED = "#a7b0bd"
_STYLE = """
QWidget { background: #1d242a; color: #f3f4f5; font-family: 'Segoe UI'; font-size: 16px; }
QLabel { background: transparent; }
QLabel[role='title'] { font-size: 36px; font-weight: 700; }
QLabel[role='muted'] { color: #a7b0bd; font-size: 14px; }
QLabel[role='eyebrow'] { color: #a7b0bd; font-size: 14px; font-weight: 600; }
QLabel[role='key'] { border: 1px solid #a7b0bd; border-radius: 6px;
    font-size: 38px; font-weight: 700; }
QLabel[role='instruction'] { font-size: 24px; font-weight: 600; }
QFrame[role='divider'] { background: #38434d; max-height: 1px; min-height: 1px; }
QFrame[role='vertical'] { background: #38434d; max-width: 1px; min-width: 1px; }
QFrame[role='capture'] { background: #20282f; border: 1px solid #64717e;
    border-radius: 6px; }
QFrame[role='capture']:focus { border: 2px solid #2dc9c0; }
QPushButton { background: transparent; border: 1px solid #64717e;
    border-radius: 4px; padding: 9px 15px; min-height: 20px; }
QPushButton:hover { background: #303b43; border-color: #a7b0bd; }
QPushButton:focus, QComboBox:focus { border: 2px solid #2dc9c0; }
QPushButton:disabled, QComboBox:disabled { color: #929aa5; border-color: #3c4852; }
QPushButton[role='primary'] { background: #2dc9c0; color: #081b1d; border: none;
    font-weight: 600; padding: 12px 20px; }
QPushButton[role='primary']:hover { background: #5cddd5; }
QPushButton[role='link'] { border: none; color: #80bfff; text-decoration: underline;
    padding: 0px; text-align: left; }
QPushButton[role='switch'] { border: none; padding: 0px; }
QComboBox { background: #20282f; border: 1px solid #53616e; border-radius: 4px;
    padding: 9px 10px; min-height: 20px; }
QComboBox QAbstractItemView { background: #253039; selection-background-color: #355c63;
    color: #f3f4f5; min-width: 220px; }
QSlider::groove:horizontal { height: 5px; background: #5b646e; border-radius: 2px; border: 0px; }
QSlider::sub-page:horizontal { background: #2dc9c0; border-radius: 2px; border: 0px; }
QSlider::add-page:horizontal { background: #5b646e; border-radius: 2px; border: 0px; }
QSlider::handle:horizontal { background: #2dc9c0; width: 18px; margin: -7px 0px;
    border-radius: 9px; }
QSlider { background: transparent; border: none; }
QSlider:focus { border: 1px solid #2dc9c0; }
QToolTip { background: #29343e; color: #ffffff; border: 1px solid #64717e; }
QMenu { background: #253039; padding: 6px; }
QMenu::item { padding: 8px 24px; }
QMenu::item:selected { background: #355c63; }
QCheckBox { spacing: 10px; padding: 6px; }
QCheckBox::indicator { width: 18px; height: 18px; }
QCheckBox::indicator:unchecked { background: #1d242a; border: 1px solid #83909c;
    border-radius: 2px; }
"""


# Probe results that on an NVIDIA machine usually mean the driver is too old for the build.
_DRIVER_REASONS = frozenset({"runtime_probe_failed", "no_gpu_device"})


def _gigabytes(artifacts: tuple[Artifact, ...]) -> str:
    return f"{sum(a.size for a in artifacts) / 1e9:.1f} GB"


def label(text: str, role: str = "") -> QLabel:
    widget = QLabel(text)
    if role:
        widget.setProperty("role", role)
    return widget


def divider(vertical: bool = False) -> QFrame:
    widget = QFrame()
    widget.setProperty("role", "vertical" if vertical else "divider")
    return widget


def _friendly_error(error: Exception) -> str:
    messages = {
        "push_to_talk_controller_dependency_missing": (
            "Controller support is not installed. Reinstall the desktop dependencies."
        ),
        "push_to_talk_device_unavailable": (
            "Push-to-talk controller is disconnected or changed. Bind it again."
        ),
        "push_to_talk_device_ambiguous": (
            "Push-to-talk controller identity is ambiguous. Bind the button again."
        ),
        "push_to_talk_button_unavailable": (
            "The saved push-to-talk control is no longer available. Bind it again."
        ),
        "push_to_talk_controller_open_failed": (
            "Push-to-talk controller could not be opened. Reconnect it and try again."
        ),
        "push_to_talk_controller_read_failed": (
            "Push-to-talk controller disconnected. Stop and bind it again."
        ),
        "driver_memory_open_failed": "Driver profile storage could not be opened.",
        "driver_memory_read_failed": "Driver preferences could not be read.",
        "driver_memory_write_failed": "Driver preferences could not be saved.",
        "driver_memory_schema_too_new": "Driver profile storage is from a newer version.",
        "driver_memory_wrong_database": "The configured driver database is not compatible.",
        "cpu_runtime_missing": "The local conversation runtime or model is missing.",
        "accelerated_runtime_missing": "The configured accelerated runtime is missing.",
        "accelerated_runtime_not_configured": "No accelerated conversation runtime is configured.",
        "runtime_probe_timeout": "The accelerated runtime device check timed out.",
        "runtime_probe_failed": "The accelerated runtime device check failed.",
        "no_gpu_device": "The accelerated runtime did not report a usable GPU.",
        "configured_device_unavailable": "The selected GPU device is unavailable.",
        "model_weights_missing": "The configured conversation model file is missing.",
        "model_startup_failed": "The local conversation model could not start.",
        "model_startup_timeout": "The local conversation model took too long to start.",
    }
    return messages.get(str(error), str(error) or type(error).__name__)


class StatusRow(QWidget):
    def __init__(self, text: str) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.icon = QLabel()
        self.text = label(text)
        layout.addWidget(self.icon)
        layout.addWidget(self.text, 1)
        self.update_status(text, False)

    def update_status(self, text: str, ready: bool) -> None:
        self.icon.setPixmap(
            qta.icon(
                "mdi6.check-circle" if ready else "mdi6.circle-outline",
                color=_ACCENT if ready else _MUTED,
            ).pixmap(32, 32)
        )
        self.text.setText(text)


def _keyboard_binding(event: QKeyEvent) -> PttBindingConfig | None:
    key = int(event.key())
    native = int(event.nativeVirtualKey())
    fallback = {
        int(Qt.Key.Key_Backspace): 0x08,
        int(Qt.Key.Key_Tab): 0x09,
        int(Qt.Key.Key_Return): 0x0D,
        int(Qt.Key.Key_Enter): 0x0D,
        int(Qt.Key.Key_Shift): 0x10,
        int(Qt.Key.Key_Control): 0x11,
        int(Qt.Key.Key_Alt): 0x12,
        int(Qt.Key.Key_Pause): 0x13,
        int(Qt.Key.Key_CapsLock): 0x14,
        int(Qt.Key.Key_Escape): 0x1B,
        int(Qt.Key.Key_Space): 0x20,
        int(Qt.Key.Key_PageUp): 0x21,
        int(Qt.Key.Key_PageDown): 0x22,
        int(Qt.Key.Key_End): 0x23,
        int(Qt.Key.Key_Home): 0x24,
        int(Qt.Key.Key_Left): 0x25,
        int(Qt.Key.Key_Up): 0x26,
        int(Qt.Key.Key_Right): 0x27,
        int(Qt.Key.Key_Down): 0x28,
        int(Qt.Key.Key_Insert): 0x2D,
        int(Qt.Key.Key_Delete): 0x2E,
    }
    if int(Qt.Key.Key_F1) <= key <= int(Qt.Key.Key_F24):
        fallback[key] = 0x70 + key - int(Qt.Key.Key_F1)
    if 0x30 <= key <= 0x5A:
        fallback[key] = key
    code = native or fallback.get(key)
    if code is None or not 1 <= code <= 0xFF:
        return None
    text = QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText).strip()
    aliases = {0x20: "SPACE", 0xA3: "RCTRL", 0xA5: "RALT"}
    label_text = aliases.get(code, text or event.text().strip() or f"Key {code:02X}")
    return PttBindingConfig(kind="keyboard", code=code, label=label_text)


class BindingCapture(QFrame):
    mouse_button_pressed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "capture")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Push-to-talk button capture")
        self.setMinimumHeight(112)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        self.value = label("Waiting for input…", "instruction")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.detail = label("Press and hold the control you want to use.", "muted")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)

    def show_binding(self, binding: PttBindingConfig) -> None:
        self.value.setText(binding.label)
        kinds = {"keyboard": "Keyboard", "mouse": "Mouse", "joystick": "Wheel / controller"}
        self.detail.setText(f"Selected · {kinds[binding.kind]}")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        codes = {
            Qt.MouseButton.LeftButton: 0x01,
            Qt.MouseButton.RightButton: 0x02,
            Qt.MouseButton.MiddleButton: 0x04,
            Qt.MouseButton.BackButton: 0x05,
            Qt.MouseButton.ForwardButton: 0x06,
        }
        code = codes.get(event.button())
        if code is not None:
            self.mouse_button_pressed.emit(code)
            event.accept()
            return
        super().mousePressEvent(event)


class BindingDialog(QDialog):
    def __init__(
        self,
        current: PttBindingConfig,
        parent: QWidget,
        *,
        detector_factory: Callable[[], JoystickBindingDetector] | None = JoystickBindingDetector,
    ) -> None:
        super().__init__(parent)
        self.binding = current
        self._detector: JoystickBindingDetector | None = None
        self.setWindowTitle("Push-to-talk binding")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setSpacing(18)
        layout.addWidget(label("Press any button", "instruction"))
        layout.addWidget(
            label("Keyboard, mouse, steering wheel, button box, joystick, or gamepad.")
        )
        self.capture = BindingCapture()
        self.capture.show_binding(current)
        self.capture.mouse_button_pressed.connect(
            lambda code: self._select(mouse_binding(code))
        )
        layout.addWidget(self.capture)
        help_text = label(
            "Hold-to-talk uses digital buttons only. Steering, pedals, and other analog axes "
            "are ignored. Choose a control not used in iRacing.",
            "muted",
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.controller_status = label("Listening for wheel and controller buttons…", "muted")
        layout.addWidget(self.controller_status)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.capture.setFocus()
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._poll_controller)
        if detector_factory is not None:
            try:
                self._detector = detector_factory()
                self._timer.start()
            except SpeechInputError:
                self.controller_status.setText(
                    "Wheel/controller input unavailable. Keyboard and mouse still work."
                )
        else:
            self.controller_status.setText("Wheel/controller detection disabled in preview.")

    def _select(self, binding: PttBindingConfig) -> None:
        self.binding = binding
        self.capture.show_binding(binding)
        self.capture.setFocus()

    def _poll_controller(self) -> None:
        assert self._detector is not None
        try:
            binding = self._detector.poll()
            if binding is not None:
                self._select(binding)
        except SpeechInputError:
            self._timer.stop()
            self.controller_status.setText(
                "Wheel/controller disconnected. Reconnect it and reopen this window."
            )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        binding = _keyboard_binding(event)
        if binding is not None and not event.isAutoRepeat():
            self._select(binding)
            event.accept()
        else:
            super().keyPressEvent(event)

    def done(self, result: int) -> None:
        self._timer.stop()
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        super().done(result)


class EngineWorker(QThread):
    status = Signal(str, str)
    failed = Signal(str)

    def __init__(
        self,
        root: Path,
        config_path: Path,
        config: AppConfig,
        settings: PanelSettings,
        preferences: CommunicationPreferences,
        mode: str,
        muted: bool,
    ) -> None:
        super().__init__()
        self.root, self.config_path, self.config = root, config_path, config
        self.settings, self.preferences, self.mode = settings, preferences, mode
        self.control = LiveControl(self.status.emit)
        if muted:
            self.control.muted.set()

    def run(self) -> None:
        async def work() -> None:
            if self.mode == "mic":
                job = test_microphone(self.settings, self.control)
            elif self.mode == "voice":
                job = test_voice(
                    self.config, self.settings, self.preferences, self.control
                )
            else:
                job = run_engineer(
                    self.root,
                    self.config_path,
                    self.config,
                    self.settings,
                    self.preferences,
                    self.control,
                )
            if self.mode == "engineer":
                # Live mode owns graceful shutdown. Do not cancel it a second time
                # while it is closing microphone/model workers.
                await job
            else:
                await run_until_stopped(job, self.control)

        try:
            asyncio.run(work())
        except Exception as error:
            logging.getLogger(__name__).error(
                "panel worker stopped",
                extra={"event": "panel_error", "reason": type(error).__name__},
            )
            self.failed.emit(_friendly_error(error))


class RadioDesk(QWidget):
    restart_ready = Signal()
    installer_ready = Signal()

    def __init__(
        self,
        root: Path,
        config_path: Path,
        settings_path: Path,
        *,
        preview: bool = False,
        devices: tuple[list[dict[str, object]], list[dict[str, object]]] | None = None,
        profile_repository: SqliteDriverProfileRepository | None = None,
        installation: Installation | None = None,
    ) -> None:
        super().__init__()
        self.root, self.config_path, self.settings_path = root, config_path, settings_path
        self.installation = installation
        self.preview = preview
        loaded_config = load_config(config_path)
        self.config = installation.apply_to(loaded_config) if installation else loaded_config
        self._missing_components = (
            installation.missing_required_components(self.config) if installation else ()
        )
        # Optional GPU parts never block Start; the CPU runtime works without them.
        self._missing_gpu = installation.missing_gpu_components() if installation else ()
        self.settings = PanelSettings.from_config(self.config)
        loaded_legacy: CommunicationPreferences | None = None
        self._settings_error = ""
        try:
            loaded = load_settings_state(settings_path, self.settings)
            self.settings = loaded.settings
            loaded_legacy = loaded.legacy_preferences
        except (OSError, ValueError):
            self._settings_error = (
                "Saved settings could not be read. Fix or move the settings file."
            )
        self.profile_repository: SqliteDriverProfileRepository | None = None
        self.profile: DriverProfile | None = None
        self.driver_preferences = CommunicationPreferences(
            profile_id="default",
            announce_position_changes=self.config.policy.strict.announce_position_changes,
            announce_pit_transitions=self.config.policy.strict.announce_pit_transitions,
        )
        if not preview and not self._settings_error:
            try:
                database_path = self.config.paths.database_path
                if not database_path.is_absolute():
                    database_path = root / database_path
                self.profile_repository = profile_repository or SqliteDriverProfileRepository(
                    database_path
                )
                self.profile = self.profile_repository.ensure_default_profile()
                if not self.profile_repository.has_explicit_preferences(
                    self.profile.profile_id
                ):
                    seed = loaded_legacy or self.driver_preferences
                    seed = seed.model_copy(update={"profile_id": self.profile.profile_id})
                    source = (
                        PreferenceSource.UI
                        if loaded_legacy is not None
                        else PreferenceSource.CONFIG
                    )
                    self.profile_repository.apply_many(
                        self.profile.profile_id,
                        self._preference_commands(seed, source=source),
                    )
                self.driver_preferences = self.profile_repository.preferences(
                    self.profile.profile_id
                )
                if loaded_legacy is not None:
                    save_settings(settings_path, self.settings)
            except (DriverMemoryError, OSError, ValueError) as error:
                self._settings_error = _friendly_error(error)
        self.worker: EngineWorker | None = None
        self._component_setup_process: subprocess.Popen[bytes] | None = None
        self._component_setup_timer = QTimer(self)
        self._component_setup_timer.setInterval(500)
        self._component_setup_timer.timeout.connect(self._poll_component_setup)
        self.restart_requested = False
        self.installer_requested: Path | None = None
        self._update_worker: UpdateWorker | None = None
        self._update_manual = False
        self._pending_update: AvailableUpdate | None = None
        self._downloaded_update: Path | None = None
        self._update_progress: QProgressDialog | None = None
        self._update_check_timer = QTimer(self)
        self._update_check_timer.setSingleShot(True)
        self._update_check_timer.timeout.connect(self._automatic_update_check)
        self._quitting = False
        self._telemetry_ready = False
        self._models_ready = False
        self._models_failed = False
        self._phase = "stopped"
        self._speaking = False
        self._preparing_speech = False
        self._compute = ""
        self._mode = "engineer"
        self._failed = False
        self.setWindowTitle(PRODUCT_NAME + (" — Design preview" if preview else ""))
        self.setWindowIcon(application_icon())
        self.resize(1040, 700)
        self.setMinimumSize(1000, 690)
        self.setStyleSheet(_STYLE)
        self._build()
        self._tray()
        self._populate_devices(devices)
        self._load_controls()
        self._connect()
        self._render()
        if self._settings_error:
            self.notice.setText(self._settings_error)
            self.start_button.setEnabled(False)
        elif self._missing_components:
            self.notice.setText(
                "Local AI components are not installed yet. Complete setup before starting."
            )
        elif self._missing_gpu and not preview:
            self.notice.setText(
                f"NVIDIA GPU found. Download GPU acceleration "
                f"({_gigabytes(self._missing_gpu)}) for faster replies, or start now on CPU."
            )
        if preview:
            self._telemetry_ready = self._models_ready = True
            self._phase = "ready"
            self._render()
            self.notice.setText("Design preview — no telemetry, microphone or speech active.")
        elif self._installer_managed() and self.settings.check_updates_on_startup:
            self._update_check_timer.start(3000)

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        main = QHBoxLayout()
        main.setContentsMargins(32, 30, 28, 22)
        main.setSpacing(30)
        outer.addLayout(main, 1)
        left = QVBoxLayout()
        left.setSpacing(18)
        self.brand_logo = QLabel()
        self.brand_logo.setAccessibleName(PRODUCT_NAME)
        self.brand_logo.setPixmap(panel_logo(214))
        left.addWidget(self.brand_logo, 0, Qt.AlignmentFlag.AlignLeft)
        self.eyebrow = label("ENGINEER STOPPED", "eyebrow")
        eyebrow_row = QHBoxLayout()
        eyebrow_row.setSpacing(10)
        self.running_icon = QLabel()
        self.running_icon.setFixedWidth(18)
        eyebrow_row.addWidget(self.running_icon)
        eyebrow_row.addWidget(self.eyebrow, 1)
        left.addLayout(eyebrow_row)
        self.heading = label("Ready to start", "title")
        left.addWidget(self.heading)
        left.addSpacing(2)
        ptt = QHBoxLayout()
        ptt.setSpacing(16)
        self.keycap = label(compact_binding_label(self.settings.ptt_binding), "key")
        self.keycap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.keycap.setFixedSize(92, 92)
        ptt.addWidget(self.keycap)
        ptt_text = QVBoxLayout()
        ptt_text.setSpacing(9)
        ptt_text.addWidget(label("Hold to talk", "instruction"))
        helper = label("Release to send your question.", "muted")
        helper.setWordWrap(True)
        ptt_text.addWidget(helper)
        ptt.addLayout(ptt_text, 1)
        left.addLayout(ptt)
        left.addSpacing(8)
        left.addWidget(divider())
        left.addSpacing(4)
        self.telemetry = StatusRow("iRacing not connected")
        self.models = StatusRow("Local speech not loaded")
        left.addWidget(self.telemetry)
        left.addWidget(self.models)
        left.addSpacing(8)
        left.addWidget(divider())
        mute = QHBoxLayout()
        mute.addWidget(label("Mute all audio"), 1)
        self.mute_button = QPushButton()
        self.mute_button.setCheckable(True)
        self.mute_button.setProperty("role", "switch")
        self.mute_button.setAccessibleName("Mute all audio")
        self.mute_button.setToolTip("Mutes automatic calls and replies, including critical calls.")
        self.mute_button.setFixedSize(54, 40)
        self.mute_button.setIconSize(QSize(48, 32))
        mute.addWidget(self.mute_button)
        left.addLayout(mute)
        left.addStretch(1)
        self.start_button = QPushButton("Start engineer")
        self.start_button.setMinimumWidth(190)
        left.addWidget(self.start_button, 0, Qt.AlignmentFlag.AlignLeft)
        main.addLayout(left, 4)
        main.addWidget(divider(True))
        right = QVBoxLayout()
        right.setSpacing(22)
        right.addWidget(label("Radio settings", "title"))
        right.addSpacing(10)
        form = QGridLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(24)
        form.setColumnStretch(1, 1)
        form.setColumnMinimumWidth(0, 138)
        self.binding = QPushButton(compact_binding_label(self.settings.ptt_binding))
        self.binding.setFixedWidth(66)
        self.binding.setAccessibleName("Change push-to-talk binding")
        self.change_binding = QPushButton("Change")
        key_row = QHBoxLayout()
        key_row.setSpacing(12)
        key_row.addWidget(self.binding)
        key_row.addWidget(self.change_binding)
        key_row.addStretch()
        form.addWidget(label("Push-to-talk"), 0, 0)
        form.addLayout(key_row, 0, 1, 1, 2)
        self.microphone = QComboBox()
        self.output = QComboBox()
        self.test_mic = QPushButton("Test mic")
        self.test_voice = QPushButton("Test voice")
        for row, caption, combo, button in (
            (1, "Microphone", self.microphone, self.test_mic),
            (2, "Output", self.output, self.test_voice),
        ):
            text = label(caption)
            text.setBuddy(combo)
            combo.setAccessibleName(caption)
            combo.setMinimumWidth(180)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(16)
            form.addWidget(text, row, 0)
            form.addWidget(combo, row, 1)
            form.addWidget(button, row, 2)
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setFixedHeight(28)
        self.volume.setRange(0, 100)
        self.volume.setAccessibleName("Speech volume")
        self.volume_label = label("80%")
        form.addWidget(label("Volume"), 3, 0)
        form.addWidget(self.volume, 3, 1)
        form.addWidget(self.volume_label, 3, 2)
        self.language = QComboBox()
        self.language.setAccessibleName("Reply language")
        self.language.addItem("Auto · English / Turkish", "auto")
        self.language.addItem("English", "en")
        self.language.addItem("Turkish", "tr")
        form.addWidget(label("Reply language"), 4, 0)
        form.addWidget(self.language, 4, 1, 1, 2)
        right.addLayout(form)
        right.addSpacing(3)
        right.addWidget(divider())
        self.preferences = QPushButton("Engineer preferences")
        self.preferences.setProperty("role", "link")
        right.addWidget(self.preferences, 0, Qt.AlignmentFlag.AlignLeft)
        note = label(
            "Stop the engineer to change radio settings.\n"
            "Output selection is for replies; calls use Windows default.",
            "muted",
        )
        note.setWordWrap(True)
        right.addWidget(note)
        self.notice = label("", "muted")
        self.notice.setWordWrap(True)
        self.notice.setAccessibleName("Session status message")
        right.addWidget(self.notice)
        self.setup_components = QPushButton()
        self.setup_components.setProperty("role", "primary")
        self._show_setup_button()
        right.addWidget(self.setup_components, 0, Qt.AlignmentFlag.AlignLeft)
        right.addStretch(1)
        main.addLayout(right, 6)
        outer.addWidget(divider())
        footer = QHBoxLayout()
        footer.setContentsMargins(32, 18, 28, 18)
        footer.addWidget(label("Runs locally on this PC", "muted"), 1)
        self.about_button = QPushButton(f"About {PRODUCT_NAME}")
        self.about_button.setProperty("role", "link")
        footer.addWidget(self.about_button)
        self.releases_button = QPushButton("Releases & updates")
        self.releases_button.setProperty("role", "link")
        footer.addWidget(self.releases_button)
        self.minimize_button = QPushButton("Minimize to tray")
        self.minimize_button.setProperty("role", "primary")
        footer.addWidget(self.minimize_button)
        outer.addLayout(footer)
        self._settings_controls = [
            self.binding,
            self.change_binding,
            self.microphone,
            self.output,
            self.test_mic,
            self.test_voice,
            self.volume,
            self.language,
            self.preferences,
        ]

    def _tray(self) -> None:
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip(PRODUCT_NAME)
        menu = QMenu(self)
        show_action = QAction("Show control panel", self)
        show_action.triggered.connect(self._restore)
        menu.addAction(show_action)
        self.tray_mute = QAction("Mute all audio", self)
        self.tray_mute.setCheckable(True)
        self.tray_mute.triggered.connect(self.mute_button.setChecked)
        menu.addAction(self.tray_mute)
        self.tray_stop = QAction("Stop engineer", self)
        self.tray_stop.triggered.connect(self._stop)
        menu.addAction(self.tray_stop)
        menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        if QSystemTrayIcon.isSystemTrayAvailable() and not self.preview:
            self.tray.show()

    def _populate_devices(
        self,
        devices: tuple[list[dict[str, object]], list[dict[str, object]]] | None,
    ) -> None:
        try:
            inputs, outputs = (
                devices
                if devices is not None
                else (([], []) if self.preview else (input_devices(), output_devices()))
            )
        except Exception:
            inputs, outputs = [], []
            self.notice.setText("Audio devices could not be listed. Check your audio installation.")
        self._devices = (inputs, outputs)
        for combo, entries in ((self.microphone, inputs), (self.output, outputs)):
            combo.addItem("System default", None)
            for entry in entries:
                combo.addItem(f"{entry['name']} ({entry['host_api']})", entry["index"])

    def _load_controls(self) -> None:
        for combo, index, name in (
            (self.microphone, self.settings.input_device, self.settings.input_name),
            (self.output, self.settings.output_device, self.settings.output_name),
        ):
            found = combo.findData(index) if name is None else combo.findText(name)
            if found < 0:
                combo.addItem("Unavailable device — choose another", -1)
                found = combo.count() - 1
            combo.setCurrentIndex(found)
        self.volume.setValue(self.settings.volume)
        self.volume_label.setText(f"{self.settings.volume}%")
        self.language.setCurrentIndex(
            self.language.findData(self.driver_preferences.reply_language)
        )
        self._show_binding()

    def _show_binding(self) -> None:
        compact = compact_binding_label(self.settings.ptt_binding)
        for widget in (self.binding, self.keycap):
            widget.setText(compact)
            widget.setToolTip(self.settings.ptt_binding.label)

    def _connect(self) -> None:
        self.start_button.clicked.connect(self._start_or_stop)
        self.minimize_button.clicked.connect(self._minimize)
        self.mute_button.toggled.connect(self._mute)
        self.binding.clicked.connect(self._change_binding)
        self.change_binding.clicked.connect(self._change_binding)
        self.preferences.clicked.connect(self._preferences)
        self.about_button.clicked.connect(self._about)
        self.releases_button.clicked.connect(self._open_releases)
        self.setup_components.clicked.connect(self._setup_local_components)
        self.test_mic.clicked.connect(lambda: self._start("mic"))
        self.test_voice.clicked.connect(lambda: self._start("voice"))
        self.volume.valueChanged.connect(lambda value: self.volume_label.setText(f"{value}%"))
        self.volume.sliderReleased.connect(self._save)
        self.volume.valueChanged.connect(self._volume_changed)
        for combo in (self.microphone, self.output):
            combo.currentIndexChanged.connect(self._save)
        self.language.currentIndexChanged.connect(self._language_changed)

    def _volume_changed(self, value: int) -> None:
        del value
        if not self.volume.isSliderDown():
            self._save()

    def _read_controls(self) -> PanelSettings:
        raw = self.settings.model_dump()
        raw.update(
            input_device=self.microphone.currentData(),
            output_device=self.output.currentData(),
            input_name=self.microphone.currentText()
            if self.microphone.currentData() is not None
            else None,
            output_name=self.output.currentText()
            if self.output.currentData() is not None
            else None,
            volume=self.volume.value(),
        )
        return PanelSettings.model_validate(raw)

    @staticmethod
    def _preference_commands(
        preferences: CommunicationPreferences,
        *,
        source: PreferenceSource,
        settings: tuple[str, ...] = (
            "announce_position_changes",
            "announce_pit_transitions",
            "reply_language",
        ),
    ) -> tuple[PreferenceCommand, ...]:
        timestamp = datetime.now(UTC)
        return tuple(
            PreferenceCommand(
                command_id=uuid.uuid4().hex,
                setting=setting,
                value=getattr(preferences, setting),
                source=source,
                timestamp=timestamp,
                scope=PreferenceScope.DRIVER,
            )
            for setting in settings
        )

    def _set_language_control(self, value: str) -> None:
        blocker = QSignalBlocker(self.language)
        self.language.setCurrentIndex(self.language.findData(value))
        del blocker

    def _refresh_preferences(self) -> bool:
        if self.preview:
            return True
        if self.profile_repository is None or self.profile is None:
            self.notice.setText(self._settings_error or "Driver profile is unavailable.")
            return False
        try:
            self.driver_preferences = self.profile_repository.preferences(
                self.profile.profile_id
            )
        except DriverMemoryError as error:
            self.notice.setText(_friendly_error(error))
            return False
        self._set_language_control(self.driver_preferences.reply_language)
        return True

    def _persist_preferences(
        self,
        candidate: CommunicationPreferences,
        changed: tuple[str, ...],
    ) -> bool:
        if self.preview:
            self.driver_preferences = candidate
            return True
        if self.profile_repository is None or self.profile is None:
            self.notice.setText(self._settings_error or "Driver profile is unavailable.")
            return False
        if not changed:
            return True
        try:
            self.driver_preferences = self.profile_repository.apply_many(
                self.profile.profile_id,
                self._preference_commands(
                    candidate, source=PreferenceSource.UI, settings=changed
                ),
            )
        except (DriverMemoryError, ValueError) as error:
            self.notice.setText(_friendly_error(error))
            self._set_language_control(self.driver_preferences.reply_language)
            return False
        self._set_language_control(self.driver_preferences.reply_language)
        self.notice.setText(
            f"Preferences saved for {self.profile.display_name}. Applied at the next Start."
        )
        return True

    def _language_changed(self, index: int) -> None:
        del index
        value = self.language.currentData()
        if value == self.driver_preferences.reply_language:
            return
        candidate = self.driver_preferences.model_copy(update={"reply_language": value})
        candidate = CommunicationPreferences.model_validate(candidate.model_dump())
        self._persist_preferences(candidate, ("reply_language",))

    def _save(self) -> bool:
        if self.preview:
            return True
        if self._settings_error:
            self.notice.setText(self._settings_error)
            return False
        try:
            candidate = self._read_controls()
            save_settings(self.settings_path, candidate)
            self.settings = candidate
        except (OSError, ValueError):
            self.notice.setText("Settings not saved. Check device selection and file permissions.")
            return False
        return True

    def _change_binding(self) -> None:
        dialog = BindingDialog(
            self.settings.ptt_binding,
            self,
            detector_factory=None if self.preview else JoystickBindingDetector,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings = self.settings.model_copy(
                update={"ptt_binding": dialog.binding}
            )
            self._show_binding()
            self._save()

    def _preferences(self) -> None:
        if not self._refresh_preferences():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Engineer preferences")
        dialog.setMinimumWidth(460)
        layout = QVBoxLayout(dialog)
        layout.setSpacing(18)
        layout.addWidget(label("My defaults", "instruction"))
        profile_name = self.profile.display_name if self.profile is not None else "Design preview"
        layout.addWidget(label(f"Driver profile · {profile_name}", "muted"))
        position = QCheckBox("Announce position changes")
        position.setChecked(self.driver_preferences.announce_position_changes)
        pits = QCheckBox("Announce pit entry and exit")
        pits.setChecked(self.driver_preferences.announce_pit_transitions)
        layout.addWidget(position)
        layout.addWidget(pits)
        note = label(
            "Saved only on this PC, applied at the next Start.\n"
            "Flags and critical calls are unchanged.\n"
            "Stored in the local driver profile. No automatic learning yet.",
            "muted",
        )
        layout.addWidget(note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            candidate = self.driver_preferences.model_copy(
                update={
                    "announce_position_changes": position.isChecked(),
                    "announce_pit_transitions": pits.isChecked(),
                }
            )
            candidate = CommunicationPreferences.model_validate(candidate.model_dump())
            changed = tuple(
                setting
                for setting in (
                    "announce_position_changes",
                    "announce_pit_transitions",
                )
                if getattr(candidate, setting) != getattr(self.driver_preferences, setting)
            )
            self._persist_preferences(candidate, changed)

    def _about(self) -> None:
        identity = read_build_identity(self.root)
        QMessageBox.about(
            self,
            f"About {PRODUCT_NAME}",
            f"{PRODUCT_NAME} {identity.version}\n"
            f"Build {identity.commit}\n\n"
            "A local race engineer for iRacing.\n"
            "Telemetry, speech, and conversation stay on this PC.",
        )

    def _open_releases(self) -> None:
        if not self._installer_managed() or self.preview:
            QDesktopServices.openUrl(QUrl(RELEASES_URL))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Pitward updates")
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(f"Installed version: {__version__}"))
        automatic = QCheckBox("Check GitHub for updates when Pitward starts")
        automatic.setChecked(self.settings.check_updates_on_startup)
        layout.addWidget(automatic)
        layout.addWidget(label("Updates are downloaded only after you choose Update now.", "muted"))
        releases = QPushButton("View releases on GitHub")
        releases.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_URL)))
        layout.addWidget(releases)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        check = buttons.addButton("Check now", QDialogButtonBox.ButtonRole.AcceptRole)
        check.setEnabled(self._update_worker is None)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        result = dialog.exec()
        previous = self.settings
        self.settings = self.settings.model_copy(
            update={"check_updates_on_startup": automatic.isChecked()}
        )
        if not self._save():
            self.settings = previous
            return
        if not self.settings.check_updates_on_startup:
            self._update_check_timer.stop()
        if result == QDialog.DialogCode.Accepted:
            self._check_updates(manual=True)

    def _installer_managed(self) -> bool:
        return bool(
            self.installation and self.installation.frozen
            and any(path.is_file() for path in self.installation.install_root.glob("unins*.exe"))
        )

    def _automatic_update_check(self) -> None:
        if self.settings.check_updates_on_startup and not self._missing_components:
            self._check_updates(manual=False)

    def _check_updates(self, *, manual: bool) -> None:
        if (
            self.preview or self._quitting or not self._installer_managed()
            or self._update_worker is not None or self._component_setup_process is not None
        ):
            return
        self._update_manual = manual
        self._downloaded_update = None
        self._pending_update = None
        self._update_worker = UpdateWorker()
        self._connect_update_worker()
        if manual:
            self.notice.setText("Checking GitHub for updates…")
        self._update_worker.start()

    def _connect_update_worker(self) -> None:
        assert self._update_worker is not None
        self._update_worker.completed.connect(self._update_result)
        self._update_worker.failed.connect(self._update_error)
        self._update_worker.progress.connect(self._update_download_progress)
        self._update_worker.finished.connect(self._update_finished)

    def _update_result(self, result: object) -> None:
        if self._quitting:
            return
        if isinstance(result, AvailableUpdate):
            self._pending_update = result
        elif isinstance(result, Path):
            self._downloaded_update = result
        elif self._update_manual:
            self.notice.setText(f"Pitward {__version__} is up to date.")

    def _update_error(self, reason: str) -> None:
        if self._update_manual and not self._quitting:
            self.notice.setText(
                f"Update unavailable ({reason}). Your current installation is unchanged. "
                "Try again from Releases & updates."
            )

    def _update_finished(self) -> None:
        worker, self._update_worker = self._update_worker, None
        if worker is None:
            return
        cancelled = worker.cancelled or worker.isInterruptionRequested()
        worker.deleteLater()
        if self._update_progress is not None:
            self._update_progress.close()
            self._update_progress.deleteLater()
            self._update_progress = None
        if self._quitting:
            self.close()
            return
        if cancelled:
            self._downloaded_update = None
            self.notice.setText("Update download cancelled. Pitward remains ready to use.")
            self._render()
            return
        self._render()
        if self._downloaded_update is not None:
            if self._save():
                self.installer_requested = self._downloaded_update
                self.close()
                self.installer_ready.emit()
            return
        self._maybe_offer_update()

    def _maybe_offer_update(self) -> None:
        if (
            self._pending_update is None or self._update_worker is not None
            or self.worker is not None or self._component_setup_process is not None
            or self._quitting or not self.isVisible() or self.isMinimized()
        ):
            return
        release, self._pending_update = self._pending_update, None
        prompt = QMessageBox(self)
        prompt.setWindowTitle("Pitward update available")
        prompt.setText(f"Pitward {release.version} is available. You have {__version__}.")
        prompt.setInformativeText(
            "Download and verify the update, then close Pitward and open the Windows installer? "
            "Your profiles and settings will be kept. New AI models may need a download; "
            "replaced models are cleaned up after successful startup."
        )
        update = prompt.addButton("Update now", QMessageBox.ButtonRole.AcceptRole)
        later = prompt.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        prompt.setDefaultButton(later)
        prompt.exec()
        if prompt.clickedButton() == update:
            self._download_update(release)

    def _download_update(self, release: AvailableUpdate) -> None:
        if self.installation is None or self.worker is not None or self._update_worker is not None:
            return
        self._update_manual = True
        self._downloaded_update = None
        self._update_worker = UpdateWorker(release, self.installation.data_root / "updates")
        self._connect_update_worker()
        self._update_progress = QProgressDialog(
            f"Downloading Pitward {release.version}…", "Cancel", 0, 100, self
        )
        self._update_progress.setWindowTitle("Pitward update")
        self._update_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._update_progress.setMinimumDuration(0)
        self._update_progress.canceled.connect(self._cancel_update)
        self._update_progress.show()
        self._render()
        self._update_worker.start()

    def _update_download_progress(self, value: int) -> None:
        if self._update_progress is not None:
            self._update_progress.setValue(min(value, 99))

    def _cancel_update(self) -> None:
        if self._update_worker is not None:
            self._update_worker.cancelled = True
            self._update_worker.requestInterruption()

    def _show_setup_button(self) -> None:
        self.setup_components.setText(
            "Download GPU acceleration"
            if self._missing_gpu and not self._missing_components
            else "Set up local AI components"
        )
        self.setup_components.setVisible(
            bool(self._missing_components or self._missing_gpu) and not self.preview
        )

    def _setup_message(self) -> str:
        assert self.installation is not None
        pending = self.installation.pending_downloads()
        terms = []
        if any(a.optional is None for a in pending):
            terms.append(
                "Ministral and Qwen3-ASR use Apache 2.0 terms. Chatterbox and its built-in "
                "multilingual voice use MIT terms."
            )
        if any(a.optional == "nvidia" for a in pending):
            terms.append(
                "The GPU runtime includes NVIDIA CUDA libraries under NVIDIA's CUDA Toolkit "
                "license terms."
            )
        return (
            f"Pitward will download about {_gigabytes(pending)} of pinned local AI "
            "components.\n\n"
            + " ".join(terms)
            + " Full notices are included with Pitward.\n\n"
            "Pitward will restart automatically after successful setup.\n\n"
            "Existing verified components are reused. The obsolete managed model is "
            "removed only after its replacement loads successfully.\n\n"
            "Continue with the download?"
        )

    def _setup_local_components(self) -> None:
        if (
            self.preview
            or self.installation is None
            or not self.installation.frozen
            or self._component_setup_process is not None
            or self._update_worker is not None
            or self.worker is not None
        ):
            return
        installer = self.installation.component_installer_path
        if not installer.is_file():
            self.notice.setText("The component installer is missing. Reinstall Pitward.")
            return
        answer = QMessageBox.question(
            self,
            "Set up local AI components?",
            self._setup_message(),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._component_setup_process = subprocess.Popen(
                [
                    str(installer), "install", "--accept-third-party-licenses",
                    "--root", str(self.installation.components_root),
                ],
                cwd=self.installation.install_root,
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
        except OSError:
            self.notice.setText("The component setup could not be started.")
            return
        self.setup_components.setEnabled(False)
        self.notice.setText(
            "Downloading local AI components in a separate window. "
            "Pitward will restart automatically when setup succeeds."
        )
        self._component_setup_timer.start()
        self._render()

    def _poll_component_setup(self) -> None:
        process = self._component_setup_process
        if process is None or self._quitting:
            return
        exit_code = process.poll()
        if exit_code is None:
            return
        self._component_setup_timer.stop()
        self._component_setup_process = None
        self.setup_components.setEnabled(True)
        logging.getLogger(__name__).info(
            "local AI component setup finished",
            extra={"event": "component_setup_finished", "exit_code": exit_code},
        )
        if exit_code != 0:
            self.notice.setText(
                f"Local AI setup failed or was cancelled (exit code {exit_code}). "
                "Retry setup to resume the downloads."
            )
            self._render()
            return
        assert self.installation is not None
        self._missing_components = self.installation.missing_required_components(self.config)
        self._missing_gpu = self.installation.missing_gpu_components()
        self._show_setup_button()
        self._render()
        if self._missing_components:
            self.notice.setText(
                "Setup finished, but required components are still missing. "
                "Retry setup or reinstall Pitward."
            )
            return
        if not self._save():
            return
        self.notice.setText("Local AI components are ready. Restarting Pitward…")
        logging.getLogger(__name__).info(
            "restarting control panel after local AI setup",
            extra={"event": "panel_restart_requested", "reason": "component_setup_completed"},
        )
        self.restart_requested = True
        self.close()
        self.restart_ready.emit()

    def _start_or_stop(self) -> None:
        if self.worker:
            self._stop()
        else:
            self._start("engineer")

    def _start(self, mode: str) -> None:
        if self._component_setup_process is not None or (
            self._update_worker is not None and self._update_worker.release is not None
        ):
            return
        if self.preview:
            self.notice.setText("Design preview only. Launch without --preview for a real session.")
            return
        if self.worker or not self._refresh_preferences() or not self._save():
            return
        if mode == "voice" and self.mute_button.isChecked():
            self.notice.setText("Turn off Mute all audio before testing the voice.")
            return
        # Re-enumerate before opening anything; stale PortAudio indexes must not silently move.
        try:
            for selected, name, entries in (
                (self.settings.input_device, self.settings.input_name, input_devices()),
                (self.settings.output_device, self.settings.output_name, output_devices()),
            ):
                if selected is not None and not any(
                    entry["index"] == selected and f"{entry['name']} ({entry['host_api']})" == name
                    for entry in entries
                ):
                    raise ValueError(
                        "Audio devices changed. Reopen the panel and select your device."
                    )
        except Exception as error:
            self.notice.setText(str(error))
            return
        if mode == "engineer" and self.settings.ptt_binding.kind == "joystick":
            try:
                button = JoystickButtonInput(self.settings.ptt_binding)
                button.close()
            except SpeechInputError as error:
                self.notice.setText(_friendly_error(error))
                return
        self._mode, self._failed = mode, False
        self._models_failed = False
        self._phase = "starting"
        self._telemetry_ready = self._models_ready = self._speaking = False
        self._preparing_speech = False
        self._compute = ""
        self.notice.setText("Do not run another live engineer alongside this panel.")
        self.worker = EngineWorker(
            self.root,
            self.config_path,
            self.config,
            self.settings,
            self.driver_preferences,
            mode,
            self.mute_button.isChecked(),
        )
        self.worker.status.connect(self._status)
        self.worker.failed.connect(self._error)
        self.worker.finished.connect(self._finished)
        self.worker.start()
        self._render()

    def _stop(self) -> None:
        if self.worker:
            self._phase = "stopping"
            self.worker.control.stop.set()
            self._render()

    def _mute(self, muted: bool) -> None:
        self.tray_mute.setChecked(muted)
        if self.worker:
            if muted:
                self.worker.control.muted.set()
                if self._mode == "voice":
                    self._stop()
            else:
                self.worker.control.muted.clear()
        self._render()

    def _status(self, topic: str, value: str) -> None:
        if topic == "telemetry":
            self._telemetry_ready = value == "ready"
        elif topic == "models":
            self._models_ready = value == "ready"
            self._models_failed = value == "no_reply_voice"
        elif topic == "phase" and self._phase != "stopping":
            self._phase = value
        elif topic == "speech":
            self._speaking = value == "speaking"
            self._preparing_speech = value == "preparing"
        elif topic == "notice":
            self.notice.setText(value)
        elif topic == "compute":
            self._compute_changed(value)
        self._render()

    def _compute_changed(self, value: str) -> None:
        mode, _, reason = value.partition(":")
        self._compute = mode
        if mode == "cpu" and reason not in ("", "cpu"):
            # A fallback reason arrives before the CPU server is ready. Keep the
            # notice: the later "cpu:cpu" only says the CPU server started.
            hint = (
                " Updating the NVIDIA driver may fix this."
                if reason in _DRIVER_REASONS
                else ""
            )
            cause = (
                "Not enough free GPU memory" if reason == "insufficient_vram" else "GPU unavailable"
            )
            self.notice.setText(f"{cause}, using CPU; replies will be slower.{hint}")

    def _error(self, message: str) -> None:
        self._failed = True
        self.notice.setText(f"Could not continue: {message}")

    def _finished(self) -> None:
        worker, self.worker = self.worker, None
        if worker:
            worker.deleteLater()
        self._phase = "error" if self._failed else "stopped"
        self._models_failed = False
        self._telemetry_ready = self._models_ready = self._speaking = False
        self._preparing_speech = False
        self._compute = ""
        self._render()
        if self._quitting:
            self.close()
        else:
            self._maybe_offer_update()

    def _render(self) -> None:
        active = self.worker is not None or self.preview
        muted = self.mute_button.isChecked()
        self.mute_button.setIcon(
            qta.icon(
                "mdi6.toggle-switch" if muted else "mdi6.toggle-switch-off-outline",
                color=_ACCENT if muted else _MUTED,
                scale_factor=1.65,
            )
        )
        titles = {
            "stopped": "Ready to start",
            "error": "Needs attention",
            "starting": "Starting…",
            "loading_model": "Loading model…",
            "loading_speech": "Loading speech…",
            "listening": "Listening…",
            "transcribing": "Transcribing…",
            "thinking": "Thinking…",
            "testing_voice": "Testing voice…",
            "testing_mic": "Speak now…",
            "stopping": "Stopping…",
            "ready": "Speech unavailable"
            if self._models_failed
            else "Radio ready"
            if self._telemetry_ready
            else "Waiting for iRacing",
        }
        heading = titles.get(self._phase, "Starting…")
        if self._preparing_speech and self._phase != "stopping":
            heading = "Preparing speech…"
        if self._speaking and self._phase != "stopping":
            heading = "Speaking…"
        if muted and self._phase == "ready":
            heading = "Audio muted"
        self.heading.setText(heading)
        self.heading.setStyleSheet(f"font-size: {40 if len(heading) <= 16 else 28}px;")
        self.running_icon.setPixmap(
            qta.icon(
                "mdi6.circle-medium",
                color="#29c66c" if active else _MUTED,
            ).pixmap(18, 18)
        )
        self.eyebrow.setText("ENGINEER RUNNING" if active else "ENGINEER STOPPED")
        if active and self._phase not in ("ready", "listening", "transcribing", "thinking"):
            self.eyebrow.setText("RADIO TEST" if self._mode != "engineer" else "ENGINEER STARTING")
        if self._phase == "stopping":
            self.eyebrow.setText("STOPPING")
        self.telemetry.update_status(
            "iRacing connected" if self._telemetry_ready else "iRacing not connected",
            self._telemetry_ready,
        )
        compute = {"gpu": " · replies on GPU", "cpu": " · replies on CPU"}.get(self._compute, "")
        self.models.update_status(
            "Local speech unavailable"
            if self._models_failed
            else f"Local speech ready{compute}"
            if self._models_ready
            else "Local speech not ready",
            self._models_ready,
        )
        self.start_button.setText(
            ("Stop engineer" if self._mode == "engineer" else "Cancel test")
            if active
            else "Start engineer"
        )
        self.start_button.setEnabled(
            self._phase != "stopping"
            and not self._settings_error
            and not self._missing_components
            and self._component_setup_process is None
            and not (self._update_worker is not None and self._update_worker.release is not None)
        )
        self.tray_stop.setEnabled(self.worker is not None)
        self.tray.setToolTip(f"{PRODUCT_NAME} — {heading}")
        for control in self._settings_controls:
            control.setEnabled(not active or self.preview)
        if self._component_setup_process is not None or (
            self._update_worker is not None and self._update_worker.release is not None
        ):
            self.test_mic.setEnabled(False)
            self.test_voice.setEnabled(False)

    def _minimize(self) -> None:
        if self.tray.isVisible() and QSystemTrayIcon.isSystemTrayAvailable():
            self.hide()
        else:
            self.showMinimized()

    def _restore(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self._maybe_offer_update()

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.worker:
            event.ignore()
            if (
                not self._quitting
                and QMessageBox.question(
                    self,
                    "Stop and quit?",
                    "Stop the engineer and close the control panel?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                == QMessageBox.StandardButton.Yes
            ):
                self._quitting = True
                self._stop()
        else:
            self._quitting = True
            self._component_setup_timer.stop()
            self._update_check_timer.stop()
            if self._update_worker is not None:
                self._update_worker.cancelled = True
                self._update_worker.requestInterruption()
                self.notice.setText("Closing after the update request stops…")
                event.ignore()
                return
            self.tray.hide()
            event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} desktop control panel")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--preview", action="store_true", help="design only; never opens hardware")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    # A pythonw launch has no console. Do not persist printed conversation text.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    set_windows_app_id()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setApplicationName(PRODUCT_NAME)
    app.setWindowIcon(application_icon())
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 11))
    installation = Installation.discover()
    root = installation.install_root
    config_path = args.config.resolve() if args.config else installation.config_path
    settings_path = args.settings.resolve() if args.settings else installation.settings_path
    lock: QLockFile | None = None
    if not args.preview:
        installation.data_root.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(installation.data_root / "control-panel.lock"))
        if not lock.tryLock(0):
            QMessageBox.information(None, PRODUCT_NAME, "The control panel is already running.")
            return 1
        installation.logs_root.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            installation.logs_root / "control-panel.jsonl",
            maxBytes=2_000_000,
            backupCount=2,
            encoding="utf-8",
        )
        handler.setFormatter(JsonFormatter())
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)
    try:
        panel = RadioDesk(
            root,
            config_path,
            settings_path,
            preview=args.preview,
            installation=installation,
        )
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, f"Cannot open {PRODUCT_NAME}", str(error))
        return 1
    panel.restart_ready.connect(app.quit)
    panel.installer_ready.connect(app.quit)
    panel.show()
    if args.smoke_test:
        app.processEvents()
        valid = not panel.windowIcon().isNull() and panel.brand_logo.pixmap() is not None
        panel.close()
        if lock:
            lock.unlock()
        return 0 if valid else 2
    result = app.exec()
    if lock:
        lock.unlock()
    if panel.installer_requested is not None:
        try:
            subprocess.Popen(
                installer_command(panel.installer_requested, root, config_path, settings_path),
                cwd=panel.installer_requested.parent,
                env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
            )
        except OSError as error:
            logging.getLogger(__name__).error(
                "update installer launch failed",
                extra={"event": "update_installer_failed", "reason": type(error).__name__},
            )
            QMessageBox.critical(
                None, PRODUCT_NAME,
                "The verified update installer could not start. Open Pitward again and retry "
                "from Releases & updates.",
            )
            return 1
    elif panel.restart_requested:
        try:
            # Release the single-instance lock before the new panel starts.
            subprocess.Popen(
                [
                    sys.executable,
                    "--config", str(config_path),
                    "--settings", str(settings_path),
                ],
                cwd=root,
                # A relaunched frozen app must be independent of the old bootloader.
                env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            logging.getLogger(__name__).error(
                "control panel restart failed",
                extra={"event": "panel_restart_failed", "reason": type(error).__name__},
            )
            QMessageBox.critical(
                None,
                PRODUCT_NAME,
                "Local AI setup completed, but Pitward could not restart. "
                "Open Pitward again manually.",
            )
            return 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
