# main.py (v0.3.0 - Threaded Alignment, Unlocked Splitter, Issue Highlighting, 2nd-Pass Window ASR, Draggable Markers, LRC Export)

import sys
import math
import time
import traceback
from pathlib import Path

try:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
        QPushButton, QSplitter, QFileDialog, QMessageBox, QLabel, QComboBox,
        QSpinBox, QDoubleSpinBox, QLineEdit, QSizePolicy, QDialog, QDialogButtonBox,
        QFormLayout, QStyleFactory, QStatusBar, QGroupBox, QGridLayout,
        QPlainTextEdit, QCheckBox, QProgressBar
    )
    from PySide6.QtGui import (
        QAction, QKeySequence, QTextCursor, QColor, QTextCharFormat, QBrush,
        QPainter, QPen, QFont
    )
    from PySide6.QtCore import Qt, Slot, QSize, QSettings, QTimer, QUrl, QThread, Signal, QRectF
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    print("ERROR: PySide6>=6.9.0 is required.", file=sys.stderr)
    sys.exit(1)

try:
    import model
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    print("ERROR: model.py not found in the same directory.", file=sys.stderr)

APP_NAME = "Parakeet_GUI"
APP_VERSION = "0.3.0"
SETTINGS_ORG = "ThereIsNoSource.org"
SETTINGS_APP = APP_NAME
DEFAULT_WINDOW_SIZE = QSize(1280, 880)
DEFAULT_FONT_SIZE = 11
DEFAULT_HIGHLIGHT_COLOR = QColor(100, 130, 230, 115)
ANOMALY_FAST_COLOR = QColor(235, 90, 90, 65)
ANOMALY_SLOW_COLOR = QColor(235, 175, 50, 65)
DEFAULT_HIGHLIGHT_DURATION_MS = 50


# --- Background Workers ---

class TranscriptionWorker(QThread):
    finished_result = Signal(list, list, float)  # raw_words, waveform_peaks, duration_sec
    failed = Signal(object)

    def __init__(self, audio_path: str, segment_length_sec: int, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self.segment_length_sec = segment_length_sec

    def run(self):
        try:
            raw_words = model.extract_raw_timed_words(
                audio_path=self.audio_path,
                segment_length_sec=self.segment_length_sec,
            )
            peaks, dur = model.extract_waveform_envelope(self.audio_path, samples_per_sec=20)
            self.finished_result.emit(raw_words, peaks, dur)
        except Exception as e:
            self.failed.emit((e, traceback.format_exc()))


class AlignmentWorker(QThread):
    finished_data = Signal(list)
    failed = Signal(object)

    def __init__(
        self,
        raw_words: list,
        use_ref: bool,
        ref_text: str,
        strip_tags: bool,
        max_chars: int,
        max_pause: float,
        max_dur: float,
        parent=None,
    ):
        super().__init__(parent)
        self.raw_words = raw_words
        self.use_ref = use_ref
        self.ref_text = ref_text
        self.strip_tags = strip_tags
        self.max_chars = max_chars
        self.max_pause = max_pause
        self.max_dur = max_dur

    def run(self):
        try:
            if self.use_ref and self.ref_text.strip():
                data = model.align_reference_lyrics(
                    timed_words=self.raw_words,
                    reference_text=self.ref_text,
                    strip_section_headers=self.strip_tags,
                )
            else:
                data = model.structure_timed_words_into_sentences(
                    timed_words=self.raw_words,
                    max_chars=self.max_chars,
                    max_pause_sec=self.max_pause,
                    max_duration_sec=self.max_dur,
                )
            self.finished_data.emit(data)
        except Exception as e:
            self.failed.emit((e, traceback.format_exc()))


class SecondPassWorker(QThread):
    finished_pass = Signal(list, dict)
    failed = Signal(object)

    def __init__(self, audio_path: str, structured_data: list, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self.structured_data = structured_data

    def run(self):
        try:
            updated, stats = model.run_second_pass_on_flagged(self.audio_path, self.structured_data)
            self.finished_pass.emit(updated, stats)
        except Exception as e:
            self.failed.emit((e, traceback.format_exc()))


class WaveformWorker(QThread):
    finished_peaks = Signal(list, float)

    def __init__(self, audio_path: str, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path

    def run(self):
        peaks, dur = model.extract_waveform_envelope(self.audio_path, samples_per_sec=20)
        self.finished_peaks.emit(peaks, dur)


# --- Draggable Visual Timeline & Waveform Marker Widget ---

class TimelineEditorWidget(QWidget):
    blockSelected = Signal(int)             # sentence_idx
    blockTimingChanged = Signal(int)        # sentence_idx

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(115)
        self.setMouseTracking(True)

        self.data = []
        self.waveform_peaks = []
        self.samples_per_sec = 20
        self.total_duration = 30.0
        self.view_start = 0.0
        self.view_span = 20.0  # seconds visible
        self.selected_idx = -1
        self.playhead_sec = 0.0

        self._drag_mode = None      # 'left', 'right', 'move', 'pan'
        self._drag_idx = -1
        self._drag_start_x = 0.0
        self._orig_start = 0.0
        self._orig_end = 0.0
        self._orig_view_start = 0.0

    def set_data(self, data: list, duration: float = 0.0):
        self.data = data or []
        if duration > 0:
            self.total_duration = duration
        elif self.data:
            self.total_duration = max(10.0, float(self.data[-1]["end_time"]) + 3.0)
        if self.selected_idx >= len(self.data):
            self.selected_idx = 0 if self.data else -1
        self.update()

    def set_waveform(self, peaks: list, duration: float):
        self.waveform_peaks = peaks or []
        if duration > 0:
            self.total_duration = duration
        self.update()

    def set_selected_index(self, idx: int, center_view: bool = False):
        self.selected_idx = idx
        if center_view and 0 <= idx < len(self.data):
            s = float(self.data[idx]["start_time"])
            e = float(self.data[idx]["end_time"])
            if s < self.view_start or e > self.view_start + self.view_span:
                mid = (s + e) / 2.0
                self.view_start = max(0.0, min(mid - self.view_span * 0.4, max(0.0, self.total_duration - self.view_span)))
        self.update()

    def set_playhead(self, sec: float, follow: bool = False):
        self.playhead_sec = sec
        if follow and (sec < self.view_start or sec > self.view_start + self.view_span * 0.92):
            self.view_start = max(0.0, sec - self.view_span * 0.15)
        self.update()

    def zoom(self, factor: float):
        center = self.view_start + self.view_span / 2.0
        self.view_span = max(3.0, min(180.0, self.view_span * factor))
        self.view_start = max(0.0, center - self.view_span / 2.0)
        self.update()

    def _time_to_x(self, t: float) -> float:
        return ((t - self.view_start) / self.view_span) * self.width()

    def _x_to_time(self, x: float) -> float:
        return self.view_start + (x / max(1, self.width())) * self.view_span

    def _hit_test(self, pos_x: float, pos_y: float):
        if pos_y < 22:
            return None, -1
        edge_tol = 7.0
        # Check selected block first for overlapping edges
        order = list(range(len(self.data)))
        if 0 <= self.selected_idx < len(self.data):
            order.remove(self.selected_idx)
            order.insert(0, self.selected_idx)

        for idx in order:
            item = self.data[idx]
            x1 = self._time_to_x(float(item["start_time"]))
            x2 = self._time_to_x(float(item["end_time"]))
            if x2 < 0 or x1 > self.width():
                continue
            if abs(pos_x - x1) <= edge_tol:
                return "left", idx
            if abs(pos_x - x2) <= edge_tol:
                return "right", idx
            if x1 < pos_x < x2:
                return "move", idx
        return None, -1

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            w, h = self.width(), self.height()

            bg = self.palette().base().color()
            fg = self.palette().text().color()
            painter.fillRect(0, 0, w, h, bg)

            # Ruler
            ruler_h = 22
            painter.setPen(QPen(fg.lighter(130) if fg.lightness() < 128 else fg.darker(150), 1))
            painter.drawLine(0, ruler_h, w, ruler_h)

            tick_step = 1.0 if self.view_span <= 18 else (2.0 if self.view_span <= 45 else 5.0)
            t_tick = math.floor(self.view_start / tick_step) * tick_step
            small_font = QFont(self.font())
            small_font.setPointSize(max(7, small_font.pointSize() - 2))
            painter.setFont(small_font)
            while t_tick <= self.view_start + self.view_span:
                x = int(self._time_to_x(t_tick))
                painter.drawLine(x, ruler_h - 6, x, ruler_h)
                mins, secs = divmod(max(0.0, t_tick), 60.0)
                painter.drawText(x + 3, 14, f"{int(mins):02}:{secs:04.1f}")
                t_tick += tick_step

            # Waveform background
            if self.waveform_peaks:
                wave_mid = ruler_h + (h - ruler_h) * 0.5
                wave_amp = (h - ruler_h) * 0.42
                painter.setPen(QPen(QColor(120, 150, 200, 75), 1))
                start_sample = max(0, int(self.view_start * self.samples_per_sec))
                end_sample = min(len(self.waveform_peaks), int((self.view_start + self.view_span) * self.samples_per_sec) + 1)
                for s_idx in range(start_sample, end_sample):
                    t = s_idx / self.samples_per_sec
                    x = int(self._time_to_x(t))
                    amp = self.waveform_peaks[s_idx] * wave_amp
                    painter.drawLine(x, int(wave_mid - amp), x, int(wave_mid + amp))

            # Subtitle blocks
            block_top = ruler_h + 6
            block_h = h - block_top - 6
            for idx, item in enumerate(self.data):
                x1 = self._time_to_x(float(item["start_time"]))
                x2 = self._time_to_x(float(item["end_time"]))
                if x2 < 0 or x1 > w:
                    continue
                rect = QRectF(x1, block_top, max(4.0, x2 - x1), block_h)

                anom = item.get("anomaly")
                if anom == "too_fast":
                    fill = QColor(225, 70, 70, 135)
                elif anom == "too_slow":
                    fill = QColor(225, 165, 45, 135)
                else:
                    fill = QColor(85, 130, 215, 115)

                painter.fillRect(rect, fill)
                border_color = QColor(255, 255, 255) if idx == self.selected_idx else QColor(60, 80, 120)
                painter.setPen(QPen(border_color, 2 if idx == self.selected_idx else 1))
                painter.drawRect(rect)

                # Edge grip markers on selected block
                if idx == self.selected_idx and rect.width() > 10:
                    painter.fillRect(QRectF(x1, block_top, 4, block_h), QColor(255, 230, 100))
                    painter.fillRect(QRectF(x2 - 4, block_top, 4, block_h), QColor(255, 230, 100))

                if rect.width() > 28:
                    painter.setPen(fg)
                    label = f"#{idx + 1} {item['text']}"
                    painter.drawText(rect.adjusted(6, 2, -6, -2), Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine, label)

            # Playhead
            px = self._time_to_x(self.playhead_sec)
            if 0 <= px <= w:
                painter.setPen(QPen(QColor(255, 80, 80), 2))
                painter.drawLine(int(px), 0, int(px), h)
        finally:
            painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            mode, idx = self._hit_test(event.position().x(), event.position().y())
            self._drag_start_x = event.position().x()
            if idx != -1:
                self._drag_mode = mode
                self._drag_idx = idx
                self._orig_start = float(self.data[idx]["start_time"])
                self._orig_end = float(self.data[idx]["end_time"])
                self.selected_idx = idx
                self.blockSelected.emit(idx)
                self.update()
            else:
                self._drag_mode = "pan"
                self._orig_view_start = self.view_start

    def mouseMoveEvent(self, event):
        x = event.position().x()
        y = event.position().y()

        if self._drag_mode is None:
            mode, _ = self._hit_test(x, y)
            if mode in ("left", "right"):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif mode == "move":
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        dt = ((x - self._drag_start_x) / max(1, self.width())) * self.view_span
        if self._drag_mode == "pan":
            self.view_start = max(0.0, self._orig_view_start - dt)
            self.update()
            return

        if not (0 <= self._drag_idx < len(self.data)):
            return

        item = self.data[self._drag_idx]
        min_bound = float(self.data[self._drag_idx - 1]["end_time"]) if self._drag_idx > 0 else 0.0
        max_bound = float(self.data[self._drag_idx + 1]["start_time"]) if self._drag_idx < len(self.data) - 1 else self.total_duration + 60.0
        min_len = 0.12

        if self._drag_mode == "left":
            new_s = max(min_bound, min(self._orig_end - min_len, self._orig_start + dt))
            new_e = self._orig_end
        elif self._drag_mode == "right":
            new_s = self._orig_start
            new_e = min(max_bound, max(self._orig_start + min_len, self._orig_end + dt))
        else:  # 'move'
            dur = self._orig_end - self._orig_start
            new_s = max(min_bound, min(max_bound - dur, self._orig_start + dt))
            new_e = new_s + dur

        self._rescale_item_words(item, new_s, new_e)
        model.detect_timing_anomalies(self.data)
        self.blockTimingChanged.emit(self._drag_idx)
        self.update()

    def mouseReleaseEvent(self, event):
        self._drag_mode = None
        self._drag_idx = -1
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(0.82 if delta > 0 else 1.22)
        else:
            shift = -self.view_span * 0.15 * (1 if delta > 0 else -1)
            self.view_start = max(0.0, self.view_start + shift)
            self.update()

    @staticmethod
    def _rescale_item_words(item: dict, new_start: float, new_end: float):
        old_s = float(item["start_time"])
        old_e = float(item["end_time"])
        old_dur = max(0.01, old_e - old_s)
        new_dur = max(0.05, new_end - new_start)
        scale = new_dur / old_dur

        item["start_time"] = new_start
        item["end_time"] = new_end
        for w in item.get("words", []):
            ws = float(w.get("start_time", old_s))
            we = float(w.get("end_time", ws + 0.05))
            w["start_time"] = new_start + (ws - old_s) * scale
            w["end_time"] = max(w["start_time"] + 0.02, new_start + (we - old_s) * scale)


# --- Main Window ---

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings(str(Path.cwd() / "settings.ini"), QSettings.Format.IniFormat)

        self.raw_asr_words = None
        self.timed_text_data = None
        self.current_sim_index = 0
        self.current_audio_path = None
        self.active_worker = None
        self.wave_worker = None

        self.simulation_timer = QTimer(self)
        self.simulation_timer.timeout.connect(self._update_highlight_from_timer)
        self.sim_start_time_real = 0.0
        self.sim_start_time_data = 0.0
        self.simulation_speed_multiplier = 1.0

        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.media_player.setAudioOutput(self.audio_output)
        self.media_player.playbackStateChanged.connect(self._media_player_state_changed)
        self.media_player.positionChanged.connect(self._update_highlight_from_playback)

        self.snippet_stop_ms = None  # Used by "Play Selected Block"

        self.highlight_format = QTextCharFormat()
        self.highlight_format.setBackground(DEFAULT_HIGHLIGHT_COLOR)
        self.default_format = QTextCharFormat()
        self.default_format.setBackground(QBrush(Qt.BrushStyle.NoBrush))

        self._previous_highlight_range = (0, 0)
        self._text_pos_maps = {"Sentence": {}, "Word": {}, "Character": {}}
        self._ignore_playback_updates = False
        self._is_programmatic_cursor_move = False

        self._init_ui()
        self._load_settings()
        self._apply_current_style_and_theme()
        self._check_dependencies()
        self._update_ui_state()

    def _init_ui(self):
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(DEFAULT_WINDOW_SIZE)
        self._create_menu_bar()

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # Top Splitter
        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.setChildrenCollapsible(False)
        main_layout.addWidget(top_splitter)
        top_splitter.addWidget(self._create_file_options_group())
        top_splitter.addWidget(self._create_sim_controls_group())
        top_splitter.setSizes([int(self.width() * 0.5), int(self.width() * 0.5)])

        # Vertical Splitter (Middle Workspace / Timeline / Log)
        vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        main_layout.addWidget(vertical_splitter, 1)

        # Middle Horizontal Splitter (Unlocked for free dragging!)
        middle_splitter = QSplitter(Qt.Orientation.Horizontal)
        middle_splitter.setChildrenCollapsible(False)
        vertical_splitter.addWidget(middle_splitter)

        transcript_group = QGroupBox("Timed Transcript (Red = Too Fast, Amber = Stretched)")
        transcript_group.setMinimumWidth(140)
        t_layout = QVBoxLayout(transcript_group)
        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.text_display.setAcceptRichText(False)
        self.text_display.setPlaceholderText("Load a media or subtitle file to display timed lines here...")
        self.text_display.selectionChanged.connect(self._on_text_selection_changed)
        t_layout.addWidget(self.text_display)
        middle_splitter.addWidget(transcript_group)

        lyrics_group = QGroupBox("Reference Lyrics / Script (Optional Alignment)")
        lyrics_group.setMinimumWidth(140)
        l_layout = QVBoxLayout(lyrics_group)

        # Wrap controls into 2 compact rows so the splitter is never width-locked
        l_row1 = QHBoxLayout()
        self.use_lyrics_checkbox = QCheckBox("Align Lyrics")
        self.use_lyrics_checkbox.setChecked(True)
        self.strip_tags_checkbox = QCheckBox("Strip [Tags]")
        self.strip_tags_checkbox.setChecked(True)
        l_row1.addWidget(self.use_lyrics_checkbox)
        l_row1.addWidget(self.strip_tags_checkbox)
        l_row1.addStretch()

        l_row2 = QHBoxLayout()
        self.load_lyrics_btn = QPushButton("Load .txt...")
        self.load_lyrics_btn.clicked.connect(self._browse_lyrics_file)
        self.align_now_btn = QPushButton("Align / Re-Segment")
        self.align_now_btn.clicked.connect(self._reapply_structuring_or_alignment)
        l_row2.addWidget(self.load_lyrics_btn)
        l_row2.addWidget(self.align_now_btn)
        l_row2.addStretch()

        l_layout.addLayout(l_row1)
        l_layout.addLayout(l_row2)

        self.lyrics_input = QPlainTextEdit()
        self.lyrics_input.setPlaceholderText(
            "Paste lyrics/script here (one subtitle line per line).\n"
            "[Chorus], [Verse], [Instrumental Break] tags are stripped automatically."
        )
        l_layout.addWidget(self.lyrics_input)
        middle_splitter.addWidget(lyrics_group)
        middle_splitter.setSizes([int(self.width() * 0.55), int(self.width() * 0.45)])

        # Interactive Timeline & Marker Refinement Group
        timeline_group = QGroupBox("Manual Marker & Issue Refinement Timeline")
        tl_layout = QVBoxLayout(timeline_group)
        tl_layout.setContentsMargins(6, 4, 6, 4)

        tl_bar = QHBoxLayout()
        self.issues_label = QLabel("Issues: 0")
        self.next_issue_btn = QPushButton("Next Issue")
        self.next_issue_btn.clicked.connect(self._jump_to_next_issue)
        self.second_pass_btn = QPushButton("2nd Pass on Flagged")
        self.second_pass_btn.setToolTip("Trim audio around flagged lines, boost vocals, and re-run Parakeet.")
        self.second_pass_btn.clicked.connect(self._run_second_pass_flagged)
        self.play_block_btn = QPushButton("Play Selected Block")
        self.play_block_btn.clicked.connect(self._play_selected_block)
        self.follow_playhead_cb = QCheckBox("Follow Playhead")
        self.follow_playhead_cb.setChecked(True)
        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setMaximumWidth(30)
        self.zoom_in_btn.clicked.connect(lambda: self.timeline_widget.zoom(0.75))
        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.setMaximumWidth(30)
        self.zoom_out_btn.clicked.connect(lambda: self.timeline_widget.zoom(1.33))

        tl_bar.addWidget(self.issues_label)
        tl_bar.addWidget(self.next_issue_btn)
        tl_bar.addWidget(self.second_pass_btn)
        tl_bar.addWidget(self.play_block_btn)
        tl_bar.addStretch()
        tl_bar.addWidget(self.follow_playhead_cb)
        tl_bar.addWidget(QLabel("Zoom:"))
        tl_bar.addWidget(self.zoom_out_btn)
        tl_bar.addWidget(self.zoom_in_btn)
        tl_layout.addLayout(tl_bar)

        self.timeline_widget = TimelineEditorWidget(self)
        self.timeline_widget.blockSelected.connect(self._on_timeline_block_selected)
        self.timeline_widget.blockTimingChanged.connect(self._on_timeline_timing_changed)
        tl_layout.addWidget(self.timeline_widget)
        vertical_splitter.addWidget(timeline_group)

        # Log Pane
        self.log_display = QPlainTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setPlaceholderText("Application Log / Diagnostics...")
        self.log_display.setMaximumHeight(140)
        vertical_splitter.addWidget(self.log_display)
        vertical_splitter.setSizes([450, 175, 110])

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _create_menu_bar(self):
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")

        open_action = QAction("&Open Media / SRT / LRC...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._browse_file)
        file_menu.addAction(open_action)

        open_lyrics_action = QAction("Open &Lyrics (.txt)...", self)
        open_lyrics_action.triggered.connect(self._browse_lyrics_file)
        file_menu.addAction(open_lyrics_action)

        self.save_srt_action = QAction("&Save SRT...", self)
        self.save_srt_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_srt_action.triggered.connect(self._save_srt_file)
        file_menu.addAction(self.save_srt_action)

        self.save_lrc_action = QAction("Export &LRC...", self)
        self.save_lrc_action.triggered.connect(lambda: self._save_lrc_file(enhanced=False))
        file_menu.addAction(self.save_lrc_action)

        self.save_elrc_action = QAction("Export &Enhanced LRC (Word-Timed)...", self)
        self.save_elrc_action.triggered.connect(lambda: self._save_lrc_file(enhanced=True))
        file_menu.addAction(self.save_elrc_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

    def _create_file_options_group(self):
        group_box = QGroupBox("File && Segmentation Options")
        group_box.setMinimumWidth(140)
        layout = QGridLayout(group_box)

        layout.addWidget(QLabel("Media / Sub File:"), 0, 0)
        self.file_path_lineedit = QLineEdit()
        self.file_path_lineedit.setReadOnly(True)
        layout.addWidget(self.file_path_lineedit, 0, 1, 1, 2)

        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self._browse_file)
        layout.addWidget(self.browse_button, 0, 3)

        layout.addWidget(QLabel("ASR Chunk (s):"), 1, 0)
        self.segment_length_spinbox = QSpinBox()
        self.segment_length_spinbox.setRange(5, 600)
        self.segment_length_spinbox.setValue(60)
        layout.addWidget(self.segment_length_spinbox, 1, 1)

        layout.addWidget(QLabel("Max Chars/Line:"), 1, 2)
        self.max_chars_spinbox = QSpinBox()
        self.max_chars_spinbox.setRange(20, 120)
        self.max_chars_spinbox.setValue(48)
        layout.addWidget(self.max_chars_spinbox, 1, 3)

        layout.addWidget(QLabel("Max Pause (s):"), 2, 0)
        self.max_pause_spinbox = QDoubleSpinBox()
        self.max_pause_spinbox.setRange(0.2, 5.0)
        self.max_pause_spinbox.setSingleStep(0.1)
        self.max_pause_spinbox.setValue(0.8)
        layout.addWidget(self.max_pause_spinbox, 2, 1)

        layout.addWidget(QLabel("Max Dur (s):"), 2, 2)
        self.max_duration_spinbox = QDoubleSpinBox()
        self.max_duration_spinbox.setRange(1.5, 20.0)
        self.max_duration_spinbox.setSingleStep(0.5)
        self.max_duration_spinbox.setValue(6.0)
        layout.addWidget(self.max_duration_spinbox, 2, 3)

        self.settings_button = QPushButton("Settings...")
        self.settings_button.clicked.connect(self._show_settings_dialog)
        layout.addWidget(self.settings_button, 3, 0)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar, 3, 1, 1, 2)

        self.transcribe_button = QPushButton("Transcribe / Load")
        self.transcribe_button.clicked.connect(self._handle_transcribe_or_load)
        layout.addWidget(self.transcribe_button, 3, 3)

        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        return group_box

    def _create_sim_controls_group(self):
        group_box = QGroupBox("Simulation && Playback")
        group_box.setMinimumWidth(140)
        layout = QGridLayout(group_box)

        layout.addWidget(QLabel("Highlight Level:"), 0, 0)
        self.highlight_level_combo = QComboBox()
        self.highlight_level_combo.addItems(["Sentence", "Word", "Character"])
        self.highlight_level_combo.setCurrentText("Sentence")
        self.highlight_level_combo.currentTextChanged.connect(self._on_highlight_level_changed)
        layout.addWidget(self.highlight_level_combo, 0, 1)

        layout.addWidget(QLabel("Sim Speed:"), 1, 0)
        self.sim_speed_spinbox = QDoubleSpinBox()
        self.sim_speed_spinbox.setRange(0.1, 5.0)
        self.sim_speed_spinbox.setSingleStep(0.1)
        self.sim_speed_spinbox.setValue(1.0)
        self.sim_speed_spinbox.valueChanged.connect(self._update_sim_speed)
        layout.addWidget(self.sim_speed_spinbox, 1, 1)

        self.play_button = QPushButton("Play Audio")
        self.play_button.clicked.connect(self._handle_play)
        self.play_section_button = QPushButton("Play Section")
        self.play_section_button.clicked.connect(self._handle_play_section)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._handle_stop)
        self.prev_button = QPushButton("Prev")
        self.prev_button.clicked.connect(lambda: self._navigate_unit(-1))
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self._navigate_unit(1))

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.play_button)
        button_layout.addWidget(self.play_section_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addStretch()
        button_layout.addWidget(self.prev_button)
        button_layout.addWidget(self.next_button)

        layout.addLayout(button_layout, 2, 0, 1, 2)
        layout.setRowStretch(3, 1)
        layout.setColumnStretch(1, 1)
        return group_box

    def _update_ui_state(self):
        is_busy = self.active_worker is not None and self.active_worker.isRunning()
        has_file = bool(self.file_path_lineedit.text())
        has_data = self.timed_text_data is not None and len(self.timed_text_data) > 0
        has_raw_asr = self.raw_asr_words is not None and len(self.raw_asr_words) > 0
        has_audio = self.current_audio_path is not None and Path(self.current_audio_path).exists()
        anom_count = sum(1 for x in (self.timed_text_data or []) if x.get("anomaly"))

        self.browse_button.setEnabled(not is_busy)
        self.transcribe_button.setEnabled(has_file and MODEL_AVAILABLE and not is_busy)
        self.align_now_btn.setEnabled(has_raw_asr and MODEL_AVAILABLE and not is_busy)

        self.play_button.setEnabled(has_data and has_audio and not is_busy)
        self.play_section_button.setEnabled(has_data and not is_busy)
        self.stop_button.setEnabled(has_data and not is_busy)
        self.prev_button.setEnabled(has_data and not is_busy)
        self.next_button.setEnabled(has_data and not is_busy)
        self.highlight_level_combo.setEnabled(has_data and not is_busy)
        self.sim_speed_spinbox.setEnabled(has_data and not is_busy)

        self.issues_label.setText(f"Issues: {anom_count}")
        self.next_issue_btn.setEnabled(anom_count > 0 and not is_busy)
        self.second_pass_btn.setEnabled(anom_count > 0 and has_audio and MODEL_AVAILABLE and not is_busy)
        self.play_block_btn.setEnabled(has_data and has_audio and not is_busy)

        self.save_srt_action.setEnabled(has_data and MODEL_AVAILABLE and not is_busy)
        self.save_lrc_action.setEnabled(has_data and MODEL_AVAILABLE and not is_busy)
        self.save_elrc_action.setEnabled(has_data and MODEL_AVAILABLE and not is_busy)

    def _check_dependencies(self):
        self.log_display.appendPlainText("Performing dependency checks...")
        if not MODEL_AVAILABLE:
            QMessageBox.critical(self, "Fatal Error", "model.py could not be imported.")
            return
        self.log_display.appendPlainText(f"- FFmpeg: {'OK' if model.check_ffmpeg_available() else 'MISSING'}")
        cuda_ok = model.NEMO_AVAILABLE and hasattr(model, "torch") and model.torch.cuda.is_available()
        self.log_display.appendPlainText(f"- NeMo/CUDA: {'OK' if cuda_ok else 'Unavailable'}")
        self.log_display.appendPlainText(f"- pydub: {'OK' if model.PYDUB_AVAILABLE else 'MISSING'}")

    @Slot()
    def _browse_file(self):
        file_filter = (
            "Media & Subtitles (*.mp4 *.mkv *.mov *.webm *.mp3 *.wav *.aac *.flac *.ogg *.m4a *.srt *.lrc);;"
            "All Files (*)"
        )
        last_dir = self.settings.value("last_file_dir", str(Path.home()), type=str)
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Media, SRT, or LRC File", last_dir, file_filter)
        if not file_path:
            return

        self.file_path_lineedit.setText(file_path)
        self.settings.setValue("last_file_dir", str(Path(file_path).parent))
        self._handle_stop()
        self.current_audio_path = None
        self.raw_asr_words = None
        self.timed_text_data = None
        self._clear_position_maps()
        self.text_display.clear()
        self.timeline_widget.set_data([])
        self.timeline_widget.set_waveform([], 30.0)
        self.status_bar.showMessage(f"Ready — Selected {Path(file_path).name}")

        txt_candidate = Path(file_path).with_suffix(".txt")
        if txt_candidate.exists() and not self.lyrics_input.toPlainText().strip():
            try:
                self.lyrics_input.setPlainText(txt_candidate.read_text(encoding="utf-8"))
                self.log_display.appendPlainText(f"Auto-loaded lyrics: {txt_candidate.name}")
            except OSError:
                pass
        self._update_ui_state()

    @Slot()
    def _browse_lyrics_file(self):
        last_dir = self.settings.value("last_file_dir", str(Path.home()), type=str)
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Lyrics (.txt)", last_dir, "Text Files (*.txt);;All Files (*)"
        )
        if not file_path:
            return
        try:
            self.lyrics_input.setPlainText(Path(file_path).read_text(encoding="utf-8"))
            self.use_lyrics_checkbox.setChecked(True)
            self.log_display.appendPlainText(f"Loaded lyrics: {Path(file_path).name}")
            if self.raw_asr_words:
                self._reapply_structuring_or_alignment()
        except OSError as e:
            QMessageBox.critical(self, "Read Error", str(e))

    def _clear_position_maps(self):
        self._text_pos_maps = {"Sentence": {}, "Word": {}, "Character": {}}

    @Slot()
    def _handle_transcribe_or_load(self):
        file_path = self.file_path_lineedit.text()
        if not file_path or not MODEL_AVAILABLE:
            return

        file_obj = Path(file_path)
        self._handle_stop()
        self.timed_text_data = None
        self.raw_asr_words = None
        self._clear_position_maps()
        self.text_display.clear()

        suffix = file_obj.suffix.lower()
        if suffix == ".srt":
            self._load_subtitle_file(str(file_obj), is_lrc=False)
            return
        if suffix == ".lrc":
            self._load_subtitle_file(str(file_obj), is_lrc=True)
            return

        srt_candidate = file_obj.with_suffix(".srt")
        if srt_candidate.exists():
            reply = QMessageBox.question(
                self,
                "Existing SRT Found",
                f"Found '{srt_candidate.name}' next to this file.\nLoad existing SRT instead of running ASR?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._load_subtitle_file(str(srt_candidate), audio_path=str(file_obj), is_lrc=False)
                return

        self._start_transcription_worker(str(file_obj))

    def _load_subtitle_file(self, sub_path: str, audio_path: str = None, is_lrc: bool = False):
        try:
            self.timed_text_data = (
                model.load_lrc_timed_text(sub_path) if is_lrc else model.load_srt_timed_text(sub_path)
            )
            self.current_audio_path = audio_path if (audio_path and Path(audio_path).exists()) else None
            if self.current_audio_path:
                self.wave_worker = WaveformWorker(self.current_audio_path, self)
                self.wave_worker.finished_peaks.connect(self.timeline_widget.set_waveform)
                self.wave_worker.start()

            self._display_timed_text()
            self.status_bar.showMessage(f"Ready — Loaded {Path(sub_path).name}")
            self.log_display.appendPlainText(f"Loaded {len(self.timed_text_data)} blocks from {Path(sub_path).name}.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
        finally:
            self._update_ui_state()

    def _start_worker(self, worker: QThread, status_msg: str):
        self.active_worker = worker
        self.progress_bar.setRange(0, 0)
        self.status_bar.showMessage(status_msg)
        self._update_ui_state()
        worker.finished.connect(self._on_worker_finished_cleanup)
        worker.start()

    @Slot()
    def _on_worker_finished_cleanup(self):
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.active_worker = None
        self._update_ui_state()

    def _start_transcription_worker(self, audio_path: str):
        self.current_audio_path = audio_path
        self.log_display.appendPlainText(f"Starting ASR transcription for '{Path(audio_path).name}'...")
        w = TranscriptionWorker(audio_path, self.segment_length_spinbox.value(), self)
        w.finished_result.connect(self._on_transcription_finished)
        w.failed.connect(self._on_worker_failed)
        self._start_worker(w, "Transcribing audio in background...")

    @Slot(list, list, float)
    def _on_transcription_finished(self, raw_words: list, peaks: list, duration: float):
        self.raw_asr_words = raw_words
        self.timeline_widget.set_waveform(peaks, duration)
        self.log_display.appendPlainText(f"ASR finished: {len(raw_words)} timed words extracted.")
        if not raw_words:
            QMessageBox.warning(self, "No Speech", "Transcription returned no timed words.")
            self.status_bar.showMessage("Ready — No speech detected.")
            return
        # Launch alignment asynchronously right after cleanup
        QTimer.singleShot(0, self._reapply_structuring_or_alignment)

    @Slot()
    def _reapply_structuring_or_alignment(self):
        if not self.raw_asr_words:
            return
        if self.active_worker and self.active_worker.isRunning():
            return
        self._handle_stop()

        use_ref = self.use_lyrics_checkbox.isChecked() and bool(self.lyrics_input.toPlainText().strip())
        msg = "Aligning reference lyrics in background..." if use_ref else "Segmenting ASR words in background..."
        self.log_display.appendPlainText(msg)

        w = AlignmentWorker(
            raw_words=self.raw_asr_words,
            use_ref=use_ref,
            ref_text=self.lyrics_input.toPlainText(),
            strip_tags=self.strip_tags_checkbox.isChecked(),
            max_chars=self.max_chars_spinbox.value(),
            max_pause=self.max_pause_spinbox.value(),
            max_dur=self.max_duration_spinbox.value(),
            parent=self,
        )
        w.finished_data.connect(self._on_alignment_finished)
        w.failed.connect(self._on_worker_failed)
        self._start_worker(w, msg)

    @Slot(list)
    def _on_alignment_finished(self, structured_data: list):
        self.timed_text_data = structured_data
        self._display_timed_text()
        anom = sum(1 for x in structured_data if x.get("anomaly"))
        ready_msg = f"Ready — {len(structured_data)} lines timed ({anom} flagged issues)."
        self.log_display.appendPlainText(ready_msg)
        self.status_bar.showMessage(ready_msg)

    @Slot()
    def _run_second_pass_flagged(self):
        if not self.timed_text_data or not self.current_audio_path:
            return
        if self.active_worker and self.active_worker.isRunning():
            return
        self._handle_stop()
        self.log_display.appendPlainText("Running 2nd-pass trimmed audio ASR on flagged windows...")
        w = SecondPassWorker(self.current_audio_path, self.timed_text_data, self)
        w.finished_pass.connect(self._on_second_pass_finished)
        w.failed.connect(self._on_worker_failed)
        self._start_worker(w, "Running 2nd-pass trimmed re-transcription...")

    @Slot(list, dict)
    def _on_second_pass_finished(self, updated_data: list, stats: dict):
        self.timed_text_data = updated_data
        self._display_timed_text()
        anom = sum(1 for x in updated_data if x.get("anomaly"))
        msg = (
            f"Ready — 2nd Pass checked {stats['windows_checked']} window(s), "
            f"improved {stats['windows_improved']}. Remaining issues: {anom}."
        )
        self.log_display.appendPlainText(msg)
        self.status_bar.showMessage(msg)

    @Slot(object)
    def _on_worker_failed(self, err_info):
        exc, tb = err_info
        self.log_display.appendPlainText(f"ERROR:\n{tb}")
        QMessageBox.critical(self, "Processing Error", str(exc))
        self.status_bar.showMessage("Ready — Error occurred.")

    # --- Export SRT & LRC ---

    def _suggest_output_path(self, ext: str) -> str:
        if self.current_audio_path:
            base = Path(self.current_audio_path).with_suffix(ext)
        elif self.file_path_lineedit.text():
            base = Path(self.file_path_lineedit.text()).with_suffix(ext)
        else:
            last_dir = self.settings.value("last_file_dir", str(Path.home()), type=str)
            base = Path(last_dir) / f"subtitles{ext}"
        return str(base)

    @Slot()
    def _save_srt_file(self):
        if not self.timed_text_data or not MODEL_AVAILABLE:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save YouTube-Ready SRT", self._suggest_output_path(".srt"), "SRT Files (*.srt);;All Files (*)"
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".srt"):
            file_path += ".srt"
        try:
            using_ref = self.use_lyrics_checkbox.isChecked() and bool(self.lyrics_input.toPlainText().strip())
            model.save_timed_text_as_srt(
                self.timed_text_data,
                file_path,
                max_chars=90 if using_ref else self.max_chars_spinbox.value(),
                tolerance=30 if using_ref else 15,
                max_pause_sec=self.max_pause_spinbox.value(),
                max_duration_sec=self.max_duration_spinbox.value(),
                include_word_tags=False,
            )
            self.status_bar.showMessage(f"Ready — Saved {Path(file_path).name}")
            self.log_display.appendPlainText(f"Saved SRT: {file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    @Slot()
    def _save_lrc_file(self, enhanced: bool = False):
        if not self.timed_text_data or not MODEL_AVAILABLE:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Enhanced LRC" if enhanced else "Export Standard LRC",
            self._suggest_output_path(".lrc"),
            "LRC Lyrics (*.lrc);;All Files (*)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".lrc"):
            file_path += ".lrc"
        try:
            title = Path(self.current_audio_path).stem if self.current_audio_path else Path(file_path).stem
            model.save_timed_text_as_lrc(self.timed_text_data, file_path, title=title, enhanced=enhanced)
            self.status_bar.showMessage(f"Ready — Exported {Path(file_path).name}")
            self.log_display.appendPlainText(f"Exported LRC ({'Enhanced' if enhanced else 'Standard'}): {file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    # --- Display, Anomaly Styling & Timeline Sync ---

    def _display_timed_text(self):
        self._clear_position_maps()
        self.text_display.clear()
        if not self.timed_text_data:
            self.timeline_widget.set_data([])
            self._update_ui_state()
            return

        builder = []
        pos = 0
        for s_idx, sentence in enumerate(self.timed_text_data):
            s_text = sentence.get("text", "").strip()
            words = sentence.get("words", [])
            if not s_text and not words:
                continue
            s_start = pos
            if words:
                for w_idx, w in enumerate(words):
                    w_txt = w.get("text", "").strip()
                    if not w_txt:
                        continue
                    if w_idx > 0:
                        builder.append(" ")
                        pos += 1
                    w_start = pos
                    for k_idx in range(len(w_txt)):
                        self._text_pos_maps["Character"][(s_idx, w_idx, k_idx)] = (pos, pos + 1)
                        builder.append(w_txt[k_idx])
                        pos += 1
                    self._text_pos_maps["Word"][(s_idx, w_idx, -1)] = (w_start, pos)
            else:
                w_start = pos
                for k_idx, ch in enumerate(s_text):
                    self._text_pos_maps["Character"][(s_idx, -1, k_idx)] = (pos, pos + 1)
                    builder.append(ch)
                    pos += 1
                self._text_pos_maps["Word"][(s_idx, -1, -1)] = (w_start, pos)

            self._text_pos_maps["Sentence"][(s_idx, -1, -1)] = (s_start, pos)
            if s_idx < len(self.timed_text_data) - 1:
                builder.append("\n")
                pos += 1

        self._is_programmatic_cursor_move = True
        try:
            self.text_display.setPlainText("".join(builder))
            self._apply_anomaly_highlights()
            cursor = self.text_display.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.Start)
            self.text_display.setTextCursor(cursor)
        finally:
            self._is_programmatic_cursor_move = False

        self.timeline_widget.set_data(self.timed_text_data)
        self._previous_highlight_range = (0, 0)
        self.current_sim_index = 0
        if self._get_flat_timed_units():
            self._update_current_unit_highlight()
        self._update_ui_state()

    def _apply_anomaly_highlights(self):
        """Colors anomalous lines in QTextEdit via ExtraSelections (doesn't clobber active playback format)."""
        extra = []
        for s_idx, item in enumerate(self.timed_text_data or []):
            anom = item.get("anomaly")
            if not anom:
                continue
            rng = self._text_pos_maps["Sentence"].get((s_idx, -1, -1))
            if not rng:
                continue
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(ANOMALY_FAST_COLOR if anom == "too_fast" else ANOMALY_SLOW_COLOR)
            cur = self.text_display.textCursor()
            cur.setPosition(rng[0])
            cur.setPosition(rng[1], QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = cur
            extra.append(sel)
        self.text_display.setExtraSelections(extra)

    @Slot()
    def _jump_to_next_issue(self):
        if not self.timed_text_data:
            return
        cur_s = self._current_sentence_index()
        total = len(self.timed_text_data)
        for offset in range(1, total + 1):
            idx = (cur_s + offset) % total
            if self.timed_text_data[idx].get("anomaly"):
                self._select_sentence_index(idx, seek_audio=True)
                return

    @Slot(int)
    def _on_timeline_block_selected(self, s_idx: int):
        self._select_sentence_index(s_idx, seek_audio=True)

    @Slot(int)
    def _on_timeline_timing_changed(self, s_idx: int):
        self._apply_anomaly_highlights()
        self._update_ui_state()
        if 0 <= s_idx < len(self.timed_text_data):
            item = self.timed_text_data[s_idx]
            self.status_bar.showMessage(
                f"Line #{s_idx + 1}: {item['start_time']:.2f}s --> {item['end_time']:.2f}s "
                f"({item.get('cps', 0):.1f} cps)"
            )

    @Slot()
    def _play_selected_block(self):
        if not self.timed_text_data or not self.current_audio_path:
            return
        s_idx = self._current_sentence_index()
        if not (0 <= s_idx < len(self.timed_text_data)):
            return
        item = self.timed_text_data[s_idx]
        if self.simulation_timer.isActive():
            self.simulation_timer.stop()
        if self.media_player.source().toLocalFile() != self.current_audio_path or self.media_player.source().isEmpty():
            self.media_player.setSource(QUrl.fromLocalFile(self.current_audio_path))
        self.snippet_stop_ms = int(float(item["end_time"]) * 1000)
        self.media_player.setPosition(int(float(item["start_time"]) * 1000))
        self._ignore_playback_updates = False
        self.media_player.play()

    def _current_sentence_index(self) -> int:
        flat = self._get_flat_timed_units()
        if flat and 0 <= self.current_sim_index < len(flat):
            return flat[self.current_sim_index]["source_sentence_index"]
        return max(0, self.timeline_widget.selected_idx)

    def _select_sentence_index(self, s_idx: int, seek_audio: bool = False):
        flat = self._get_flat_timed_units()
        for u in flat:
            if u["source_sentence_index"] == s_idx:
                self.current_sim_index = u["flat_index"]
                self._update_current_unit_highlight()
                self.timeline_widget.set_selected_index(s_idx, center_view=True)
                t_sec = u["start_time"]
                self.timeline_widget.set_playhead(t_sec, follow=False)
                if seek_audio and self.current_audio_path:
                    if self.media_player.source().isEmpty():
                        self.media_player.setSource(QUrl.fromLocalFile(self.current_audio_path))
                    self.media_player.setPosition(int(t_sec * 1000))
                break

    @Slot(str)
    def _on_highlight_level_changed(self, _level: str):
        if self.timed_text_data:
            self._handle_stop()
            self.current_sim_index = 0
            if self._get_flat_timed_units():
                self._update_current_unit_highlight()
        self._update_ui_state()

    def _get_current_level_pos_map(self):
        return self._text_pos_maps.get(self.highlight_level_combo.currentText(), {})

    def _get_flat_timed_units(self):
        level = self.highlight_level_combo.currentText()
        flat = []
        if not self.timed_text_data:
            return flat
        idx = 0
        for i, s in enumerate(self.timed_text_data):
            s_start = float(s.get("start_time", 0.0))
            s_end = max(s_start + 0.01, float(s.get("end_time", s_start + 0.01)))
            if level == "Sentence":
                if s.get("text", "").strip():
                    flat.append({
                        "start_time": s_start, "end_time": s_end,
                        "source_sentence_index": i, "source_word_index": -1, "source_char_index": -1,
                        "flat_index": idx,
                    })
                    idx += 1
            else:
                words = s.get("words", [])
                if not words and s.get("text", "").strip() and level == "Word":
                    flat.append({
                        "start_time": s_start, "end_time": s_end,
                        "source_sentence_index": i, "source_word_index": -1, "source_char_index": -1,
                        "flat_index": idx,
                    })
                    idx += 1
                else:
                    for j, w in enumerate(words):
                        w_txt = w.get("text", "").strip()
                        if not w_txt:
                            continue
                        ws = float(w.get("start_time", s_start))
                        we = max(ws + 0.01, float(w.get("end_time", ws + 0.05)))
                        if level == "Word":
                            flat.append({
                                "start_time": ws, "end_time": we,
                                "source_sentence_index": i, "source_word_index": j, "source_char_index": -1,
                                "flat_index": idx,
                            })
                            idx += 1
                        else:
                            c_dur = (we - ws) / len(w_txt)
                            for k in range(len(w_txt)):
                                cs = ws + k * c_dur
                                flat.append({
                                    "start_time": cs, "end_time": cs + c_dur,
                                    "source_sentence_index": i, "source_word_index": j, "source_char_index": k,
                                    "flat_index": idx,
                                })
                                idx += 1
        return flat

    def _clear_highlight_range(self, start_pos: int, end_pos: int):
        doc_len = len(self.text_display.document().toPlainText())
        start_pos = max(0, min(start_pos, doc_len))
        end_pos = max(0, min(end_pos, doc_len))
        if start_pos >= end_pos:
            return
        cursor = self.text_display.textCursor()
        cursor.setPosition(start_pos)
        cursor.setPosition(end_pos, QTextCursor.MoveMode.KeepAnchor)
        cursor.mergeCharFormat(self.default_format)

    def _clear_highlight(self):
        self._clear_highlight_range(0, len(self.text_display.document().toPlainText()))
        self._previous_highlight_range = (0, 0)

    def _update_current_unit_highlight(self):
        flat_units = self._get_flat_timed_units()
        pos_map = self._get_current_level_pos_map()
        if not flat_units or not (0 <= self.current_sim_index < len(flat_units)):
            self._clear_highlight()
            return

        self._clear_highlight_range(*self._previous_highlight_range)
        unit = flat_units[self.current_sim_index]
        level = self.highlight_level_combo.currentText()
        if level == "Sentence":
            key = (unit["source_sentence_index"], -1, -1)
        elif level == "Word":
            key = (unit["source_sentence_index"], unit["source_word_index"], -1)
        else:
            key = (unit["source_sentence_index"], unit["source_word_index"], unit["source_char_index"])

        if key in pos_map:
            s_pos, e_pos = pos_map[key]
            self._is_programmatic_cursor_move = True
            try:
                cursor = self.text_display.textCursor()
                cursor.setPosition(s_pos)
                cursor.setPosition(e_pos, QTextCursor.MoveMode.KeepAnchor)
                cursor.mergeCharFormat(self.highlight_format)

                vis = self.text_display.textCursor()
                vis.setPosition(s_pos)
                self.text_display.setTextCursor(vis)
                self.text_display.ensureCursorVisible()
            finally:
                self._is_programmatic_cursor_move = False
            self._previous_highlight_range = (s_pos, e_pos)
            self.timeline_widget.set_selected_index(unit["source_sentence_index"], center_view=False)

    @Slot()
    def _handle_play(self):
        if not self.timed_text_data or not self.current_audio_path:
            return
        self.snippet_stop_ms = None
        if self.simulation_timer.isActive():
            self.simulation_timer.stop()
        if self.media_player.source().toLocalFile() != self.current_audio_path or self.media_player.source().isEmpty():
            self.media_player.setSource(QUrl.fromLocalFile(self.current_audio_path))

        state = self.media_player.playbackState()
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.media_player.pause()
        elif state == QMediaPlayer.PlaybackState.PausedState:
            self._ignore_playback_updates = False
            self.media_player.play()
        else:
            flat_units = self._get_flat_timed_units()
            start_sec = flat_units[self.current_sim_index]["start_time"] if (flat_units and self.current_sim_index < len(flat_units)) else 0.0
            self.media_player.setPosition(int(start_sec * 1000))
            self._ignore_playback_updates = False
            self.media_player.play()
            self._update_current_unit_highlight()
        self._update_ui_state()

    @Slot()
    def _handle_play_section(self):
        flat_units = self._get_flat_timed_units()
        if not flat_units:
            return
        self.snippet_stop_ms = None
        if self.media_player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self._ignore_playback_updates = True
            self.media_player.stop()

        if self.simulation_timer.isActive():
            self.simulation_timer.stop()
            self.status_bar.showMessage("Simulation paused.")
        else:
            if not (0 <= self.current_sim_index < len(flat_units)):
                self.current_sim_index = 0
            self.sim_start_time_real = time.time()
            self.sim_start_time_data = flat_units[self.current_sim_index]["start_time"]
            self._update_current_unit_highlight()
            self.simulation_timer.start(DEFAULT_HIGHLIGHT_DURATION_MS)
        self._update_ui_state()

    @Slot()
    def _handle_stop(self):
        self.snippet_stop_ms = None
        self._ignore_playback_updates = True
        if self.media_player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.media_player.stop()
        if self.simulation_timer.isActive():
            self.simulation_timer.stop()
        self._clear_highlight()
        self._update_ui_state()

    @Slot()
    def _update_highlight_from_timer(self):
        flat_units = self._get_flat_timed_units()
        if not flat_units:
            self._handle_stop()
            return
        sim_time = self.sim_start_time_data + (time.time() - self.sim_start_time_real) * self.simulation_speed_multiplier
        self.timeline_widget.set_playhead(sim_time, follow=self.follow_playhead_cb.isChecked())
        if sim_time >= flat_units[-1]["end_time"]:
            self._handle_stop()
            self.status_bar.showMessage("Ready — Simulation finished.")
            return

        idx = self.current_sim_index
        while idx < len(flat_units) - 1 and sim_time >= flat_units[idx]["end_time"]:
            idx += 1
        while idx > 0 and sim_time < flat_units[idx]["start_time"]:
            idx -= 1
        if idx != self.current_sim_index:
            self.current_sim_index = idx
            self._update_current_unit_highlight()

        self.status_bar.showMessage(f"Sim: {sim_time:.2f}s | Unit {self.current_sim_index + 1}/{len(flat_units)}")

    @Slot(int)
    def _update_highlight_from_playback(self, position_ms: int):
        if self._ignore_playback_updates or self.media_player.playbackState() == QMediaPlayer.PlaybackState.StoppedState:
            return
        if self.snippet_stop_ms is not None and position_ms >= self.snippet_stop_ms:
            self.snippet_stop_ms = None
            self.media_player.pause()
            return

        cur_t = position_ms / 1000.0
        self.timeline_widget.set_playhead(cur_t, follow=self.follow_playhead_cb.isChecked())

        flat_units = self._get_flat_timed_units()
        if not flat_units:
            return
        idx = max(0, min(self.current_sim_index, len(flat_units) - 1))
        while idx < len(flat_units) - 1 and cur_t >= flat_units[idx]["end_time"]:
            idx += 1
        while idx > 0 and cur_t < flat_units[idx]["start_time"]:
            idx -= 1
        if idx != self.current_sim_index:
            self.current_sim_index = idx
            self._update_current_unit_highlight()

        self.status_bar.showMessage(f"Audio: {cur_t:.2f}s | Unit {self.current_sim_index + 1}/{len(flat_units)}")

    @Slot(float)
    def _update_sim_speed(self, value: float):
        if self.simulation_timer.isActive():
            elapsed = time.time() - self.sim_start_time_real
            self.sim_start_time_data += elapsed * self.simulation_speed_multiplier
            self.sim_start_time_real = time.time()
        self.simulation_speed_multiplier = value

    @Slot()
    def _navigate_unit(self, direction: int):
        flat_units = self._get_flat_timed_units()
        if not flat_units:
            return
        self._handle_stop()
        self.current_sim_index = max(0, min(self.current_sim_index + direction, len(flat_units) - 1))
        self._update_current_unit_highlight()
        t_sec = flat_units[self.current_sim_index]["start_time"]
        self.timeline_widget.set_selected_index(flat_units[self.current_sim_index]["source_sentence_index"], center_view=True)
        self.timeline_widget.set_playhead(t_sec, follow=False)
        if self.current_audio_path and not self.media_player.source().isEmpty():
            self.media_player.setPosition(int(t_sec * 1000))
        self.status_bar.showMessage(f"Unit {self.current_sim_index + 1}/{len(flat_units)} ({t_sec:.2f}s)")

    @Slot()
    def _on_text_selection_changed(self):
        if self._is_programmatic_cursor_move or not self.timed_text_data:
            return
        cursor = self.text_display.textCursor()
        target_pos = cursor.selectionStart() if cursor.hasSelection() else cursor.position()
        pos_map = self._get_current_level_pos_map()
        flat_units = self._get_flat_timed_units()
        if not pos_map or not flat_units:
            return

        level = self.highlight_level_combo.currentText()
        found_key = next((k for k, (s, e) in pos_map.items() if s <= target_pos <= e), None)
        if found_key is None:
            return

        for u in flat_units:
            if level == "Sentence":
                u_key = (u["source_sentence_index"], -1, -1)
            elif level == "Word":
                u_key = (u["source_sentence_index"], u["source_word_index"], -1)
            else:
                u_key = (u["source_sentence_index"], u["source_word_index"], u["source_char_index"])
            if u_key == found_key:
                self.current_sim_index = u["flat_index"]
                self._update_current_unit_highlight()
                self.timeline_widget.set_selected_index(u["source_sentence_index"], center_view=True)
                t_sec = u["start_time"]
                self.timeline_widget.set_playhead(t_sec, follow=False)
                if self.current_audio_path:
                    if self.media_player.source().isEmpty():
                        self.media_player.setSource(QUrl.fromLocalFile(self.current_audio_path))
                    self.snippet_stop_ms = None
                    self.media_player.setPosition(int(t_sec * 1000))
                    if self.simulation_timer.isActive():
                        self.simulation_timer.stop()
                    self._ignore_playback_updates = False
                    self.media_player.play()
                break

    @Slot(QMediaPlayer.PlaybackState)
    def _media_player_state_changed(self, state: QMediaPlayer.PlaybackState):
        if state == QMediaPlayer.PlaybackState.StoppedState:
            if self.simulation_timer.isActive():
                self.simulation_timer.stop()
            self._clear_highlight()
        self._update_ui_state()

    def _show_settings_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Settings")
        layout = QFormLayout(dialog)

        style_combo = QComboBox()
        styles = QStyleFactory.keys()
        style_combo.addItems(styles)
        cur_style = QApplication.instance().style().objectName()
        if cur_style in styles:
            style_combo.setCurrentText(cur_style)
        layout.addRow("Application Style:", style_combo)

        theme_combo = QComboBox()
        theme_combo.addItems(["Auto", "Light", "Dark"])
        scheme = QApplication.instance().styleHints().colorScheme()
        theme_combo.setCurrentIndex(1 if scheme == Qt.ColorScheme.Light else 2 if scheme == Qt.ColorScheme.Dark else 0)
        layout.addRow("Color Scheme:", theme_combo)

        font_spin = QSpinBox()
        font_spin.setRange(8, 24)
        font_spin.setValue(self.text_display.font().pointSize())
        layout.addRow("Font Size:", font_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings.setValue("style", style_combo.currentText())
            self.settings.setValue("colorScheme", theme_combo.currentIndex())
            self.settings.setValue("fontSize", font_spin.value())
            self._apply_current_style_and_theme()
            font = self.font()
            font.setPointSize(font_spin.value())
            self.setFont(font)
            self.text_display.setFont(font)
            self.lyrics_input.setFont(font)
            self.log_display.setFont(font)

    def _apply_current_style_and_theme(self):
        app = QApplication.instance()
        if not app:
            return
        style_name = self.settings.value("style", "Fusion", type=str)
        if style_name in QStyleFactory.keys():
            app.setStyle(QStyleFactory.create(style_name))
        idx = self.settings.value("colorScheme", 0, type=int)
        scheme = Qt.ColorScheme.Light if idx == 1 else Qt.ColorScheme.Dark if idx == 2 else Qt.ColorScheme.Unknown
        app.styleHints().setColorScheme(scheme)
        app.setStyleSheet("")

    def _load_settings(self):
        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)
        font_size = self.settings.value("fontSize", DEFAULT_FONT_SIZE, type=int)
        font = self.font()
        font.setPointSize(font_size)
        self.setFont(font)
        self.text_display.setFont(font)
        self.lyrics_input.setFont(font)
        self.log_display.setFont(font)

    def closeEvent(self, event):
        self._handle_stop()
        for w in (self.active_worker, self.wave_worker):
            if w and w.isRunning():
                w.wait(2000)
        self.settings.setValue("geometry", self.saveGeometry())
        event.accept()


if __name__ == "__main__":
    if "--test" in sys.argv:
        try:
            idx = sys.argv.index("--test")
            level = int(sys.argv[idx + 1])
        except (ValueError, IndexError):
            print("Usage: python main.py --test LEVEL", file=sys.stderr)
            sys.exit(1)
        if MODEL_AVAILABLE:
            model.run_model_tests(level)
        sys.exit(1)

    if not MODEL_AVAILABLE:
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setApplicationName(SETTINGS_APP)
    app.setOrganizationName(SETTINGS_ORG)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())