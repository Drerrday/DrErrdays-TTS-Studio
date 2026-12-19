"""JARVIS speech studio. Playback and file export are separate actions."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QPainter, QPen, QShortcut, QKeySequence, QDesktopServices
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QComboBox,
    QDoubleSpinBox, QSpinBox, QFileDialog, QPlainTextEdit, QVBoxLayout, QHBoxLayout,
    QMessageBox)
from outputs import Devices, scan, sd, settings
from speech import Studio, HOME, LIMIT, RATE, GROUPS, language, check, export
from conversion import read_model


def route(dev, action, headphones):
    if action=='preview' and headphones in dev.local:
        return dev.outputs[headphones]
    if action=='send' and dev.paired:
        return dev.outputs[dev.send]
    raise ValueError('Output unavailable. Check devices and rescan.')


def play(take,device,stop):
    count = min(2,sd.query_devices(device)['max_output_channels'])
    with sd.OutputStream(device=device,channels=count,samplerate=RATE,dtype='float32',
                         latency='low',extra_settings=sd.WasapiSettings(auto_convert=True)) as stream:
        for offset in range(0,len(take),960):
            if stop.is_set():
                stream.abort()
                raise InterruptedError('Playback stopped')
            block = take[offset:offset+960,None]
            stream.write(np.repeat(block,count,axis=1))


class Wave(QWidget):
    peaks = None

    def display(self,take):
        self.peaks = None if take is None else [np.max(abs(b)) for b in np.array_split(take,min(160,len(take)))]
        self.update()

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor('#09192a'))
        w,h = self.width(),self.height()//2
        values = self.peaks or [0]*160
        for i,v in enumerate(values):
            x = int((i+.5)*w/len(values))
            a = max(1,int(v*(h-4)))
            p.setPen(QPen(QColor('#4de2db' if self.peaks else '#2c536b'),2))
            p.drawLine(x,h-a,x,h+a)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('DrErrdays TTS Studio')
        self.resize(750,640)
        self.studio = Studio()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.last = None
        self.cancel = Event()
        self.manifest = ''
        from import_voice import LOCAL, assets
        self.f5_config = HOME/'f5-folder.txt'
        try:
            self.f5 = self.f5_config.read_text(encoding='utf8').strip()
        except (OSError, UnicodeError):
            self.f5 = ''
        try:
            assets(LOCAL)
        except (OSError,ValueError):
            pass
        else:
            self.f5 = str(LOCAL)
        self.setStyleSheet("""
        QWidget {background:#08121f;color:#e4f1fb;font:14px 'Segoe UI'}
        QLabel#title {font:bold 22px 'Segoe UI';color:#64ede2}
        QLabel#muted {color:#93b3ca;font:12px 'Segoe UI'}
        QPushButton,QPlainTextEdit,QComboBox,QSpinBox,QDoubleSpinBox {
        background:#102338;border:1px solid #254660;padding:8px;border-radius:6px}
        QPushButton[step="true"] {padding:0;background:#173951;color:#69f2e8;
            font:bold 14px 'Segoe UI Symbol';border-radius:4px}
        QPushButton[step="true"]:hover {background:#255570;border-color:#53dfd7}
        QPushButton[step="true"]:pressed {background:#326981}
        QPushButton[step="true"]:disabled {background:#102338;color:#7794a9}
        QPushButton:hover {border-color:#53dfd7}
        QPlainTextEdit {font:18px 'Segoe UI';padding:14px;selection-background-color:#245578}
        QPushButton#primary {background:#53ded4;color:#061927;font-weight:bold}
        QPushButton:disabled,QPushButton#primary:disabled {background:#101e30;color:#668096}
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(24,20,24,20)
        box.setSpacing(12)

        def row():
            r = QHBoxLayout()
            box.addLayout(r)
            return r

        def label(layout,text,style='muted'):
            w = QLabel(text)
            w.setObjectName(style)
            layout.addWidget(w)
            return w

        def button(layout,text,fn):
            w = QPushButton(text)
            w.clicked.connect(fn)
            layout.addWidget(w)
            return w

        def stepper(layout, field, name):
            field.setAccessibleName(name)
            field.setButtonSymbols(field.ButtonSymbols.NoButtons)
            field.setFixedHeight(46)
            group = QHBoxLayout()
            group.setSpacing(3)
            group.addWidget(field)
            arrows = QVBoxLayout()
            arrows.setSpacing(2)
            group.addLayout(arrows)
            layout.addLayout(group)
            for symbol,action,step in [('▲','Increase',field.stepUp),('▼','Decrease',field.stepDown)]:
                arrow = button(arrows,symbol,step)
                arrow.setProperty('step',True)
                arrow.setFixedSize(34,22)
                arrow.setAccessibleName(f'{action} {name}')
                arrow.setToolTip(arrow.accessibleName())
                arrow.setAutoRepeat(True)
                arrow.setEnabled(field.isEnabled())
                self.step_buttons.append((field,arrow))

        self.step_buttons = []
        head = row()
        label(head,self.windowTitle(),'title')
        head.addStretch()
        label(head,'LOCAL    •    48 kHz    •    MONO')
        line = row()
        label(line,'SCRIPT')
        self.example = button(line,'Try a sample',self.sample)
        line.addStretch()
        self.count = label(line,'')
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText('Type a message or paste your narration here…')
        self.editor.setMinimumHeight(110)
        box.addWidget(self.editor,1)
        controls = row()
        controls.setSpacing(8)
        label(controls,'Voice')
        self.category = QComboBox()
        self.category.setAccessibleName('Voice category')
        self.category.addItems(['Male','Female'])
        controls.addWidget(self.category)
        self.voice = QComboBox()
        self.voice.setAccessibleName('Voice and accent')
        self.voice.setMaxVisibleItems(18)
        self.voice.setMinimumContentsLength(13)
        self.voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        controls.addWidget(self.voice,1)
        self.last_voice = {}
        label(controls,'Speed')
        self.speed = QDoubleSpinBox()
        self.speed.setRange(.65,1.45)
        self.speed.setSingleStep(.05)
        self.speed.setValue(1.)
        self.speed.setSuffix(' ×')
        stepper(controls,self.speed,'speed')
        self.model = button(controls,'Add RVC voice…',self.choose)
        self.pitch = QSpinBox()
        self.pitch.setRange(-12,12)
        self.pitch.setSuffix(' st')
        self.pitch.setEnabled(False)
        stepper(controls,self.pitch,'pitch (semitones)')
        self.wave = Wave()
        self.wave.setFixedHeight(64)
        box.addWidget(self.wave)
        info = row()
        self.duration = label(info,'')
        info.addStretch()
        self.cable = label(info,'')
        line = row()
        label(line,'Preview on')
        self.headphones = QComboBox()
        self.headphones.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        line.addWidget(self.headphones,1)
        self.refresh = button(line,'Rescan',self.scan)
        self.stop = button(line,'Stop',self.cancel.set)
        self.actions = {}
        line = row()
        for key,title in [('preview','Preview  ·  Ctrl+Enter'),('send','Send to cable'),('wav','Save WAV'),('mp3','Save MP3')]:
            self.actions[key] = button(line,title,lambda _,k=key:self.start(k))
        self.actions['preview'].setObjectName('primary')
        self.actions['send'].setToolTip('Play through CABLE Input. Discord and OBS can hear this.')
        line = row()
        self.status = label(line,'Type a line to begin. Save works without an audio device.','normal')
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        line.setStretch(0,1)
        self.folder = button(line,'Show folder',self.show_folder)
        self.folder.hide()
        self.shortcut = QShortcut(QKeySequence('Ctrl+Return'),self)
        self.shortcut.activated.connect(self.actions['preview'].click)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.finish)
        self.timer.start(60)
        self.editor.textChanged.connect(self.update_ui)
        self.headphones.currentIndexChanged.connect(self.update_ui)
        self.category.currentTextChanged.connect(self.populate_voices)
        self.voice.currentIndexChanged.connect(self.voice_changed)
        self.speed.valueChanged.connect(self.update_ui)
        self.pitch.valueChanged.connect(self.update_ui)
        self.populate_voices()
        self.scan(initial=True)
        self.editor.setFocus()

    def populate_voices(self):
        category = self.category.currentText()
        with QSignalBlocker(self.voice):
            self.voice.clear()
            for region in ('UK','US'):
                for name in GROUPS[f'{region} {category.lower()}']:
                    self.voice.addItem(f'{name}  ·  {region}',name)
            if category == 'Male':
                self.voice.addItem('JARVIS  ·  UK (F5)','JARVIS')
            saved = self.last_voice.get(category)
            if saved:
                self.voice.setCurrentIndex(self.voice.findData(saved))
        self.voice_changed()

    def voice_changed(self):
        self.last_voice[self.category.currentText()] = self.voice.currentData()
        self.update_ui()

    def scan(self,checked=False,initial=False):
        selected = self.headphones.currentData() or settings().get('monitor','')
        try:
            if not initial:
                if sd._initialized:
                    sd._terminate()
                sd._initialize()
            self.devices = Devices(scan())
        except Exception as exc:
            self.devices = Devices([])
            self.status.setText(str(exc))
        self.headphones.clear()
        self.headphones.addItem('Choose headphones','')
        for n in self.devices.local:
            self.headphones.addItem(n,n)
        self.headphones.setCurrentIndex(max(0,self.headphones.findData(selected)))
        self.cable.setText('VB-CABLE connected' if self.devices.paired else 'VB-CABLE unavailable')
        self.update_ui()

    def sample(self):
        if not self.editor.toPlainText().strip():
            self.editor.setPlainText('Good evening, sir. All systems are online and ready for your instructions.')

    def choose(self):
        if self.voice.currentData() == 'JARVIS':
            from f5_local import assets
            folder = QFileDialog.getExistingDirectory(self,'Select JARVIS-F5',
                        self.f5 or str(Path.home()/'Desktop'/'JARVIS-F5'))
            if folder:
                try:
                    assets(folder)
                    self.f5_config.parent.mkdir(parents=True,exist_ok=True)
                    self.f5_config.write_text(folder,encoding='utf8')
                    self.f5 = folder
                    self.update_ui()
                except (OSError,ValueError) as exc:
                    QMessageBox.warning(self,'F5 folder',str(exc))
            return
        if self.manifest:
            self.manifest = ''
        else:
            suggested = HOME/'models'/'jarvis-test'/'voice.json'
            name,_ = QFileDialog.getOpenFileName(self,'Local voice',str(suggested),'Voice manifest (*.json)')
            if not name:
                return
            try:
                spec = read_model(name)
            except Exception as exc:
                self.status.setText(str(exc))
                return
            if QMessageBox.question(self,'Optional voice conversion',
                f"{spec['name']}\n{spec['license']}\n\nThis adds processing time. Do you trust these files and have permission for your intended use?",
                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
            self.manifest = name
        self.model.setText('Remove RVC voice' if self.manifest else 'Add RVC voice…')
        self.model.setToolTip(self.manifest)
        self.update_ui()

    def key(self):
        if self.voice.currentData() == 'JARVIS':
            return (self.editor.toPlainText().strip(),'JARVIS',self.speed.value(),self.f5,0)
        return (self.editor.toPlainText().strip(),self.voice.currentData(),self.speed.value(),self.manifest,self.pitch.value() if self.manifest else 0)

    def update_ui(self):
        idle = self.job is None
        text = self.key()[0]
        ready = idle and 0<len(text)<=LIMIT
        self.count.setText(f'{len(text):,} / {LIMIT:,}')
        self.example.setEnabled(idle and not text)
        for w in (self.editor,self.headphones,self.refresh,self.category,self.voice,self.speed,self.model):
            w.setEnabled(idle)
        f5 = self.voice.currentData() == 'JARVIS'
        self.model.setText('F5 folder…' if f5 else 'Remove RVC voice' if self.manifest else 'Add RVC voice…')
        self.model.setToolTip(self.f5 if f5 else self.manifest)
        self.pitch.setEnabled(idle and not f5 and bool(self.manifest))
        for field,arrow in self.step_buttons:
            arrow.setEnabled(field.isEnabled())
        self.stop.setEnabled(not idle)
        for k,b in self.actions.items():
            b.setEnabled(ready and (k!='send' or self.devices.paired) and
                          (k!='preview' or bool(self.headphones.currentData())))
        take = self.studio.cached if self.key()==self.studio.key else None
        self.wave.display(take)
        if f5:
            self.duration.setText('Synthetic UK • CUDA • Personal use only' if self.f5 else 'Select F5 folder… to set up JARVIS')
            return
        accent = 'American' if language(self.voice.currentData())=='en-us' else 'British'
        self.duration.setText(f'{len(take)/RATE:.2f} seconds   •   Ready' if take is not None else
                              'Shorten the script' if len(text)>LIMIT else f'{accent} English   •   CPU')

    def start(self,action):
        if self.job or not self.actions[action].isEnabled():
            return
        target = None
        if action in ('wav','mp3'):
            suggested = (self.last.parent if self.last else Path.home())/('JARVIS.'+action)
            name,_ = QFileDialog.getSaveFileName(self,'Save speech',str(suggested),
                                                 f'{action.upper()} audio (*.{action})')
            if not name:
                return
            target = Path(name)
            if target.suffix.lower()!='.'+action:
                target = Path(name+'.'+action)
                if target.exists() and QMessageBox.question(self,'Replace file?',str(target))!=QMessageBox.Yes:
                    return
        self.cancel.clear()
        self.status.setText('Preparing speech locally…' if self.key()!=self.studio.key else 'Using the last take…')
        self.job = self.pool.submit(self.perform,self.key(),action,target,self.headphones.currentData())
        self.update_ui()

    def perform(self,key,action,target,headphones):
        audio = self.studio.render(key,self.cancel)
        check(self.cancel)
        if target:
            export(audio,target)
            return 'Saved '+target.name,target
        device = route(self.devices,action,headphones)
        play(audio,device,self.cancel)
        return ('Preview finished' if action=='preview' else 'Played to CABLE Input'),None

    def finish(self):
        if not self.job or not self.job.done():
            return
        job,self.job = self.job,None
        try:
            message,path = job.result()
            if path:
                self.last = path
                self.folder.show()
            self.status.setText(message)
        except Exception as exc:
            self.status.setText(str(exc)[:280] or 'Speech failed. Try another line.')
        self.update_ui()

    def show_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last.parent)))

    def closeEvent(self,event):
        self.cancel.set()
        self.pool.shutdown(wait=False,cancel_futures=True)
        event.accept()


if __name__=='__main__':
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
