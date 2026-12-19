import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import wave
from unittest import TestCase, mock, skipUnless
from importlib.util import find_spec
from threading import Event
import numpy as np
from speech import Studio, export, recolor, RATE
from studio import Window, QApplication, QFileDialog, Devices, route
SEND = 'CABLE Input (VB-Audio Virtual Cable)'
REC = 'CABLE Output (VB-Audio Virtual Cable)'
ROWS = [(1,'USB',1,0),(2,SEND,0,2),(3,REC,2,0),(4,'Phones',0,2)]


class SpeechTests(TestCase):
    def test_preview_is_local(self):
        dev = Devices(ROWS)
        self.assertEqual(route(dev,'preview','Phones'),4)
        self.assertEqual(route(dev,'send','Phones'),2)
        with self.assertRaises(ValueError):
            route(dev,'preview',dev.send)
        with self.assertRaises(ValueError):
            route(Devices(ROWS[:2]),'send','Phones')

    def test_cache_and_cancel(self):
        s = Studio()
        s.tts = mock.Mock()
        s.tts.create.return_value = np.ones(24000,'float32'),24000
        key = ('Hello','George',1.,'',0)
        y = s.render(key,Event())
        self.assertEqual(len(y),RATE)
        self.assertIs(y,s.render(key,Event()))
        s.tts.create.assert_called_once()
        stop = Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            s.render(key,stop)
        with self.assertRaises(ValueError):
            s.render(('',*key[1:]),Event())

    def test_optional_conversion(self):
        m = mock.Mock()
        m.convert.side_effect = lambda x,pitch:x
        y = np.random.default_rng(2).normal(size=144010).astype('float32')
        np.testing.assert_allclose(y,recolor(y,m,0,Event()),atol=1e-6)

    @skipUnless(find_spec('lameenc'),'optional MP3 dependency')
    def test_mp3(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sample.mp3'
            export(np.sin(np.arange(RATE)*.04),path)
            self.assertGreater(path.stat().st_size,20000)

    def test_save_without_devices(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder, mock.patch('studio.scan',return_value=[]):
            path = Path(folder)/'audio.wav'
            window = Window()
            try:
                window.sample()
                window.studio.tts = mock.Mock()
                window.studio.tts.create.return_value = np.ones(24000,'float32'),24000
                self.assertFalse(window.actions['send'].isEnabled())
                self.assertFalse(window.actions['preview'].isEnabled())
                with mock.patch.object(QFileDialog,'getSaveFileName',return_value=(str(path),'wav')):
                    window.actions['wav'].click()
                    window.job.result(timeout=5)
                    window.finish()
                with wave.open(str(path)) as f:
                    self.assertEqual((f.getframerate(),f.getnchannels(),f.getnframes()),(RATE,1,RATE))
            finally:
                window.close()

    def test_voice_groups_and_blends(self):
        from speech import GROUPS, VOICES, BLENDS, language, style
        self.assertEqual(len(VOICES),30)
        bank = mock.Mock()
        bank.get_voice_style.side_effect = lambda key: np.array([1. if key in ('bf_emma','af_bella') else 0.])
        for name in VOICES:
            self.assertEqual(language(name),'en-us' if name in GROUPS['US female']+GROUPS['US male'] else 'en-gb')
            if name in BLENDS:
                self.assertAlmostEqual(float(style(bank,name)[0]),BLENDS[name][2])
            else:
                self.assertEqual(style(bank,name),VOICES[name])

    def test_switching_accents_regenerates(self):
        s = Studio()
        s.tts = mock.Mock()
        s.tts.create.return_value = np.ones(2400,'float32'),24000
        for voice,code in [('Emma','en-gb'),('Bella','en-us'),('George','en-gb')]:
            s.render(('Hello',voice,1.,'',0),Event())
            self.assertEqual(s.tts.create.call_args.kwargs['lang'],code)
        self.assertEqual(s.tts.create.call_count,3)

    def test_voice_picker(self):
        app = QApplication.instance() or QApplication([])
        with mock.patch('studio.scan',return_value=[]):
            window = Window()
            try:
                window.category.setCurrentText('Female')
                for name,accent in [('Ember','American'),('Velvet','British')]:
                    window.voice.setCurrentIndex(window.voice.findData(name))
                    self.assertEqual(window.key()[1],name)
                    self.assertIn(accent,window.duration.text())
            finally:
                window.close()

    def test_titles_and_step_buttons(self):
        from PySide6.QtWidgets import QLabel
        app = QApplication.instance() or QApplication([])
        with mock.patch('studio.scan',return_value=[]):
            w = Window()
            try:
                self.assertEqual(w.windowTitle(),'DrErrdays TTS Studio')
                self.assertEqual(w.findChild(QLabel,'title').text(),w.windowTitle())
                up,down,higher,lower = [b for _,b in w.step_buttons]
                self.assertFalse(higher.isEnabled())
                up.click()
                self.assertEqual(w.speed.value(),1.05)
                down.click()
                self.assertEqual(w.speed.value(),1.)
                w.manifest = 'test.json'
                w.update_ui()
                higher.click()
                self.assertEqual(w.pitch.value(),1)
                lower.click()
                self.assertEqual(w.pitch.value(),0)
            finally:
                w.close()

    def test_categories_filter_and_retain_selections(self):
        from speech import GROUPS
        app = QApplication.instance() or QApplication([])
        with mock.patch('studio.scan',return_value=[]):
            w = Window()
            try:
                self.assertEqual(w.key()[1],'George')
                w.editor.setPlainText('Keep this line.')
                w.speed.setValue(.90)
                for category,choice,count in [('Male','Onyx',14),('Female','Ember',17)]:
                    w.category.setCurrentText(category)
                    self.assertEqual(w.voice.count(),count)
                    expected = [n for region in ('UK','US') for n in GROUPS[region+' '+category.lower()]]
                    if category == 'Male':
                        expected.append('JARVIS')
                        w.voice.setCurrentIndex(w.voice.findData('JARVIS'))
                        self.assertEqual(w.model.text(),'F5 folder…')
                        self.assertFalse(w.pitch.isEnabled())
                    self.assertEqual([w.voice.itemData(i) for i in range(count)],expected)
                    w.voice.setCurrentIndex(w.voice.findData(choice))
                for category,choice in [('Male','Onyx'),('Female','Ember')]:
                    w.category.setCurrentText(category)
                    self.assertEqual(w.key()[:3],('Keep this line.',choice,.90))
                    self.assertIn('American',w.duration.text())
            finally:
                w.close()
