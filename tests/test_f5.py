from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import wave

import numpy as np
import f5_local as f5
from speech import Studio


class LocalVoice(unittest.TestCase):
    def test_folder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'Missing'):
                f5.assets(root)
            model = root/f5.MODEL
            model.write_bytes(b'x')
            with wave.open(str(root/f5.REFERENCE),'wb') as audio:
                audio.setparams((1,2,24000,0,'NONE',''))
                audio.writeframes(bytes(240))
            with self.assertRaisesRegex(ValueError, 'download'):
                f5.assets(root)
            with model.open('wb') as stream:
                stream.truncate(674238192)
            self.assertEqual(f5.assets(root),(str(model),str(root/f5.REFERENCE)))

    def test_render(self):
        studio = Studio()
        key = ('Test','JARVIS',1.0,'local',0)
        stop = Event()
        with patch.object(f5,'generate',return_value=(24000,np.ones(2400,'f'))) as generate:
            result = studio.render(key,stop)
            self.assertEqual(len(result),4800)
            self.assertIs(studio.render(key,stop),result)
            generate.assert_called_once_with('local','Test',1.0,stop)
            self.assertIsNone(studio.tts)
            self.assertIsNone(studio.rvc)

    def test_import_once(self):
        from import_voice import import_voice
        with TemporaryDirectory() as directory:
            src = Path(directory)/'Desktop'/'JARVIS-F5'
            dst = Path(directory)/'models'/'JARVIS-F5'
            self.assertFalse(import_voice(src,dst))
            src.mkdir(parents=True)
            for name in (f5.MODEL,f5.REFERENCE,'infer.py'):
                (src/name).write_text('original')
            with patch('import_voice.assets',side_effect=lambda d: [d/f5.MODEL,d/f5.REFERENCE]):
                self.assertTrue(import_voice(src,dst))
                self.assertEqual({p.name for p in dst.iterdir()},{f5.MODEL,f5.REFERENCE})
                (src/f5.MODEL).write_text('changed')
                self.assertTrue(import_voice(src,dst))
                self.assertEqual((dst/f5.MODEL).read_text(),'original')
