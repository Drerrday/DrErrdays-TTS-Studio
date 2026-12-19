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

    def test_short_phrase_retry(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as directory:
            ref = str(Path(directory)/'ref.wav')
            with wave.open(ref,'wb') as audio:
                audio.setparams((1,2,24000,0,'NONE',''))
                audio.writeframes(bytes(360000))
            engine = Mock()
            engine.infer.side_effect = [(np.zeros(10),24000,None),(np.ones(10),24000,None)]
            data,rate = f5.synthesize(engine,ref,'Low Prayer',1)
            self.assertEqual(rate,24000)
            self.assertTrue(data.all())
            self.assertGreater(engine.infer.call_args.kwargs['fix_duration'],8.5)
            self.assertEqual(engine.infer.call_args.kwargs['gen_text'],'Low Prayer.')
            engine.infer.side_effect = None
            engine.infer.return_value = (np.ones(10),24000,None)
            for line in ('Sir, your minion is dying', 'Sir, your minion is dying.'):
                f5.synthesize(engine,ref,line,1)
                args = engine.infer.call_args.kwargs
                self.assertEqual(args['gen_text'],'Sir, your minion is dying.')
                self.assertGreaterEqual(args['fix_duration'],7.5+2.4)

    def test_bad_audio(self):
        from unittest.mock import Mock
        for data,reason in [(None,'empty'),(np.array([np.nan]),'invalid'),(np.zeros(4),'silence')]:
            engine = Mock()
            engine.infer.return_value = (data,24000,None)
            with self.assertRaisesRegex(ValueError,reason):
                f5.synthesize(engine,'ref.wav','A longer test sentence. A longer test sentence. A longer test sentence. A longer test sentence. ',1)
