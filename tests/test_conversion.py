from unittest import TestCase, skipUnless
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np
from conversion import RVC, read_model, resample, pitch_track


class Conversion(TestCase):
    def test_pitch_and_resampling(self):
        x = np.sin(2*np.pi*200*np.arange(15360)/48000).astype('float32')
        audio = resample(x,48000,16000)
        self.assertEqual(len(audio),5120)
        for shift,expected in [(-12,100),(0,200),(12,400)]:
            bins,hz = pitch_track(audio,shift)
            self.assertEqual(bins.shape,(1,32))
            np.testing.assert_allclose(hz,expected,atol=1)
        self.assertFalse(pitch_track(audio*0,0)[1].any())

    def test_manifest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'voice.json'
            spec = json.loads((Path(__file__).parents[1]/'voice.example.json').read_text())
            for field,value in [('license',''),('license','own'),('voice','../voice.onnx'),
                                ('architecture','other')]:
                spec[field] = value
                path.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    read_model(path)

    @skipUnless(find_spec('onnx') and find_spec('onnxruntime'),'optional ONNX graph test')
    def test_onnx_runtime(self):
        # Generated contract fixtures only. Neither file contains trained voice weights.
        import onnx
        from onnx import helper as h, TensorProto as T
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def save(name,inputs,shape,nodes,constants):
                graph = h.make_graph(nodes,name,[h.make_tensor_value_info(*i) for i in inputs],
                    [h.make_tensor_value_info('output',T.FLOAT,shape)],constants)
                model = h.make_model(graph,opset_imports=[h.make_opsetid('',17)],ir_version=9)
                onnx.checker.check_model(model)
                onnx.save(model,root/name)
            save('contentvec.onnx',[('audio',T.FLOAT,[1,5120])],[1,16,768],
                 [h.make_node('ReduceMean',['audio'],['avg'],keepdims=0),
                  h.make_node('Expand',['avg','dims'],['output'])],
                 [h.make_tensor('dims',T.INT64,[3],[1,16,768])])
            save('assistant.onnx',[('feats',T.FLOAT,[1,32,768]),('p_len',T.INT64,[1]),
                ('pitch',T.INT64,[1,32]),('pitchf',T.FLOAT,[1,32]),('sid',T.INT64,[1])],
                [1,12800],[h.make_node('Tile',['pitchf','reps'],['output'])],
                [h.make_tensor('reps',T.INT64,[2],[1,400])])
            path = root/'voice.json'
            spec = json.loads((Path(__file__).parents[1]/'voice.example.json').read_text())
            spec['license'] = 'synthetic test'
            path.write_text(json.dumps(spec))
            model = RVC(path)
            x = np.sin(2*np.pi*200*np.arange(15360)/48000).astype('float32')
            self.assertAlmostEqual(float(np.median(model.convert(x,12))),400,delta=2)
            model.rate = 32000
            with self.assertRaises(ValueError):
                model.convert(x,0)
