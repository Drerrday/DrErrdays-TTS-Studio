"""Local, pitch-guided RVC v2 inference. All signals at the boundary are 48 kHz mono."""
from pathlib import Path
from math import gcd
import json
import numpy as np
from scipy.signal import resample_poly

RATE = 48000


def resample(audio, source, target):
    factor = gcd(source, target)
    return resample_poly(audio, target // factor, source // factor).astype(np.float32)


def pitch_track(audio, semitones):
    # 40 ms centered frames with 10 ms hops, normalized autocorrelation.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(audio, (240, 240)),640)[::160]
    x = windows - windows.mean(axis=1,keepdims=True)
    corr = np.fft.irfft(abs(np.fft.rfft(x,1280))**2,1280)[:,:321]
    energy = np.pad(np.cumsum(x*x,axis=1),((0,0),(1,0)))
    lags = np.arange(321)
    corr *= 2 / np.maximum(energy[:,640-lags]+energy[:,640:]-energy[:,lags],1e-8)
    peaks = (corr[:,1:-1]>corr[:,:-2]) & (corr[:,1:-1]>=corr[:,2:])
    candidates = np.where(peaks[:,19:],corr[:,20:-1],0)
    threshold = np.maximum(.52,.90*candidates.max(axis=1,keepdims=True))
    lag = (candidates>=threshold).argmax(axis=1)+20
    rows = np.arange(len(lag))
    a,b,c = (corr[rows,lag+i] for i in (-1,0,1))
    lag = lag + np.clip(.5*(c-a)/np.maximum(2*b-a-c,1e-6),-.5,.5)
    voiced = (candidates.max(axis=1)>=.52)&(energy[:,-1]>.001)
    hz = np.where(voiced,16000/lag*2**(semitones/12),0).astype('float32')
    low,high = np.log1p(np.array([50,1100])/700)
    coarse = np.clip(np.rint(1+254*(np.log1p(hz/700)-low)/(high-low)),1,255)
    return coarse.astype('int64')[None],hz[None]


def read_model(filename):
    path = Path(filename)
    if path.suffix.lower() != '.json' or path.stat().st_size>65536:
        raise ValueError('Choose a small JSON voice manifest.')
    spec = json.loads(path.read_text('utf-8-sig'))
    if not isinstance(spec,dict) or spec.get('architecture')!='rvc-v2-f0':
        raise ValueError('Expected rvc-v2-f0.')
    for key in ('name','license','voice','encoder'):
        if not isinstance(spec.get(key),str) or not spec[key].strip():
            raise ValueError('Missing model field '+key)
    if spec.get('rate') not in (32000,40000,48000):
        raise ValueError('Expected 32000, 40000 or 48000 Hz.')
    for key in ('voice','encoder'):
        name = spec[key]
        if Path(name).name != name or not name.lower().endswith('.onnx'):
            raise ValueError('Use local .onnx filenames beside the JSON.')
        file = path.with_name(name)
        if not file.is_file() or not 0<file.stat().st_size<=2**30:
            raise ValueError(f'Missing, empty or oversized file: {name}')
        spec[key] = str(file)
    return spec


class RVC:
    def __init__(self, manifest):
        spec = read_model(manifest)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError('Run Start Speech Studio.cmd first. '+str(exc)) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        providers = ['CPUExecutionProvider']
        def session(key):
            graph = ort.InferenceSession(spec[key],options,providers=providers)
            graph.disable_fallback()
            return graph

        self.name,self.rate = spec['name'],int(spec['rate'])
        self.encoder = session('encoder')
        self.voice = session('voice')
        enc = self.encoder.get_inputs()
        if len(enc)!=1 or len(enc[0].shape) not in (2,3) or enc[0].type!='tensor(float)':
            raise ValueError('Expected one float32 waveform input.')
        self.source = enc[0]
        self.long_context = self.source.shape[-1] == 32000
        self.inputs = {i.name:i for i in self.voice.get_inputs()}
        names = set(self.inputs)
        if names-{'rnd'} == {'feats','p_len','pitch','pitchf','sid'}:
            self.features,self.length,self.speaker = 'feats','p_len','sid'
        elif names-{'rnd'} == {'phone','phone_lengths','pitch','pitchf','ds'}:
            self.features,self.length,self.speaker = 'phone','phone_lengths','ds'
        else:
            raise ValueError('Unsupported RVC inputs: '+str(sorted(names)))
        shape = self.inputs[self.features].shape
        if len(shape)!=3 or (isinstance(shape[-1],int) and shape[-1]!=768):
            raise ValueError('Expected RVC v2 with 768 feature channels.')
        self.rng = np.random.default_rng()

    def convert(self, x, semitones):
        audio = resample(x,RATE,16000)
        feed = audio[None] if len(self.source.shape)==2 else audio[None,None]
        features = self.encoder.run(None,{self.source.name:feed})[0]
        if features.ndim==3 and features.shape[1]==768:
            features = features.transpose(0,2,1)
        n = len(audio)//160
        if features.ndim!=3 or features.shape[0]!=1 or features.shape[2]!=768 or abs(2*features.shape[1]-n)>4:
            raise ValueError('Encoder must return 768 channels at 50 Hz.')
        features = np.repeat(features,2,axis=1)
        features = np.pad(features,((0,0),(0,max(0,n-features.shape[1])),(0,0)),mode='edge')[:,:n]
        coarse,hz = pitch_track(audio,semitones)
        args = {self.features:features,self.length:np.array([n],dtype='int64'),
                self.speaker:np.zeros(1,dtype='int64'),'pitch':coarse,'pitchf':hz}
        if 'rnd' in self.inputs:
            args['rnd'] = .6666667*self.rng.standard_normal((1,192,n),dtype=np.float32)
        for name,node in self.inputs.items():
            if node.type in ('tensor(float16)','tensor(float)'):
                args[name] = args[name].astype('float16' if '16' in node.type else 'float32')
        y = self.voice.run(None,args)[0].squeeze()
        if y.shape!=(n*self.rate//100,) or not np.isfinite(y).all():
            raise ValueError('Invalid voice output. Verify model sample rate and architecture.')
        return resample(y.astype('float32'),self.rate,RATE)
