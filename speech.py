"""Offline text rendering and file export. No microphone capture."""
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from urllib.request import urlopen
import hashlib
import os
import shutil
import wave

import numpy as np
from conversion import RATE, RVC, resample

HOME = Path(os.getenv('LOCALAPPDATA', Path.home())) / 'JarvisVoice'
ASSETS = HOME / 'kokoro-v1'
BASE = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
FILES = {
    'kokoro-v1.0.int8.onnx':'6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb',
    'voices-v1.0.bin':'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d',
}
GROUPS = {
    'UK male': ('George','Fable','Daniel','Lewis'),
    'US male': ('Adam','Echo','Eric','Fenrir','Liam','Michael','Onyx','Puck','Santa'),
    'UK female': ('Velvet','Emma','Isabella','Alice','Lily'),
    'US female': ('Ember','Bella','Heart','Nicole','Sarah','Sky','Nova','Jessica',
                  'Kore','Alloy','Aoede','River'),
}
BLENDS = {
    'Velvet': ('bf_emma','bf_isabella',.60),
    'Ember': ('af_bella','af_nicole',.65),
}
VOICES = {}
for group,names in GROUPS.items():
    prefix = {'UK male':'bm_', 'US male':'am_', 'UK female':'bf_', 'US female':'af_'}[group]
    for name in names:
        VOICES[name] = prefix+name.lower() if name not in BLENDS else BLENDS[name][0]


def language(name):
    return 'en-us' if VOICES[name].startswith('a') else 'en-gb'


def style(tts,name):
    if name not in BLENDS:
        return VOICES[name]
    a,b,ratio = BLENDS[name]
    return tts.get_voice_style(a)*ratio + tts.get_voice_style(b)*(1-ratio)



LIMIT = 2000


def valid(path,digest):
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()==digest


def install(folder=ASSETS):
    folder.mkdir(parents=True,exist_ok=True)
    for file,digest in FILES.items():
        target = folder/file
        if valid(target,digest):
            continue
        print('Downloading',file,flush=True)
        with TemporaryDirectory(dir=folder) as temp:
            part = Path(temp)/file
            with urlopen(BASE+file,timeout=120) as src, part.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            if not valid(part,digest):
                raise ValueError('Checksum mismatch for '+file)
            part.replace(target)


def check(stop):
    if stop.is_set():
        raise InterruptedError('Stopped')


def recolor(samples, model, pitch, stop):
    # Two-second encoder input, with guard audio on both sides of every join.
    step, guard, overlap = 72000, 12000, 1440
    padded = np.pad(samples,(guard,2*RATE))
    result = np.empty_like(samples)
    fade = np.linspace(0,1,overlap,dtype='float32')
    for pos in range(0,len(samples),step):
        check(stop)
        y = model.convert(padded[pos:pos+2*RATE],pitch)
        end = min(len(samples),pos+step+overlap)
        block = y[guard:guard+end-pos].copy()
        if pos:
            size = min(overlap,len(block))
            block[:size] = result[pos:pos+size]*(1-fade[:size])+block[:size]*fade[:size]
        result[pos:end] = block
    return result


class Studio:
    def __init__(self,folder=ASSETS):
        self.folder = folder
        self.tts = self.rvc = self.path = None
        self.cached = self.key = None

    def render(self, key, stop):
        check(stop)
        if key==self.key:
            return self.cached
        text,voice,speed,manifest,pitch = key
        if not text.strip() or len(text)>LIMIT or not any(c.isalnum() for c in text):
            raise ValueError('Enter up to 2,000 characters including letters or numbers.')
        if voice == 'JARVIS':
            from f5_local import generate
            self.rvc = self.path = None
            rate,data = generate(manifest,text,speed,stop)
            take = resample(data,rate,RATE)
        else:
            if self.tts is None:
                from kokoro_onnx import Kokoro
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(os.cpu_count() or 2,4)
                opts.add_session_config_entry('session.intra_op.allow_spinning','0')
                net,bank = [str(self.folder/file) for file in FILES]
                session = ort.InferenceSession(net,opts,providers=['CPUExecutionProvider'])
                self.tts = Kokoro.from_session(session,bank)
            selected = style(self.tts,voice)
            pieces = []
            for line in text.splitlines():
                check(stop)
                if not any(c.isalnum() for c in line):
                    continue
                if pieces:
                    pieces.append(np.zeros(RATE//4,dtype='float32'))
                data,rate = self.tts.create(line.strip(),voice=selected,speed=speed,lang=language(voice))
                pieces.append(resample(data,rate,RATE))
            check(stop)
            take = np.concatenate(pieces)
            if manifest:
                if self.path!=manifest:
                    self.rvc = RVC(manifest)
                    self.path = manifest
                if not self.rvc.long_context:
                    raise ValueError('Choose the repaired 32,000-sample RVC encoder manifest.')
                take = recolor(take,self.rvc,pitch,stop)
        check(stop)
        if not take.size or not np.isfinite(take).all() or np.max(np.abs(take))<1e-5:
            raise ValueError('No usable speech generated. Try another line.')
        take *= min(3.,.89/np.max(np.abs(take)))
        self.cached = np.ascontiguousarray(take,dtype='float32')
        self.key = key
        return self.cached


def export(take,path):
    path = Path(path)
    pcm = np.rint(np.clip(take,-1,1)*32767).astype('<i2').tobytes()
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        if path.suffix.lower()=='.wav':
            with wave.open(str(tmp),'wb') as dest:
                dest.setparams((1,2,RATE,0,'NONE','not compressed'))
                dest.writeframes(pcm)
        elif path.suffix.lower()=='.mp3':
            import lameenc
            enc = lameenc.Encoder()
            enc.set_in_sample_rate(RATE)
            enc.set_channels(1)
            enc.set_bit_rate(192)
            enc.set_quality(2)
            tmp.write_bytes(enc.encode(pcm)+enc.flush())
        else:
            raise ValueError('Select WAV or MP3.')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__=='__main__':
    install()
