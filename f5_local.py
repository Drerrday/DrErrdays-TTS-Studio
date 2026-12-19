"""Isolated local F5 synthesis for Speech Studio."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT/'.f5-env'/'Scripts'/'python.exe'
MODEL = 'jarvis-f5tts-v1-ft-u0800.safetensors'
REFERENCE = 'jarvis_ref_synthetic.wav'
# Exact synthetic clip transcript from praharshbhatt/jarvis-f5-tts.
TRANSCRIPT = ('Good evening, sir. All systems are online, and the workshop is ready for you. '
              'Shall I prepare a cup of tea while you review the overnight reports?')


def assets(folder):
    if not folder:
        raise ValueError('Click F5 folder… and select JARVIS-F5.')
    root = Path(folder).resolve()
    def locate(name, sub):
        for path in (root/name, root/sub/name):
            if path.is_file():
                return path
        raise ValueError(f'Missing {name} in {root}')
    model = locate(MODEL, 'checkpoints')
    ref = locate(REFERENCE, 'reference')
    if model.stat().st_size != 674238192:
        raise ValueError(f'Check the download of {MODEL}. Expected 674,238,192 bytes.')
    try:
        with wave.open(str(ref)) as audio:
            if audio.getframerate()!=24000 or audio.getnchannels()!=1 or not audio.getnframes():
                raise ValueError('Select the original mono 24 kHz reference WAV.')
    except (wave.Error, EOFError) as exc:
        raise ValueError('Download the original reference WAV again.') from exc
    return str(model), str(ref)


def generate(folder, text, speed, stop):
    from scipy.io import wavfile
    model, ref = assets(folder)
    if not PYTHON.exists():
        raise ValueError('Run Install F5.cmd in the Speech Studio folder first.')
    with TemporaryDirectory() as tmp:
        request = Path(tmp)/'request.json'
        output = Path(tmp)/'speech.wav'
        request.write_text(json.dumps([model, ref, text, speed]), encoding='utf8')
        with (Path(tmp)/'errors.txt').open('w+b') as log:
            proc = subprocess.Popen([str(PYTHON), '-I', __file__, str(request), str(output)],
                                    cwd=ROOT, stderr=log, stdout=log)
            try:
                while proc.poll() is None:
                    if stop.wait(.1):
                        raise InterruptedError('Stopped')
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                log.seek(0)
                lines = log.read().decode(errors='replace').strip().splitlines()
                raise RuntimeError('F5 failed. ' + (lines[-1][:350] if lines else 'Run Install F5.cmd again.'))
        return wavfile.read(output)


def synthesize(engine, ref, text, speed):
    import numpy as np
    text = text.strip()
    short = len(text.encode('utf8')) <= 80
    if short and text[-1:].isalnum():
        text += '.'
    for seed in (0, 1):
        options = {}
        if short:
            # F5's fixed duration includes the reference clip itself.
            with wave.open(ref) as clip:
                seconds = clip.getnframes() / clip.getframerate()
            options['fix_duration'] = seconds + (
                max(.85, len(text)/13, len(text.split())*.34) + .14*text.count(',')
            )/speed + .35 + seed*.25
        samples, rate, _ = engine.infer(ref_file=ref, ref_text=TRANSCRIPT,
                                        gen_text=text, speed=speed, seed=seed, **options)
        if samples is None or not np.size(samples):
            reason = 'empty audio'
        elif not np.isfinite(samples).all():
            reason = 'invalid numeric samples'
        elif np.max(np.abs(samples)) < 1e-5:
            reason = 'silence'
        else:
            return samples, rate
    raise ValueError(f'F5 returned {reason} twice. Test a full sentence at 1.00x.')


if __name__ == '__main__':
    import os
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import soundfile
    from huggingface_hub import try_to_load_from_cache
    from f5_tts.api import F5TTS
    model, ref, text, speed = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check your NVIDIA driver and run Install F5.cmd.')
    vocos = ROOT/'models'/'Vocos'
    files = ('config.yaml','pytorch_model.bin')
    if not all((vocos/name).is_file() for name in files):
        cached = try_to_load_from_cache('charactr/vocos-mel-24khz', files[0])
        if not isinstance(cached,str) or not Path(cached).with_name(files[1]).is_file():
            raise RuntimeError('Vocos missing. Put config.yaml and pytorch_model.bin in models/Vocos.')
        vocos = Path(cached).parent
    engine = F5TTS(model='F5TTS_v1_Base', ckpt_file=model, use_ema=False, device='cuda',
                   vocoder_local_path=str(vocos))
    engine.ema_model.float()
    samples, rate = synthesize(engine, ref, text, speed)
    soundfile.write(sys.argv[2], samples, rate, subtype='FLOAT')
