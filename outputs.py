import json, os, re
from collections import Counter
from pathlib import Path
import sounddevice as sd

CONFIG = Path(os.getenv('LOCALAPPDATA', Path.home())) / 'JarvisVoice' / 'settings.json'


def settings(path=CONFIG):
    try:
        data = json.loads(path.read_text('utf8'))
        return {k:v for k,v in data.items() if isinstance(v,str)}
    except (OSError, ValueError, AttributeError):
        return {}


def scan(api=sd):
    hosts = api.query_hostapis()
    return [(i,d['name'],d['max_input_channels'],d['max_output_channels'])
            for i,d in enumerate(api.query_devices())
            if 'WASAPI' in hosts[d['hostapi']]['name']]


def cable(name, side):
    return bool(re.match(r'^(?:\d+- )?CABLE '+side+r'\s*\((?:\d+- )?VB-Audio Virtual Cable\)$',
                         name, re.I))


class Devices:
    def __init__(self, rows):
        def group(col):
            count = Counter(r[1] for r in rows if r[col])
            return {r[1]:r[0] for r in rows if r[col] and count[r[1]] == 1}
        inputs, self.outputs = group(2), group(3)
        self.inputs = inputs
        def one(group,side):
            names = [n for n in group if cable(n,side)]
            return names[0] if len(names)==1 else ''
        self.send = one(self.outputs,'Input')
        self.receive = one(inputs,'Output')
        self.paired = bool(self.send and self.receive)
        self.local = [n for n in self.outputs if not re.search(
            'cable|virtual|voicemeeter|loopback',n,re.I)]
