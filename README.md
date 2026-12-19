# JARVIS Speech Studio v1.1 preview for Windows

**Extract the ZIP to a new folder. Double-click Start Speech Studio.cmd.** Python 3.11 x64 with the Windows py launcher is required. On first use it installs a separate .tts-env and downloads about 115 MiB of checksum-verified Kokoro voice assets plus dependencies. Keep the console open. Subsequent launches use the local cache. No NVIDIA driver, microphone, virtual cable or account is needed to generate and save speech.

1. Type up to 2,000 characters or click Try a sample. Each new line adds a short pause. Choose Male or Female, then pick a voice in the adjacent dropdown. UK and US indicate accent. Each category remembers your last choice while the window stays open.
2. Select your headset and press Ctrl+Enter to preview. Check the output name before playback. Only Send to cable writes to the standard paired CABLE Input. Select CABLE Output in Discord or OBS. Rescan after changing devices.
3. Save WAV creates 48 kHz 16-bit mono PCM suitable for editing. Save MP3 creates a 192 kbps mono copy. Both open a file picker. Show folder opens the last save location. Saving works without preview and never plays the audio. With settings unchanged the same generated take is reused. Normal MP3 encoder padding may add a few milliseconds.
4. Optional Add RVC voice lets you select an authorized local voice.json using a 32,000-sample encoder. Speech is generated on CPU, then converted in overlapping windows before playback or export. Pitch applies to this stage only. Allow extra time. This does not guarantee a specific speaker identity or rights to publish that voice. Check voice permissions before sharing a video.
5. Stop interrupts playback and cancels generation between inference calls. A single running inference may take time to return. The script and latest audio are held in memory. Save before closing. No text is sent to a synthesis service.

### Voice previews

Open the Voice Samples folder to compare the same line at 0.95× speed. These are local Kokoro renders with no RVC processing. For a slower delivery try Velvet (60% Emma and 40% Isabella) or Ember (65% Bella and 35% Nicole) at 0.90–0.95×. Choose Remove RVC voice if a previous conversion model is still active.

**Male (13)** — George, Fable, Daniel and Lewis use British English. Adam, Echo, Eric, Fenrir, Liam, Michael, Onyx, Puck and Santa use American English.

**Female (17)** — The British options are Velvet, Emma, Isabella, Alice and Lily. The American options are Ember, Bella, Heart, Nicole, Sarah, Sky, Nova, Jessica, Kore, Alloy, Aoede and River. The pronunciation engine follows the selected accent.

## Optional local voice

Use Add RVC voice to open your existing voice.json. If preparing a new manifest, copy voice.example.json alongside your trusted ONNX files. Enter their filenames, the actual sample rate and authorization details. Use a pitch-guided RVC v2 voice with speaker 0 and a 16 kHz encoder that takes 32,000 samples and returns 768 features per frame at 50 Hz. Models stay local.

## Troubleshooting

Use Start Speech Studio.cmd from the extracted directory. A first-run connection to PyPI and GitHub is needed. A failed download can be retried by launching again. Install the Microsoft Visual C++ 2015–2022 x64 runtime if a native module cannot load. If Preview is grey, choose your headset. If Send to cable is grey, enable both standard VB-CABLE endpoints and rescan. Save WAV and Save MP3 work independently. To troubleshoot optional conversion, remove RVC voice and try George at 1.00× first.

## Testing

Run `.tts-env\Scripts\python.exe -m unittest discover -s tests` after installation. The optional synthetic graph test requires the onnx package.

## Optional synthetic JARVIS voice for Windows NVIDIA GPUs

1. Leave JARVIS-F5 on your Windows Desktop with the original checkpoint and WAV.
2. Run **Start Speech Studio.cmd**. The launcher copies the two files into models/JARVIS-F5 once and installs the optional GPU environment when the model is present. Allow several GB. Keep the original folder as a backup.
3. Select **Male → JARVIS · UK (F5)**. If automatic import fails, run **Install F5.cmd** and use **F5 folder…** to select the source folder. A valid project copy takes priority on restart.

4. Start at 1.0× and preview a short sentence. F5 runs offline with the cached Vocos vocoder or local config.yaml and pytorch_model.bin from charactr/vocos-mel-24khz in models/Vocos. Each new take loads F5 into GPU memory. Preview, cable playback and WAV/MP3 export reuse the most recent unchanged take. RVC and pitch are bypassed for this voice.

Use only with authorized local files. The [JARVIS-style model by praharshbhatt](https://huggingface.co/praharshbhatt/jarvis-f5-tts) uses [F5-TTS](https://github.com/SWivid/F5-TTS) and is gated for personal noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The reference transcript comes from its model card. Follow the publisher's terms, credit the creators and label audio as synthetic. No impersonation, misleading use or commercial videos. Model files are excluded from this project.
