# Local Voice Assistant

A voice assistant that runs **entirely on your own Windows PC**: no cloud APIs, no data leaving the machine.

**Speech → faster-whisper → Ollama (local LLM) → Piper TTS → speaker**

The point of this project isn't the chatbot. It's the engineering around it:

- **A measured latency budget.** Every turn is broken down into speech-to-text, LLM time to first token, sentence assembly and TTS, then logged and plotted.
- **Streaming everywhere.** The assistant starts speaking after the first sentence, while the model is still generating the rest.
- **Graceful degradation.** Every stage has a timeout and a defined, spoken fallback. The failure modes are analysed in an [FMEA](docs/FMEA.md) and each one has a test.
- **Replay mode.** Recorded utterances can be fed back through the pipeline for repeatable debugging and benchmarking.

## Architecture

```mermaid
flowchart LR
    MIC[Microphone] --> VAD[Silero VAD<br/>end-of-speech detection]
    VAD --> STT[faster-whisper<br/>speech-to-text]
    STT --> LLM[Ollama<br/>streaming tokens]
    LLM --> SPLIT[Sentence splitter]
    SPLIT -->|sentence 1, 2, ...| TTS[Piper TTS]
    TTS --> SPK[Speaker]
    TTS -.->|on failure| SAPI[Windows SAPI voice]
    LLM -.->|timeouts| FB[Spoken fallback phrases]
    STT & LLM & TTS & SPK --> LOG[(latency.csv)]
```

Three threads run concurrently: the main thread reads tokens and splits them into sentences, a TTS thread synthesises each sentence as it arrives, and a playback thread plays clips in order. Sentence *n + 1* is synthesised while sentence *n* is playing.

| Stage | Library | Notes |
|---|---|---|
| Voice activity detection | Silero VAD (ONNX model bundled with faster-whisper) | No PyTorch needed. Custom streaming wrapper keeps model state between 32 ms frames |
| Speech-to-text | faster-whisper (`base.en` default) | NVIDIA GPU if available, automatic CPU fallback |
| Language model | Ollama (`llama3.2:3b` default) | Streaming, seeded, history-limited |
| Text-to-speech | Piper (`en_GB-alba-medium`) | Windows SAPI voice as fallback |

The diagram above is the voice path only. The full set, including the iPad link, the vision pipeline, the grounding check and the timing points, is in [docs/architecture.md](docs/architecture.md).

## Documentation

| Document | What it holds |
| --- | --- |
| [docs/DECISION_HISTORY.md](docs/DECISION_HISTORY.md) | How the project developed: each revision, the decision behind it and the measured result |
| [docs/architecture.md](docs/architecture.md) | System context, function-to-tool mapping, voice, iPad link, vision, grounding and timing diagrams |
| [docs/requirements/stakeholder-requirements.md](docs/requirements/stakeholder-requirements.md) | 39 stakeholder requirements and 6 design constraints, with status against 0.3.1 |
| [docs/requirements/system-requirements.md](docs/requirements/system-requirements.md) | 75 system requirements traced to their stakeholder parents |
| [docs/FMEA.md](docs/FMEA.md) | Failure modes and effects analysis with risk priority numbers |
| [docs/perf/README.md](docs/perf/README.md) | Latency baseline and results by version |

## Quick start (Windows)

**Prerequisites:** [Python 3.10–3.13 (64-bit)](https://www.python.org/downloads/) and [Ollama for Windows](https://ollama.com/download).

```powershell
git clone https://github.com/aag92000/local-voice-assistant.git
cd local-voice-assistant
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

The setup script creates a virtual environment, installs everything, downloads the Piper voice into `voices/` and pulls the Ollama model. The first run also downloads the Whisper model (about 145 MB for `base.en`) automatically.

## Usage

| Command | What it does |
|---|---|
| `python -m voice_assistant --text` | Type questions: tests Ollama + TTS without the mic |
| `python -m voice_assistant` | Talk to it (say "goodbye" or press Ctrl+C to stop) |
| `python -m voice_assistant --save-audio` | Also save each utterance to recordings/ for replay |
| `python -m voice_assistant --replay recordings` | Feed saved WAVs through the pipeline |
| `python -m voice_assistant --replay recordings --mute --model qwen2.5:3b` | Silent benchmark run |
| `python -m voice_assistant --list-devices` | Pick a mic / speaker, then set them in config.yaml |
| `python -m voice_assistant --serve` | Use an iPad as mic + speaker (see below) |
| `python -m voice_assistant --watch` | Webcam commentary (see Phase 5 below) |

Each turn prints its latency budget:

```
[turn 3] STT    210 ms | LLM TTFT    380 ms | TTS first audio    140 ms | END-TO-END    890 ms | 42.5 tok/s
```

The timings start when the assistant *decides* you have finished speaking. It waits for `vad.min_silence_ms` of silence first (2 s by default, so a pause mid-question does not cut you off), so the time from your last word to the reply is that wait plus END-TO-END.

Plot the results:

```powershell
python scripts/plot_latency.py --out docs/latency_budget.png
```

This prints P50 / P95 per configuration and saves a stacked bar chart per turn.

## iPad as the microphone and speaker (Phase 4)

The iPad becomes a thin voice front end: Safari captures your voice and plays the answers, while Whisper, Ollama and Piper keep running on the PC. Nothing leaves your home network.

```mermaid
flowchart LR
    subgraph iPad [iPad Safari]
      MIC2[Mic 48 kHz] --> RS[AudioWorklet<br/>resample to 16 kHz]
      PLAY[Ordered clip playback]
    end
    subgraph PC [Windows PC]
      WS[FastAPI WebSocket] --> VAD2[Silero VAD] --> PIPE[Whisper → Ollama → Piper]
    end
    RS -- "PCM frames (wss://)" --> WS
    PIPE -- "WAV per sentence + text" --> PLAY
    PLAY -- "started / ended acks" --> WS
```

**Start the server on the PC** (the install line is only needed once, and is already included in `setup_windows.ps1`)

```powershell
python -m pip install -e ".[server]"
python -m voice_assistant --serve
```

It prints the address to open, for example `https://192.168.1.23:8443`. The first time, Windows Firewall asks whether Python may communicate on networks: allow **Private networks**, and make sure your Wi-Fi is set to Private in Windows settings.

**Open it on the iPad**

1. Join the same Wi-Fi network and open the printed `https://` address in **Safari**.
2. Safari warns *"This Connection Is Not Private"*, because the server made its own certificate. Tap **Show Details → visit this website → Visit Website**.
3. Tap the circle and allow microphone access. Then just talk. Tap the circle again to pause the mic, or type in the box instead.
4. Optional: **Share → Add to Home Screen** for an app-like icon.

If Safari still refuses the microphone, give the iPad a certificate it trusts:
- **mkcert:** run `mkcert -install` and then `mkcert -cert-file certs/cert.pem -key-file certs/key.pem <pc-ip> localhost` on the PC. Copy mkcert's `rootCA.pem` to the iPad, install it, and enable it under *Settings → General → About → Certificate Trust Settings*.
- **Tailscale:** install it on both devices, then `tailscale serve` gives the PC a real HTTPS address.

**Design notes**
- **Half duplex:** the iPad only streams microphone audio while the PC is listening and nothing is playing, so the assistant never hears itself.
- **No gaps between sentences:** the PC sends each sentence as soon as it's synthesised, and the iPad queues and plays clips in order.
- **Measured network cost:** the iPad pings every 5 s and the round-trip time is logged with each turn (`net_rtt_ms`, mode `ipad`). "Playback started" is taken from the iPad's own acknowledgement, so end-to-end latency includes the trip back over Wi-Fi. It is late by about half a round trip, while the uplink of your last words is not included, so the two roughly offset.
- **Reconnects:** if the Wi-Fi drops, the page reconnects automatically. A new connection takes over any old one immediately, so a dead socket can't lock the iPad out. A second tab or device takes over the conversation and the first one stops retrying.

## Webcam vision (Phase 5)

The camera adds a second input: **webcam → object detection → language-model reasoning**. It is set up for a CPU-only PC: the smallest YOLO26 model, a capped frame rate, and reasoning by the same small text model, which receives a plain description of the scene and never the image itself.

```mermaid
flowchart LR
    CAM[Webcam / video file<br/>OpenCV, newest frame only] --> YOLO[YOLO26n + tracker<br/>Ultralytics, CPU]
    YOLO --> SUM[Scene summary<br/>counts + left/centre/right]
    SUM --> CHG[Change detector<br/>2 s debounce, 4 s cooldown]
    CHG -->|watch mode| TPL[Template comment]
    TPL --> TTS
    SUM -->|--vision: context for each question| LLM[Ollama]
    LLM --> TTS[Piper → speaker]
    YOLO --> WIN[Camera window on the PC<br/>boxes + class names]
```

**Camera window.** Whenever vision is running, a window on the PC shows the latest frame with a box and label (class, confidence, tracking number) for each detection. This works with the webcam and with the iPad camera. Green boxes are objects the assistant counts; grey boxes are detections below the confidence needed to count. The bar at the top shows the counts, YOLO time and frame rate, and says when detection is slowed while the assistant answers. Press `q` in the window (or close it) to hide it; detection carries on. Add `--no-show`, or set `vision.show_window: false` in `config.yaml`, to run without it.

**Install once**

```powershell
python -m pip install -e ".[vision]"
```

The first run downloads `yolo26n.pt` (about 5 MB) automatically.

**Use it**

| Command | What it does |
|---|---|
| `python -m voice_assistant --watch` | Speaks when something changes in view |
| `python -m voice_assistant --watch --no-show` | Same, without the camera window |
| `python -m voice_assistant --vision --text` | Type "what do you see?" |
| `python -m voice_assistant --vision` | Ask by voice |
| `python -m voice_assistant --vision --serve` | Ask from the iPad; the PC webcam watches |
| `python -m voice_assistant --serve --vision --camera ipad` | The iPad is the camera too: ask "what do you see?" from the iPad |
| `python -m voice_assistant --serve --watch --camera ipad` | The iPad is microphone, speaker **and** camera, and speaks when the scene changes |
| `python -m voice_assistant --watch --camera desk.mp4` | Replay a recorded video instead of the webcam |

**The iPad as the camera**

With `--camera ipad`, the iPad page also opens the iPad's camera (the back camera by default). It shows a small preview with **Camera off** and **Flip camera** buttons, and sends 4 frames a second to the PC as JPEGs (640 px wide, about 30–70 KB each) over the same secure connection as the audio. All detection and reasoning still runs on the PC, so the iPad only needs to stay on the page. Stand it somewhere with a view of the room.

```mermaid
flowchart LR
    subgraph iPad [iPad Safari]
      CAMI[Camera] --> JPG[Canvas → JPEG<br/>4 fps, 640 px]
      SPK[Speaker]
    end
    subgraph PC [Windows PC]
      RFS[Newest-frame buffer] --> Y[YOLO26n] --> EV[Change detector] --> N[Narrator model] --> P[Piper]
    end
    JPG -- "wss://" --> RFS
    P -- "spoken comment" --> SPK
```

How it behaves:
- **It never talks over you.** If the scene changes while you're mid-sentence, the comment waits until your question has been answered.
- **Slow Wi-Fi drops frames instead of queuing them.** If the connection backs up, the page skips frames, so the PC always works on a recent picture.
- **Backgrounding is handled.** Safari pauses the camera when you switch apps. The PC notices the view has gone stale and stops describing it, and the page restarts the camera when you come back.
- **Same camera rules as the microphone.** Safari only allows the camera on an `https://` page it trusts, so see the certificate notes in the iPad section above.

Settings are in `config.yaml` under `vision:`: `ipad_fps`, `ipad_width`, `ipad_jpeg_quality` and `ipad_facing` (`environment` = back camera, `user` = front camera).

**Observability: where the time goes**

| # | Metric | Measured from → to | Where to see it |
|---|---|---|---|
| 1 | **Frame → YOLO** (`frame_to_yolo_ms`) | Frame captured on the iPad → YOLO starts on it, split into **uplink** (Wi-Fi trip) and **wait** (JPEG decode + detector busy) | Live panel on the page, `/metrics`, console every 30 s, `vision_latency.csv` |
| 2 | **YOLO time** (`yolo_ms`) | Inference on the latest frame, plus median and 95th percentile over the last 120 frames | Same as above |
| 3 | **Camera context → answer** | How old the camera view was when used (`context_age_ms`); context ready → model's first token (`context_to_first_token_ms`) and → full reply (`context_to_reply_ms`) | Page latency panel, console per turn, `latency.csv` |
| 4 | **Answer → on screen** | First sentence ready → shown (`text_display_ms`); model finished → whole reply shown (`reply_display_ms`); end of your question → first words shown (`e2e_text_ms`) | Same as above |

The iPad's clock isn't the PC's clock, so the page estimates the offset between them from its pings, using the one with the shortest round trip, the same idea as NTP. Each frame carries its capture time, and each block of text is acknowledged with the time it was drawn. Both are converted to PC time with that offset, so the Wi-Fi and display times are measured rather than guessed. On the PC console, text is shown the moment each sentence is ready, so `text_display_ms` there is close to zero.

Live JSON while `--serve` is running: `https://localhost:8443/metrics`.

**Keeping answers to what the camera actually saw**

The model only receives a list of detected objects, so anything else it mentions is invented. Three layers stop that:
1. **Prompt rules:** for comments and camera questions, only the listed objects and counts may be mentioned; nothing YOLO can't detect (doors, walls, furniture); and no actions or poses, since the detector can't see them. A worked example shows how to say "I can't tell".
2. **Temperature 0** (`vision.llm_temperature`) for every model call that involves the camera.
3. **A check before anything is shown or spoken** (`grounding.py`): each sentence's object words must be detected COCO classes (synonyms such as "someone" → person are understood) in the right number. If not, the model is asked once more, told what it got wrong. If the retry also fails, the assistant says the language model described things the camera didn't detect and asks you to try again. Questions not about the camera, such as "should I take an umbrella?", aren't checked.

Each retry or block is logged (`hallucination_retry`, `hallucination_blocked`), and `compare_runs.py` reports their rates per build.

**Measuring improvements**

Latency changes are tracked against a frozen baseline in [`docs/perf/`](docs/perf/README.md). Every log row records which build produced it, and `python scripts/compare_runs.py` shows each segment's median for every build against the baseline.

**Tune it for your CPU**

```
python scripts/bench_detector.py --sizes 320 480 640
```

To benchmark the language model's prompts (the 0.3.2 prompts against the current ones), with Ollama running:

```
python scripts/bench_prompts.py
```

It runs 15 fixed requests (scene comments, camera questions, general questions) per model and prompt version, writes `logs/bench_prompts.csv` and prints prompt tokens, time to first token and grounding failures. The default is `llama3.2:3b` with 2 repeats, about 8 minutes on a CPU-only PC; add `--models llama3.2:1b,llama3.2:3b` to compare both models.

This measures inference time at each image size. On a 2-core cloud CPU, YOLO26n took about 24 / 37 / 56 ms at 320 / 480 / 640. The default is 480, capped at 8 detections per second, so Whisper and Ollama still get CPU time. Use `vision.ignore_classes` to stop the assistant mentioning furniture.

**How it stays sensible**
- **The camera never lags.** A separate thread keeps only the newest frame, so a slow detector never works through a backlog and describes the room as it was seconds ago.
- **No flicker, no chatter.** An object being tracked stays counted while its confidence dips (it must reach 0.5 to be counted, but stays down to 0.3). It counts as gone only after 4 s out of sight. A change must hold for 2 s, comments come at most once every 4 s, and a change that simply reverses the previous one within 30 s (an object blinking out and back) isn't spoken. Changes that queue up while it's speaking are merged into one comment.
- **It cannot describe a view it doesn't have.** If the newest frame is older than 2 s, the model is told the camera is unavailable. It is also told never to invent objects that aren't in the list.
- **The camera view is not remembered.** It is given to the model fresh for each question and never stored in the conversation history, so old views can't contradict the current one.

Per-event latency (detection time and fps, debounce, LLM time to first token, TTS, end to end) is logged to `logs/vision_latency.csv`.

## Recognising the people in your home (0.4.0)

The camera can tell the people in your home apart: comments say "Dad appeared." instead of "A person appeared.", camera answers say "I can see Dad and one other person.", and the camera window shows each recognised person's name on their box.

**Add people from the iPad.** Open the assistant page on the iPad and tap **People**. Type a name, choose 5–20 photos of that person from the photo library (face clearly visible, ideally one person per photo, different days and lighting), and tap **Add photos**. The page reports how many photos were used; photos without a usable face are skipped. Repeat for each person. The first time, the PC downloads the two OpenCV face models (about 37 MB) into `models/`.

**Announcements.** When someone appears, the assistant waits up to 2 s (`faces.announce_wait_s`) for their face to be recognised, so it can say "Dad appeared." rather than "A person appeared." If the face is only recognised later (they were facing away at first), it says "Dad is here." once, and not again for the same person within 30 s.

**How it works.** When YOLO finds a person, OpenCV's YuNet looks for a face inside their box and OpenCV's SFace turns it into a fingerprint of 128 numbers, which is compared with the enrolled people. A name is given only if the match is close enough (`faces.match_threshold`) and clearly better than the next person (`faces.margin`); otherwise the person stays "not recognised", because a wrong name is worse than none. Each tracked person is checked when they appear, then every 2 s while unknown and every 10 s once named, at most two faces per frame, so recognition adds little to the camera loop. A face needs to be reasonably front-on and big enough: someone facing away, or far from the camera, stays unrecognised.

**Privacy.** Photos are never stored: the PC keeps only the fingerprints, in `faces/gallery.npz`, which (like `models/`) is excluded from git. Log files write "known person" instead of names (`faces.log_names: false`). To remove someone, tap **Delete** next to their name on the iPad, or run:

| Command | What it does |
|---|---|
| `python scripts/faces.py list` | Who is enrolled, and with how many photos |
| `python scripts/faces.py delete Dad` | Removes everything stored for that person |
| `python scripts/faces.py delete-all` | Removes all face data |
| `python scripts/faces.py add Dad C:\path\to\photos` | Adds every photo in a folder on the PC |

Ask everyone, or a parent for children, before adding them.

## Configuration

Everything is in [`config.yaml`](config.yaml): model choices, VAD sensitivity, every timeout, the system prompt and the fallback phrases. Version it alongside the code, because a config or prompt change can alter behaviour as much as a code change.

## Experiments to run (Phase 2)

Record a fixed set of 20–30 questions once with `--save-audio`, then replay the same set under each configuration:

| Experiment | Command-line variation | What to look for |
|---|---|---|
| Whisper size | `--stt-model tiny.en / base.en / small.en` | STT ms vs transcription accuracy |
| LLM choice | `--model llama3.2:1b / llama3.2:3b / qwen2.5:3b / phi4-mini` | TTFT, tokens/s, answer quality |
| Quantisation | e.g. `llama3.2:1b-instruct-q4_K_M` vs `-q8_0` | Speed vs quality trade-off |
| Endpointing | `vad.min_silence_ms` 1000 / 1500 / 2000 | Latency vs cutting the user off (FMEA #13) |
| GPU vs CPU | `stt.device: cpu` vs `cuda` | Size of the STT share of the budget |

Write up the results in `docs/RESULTS.md` with the charts. That write-up is the main portfolio deliverable.

## Resilience (Phase 3)

| Situation | What happens |
|---|---|
| Model slow to respond (> 10 s) | Says "Give me a moment." and keeps waiting |
| No response at all (> 30 s) | Cancels and apologises |
| Answer stalls mid-stream | Speaks what arrived, then says so |
| Ollama crashes | Spoken apology; the next turn works once Ollama is back |
| Nothing intelligible heard | Asks the user to repeat |
| Whisper hangs or crashes | Bounded by a timeout; asks the user to repeat |
| CUDA missing | Whisper falls back to CPU at start-up |
| Piper fails | Switches to the Windows built-in voice |

Each fallback is recorded in the `events` column of `logs/latency.csv`, so occurrence rates come from data. See [docs/FMEA.md](docs/FMEA.md) for the full analysis.

## Tests

```powershell
pytest -q
```

The pipeline tests inject each failure using fake components, so they run in seconds without Ollama, a microphone or any models. The VAD test checks the streaming wrapper against faster-whisper's own implementation.

## GPU notes

faster-whisper uses an NVIDIA GPU automatically if CUDA 12 cuBLAS and cuDNN 9 libraries are available. If they aren't, it logs a message and runs on the CPU. See the [faster-whisper GPU instructions](https://github.com/SYSTRAN/faster-whisper#gpu). Ollama uses the GPU on its own.

## Roadmap

- [x] Phase 1: streaming pipeline end to end
- [x] Phase 2: per-stage latency budget, CSV logging, plots
- [x] Phase 3: timeouts, fallbacks, replay mode, FMEA with tests
- [x] Phase 4: iPad / browser client over HTTPS WebSockets, with network RTT in the latency budget
- [x] Phase 5: webcam vision (YOLO26 + tracking), spoken scene commentary, camera context for questions
- [x] Phase 5b: the iPad as the camera, with comments spoken on the iPad
- [x] 0.2.0: bottleneck fixes from measured logs (merged comments, YOLO slowed while busy, Whisper base.en, shorter comments)
- [x] 0.3.0: grounding check on camera answers (COCO classes, retry once, temperature 0)
- [x] 0.3.1: no repeated comments for an unchanged scene
- [x] 0.3.2: default model `llama3.2:1b` for a faster first word; model added to the build label
- [x] 0.3.3: prompts halved, 2048-token context window, history trimmed to fit, Ollama prompt timings logged; prompt benchmark
- [x] 0.3.4: back to `llama3.2:3b`; comment prompt without an example; camera context after the history so Ollama can reuse the cached prompt start; check reads "two now"
- [x] 0.3.5: scene comments built from templates in code ("A cup appeared."), no language model
- [x] 0.3.6: camera answers as full sentences ("I can see two cups and one person."); camera rules in the cached system prompt
- [x] 0.3.7: camera window on the PC with boxes and class names (green counted, grey below threshold), on by default
- [x] 0.3.8: camera rules only for questions about the camera; tighter camera-question test; iPad comments shown once
- [x] 0.4.0: recognises enrolled household members (OpenCV YuNet + SFace); enrol from iPad photos; logs say "known person"
- [x] 0.4.1: names in announcements: waits up to 2 s for a face, says "Dad is here." if recognised later, names kept when changes merge
- [x] 0.4.2: at most one camera comment every 4 s instead of 8 s
- [x] 0.4.3: a change must hold 2 s before it's announced; departures are shown as text, not spoken
- [ ] Barge-in: stop speaking when the user starts talking
- [ ] `docs/RESULTS.md` with benchmark results

## Project layout

```
src/voice_assistant/
  __main__.py     CLI: live / text / replay / serve modes
  server.py       Phase 4: FastAPI WebSocket server, remote speaker, self-signed HTTPS
  vision.py       Phase 5: camera thread, YOLO adapter, scene summary, change detector
  watch.py        Phase 5: spoken commentary loop and vision latency log
  web/index.html  Phase 4: iPad / browser client (mic capture, playback, latency display)
  pipeline.py     turn orchestration, threads, timeouts, fallbacks
  audio_io.py     microphone capture with endpointing, playback, WAV helpers
  vad.py          streaming Silero VAD (ONNX) + endpointer
  stt.py          faster-whisper wrapper with GPU→CPU fallback
  llm.py          Ollama streaming client on a background thread
  tts.py          Piper and Windows SAPI engines
  text_utils.py   token stream → speakable sentences
  latency.py      per-turn timing marks and CSV logger
  config.py       typed config loader
scripts/plot_latency.py   latency budget chart + P50/P95 table
scripts/bench_detector.py YOLO speed per model and image size on this PC
scripts/bench_prompts.py   language model prompts: old against new, per model
scripts/faces.py           list, add or delete the people the camera recognises
docs/FMEA.md              failure modes and effects analysis
tests/                    unit and failure-injection tests
```

## Licence

MIT
