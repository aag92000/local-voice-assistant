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
| Speech-to-text | faster-whisper (`small.en` default) | NVIDIA GPU if available, automatic CPU fallback |
| Language model | Ollama (`llama3.2:3b` default) | Streaming, seeded, history-limited |
| Text-to-speech | Piper (`en_GB-alba-medium`) | Windows SAPI voice as fallback |

## Quick start (Windows)

**Prerequisites:** [Python 3.10–3.13 (64-bit)](https://www.python.org/downloads/) and [Ollama for Windows](https://ollama.com/download).

```powershell
git clone https://github.com/aag92000/local-voice-assistant.git
cd local-voice-assistant
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

The setup script creates a virtual environment, installs everything, downloads the Piper voice into `voices/` and pulls the Ollama model. The first run also downloads the Whisper model (about 480 MB for `small.en`) automatically.

## Usage

```powershell
python -m voice_assistant --text              # type questions: tests Ollama + TTS without the mic
python -m voice_assistant                     # talk to it (say "goodbye" or press Ctrl+C to stop)
python -m voice_assistant --save-audio        # also save each utterance to recordings/ for replay
python -m voice_assistant --replay recordings # feed saved WAVs through the pipeline
python -m voice_assistant --replay recordings --mute --model qwen2.5:3b   # silent benchmark run
python -m voice_assistant --list-devices      # pick a mic / speaker, then set them in config.yaml
```

Each turn prints its latency budget:

```
[turn 3] STT    210 ms | LLM TTFT    380 ms | TTS first audio    140 ms | END-TO-END    890 ms | 42.5 tok/s
```

Plot the results:

```powershell
python scripts/plot_latency.py --out docs/latency_budget.png
```

This prints P50 / P95 per configuration and saves a stacked bar chart per turn.

## Configuration

Everything is in [`config.yaml`](config.yaml): model choices, VAD sensitivity, every timeout, the system prompt and the fallback phrases. Version it alongside the code, because a config or prompt change can alter behaviour as much as a code change.

## Experiments to run (Phase 2)

Record a fixed set of 20–30 questions once with `--save-audio`, then replay the same set under each configuration:

| Experiment | Command-line variation | What to look for |
|---|---|---|
| Whisper size | `--stt-model tiny.en / base.en / small.en` | STT ms vs transcription accuracy |
| LLM choice | `--model llama3.2:3b / qwen2.5:3b / phi4-mini` | TTFT, tokens/s, answer quality |
| Quantisation | e.g. `llama3.2:3b-instruct-q4_K_M` vs `-q8_0` | Speed vs quality trade-off |
| Endpointing | `vad.min_silence_ms` 400 / 600 / 800 | Latency vs cutting the user off (FMEA #13) |
| GPU vs CPU | `stt.device: cpu` vs `cuda` | Size of the STT share of the budget |

Write up the results in `docs/RESULTS.md` with the charts. That write-up is the main portfolio deliverable.

## Resilience (Phase 3)

| Situation | What happens |
|---|---|
| Model slow to respond (> 2.5 s) | Says "Give me a moment." and keeps waiting |
| No response at all (> 15 s) | Cancels and apologises |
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
- [ ] Phase 4: **iPad / browser client**, with a FastAPI + WebSocket server so an iPad's mic and speaker can be used while all processing stays on the PC
- [ ] Barge-in: stop speaking when the user starts talking
- [ ] `docs/RESULTS.md` with benchmark results

## Project layout

```
src/voice_assistant/
  __main__.py     CLI: live / text / replay modes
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
docs/FMEA.md              failure modes and effects analysis
tests/                    unit and failure-injection tests
```

## Licence

MIT
