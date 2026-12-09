# Architecture

Version 0.4.0. Six diagrams describe the tool from the outside in: what runs where, which tool implements each function, and how voice, the iPad link, vision, grounding and timing work. Requirement IDs (StR, SyR) refer to [the requirements](requirements/).

## 1. System context

Everything runs on the Windows PC. The iPad is only a browser front end on the home Wi-Fi; nothing leaves the home network (SyR-64).

```mermaid
flowchart LR
    subgraph IPAD["iPad (Safari)"]
        IMIC[Microphone]
        ISPK[Speaker]
        ICAM[Camera]
        IUI[Page: text, metrics]
    end
    subgraph PC["Windows PC, CPU only"]
        SRV["FastAPI server<br/>HTTPS + WebSocket :8443"]
        VA["voice_assistant<br/>(Python)"]
        OLL["Ollama<br/>llama3.2:3b :11434"]
        LOGS[("logs/*.csv")]
        PMIC[PC microphone]
        PSPK[PC speaker]
        PCAM[PC webcam]
    end
    IMIC -- "16 kHz audio" --> SRV
    ICAM -- "JPEG frames, 4 fps" --> SRV
    SRV -- "WAV clips" --> ISPK
    SRV -- "reply text, vision stats" --> IUI
    IUI -- "shown / playing acks" --> SRV
    SRV <--> VA
    PMIC --> VA
    PCAM --> VA
    VA --> PSPK
    VA <-->|HTTP streaming| OLL
    VA --> LOGS
```

## 2. Functions and the tools that implement them

| Logical function | Tool or library | Module | Key settings |
| --- | --- | --- | --- |
| Audio capture and playback | sounddevice (PC); Web Audio AudioWorklet (iPad) | `audio_io.py`, `web/index.html` | 16 kHz mono; iPad resamples 48 to 16 kHz |
| End-of-question detection | Silero VAD (ONNX, bundled with faster-whisper) | `vad.py` | threshold 0.5, 2000 ms silence, 30 s cap |
| Speech-to-text | faster-whisper | `stt.py` | base.en, int8, beam 1, 10 s timeout |
| Reasoning | Ollama, llama3.2:3b | `llm.py` | context 2048 tokens; 3 turns of history, trimmed to fit; answers 120 tokens, comments 24; temperature 0.3, 0 with camera |
| Sentence streaming | Own sentence splitter | `text_utils.py`, `pipeline.py` | 3 threads: main, TTS, playback |
| Text-to-speech | Piper; Windows SAPI fallback | `tts.py` | en_GB alba medium |
| iPad link | FastAPI, uvicorn, WebSocket, self-signed TLS | `server.py` | port 8443 |
| Frame capture | OpenCV (webcam, file); iPad camera via WebSocket | `vision.py` | newest frame only; stale after 2 s |
| Object detection and tracking | Ultralytics YOLO26n with its default BoT-SORT tracker (needs `lap`) | `vision.py` | 480 px, CPU, 8 fps (1 fps while busy) |
| Scene change detection | Own hysteresis, absence hold, change detector | `vision.py`, `watch.py` | conf 0.5 / 0.3, 4 s, 1 s, 8 s, 30 s |
| Camera window on the PC | OpenCV HighGUI | `viewer.py` | latest frame, green boxes for counted objects, grey below threshold; `q` hides it |
| Recognising household members | OpenCV YuNet (face) + SFace (fingerprint) | `faces.py` | match 0.42, margin 0.05; new tracks then every 2 s / 10 s; max 2 faces per frame; fingerprints in `faces/` |
| Grounding check | Own COCO vocabulary check | `grounding.py` | 80 classes, synonyms, retry once |
| Latency logging and comparison | CSV logs, `compare_runs.py`, `plot_latency.py` | `latency.py`, `watch.py`, `scripts/` | build label on every row |
| Configuration | YAML | `config.py`, `config.yaml` | every tunable value |

## 3. Voice pipeline

A sentence is spoken while the next is still being generated (SyR-12, SyR-22). The "Give me a moment" filler waits 10 s (SyR-17).

```mermaid
flowchart LR
    MIC["Microphone<br/>PC or iPad"] --> VAD["Silero VAD<br/>2000 ms silence ends question"]
    VAD --> STT["faster-whisper base.en<br/>10 s timeout"]
    STT --> CTX{"Question about<br/>the camera?"}
    CTX -- yes --> ADD["Add detector results to the question<br/>camera system prompt with rules, temperature 0"]
    CTX -- no --> LLM
    ADD --> LLM["Ollama llama3.2:3b<br/>streaming tokens"]
    LLM --> SPLIT[Sentence splitter]
    SPLIT --> GRD{"Grounding check<br/>camera answers only"}
    GRD -- pass --> SHOW["Show text<br/>console and iPad"]
    GRD -- pass --> TTS["Piper TTS<br/>SAPI fallback"]
    GRD -- fail --> RETRY["Retry once, then<br/>hallucination message"]
    TTS --> SPK["Speaker<br/>PC or iPad"]
    LLM -. "no token in 10 s" .-> FILL["Give me a moment"]
    LLM -. "no token in 30 s" .-> FAIL[Apologise and listen]
```

## 4. iPad link

One WebSocket carries audio, frames, text and timing. A new connection takes over the old one (SyR-29).

```mermaid
sequenceDiagram
    participant I as iPad page
    participant S as PC server
    participant A as Assistant
    I->>S: connect (HTTPS, WebSocket)
    S->>I: config (camera, fps, width, quality, facing)
    loop on connect, then every 5 s
        I->>S: ping (iPad time t)
        S->>I: pong (t, PC time s)
        I->>S: rtt (round trip, clock offset)
        Note over I,S: shortest round trip gives the clock offset
    end
    loop up to 4 fps while the camera is on
        I->>S: frame (capture time t) + JPEG
    end
    I->>S: 16 kHz audio chunks (binary)
    S->>A: utterance after 2 s of silence
    A->>S: reply sentence
    S->>I: text_chunk
    I->>S: shown (display time)
    A->>S: speech clip
    S->>I: audio header + WAV
    I->>S: started, then ended
    S->>I: vision_stats every 2 s
```

## 5. Vision pipeline

Detection runs continuously; questions read the latest summary, and scene changes produce spoken comments built from the counts in code, without the language model.

```mermaid
flowchart TB
    SRC["Frame source<br/>webcam, iPad or file"] --> NEW["Newest frame only<br/>stale after 2 s"]
    NEW --> YOLO["YOLO26n track<br/>480 px, max 8 fps<br/>1 fps while busy"]
    YOLO --> HYS["Confidence hysteresis<br/>count at 0.5, keep to 0.3"]
    HYS --> SUM["Scene summary<br/>counts + left, centre, right"]
    SUM --> HOLD["Absence hold 4 s"]
    HOLD --> CHG["Change detector<br/>holds 1 s, max 1 comment per 8 s<br/>no reversal within 30 s"]
    CHG --> Q[("Event queue<br/>merged while waiting")]
    Q --> COM["Template comment, no model<br/>A cup appeared. / Two cups left; none now."]
    COM --> OUT[Speak and show comment]
    SUM --> CTX["Camera context<br/>for questions"]
    CTX --> ASK[Voice pipeline]
    BUSY["Busy flag<br/>STT or model working"] -.-> YOLO
    HYS --> WIN["Camera window on the PC<br/>boxes, class names, counts"]
    YOLO --> FACE["Face recognition per person track<br/>YuNet + SFace, enrolled fingerprints"]
    FACE --> SUM
```

## 6. Grounding check

Each sentence of a camera answer is checked before it is shown or spoken (SyR-45 to SyR-49). Template comments don't need the check: they are built from the detector's counts.

```mermaid
flowchart TB
    S[Sentence from model] --> M["Find mentions<br/>COCO names, synonyms, counts, negations"]
    M --> U{"Undetectable object?<br/>door, wall, window, decor"}
    U -- yes --> F[Fail]
    U -- no --> D{"Object detected?"}
    D -- no --> F
    D -- yes --> C{"Count matches?"}
    C -- no --> F
    C -- yes --> P[Pass: show and speak]
    F --> R{"First failure?"}
    R -- yes --> RE["Re-ask once, naming the<br/>rejected words and the detected objects"]
    R -- no --> H["Discard and say the model<br/>described things the camera did not detect"]
    RE --> S
```

Positions and actions are not checked yet (SyR-50).

## 7. Timing points

Every row in the logs carries a build label, for example `0.4.0+<commit> llm=llama3.2:3b ctx=2048 stt=base.en yolo=480@8` (SyR-54).

```mermaid
flowchart LR
    A["frame captured<br/>(iPad clock)"] -- uplink_ms --> B[frame received]
    B -- wait_ms --> C[YOLO starts]
    C -- detect_ms --> D[detections]
    D -- confirm_ms --> E[change confirmed]
    E -- context_to_first_token_ms --> F[first token]
    F -- tts_ttfa_ms --> G[first audio]
    F -- text_display_ms --> H[text shown on iPad]
```

Voice turns log speech end, STT done, context ready, LLM request, first token, first sentence, first audio, playback start, LLM done, text shown, reply shown and turn end to `logs/latency.csv`. Camera events log the segments above to `logs/vision_latency.csv`. `scripts/compare_runs.py` compares builds against `docs/perf/baseline-2026-12-08.json`.
