"""Command-line entry point.

    python -m voice_assistant                      # talk to it through the microphone
    python -m voice_assistant --text               # type instead of speaking (no mic / Whisper needed)
    python -m voice_assistant --replay recordings  # feed saved WAV files through the pipeline
    python -m voice_assistant --list-devices       # show audio devices
    python -m voice_assistant --serve              # use an iPad / browser as mic and speaker
    python -m voice_assistant --watch              # webcam: spoken comments when the scene changes
    python -m voice_assistant --serve --watch --camera ipad   # iPad is mic, speaker AND camera
    python -m voice_assistant --vision --text      # questions can use what the webcam sees
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import load_config
from .latency import LatencyLogger, TurnTimer, build_label, console_text_printer

EXIT_WORDS = {"goodbye", "good bye", "bye", "exit", "quit", "stop listening"}


def _is_exit(text: str) -> bool:
    return text.lower().strip(" .!?,") in EXIT_WORDS


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="voice_assistant", description="Local offline voice assistant")
    p.add_argument("--config", default="config.yaml", help="path to config file")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="type your questions instead of speaking")
    mode.add_argument("--replay", metavar="DIR", help="run every .wav file in DIR through the pipeline")
    mode.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    mode.add_argument("--serve", action="store_true", help="run the web server for the iPad / browser client")
    p.add_argument("--watch", action="store_true",
                   help="comment out loud when the camera scene changes (alone, or with --serve for the iPad)")
    p.add_argument("--vision", action="store_true", help="turn the webcam on so answers can use what it sees")
    p.add_argument("--camera", metavar="SOURCE",
                   help="webcam number (0, 1, ...), 'ipad' (needs --serve), or a video file to replay")
    p.add_argument("--show", action="store_true", help="show the camera picture with detection boxes")
    p.add_argument("--no-show", action="store_true", help="don't open the camera window")
    p.add_argument("--mute", action="store_true", help="don't play audio (still synthesises, for timing)")
    p.add_argument("--save-audio", action="store_true", help="save each spoken utterance for later replay")
    p.add_argument("--model", help="override the Ollama model, e.g. qwen2.5:3b")
    p.add_argument("--stt-model", help="override the Whisper model, e.g. base.en")
    p.add_argument("--version", action="version", version=__version__)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.list_devices:
        from .audio_io import list_devices

        print(list_devices())
        return 0

    cfg = load_config(args.config)
    if args.model:
        cfg.llm.model = args.model
    if args.stt_model:
        cfg.stt.model = args.stt_model
    if args.save_audio:
        cfg.logging.save_utterances = True
    if args.camera is not None:
        cfg.vision.source = args.camera
    if args.show:
        cfg.vision.show_window = True
    if args.no_show:
        cfg.vision.show_window = False

    from .vision import is_ipad_source

    if is_ipad_source(cfg.vision.source) and not args.serve and (args.vision or args.watch):
        print("ERROR: the iPad camera works through the iPad page, so it needs --serve, for example:\n"
              "  python -m voice_assistant --serve --watch --camera ipad")
        return 2
    if args.watch and (args.text or args.replay):
        print("ERROR: --watch runs on its own, or with --serve to use the iPad.")
        return 2
    if args.watch and not args.serve:
        return _watch(cfg, args)

    watcher = None
    if args.vision or args.watch:
        from .vision import start_vision, with_camera_rules

        cfg.llm = with_camera_rules(cfg.llm, cfg.vision)       # camera questions: own prompt with the rules, temp 0

        try:
            from .faces import build_faces

            watcher = start_vision(cfg.vision, faces=build_faces(cfg.faces))
        except Exception as exc:  # noqa: BLE001
            print(f"\nERROR: could not start vision ({exc.__class__.__name__}: {exc}).\n"
                  f'Install it with:  python -m pip install -e ".[vision]"')
            return 1

    if args.serve:
        from .server import serve

        try:
            return serve(cfg, vision_watcher=watcher, commentary=args.watch)
        finally:
            if watcher:
                watcher.stop()

    # Heavy imports only after argument parsing, so --help is instant.
    from .audio_io import Microphone, Speaker, load_wav_16k_mono, save_wav
    from .llm import OllamaChat
    from .pipeline import Assistant
    from .tts import build_tts

    print("Starting up...")
    llm = OllamaChat(cfg.llm)
    try:
        llm.check()
    except RuntimeError as exc:
        print(f"\nERROR: {exc}")
        return 1
    t0 = time.perf_counter()
    llm.warm_up()
    print(f"[llm] '{cfg.llm.model}' ready ({time.perf_counter() - t0:.1f}s to load)")

    stt = None
    if not args.text:
        from .stt import SpeechToText

        stt = SpeechToText(cfg.stt)

    tts, tts_fallback = build_tts(cfg.tts)
    speaker = Speaker(cfg.audio, mute=args.mute)
    assistant = Assistant(cfg, stt, llm, tts, tts_fallback, speaker)
    assistant.on_text = console_text_printer()
    if watcher is not None:
        from .vision import VisionContext

        assistant.context_provider = VisionContext(watcher)
        watcher.busy = assistant.busy           # slow detection while it transcribes or answers
    logger = LatencyLogger(cfg.logging.latency_csv, cfg.stt.model if stt else "-", cfg.llm.model, tts.name,
                           build=build_label(cfg))

    mode = "text" if args.text else "replay" if args.replay else "live"
    turn = 0

    def run_turn(user_text_or_audio, speech_end: float) -> bool:
        """Returns False when the user asked to stop."""
        nonlocal turn
        turn += 1
        timer = TurnTimer(turn=turn, mode=mode)
        timer.mark("speech_end", when=speech_end)
        if isinstance(user_text_or_audio, str):
            timer.mark("stt_done", when=speech_end)
            text = user_text_or_audio.strip()
            timer.transcript = text
        else:
            text = assistant.transcribe(user_text_or_audio, timer)
            if text is None:
                timer.mark("turn_end")
                logger.write(timer)
                return True
            print(f"You: {text}")
        if _is_exit(text):
            assistant.say("Goodbye.")
            return False
        reply = assistant.respond(text, timer)
        if not reply:
            print("Assistant: (no reply)")
        print(timer.pretty())
        logger.write(timer)
        return True

    try:
        if mode == "text":
            print("\nType a question (or 'quit').")
            while True:
                try:
                    line = input("\nYou: ")
                except EOFError:
                    break
                if not line.strip():
                    continue
                if not run_turn(line, time.perf_counter()):
                    break

        elif mode == "replay":
            files = sorted(Path(args.replay).glob("*.wav"))
            if not files:
                print(f"No .wav files found in {args.replay}")
                return 1
            print(f"\nReplaying {len(files)} recordings from {args.replay}")
            for f in files:
                print(f"\n--- {f.name}")
                audio = load_wav_16k_mono(f, cfg.audio.sample_rate)
                llm.history.clear()   # each recording is an independent test case
                run_turn(audio, time.perf_counter())

        else:
            mic = Microphone(cfg.audio, cfg.vad)
            assistant.say("Hello. I'm listening.")
            while True:
                print("\nListening... (Ctrl+C to quit)")
                utt = mic.listen(on_speech_start=lambda: print("  (hearing you)"))
                if utt is None:
                    continue
                if cfg.logging.save_utterances:
                    name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
                    save_wav(Path(cfg.logging.recordings_dir) / name, utt.audio, cfg.audio.sample_rate)
                if not run_turn(utt.audio, utt.speech_end):
                    break
    except KeyboardInterrupt:
        print("\nStopped.")

    if watcher is not None:
        watcher.stop()
    print(f"\nLatency log: {cfg.logging.latency_csv}")
    return 0


def _watch(cfg, args) -> int:
    """--watch: spoken commentary on scene changes (no microphone or Whisper needed)."""
    from .audio_io import Speaker
    from .llm import OllamaChat
    from .pipeline import Assistant
    from .tts import build_tts
    from .vision import start_vision
    from .watch import VisionLatencyLogger, commentary_llm_config, run_watch

    print("Starting up...")
    llm = OllamaChat(commentary_llm_config(cfg))
    if cfg.vision.commentary == "llm":           # template comments don't use the model at all
        try:
            llm.check()
        except RuntimeError as exc:
            print(f"\nERROR: {exc}")
            return 1
        llm.warm_up()
    tts, tts_fallback = build_tts(cfg.tts)
    assistant = Assistant(cfg, None, llm, tts, tts_fallback, Speaker(cfg.audio, mute=args.mute))
    assistant.on_text = console_text_printer()
    try:
        from .faces import build_faces

        watcher = start_vision(cfg.vision, faces=build_faces(cfg.faces))
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: could not start vision ({exc.__class__.__name__}: {exc}).\n"
              f'Install it with:  python -m pip install -e ".[vision]"')
        return 1
    watcher.busy = assistant.busy               # slow detection while a comment is being written
    logger = VisionLatencyLogger(cfg.vision.latency_csv, cfg.vision.model, cfg.vision.imgsz, build=build_label(cfg))
    print("\nWatching. I'll speak when something changes. Press Ctrl+C to stop.")
    n = run_watch(cfg, watcher, assistant, logger)
    print(f"\n{n} scene changes handled. Latency log: {cfg.vision.latency_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
