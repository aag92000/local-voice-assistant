# Failure Modes and Effects Analysis (FMEA)

Scope: the live voice pipeline (microphone → VAD → Whisper → Ollama → Piper → speaker), including the Phase 4 iPad link and the Phase 5 vision pipeline (PC webcam or iPad camera).
Goal: **the assistant never hangs silently and never crashes because one component misbehaves.**
Every failure mode has a detection mechanism, a defined degraded behaviour, and test evidence.

Severity (S), Occurrence (O) and Detection (D) are rated 1–10, and RPN = S × O × D.
The ratings are initial engineering judgements. Update the O column from real data in `logs/latency.csv` (the `events` column).

| # | Component | Failure mode | Effect on user | Detection | Mitigation / degraded behaviour | S | O | D | RPN | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Ollama | Not running / model not pulled at start-up | Assistant unusable | `OllamaChat.check()` at start-up | Exit with a clear instruction (`ollama pull …`) | 6 | 4 | 1 | 24 | Manual start-up test |
| 2 | Ollama | Slow first token (model loading, CPU contention) | Silence after the question | Soft timeout on token queue (`first_token_soft_timeout_s`) | Speak filler phrase, keep waiting | 4 | 5 | 2 | 40 | `test_slow_first_token_speaks_filler_then_answer` |
| 3 | Ollama | No first token at all | Indefinite silence | Hard timeout (`first_token_hard_timeout_s`) | Cancel request, spoken apology, turn not added to history | 6 | 2 | 2 | 24 | `test_no_first_token_times_out_with_apology` |
| 4 | Ollama | Stream stalls mid-answer | Answer stops mid-sentence | Inter-token timeout | Speak what was received, then "lost my train of thought" | 5 | 2 | 2 | 20 | `test_stream_stall_mid_answer_is_handled` |
| 5 | Ollama | Connection error / server crash | Silence or crash | Exception captured in stream worker → `Failed` item | Spoken apology, pipeline continues | 6 | 2 | 1 | 12 | `test_llm_error_gives_spoken_apology` |
| 6 | Whisper | Returns empty or noise transcript | Assistant answers nothing / nonsense | Transcript length check | "Sorry, I didn't catch that" | 4 | 5 | 3 | 60 | `test_stt_empty_prompts_user_to_repeat` |
| 7 | Whisper | Transcription hangs | Indefinite silence | Future timeout (`stt.timeout_s`) | Prompt to repeat; fresh worker for next turn | 6 | 1 | 2 | 12 | `test_stt_timeout_is_bounded` |
| 8 | Whisper | Exception during transcription | Crash | Exception handler | Prompt to repeat | 6 | 1 | 1 | 6 | `test_stt_crash_is_handled` |
| 9 | Whisper | CUDA libraries missing on Windows | Crash at start-up | Exception on load / warm-up | Automatic fallback to CPU (slower) | 5 | 4 | 1 | 20 | Start-up log message |
| 10 | Piper | Voice file missing / fails to load | No speech | Exception at start-up | Use Windows SAPI voice | 4 | 3 | 1 | 12 | Start-up log message |
| 11 | Piper | Synthesis error mid-conversation | Missing sentence | Exception per sentence | Re-synthesise with SAPI; print text if that fails too | 5 | 1 | 2 | 10 | `test_tts_failure_switches_to_fallback_voice` |
| 12 | VAD | Background noise triggers speech start | False turn, wasted compute | — (not yet detected) | Raise `vad.threshold`; Whisper empty-check catches most | 3 | 4 | 6 | 72 | Open – to evaluate with replay |
| 13 | VAD | User pauses mid-sentence, turn ends early | Question cut off | — | `vad.min_silence_ms` raised from 600 to 2000 ms so natural pauses do not end the turn (cost: about 1.4 s more before every reply) | 4 | 2 | 6 | 48 | Open – confirm with a replay set of questions with pauses |
| 14 | VAD | Utterance never ends (constant noise) | Assistant never answers | `max_utterance_s` cap | Turn forced to end | 5 | 2 | 2 | 20 | Code review |
| 15 | Audio | Mic buffer overflow | Audio glitch in transcript | `sounddevice` status flag | Logged, not fatal | 3 | 2 | 3 | 18 | Log message |
| 16 | LLM | Answer contains markdown / emojis | TTS reads out symbols | — | System prompt + `clean_for_speech()` filter | 2 | 6 | 2 | 24 | `test_markdown_is_removed_for_speech` |
| 17 | Audio | Output device rejects the TTS sample rate (e.g. Piper 22.05 kHz on a 48 kHz Windows device) | No speech; playback thread crashed | `PortAudioError` when opening the stream | Resample to the device's native rate for the rest of the session; any other playback error is logged once per turn and replies are still printed | 5 | 6 | 1 | 30 | `test_resamples_when_device_rejects_rate`, `test_speaker_failure_does_not_crash_turn` |
| 18 | iPad link | Wi-Fi drops mid-conversation | Conversation stops | WebSocket close / missing acks | Page reconnects automatically with backoff; the new connection takes over the stale session at once | 5 | 4 | 2 | 40 | `test_device_can_reconnect_after_disconnect`, `test_new_device_takes_over_old_session` |
| 19 | iPad link | iPad receives audio but never plays it (tab in background, decode error) | Server waits forever; next turn never starts | Playback-start ack timeout (`server.playback_ack_timeout_s`) | Clip marked `playback_error`; turn completes and listening resumes | 5 | 3 | 2 | 30 | `test_client_that_never_plays_audio_does_not_hang_server` |
| 20 | iPad link | Assistant hears its own voice through the iPad mic | False turns, feedback loop | — (prevented by design) | Half duplex: the iPad streams only while the PC is listening and nothing is playing; browser echo cancellation on | 6 | 2 | 4 | 48 | Code review; manual test |
| 21 | iPad link | Safari blocks the microphone (http:// page or untrusted certificate) | Voice input unavailable | `getUserMedia` error shown in the page | Typed questions still work; README gives the mkcert / Tailscale routes | 4 | 4 | 1 | 16 | Manual test |
| 22 | iPad link | Two tabs or devices connect | Sessions fight over the model | Connection registry on the server | Newest connection takes over; the older page stops auto-reconnecting | 3 | 3 | 1 | 9 | `test_new_device_takes_over_old_session` |
| 23 | Camera | Webcam unplugged, or taken by another app (Teams, Zoom) | Assistant describes an old view | Newest-frame age check (`vision.stale_after_s`) | Model told "camera unavailable"; "camera feed has stopped / is back" spoken; camera reopened every 2 s | 6 | 4 | 2 | 48 | `test_watcher_reports_camera_lost_and_restored`, `test_webcam_source_reconnects_after_unplug` |
| 24 | Camera | Detector slower than the camera, so frames back up | Commentary about the past | — (prevented by design) | Grabber thread keeps only the newest frame | 5 | 5 | 2 | 50 | `test_video_file_source_plays_and_ends`; real replay test |
| 25 | Detector | Detection flickers in and out on borderline confidence | Repeated "a cup appeared / disappeared" | Debounce (`vision.debounce_s`) | Change must hold 1 s; confidence threshold 0.5 | 4 | 6 | 2 | 48 | `test_flicker_shorter_than_debounce_is_ignored` |
| 26 | Detector | Many real changes in a short time | Continuous chatter | Cooldown (`vision.min_event_interval_s`) | At most one comment per 8 s; queued changes merged into one | 3 | 5 | 2 | 30 | `test_cooldown_delays_but_does_not_lose_a_change`, `test_queued_changes_are_coalesced` |
| 27 | Detector | Inference error on a corrupt frame | Vision thread stops | Exception per frame | Frame skipped and counted; vision continues | 5 | 2 | 1 | 10 | `test_watcher_emits_change_events_and_survives_bad_frames` |
| 28 | Detector | Object missed or misclassified (low light, unusual angle, not one of the 80 COCO classes) | Wrong or missing description | — (not detected) | Larger `imgsz` or `yolo26s.pt`; answers are framed as "the camera sees", not certainty | 5 | 5 | 8 | 200 | Open – measure on recorded clips of your own rooms |
| 29 | LLM | Model invents objects not in the scene list | Confident false statement | — | Context instructs it never to invent objects; it only ever gets the text list | 6 | 3 | 7 | 126 | Open – add a check that compares reply nouns with detected classes |
| 30 | CPU | Vision competes with Whisper and Ollama for a CPU-only PC | Slower voice replies | Latency logs from both pipelines | Detection capped at `vision.max_fps` (8); nano model; imgsz 480 | 4 | 6 | 3 | 72 | Benchmark with `scripts/bench_detector.py` |
| 31 | iPad camera | Safari pauses the camera (app switched, screen locked) | Commentary about a view it no longer has | Frame age > `vision.stale_after_s` | Model told the view is unavailable; "camera feed has stopped" spoken; page restarts the camera when it is visible again | 5 | 6 | 2 | 60 | `test_disconnect_marks_camera_gone`; manual test |
| 32 | iPad camera | Wi-Fi too slow for 4 frames/s | Frames pile up, view lags behind reality | WebSocket `bufferedAmount` on the iPad | Page skips frames above 256 KB backlog; PC keeps only the newest frame | 4 | 4 | 3 | 48 | Code review; skipped count shown on the page |
| 33 | iPad camera | Corrupt or truncated JPEG | Detector crash, or stale frame reported as new | JPEG header check and decode result | Frame rejected and counted; previous good frame kept and not re-processed | 4 | 2 | 1 | 8 | `test_remote_source_decodes_newest_frame_and_rejects_junk` |
| 34 | iPad camera | Scene comment while the user is speaking | User interrupted, question lost | Voice detection state on the PC | Comment queued until the question has been answered; queued changes merged | 5 | 3 | 1 | 15 | `test_comment_waits_until_the_user_has_finished_speaking` |
| 35 | iPad camera | Frame timing: the iPad's clock differs from the PC's | Latency figures wrong or misleading | Clock offset estimated from pings (shortest round trip) | Each frame carries its iPad capture time, converted to PC time; falls back to arrival minus half the round trip until the first sync | 2 | 8 | 2 | 32 | `test_ipad_clock_sync_measures_wifi_uplink_and_text_display` (5 s clock difference, 80 ms uplink recovered within 20 ms) |
| 36 | Logging | Log CSV locked by another program (Excel) or a second running copy | Assistant crashed at start-up or mid-turn | `OSError` on rename or append | Log moves to a new timestamped file next to the original, with one console warning; no rows lost | 6 | 5 | 1 | 30 | `test_locked_file_at_start_up_uses_a_new_file`, `test_file_locked_while_running_keeps_every_row` |

## Highest-priority open items
1. **#28 missed or misclassified objects** (RPN 200): nothing can detect a miss automatically. Record short clips of the rooms the camera will watch, label what is actually there, and measure recall per class at imgsz 480 vs 640 and nano vs small.
2. **#29 invented objects** (RPN 126): add an automatic check that compares the nouns in each reply with the detected classes, and log a `possible_hallucination` event when they differ. That would bring detection from 7 to about 3.
3. **#12 background noise false starts** (RPN 72) and **#30 CPU contention** (RPN 72): measure both with the replay set and the two latency logs.
4. **#13 premature endpointing** (RPN 48): confirm the 2 s setting with a replay set of questions with natural pauses.

## How to add evidence
- Unit tests: `pytest -q` (failure modes 2–8, 11 and 16 use fake components to inject each fault).
- Field data: every turn's `events` column in `logs/latency.csv` records which fallback fired, so occurrence rates can be measured instead of estimated.
