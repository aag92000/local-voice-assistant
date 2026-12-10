# Decision and technical change history

How the local voice and vision assistant developed between 6 and 10 December 2026: the revisions, the decision
behind each one, and what each achieved. Measurements come from the latency logs and are summarised in
[`perf/README.md`](perf/README.md). The architecture is described in [`architecture.md`](architecture.md), and the
requirements in [`requirements/`](requirements/).

## Starting point and constraints

The idea was a simple home assistant. A camera looks at part of the home, YOLO says what is in view, a language
model puts that into words, and speech synthesis says it aloud. The user can also ask spoken questions about the scene.

Everything runs locally on an ordinary laptop, with nothing sent to the cloud:

| Item | Choice |
|---|---|
| PC | Windows laptop, Intel Core i5-6300U (2 cores, 2.4 GHz), 12 GB RAM, no usable GPU |
| Object detection | YOLO26n (Ultralytics), 480 px input |
| Language model | Llama 3.2 3B through Ollama (1B was tried and rejected) |
| Speech recognition | faster-whisper (`small.en`, then `base.en`) |
| Speech synthesis | Piper |
| Front end | iPad in Safari: microphone, speaker, camera and screen, over HTTPS WebSockets |
| Face recognition | OpenCV YuNet (detection) and SFace (fingerprints), on the laptop only |

It was not clear at the start whether a 3B model would run usefully on this CPU. It does: about 26 prompt tokens
per second to read, and about 7 tokens per second to write.

## Revision summary

| Version | Date | What changed | Why (the decision) | Result |
|---|---|---|---|---|
| 0.1 | 6-7 Dec | Voice loop on the laptop (Whisper, Ollama, Piper). The iPad then became the microphone and speaker. | Prove the local voice pipeline first; use the iPad as a better audio device. | Working spoken question and answer, all on the laptop. |
| 0.1 (vision) | 8 Dec | YOLO26n on the laptop webcam, then on the **iPad camera** at 4 frames/s, with spoken scene comments and camera context for questions. | The iPad is a better camera and can be pointed anywhere; one device for camera, voice and screen. | Camera to YOLO in about 0.04 s, YOLO about 0.10 s per frame. The camera link was never the bottleneck. |
| 0.1 (logs) | 8 Dec | **Latency logging** for every segment: frame to YOLO, YOLO, confirmation, queue, model first word, model total, speech start, text on screen. Frozen as the baseline. | Measure before optimising. | Baseline: change to speech 11.98 s median. The model and queuing dominated; speech recognition took 6.9 s and timed out on 38% of questions. |
| 0.2.0 | 8 Dec | Comments that queue up are merged. YOLO slows to 1 frame/s while Whisper or the model is working. Whisper `base.en` instead of `small.en`. Shorter comments. | YOLO and the model compete for the same two CPU cores; queued comments made the backlog worse. | Worst change to speech 27.8 → 15.9 s, mean down 27%. Median 8.0 s on the full run. |
| 0.3.0 | 8 Dec | **Grounding check** on every sentence about the camera: only objects and counts that YOLO reported. One retry, then "please try again". Temperature 0 for camera answers. | The model invented things YOLO cannot see ("a second mouse", "standing in front of a door"). | Invented objects are caught before they are spoken. A retry costs about one more answer (3-4 s). |
| 0.3.1 | 8 Dec | **Flicker control**: confidence hysteresis (on at 0.5, off at 0.3), a 4 s hold before "gone", no comment if a change reverses within 30 s, and at most one comment every 8 s. | A still phone was announced as gone and back every 10-20 s. | Comments that reversed the previous one fell from 78% to 14%. |
| 0.3.2 | 9 Dec | Default model **llama3.2:1b**. | The model's first word was the largest segment (about 3.8 s); a smaller model should start sooner. | First word only 0.75-0.9 s faster, and wrong comments rose from 8% to 40%. **Rejected.** |
| 0.3.3 | 9 Dec | Prompts **halved**; context fixed at 2048 tokens; history 3 turns, trimmed to fit; answers capped at 120 tokens. Prompt benchmark script added. | On a CPU, the first word is mostly the time to read the prompt. | Prompt tokens halved. Camera answers failing the check: 75% → 0% with 3B. |
| 0.3.4 | 9 Dec | Back to **llama3.2:3b**. The camera view moved after the history, so Ollama can reuse the cached start of the prompt. | 1B invented objects with any prompt; a changing scene at the start of the prompt forced a full re-read. | Camera question first word about 9 s → 3-5 s; slowest general question 4.1 → 0.9 s. |
| 0.3.5 | 9 Dec | **Scene comments built from templates in code**, without the language model ("A cup appeared."). The model is kept for spoken questions only. | Comments need facts, not imagination; the model added delay, retries and errors. | Change to speech 8.45 → **1.76 s** median; wrong comments 1 of 13 → 0 of 9. |
| 0.3.6 | 9 Dec | Camera answers as full sentences ("I can see two cups."); camera rules in the cached system prompt. | Answers were terse lists ("2 cups, 1 person"). | Camera question first word 3.07 → 1.78 s. Regression: the rules leaked into general questions. |
| 0.3.7 | 9 Dec | Camera window on the PC with boxes, class names and confidence. | To see what YOLO sees while testing. | Easier diagnosis of false detections. |
| 0.3.8 | 9 Dec | Camera rules and the check only for **camera questions**; a stricter "is this about the camera?" test. Text shown once on the iPad. | "What is the capital of France?" was answered "I can see the Eiffel Tower". | General questions answered normally again. |
| 0.4.0 | 9 Dec | **Face recognition** of the four household members, enrolled from photos on the iPad. | A personal touch: say who has come into view. | Names on boxes and in announcements. Fingerprints stay on the laptop; logs say "known person". |
| 0.4.1 | 9 Dec | Announcement waits up to 2 s for a name; "Dad is here." if the name comes later. | The iPad said "A person appeared" before the face was recognised. | The recognised name is used in the spoken announcement. |
| 0.4.2 | 10 Dec | At most one comment every **4 s** instead of 8 s (simulated first, then measured). | The 8 s gap made some comments wait up to 6 s. | Median 1.79 → 1.57 s; worst 6.4 → 4.0 s. The measurement matched the simulation. |
| 0.4.3 | 10 Dec | A change must hold for **2 s** before it is confirmed (was 1 s). **Departures shown as text only**, not spoken. | Low-confidence objects flickered in and out and were announced arriving and leaving. | Far fewer and cleaner announcements. Spoken comments 2.33-2.65 s from capture (median 2.38 s), and very consistent. |
| 0.4.4 | 10 Dec | Text-only comments are timed to when the iPad shows them. | Departures had no text time in the logs. | Every comment now has an end-to-end time. |
| 0.4.5 | 10 Dec | "Scene", "surroundings" and "describe the room" count as camera questions. | "Describe the scene for me" was answered without the camera view. | The scene reaches the model for these questions again. |

## How it developed

**From a laptop demo to an iPad front end.** The first working version was a voice loop on the laptop: Whisper
for speech recognition, Llama 3.2 through Ollama, and Piper for speech. The iPad soon became the microphone and
speaker. YOLO26n was then added, first on the laptop webcam and then on the iPad camera. The iPad sends frames at
4 per second over the home network, and the laptop does all the processing. The iPad shows and speaks the result.
One device in the room covers camera, voice and screen, and the laptop can stay anywhere.

**Measure first.** The first sessions felt slow, so before changing anything every segment of the journey was
logged. That runs from the moment the iPad captures a frame, through YOLO, the change confirmation, the language
model and speech synthesis, to the text on the iPad screen and the start of the voice. The baseline showed that the
camera link and YOLO were not the problem: a frame reached YOLO in about 40 ms, and YOLO took about 100 ms.
Lowering the frame rate would have gained nothing. The time went into the model's first word, the model writing its
answer, and comments queuing behind one another. Speech recognition was also slow, and often timed out.

**Sharing two CPU cores.** YOLO and the language model run on the same two cores. In 0.2.0, YOLO drops to one
frame per second while Whisper or the model is working, and returns to full rate afterwards. Comments that build up
while the iPad is speaking are merged into one. Whisper moved to the smaller `base.en` model. The worst delays
roughly halved.

**Keeping the model honest.** The 3B model sometimes described things YOLO cannot detect: a second mouse, a door,
a Christmas tree. In 0.3.0 every sentence about the camera is checked against YOLO's classes and counts before it is
spoken. It gets one retry, and then the assistant asks the user to try again rather than say something false.
In 0.3.1, timing rules were added so that flicker is not announced. An object needs enough confidence to count,
must be absent for 4 s before it is reported as gone, and changes that reverse within 30 s are dropped. There was
also a minimum gap of 8 s between comments.

**A smaller model did not help.** Llama 3.2 1B was tried in 0.3.2 to shorten the model's first word. It was only
about 0.8 s faster at the median, and no faster in the slowest cases. It got facts wrong about five times as often
as 3B (40% of comments against 8%). The prompt benchmark that followed (0.3.3) showed why speed was poor with either
model: on this CPU, most of the delay is reading the prompt, not writing the answer. Halving the prompts, fixing the
context at 2048 tokens and placing the changing camera view after the cached part of the prompt (0.3.4) cut camera
questions from about 9 s to 3-5 s. That had more effect than the smaller model, so 3B was restored.

**Templates instead of the model for comments.** Scene comments only need to state facts that YOLO already
provides, so in 0.3.5 they are built directly in code: "A cup appeared.", "Two cups left; none now." The language
model is kept for what it is good at, which is answering spoken questions about the scene. This removed the model's
delay, retries and errors from comments entirely. The median time from a change to speech fell from 8.45 s to
1.76 s, with no wrong comments. Camera answers then became full sentences (0.3.6). The camera rules were limited to
camera questions after they leaked into general ones (0.3.8).

**Recognising the household.** In 0.4.0 the assistant learned to recognise the four people at home. Photos are
enrolled from the iPad, and each is turned into a face fingerprint (an embedding) that stays on the laptop and is
not stored in git. When YOLO finds a person, the face is compared with these fingerprints. Logs record only "known
person". In 0.4.1 the announcement waits briefly for a name, so it says who has arrived, not just "a person".

**Fine-tuning the timing.** The gap between comments was reduced from 8 s to 4 s in 0.4.2, after a simulation on
the previous day's log predicted the gain; the real session matched it (median 1.57 s). Low-confidence objects
still flickered in and out, so 0.4.3 made two changes. A new object must stay in view for 2 s before it is
confirmed. Objects that leave are shown as text on the iPad but not spoken. Each spoken comment now takes about
0.8 s longer (median 2.38 s from capture), but the times are very consistent (2.33-2.65 s). The announcements are
much quieter and cleaner, which matters more in a home than the extra second.

## Overall improvement

| Measure | Baseline (0.1) | Latest (0.4.3) |
|---|---|---|
| Scene change to spoken comment, median | 11.98 s | 2.38 s (including a deliberate 2 s confirmation) |
| Worst spoken comment in a session | 27.8 s | 2.65 s |
| Wrong object, count or event in comments | up to 21% (3B), 40% (1B) | 0 (templates only name what YOLO reported) |
| Comments reversing the previous one within 30 s | 78% (0.3.0) | departures no longer spoken |
| Camera question, model's first word | about 9-11 s | about 1.8 s median (0.3.6 benchmark) |

## Decisions that shaped the design

1. **Measure every segment before optimising.** The logs ruled out the camera link and YOLO, and pointed to the
   model and queuing.
2. **Use the language model only where it adds value.** Facts from the detector go straight to speech; the model
   answers open questions.
3. **Prompt size matters more than model size on a CPU.** Reading the prompt dominated the first word; caching the
   unchanging part helped more than a smaller model.
4. **Never say what the camera has not seen.** Every camera answer is checked against the detector, with a graceful
   fallback.
5. **Prefer calm, reliable announcements to the fastest possible ones.** 2 s confirmation, a 4 s gap, and silent
   departures.
6. **Keep personal data local.** Face fingerprints stay on the laptop, out of git, and names are kept out of logs.

## Open items

- Face recognition accuracy (named correctly, named wrongly, not recognised) has not been measured yet.
- Speech recognition is still slow for short questions. Utterance length is not logged, so the cause is unconfirmed.
- Positions and actions ("sitting", "on the left") are not checked by the grounding check.
- The camera-answer benchmark has not been rerun since 0.3.8.
