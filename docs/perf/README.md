# Performance tracking

Each change aimed at latency is measured against a frozen baseline, using the same segments every time.

## Baseline: 2026-12-08, version 0.1 (before the bottleneck fixes)

Windows PC, CPU only. `stt.model small.en`, `yolo26n.pt` at imgsz 480, iPad camera at 4 fps, `llama3.2:3b`.
Figures are medians; the full numbers are in [`baseline-2026-12-08.json`](baseline-2026-12-08.json).

| Camera comments (15) | Median | | Voice questions (73) | Median |
|---|---|---|---|---|
| Debounce / cooldown | 1.01 s | | Speech recognition | 6.92 s |
| **Queued + writing first sentence** | **6.22 s** | | **Model's first word** | 4.21 s |
| Model's first word | 3.50 s | | Question to first audio | 11.64 s |
| Text to speech start | 0.88 s | | Whisper timeouts | **38% of turns** |
| iPad frame to YOLO | 0.04 s | | | |
| YOLO per frame | 0.10 s | | | |
| **Change to speech** | **11.98 s** | | | |

Top two bottlenecks: comments queuing behind each other (camera), and speech recognition (voice).
Model time to first word was second in both.

## Changes in 0.2.0

| # | Change | Targets |
|---|---|---|
| 1 | iPad session merges camera changes that queue up while it is speaking; changes that cancel out are dropped | Queued + writing first sentence |
| 2 | YOLO slows to `vision.busy_fps` (1 fps) while Whisper or the model is working | CPU contention: speech recognition, first word, YOLO spikes |
| 3 | Whisper `base.en` instead of `small.en` | Speech recognition time and timeouts |
| 4 | Comments capped at 40 tokens and asked for at most 15 words | Writing the first sentence; time spent speaking |

## Changes in 0.3.0 (answer accuracy)

Prompt rules, temperature 0 for camera answers, and a check on every sentence before it is spoken: one
retry, then "please try again". The new `retry rate` and `blocked rate` rows in `compare_runs.py` show how
often answers about the camera had to be corrected or were discarded. Earlier builds show 0% because they
had no check, not because they invented nothing. The 0.2.0 logs contain at least two invented answers.

A retry adds roughly one more model answer (about 3–4 s on the CPU) to that turn, so watch `total` alongside
these rates.

## Changes in 0.3.1 (flicker)

A still cell phone was announced as gone and back every 10-20 s (19:14-19:22 log). Now there's confidence
hysteresis per tracked object, a 4 s absence hold, and no comment when a change reverses the previous one
within 30 s. Expect far fewer comments per session. "Gone" comments arrive about 4 s later by design, so
`total` for those events rises. Suppressed flickers are counted as `flicker_suppressed` in /metrics.

## Changes in 0.4.5

On 10 Dec "describe the scene for me" was answered as a general question ("I'm not currently able to see"), with no
camera view sent to the language model (64 prompt tokens instead of about 200). The camera-question check did not
know the word "scene". 0.4.5 adds "scene", "surroundings", "what is around", "describe the room" and "this room".

## Results and changes in 0.4.4

0.4.3 session, 10 Dec 10:22-10:25 (11 changes): the 7 spoken comments reached the voice in 2.33-2.65 s from capture
(median 2.38 s; 0.4.2: 1.57 s), almost all of it the 2 s confirmation. The 4 departures were shown as text only, but
their log rows had no text time: the log row was written before the iPad confirmed the text was on screen. 0.4.4
waits up to 1.5 s for that confirmation on text-only comments, so they are timed too.

## Changes in 0.4.3 (2 s confirmation; departures as text)

- A change must hold for 2 s before it is confirmed (was 1 s): fewer false detections announced, about 1 s more per
  comment (typical capture to voice about 2.6 s instead of 1.6 s).
- Departures ("The book left.") are shown on the iPad and console but not spoken; their log rows carry
  `text_only` and have no voice time, so compare change-to-text (`e2e_text_ms`) for them.
- Test fix: `run_turn` in test_server.py now accepts a status message between an audio header and its WAV bytes, as
  the iPad page does. This was the intermittent failure seen earlier (`test_device_can_reconnect_after_disconnect`).

## Changes in 0.4.2 (4 s between comments)

At most one camera comment every 4 s instead of 8 s. Capture to voice, template comments, iPad camera:

| | 8 s gap, measured 9 Dec (33) | 4 s gap, simulated on the same 33 | 4 s gap, measured 10 Dec (24) |
|---|---|---|---|
| Median | 1.79 s | 1.62 s | 1.57 s |
| Average | 2.75 s | 1.89 s | 1.88 s |
| Slowest 10% | 5.65 s | 2.91 s | 3.38 s |
| Worst | 6.42 s | 3.73 s | 3.97 s |
| Held over 1.1 s to confirm | 11 | 2 | 4 |

The 10 Dec run had changes a median 6 s apart (busier than 9 Dec), and the measurement matched the simulation.
Remaining slow comments: the first of the session (2.8 s to start speaking, a cold start), one 2 s wait for an
unrecognised person's name, and one 3.0 s confirmation.

## Changes in 0.4.1 (names in announcements)

The 15:15 session announced "A person appeared." 1.5 s after the person came into view, before their face was
recognised; the name then showed only in the window. Now an announcement for someone who appears unrecognised waits
up to 2 s for their name (that time is included in change to speech), and a name that comes later is announced as
"Dad is here." once. Merged changes keep their names.

## Changes in 0.4.0 (recognising household members)

Face recognition runs only on person tracks that are new or due a re-check, at most two faces per frame, and only
once someone is enrolled. Expect about 5-10 ms for YuNet and 20-40 ms for SFace per face on this CPU, so most
frames are unaffected. To be measured on the PC: recognition time per face, and how often enrolled people are named
correctly, named wrongly or left unrecognised.

## Changes in 0.3.8 (camera rules only for camera questions; iPad text shown once)

- Questions about the camera get their own system prompt (the usual one with the camera rules after it) and
  temperature 0; all other questions keep the usual prompt and temperature 0.3, with no camera view. Both prompts
  start the same way and stay unchanged between questions, so Ollama can still reuse them from its cache.
- The test for "is this about the camera?" was too broad: any question starting "What is" counted, so "What is the
  capital of France?" got the camera view, the rules and the check. A question now counts if it uses a seeing word
  ("see", "look", "camera", "in front", "in the room", "anyone"), or names an object the detector knows together
  with "how many", "is there", "doing" or similar.
- The camera rules now forbid tables, furniture, rooms and positions unless detected (0.3.6: "two cups on the table
  to my left").
- iPad: template comments appeared twice, because their text was sent with the audio as well as on screen. The
  page also showed the raw change ("Camera: 1 person appeared (1 now)") before each comment. Both removed.

### Results, 9 Dec 2026, 13:23-13:31

Live session, 0.3.5 template comments (9 comments, iPad camera, no questions):

| | 3b model comments, 9 Dec (0.3.1) | Template comments (0.3.5) |
|---|---|---|
| Change to speech, median / mean / worst | 8.45 / 9.9 / 16.6 s | **1.76 / 2.3 / 6.9 s** |
| Comments with a wrong object, count or event | 1 of 13 | 0 of 9 |

The worst (6.9 s) waited 6.3 s for the 8 s gap between comments; the rest took 1.4-2.4 s (1-1.8 s confirmation plus 0.2-0.7 s speech synthesis).

Prompt benchmark, 0.3.6 (llama3.2:3b):

| | 0.3.4 | 0.3.6 |
|---|---|---|
| Camera question, first word (median / 90th percentile) | 3.07 / 4.80 s | 1.78 / 4.49 s |
| Camera answers failing the check | 0% | 25% ("two cups on the table", the table not detected) |
| General question, first word | 0.80 / 0.87 s | 0.83 / 0.91 s |

- Camera rules in the cached system prompt made camera questions faster, and answers are full sentences
  ("I can't see a dog in the room."), though not always starting "I can see" ("There are two cups.").
- **Regression:** the rules leaked into general questions. "What is the capital of France?" got "I can see the Eiffel
  Tower..."; "Give me one tip for sleeping better" got "I can't tell that from the camera." The camera rules must
  only reach questions about the camera.

## Changes in 0.3.6 (full-sentence camera answers)

- Camera answers are asked for as a full spoken sentence starting "I can see", naming only the listed objects with
  their counts in words, and "I can't see a dog" for anything not listed (0.3.4 gave "2 cups, 1 person" and
  "No, I can't tell.").
- The camera rules moved from the question into the system prompt (`vision.camera_rules`, added when the camera is
  on). The system prompt is the same for every question and stays in Ollama's cache, so only the detector results
  and the question are read afresh: about 40 tokens instead of about 85, roughly 1.5 s instead of 3 s with 3b.
- `bench_prompts.py` now runs camera and general questions with the camera rules in the system prompt, as the
  assistant does with the camera on, and records template comments without a model request.

## Changes in 0.3.5 (template comments)

Scene comments are now built in code from the detector's counts, without the language model (`vision.commentary: template`,
the default). "1 cup appeared (1 now)" becomes "A cup appeared."; two cups leaving becomes "Two cups left; none now."
Changes of one kind are grouped: "A bed and two chairs appeared. The dining table and the potted plant left."
- No model step: the 1-2 s first word, the 2-4 s of writing, retries and the grounding check are gone for comments.
  Change to speech should be about the 1 s confirmation plus speech synthesis.
- A template comment can only name objects the detector reported (a test checks every combination of counts).
- The model is no longer loaded in `--watch` mode, and Ollama is free for questions while comments are spoken.
- `vision.commentary: llm` brings back model-written comments for comparison. Template rows carry `template` in the
  `events` column, and their model columns are empty.

### Prompt benchmark, 9 Dec 2026, 13:00 (llama3.2:3b, 0.3.2 vs 0.3.3 vs 0.3.4 prompts)

| llama3.2:3b | 0.3.2 | 0.3.3 | 0.3.4 |
|---|---|---|---|
| Camera question, first word (median / 90th percentile) | 10.4 / 13.2 s | 0.83 / 8.85 s | 3.07 / 4.80 s |
| Scene comment, first word | 1.94 / 2.41 s | 1.02 / 1.44 s | 0.92 / 1.17 s |
| General question, first word | 0.91 / 7.55 s | 0.86 / 4.13 s | 0.80 / 0.87 s |
| Camera answers failing the check | 75% | 0% | 0% |
| Comments failing the check | 0% | 25% | 50% |

- With the camera view after the history, Ollama reads only the new part of a camera question (about 85 tokens, around 3 s).
  In 0.3.3 a question either matched the previous prompt exactly (0.5 s, only in the benchmark's repeats) or was read in full
  (about 9 s). In real use the scene changes between questions, so 0.3.4's 3-5 s is the realistic figure, against about 9 s before.
- General questions now reuse the cached system prompt and history every time: the slowest fell from 4.1 to 0.9 s.
- Comments are now bare lists ("1 person", "1 cup") that don't say what changed. Half fail the check, because the count given
  is the number that appeared or left, not the number now. Without an example the model doesn't write a sentence; with one it copied it.
- Camera answers stay grounded but terse ("2 cups, 1 person"; "No, I can't tell." for "Is there a dog?").

## Changes in 0.3.4 (fixes from the prompt benchmark)

- Default model back to `llama3.2:3b`: 1b invented objects with either prompt.
- The comment prompt has no example any more, and the change is sent as "Change: 1 cup appeared (1 now)". Both models had copied the example "1 more cup (2 now)".
- The camera view now goes into the question itself, after the conversation history, instead of a system message before it. The system prompt and history then stay the same when the scene changes, so Ollama can reuse them from its cache instead of re-reading them at about 26 tokens/s.
- The check ties a number followed by "now" to the one object named in the sentence ("1 more cup appeared; there are two now" with one cup is rejected). It also accepts "no longer" up to six words after the object, which fixes the wrongly rejected "1 cell phone and 2 cups are no longer visible".

## Changes in 0.3.3 (shorter prompts, 2048-token context)

The model's first word was the largest segment (3.3-4.1 s), and on a CPU much of it is the time taken to read the prompt.

| Request | Prompt size in 0.3.2 | Prompt size in 0.3.3 |
|---|---|---|
| Scene comment | about 720 characters (rules plus the change and the full scene) | about 290 (shorter rules, the change only) |
| Camera question | about 1,720 (rules, example, 6 history turns) | about 770 (shorter rules, 3 history turns) |
| General question | about 1,080 (6 history turns) | about 530 (3 history turns) |

- Context window fixed at 2048 tokens (`llm.num_ctx`) for every request and for the warm-up, so Ollama never reloads the model when it switches between questions and comments.
- History trimmed to fit the window, oldest first. Ollama would otherwise drop the start of the prompt, where the rules are (FMEA #38).
- Answers capped at 120 tokens, comments at 24.
- The grounding check now reads counts written as digits ("1 person"), and rejects "another person" when nobody is in view. Both let wrong 1b comments through in 0.3.2.
- Ollama's own `prompt_eval_count`, prompt processing time and load time are logged for every request (`llm_prompt_tokens`, `llm_prompt_ms`, `llm_load_ms`), and `compare_runs.py` reports them.

To measure the prompts on their own, without a camera session: `python scripts/bench_prompts.py` (see the README).

### Prompt benchmark, 9 Dec 2026 (`bench_prompts.py`, 2 repeats, 0.3.2 prompts against 0.3.3)

Prompt tokens fell by half for every request type (camera questions 472 → 236, comments 190 → 97, general 325 → 177).
On this CPU, Ollama reads an uncached prompt at about 26 tokens/s with 3b and 45 tokens/s with 1b. The first
word therefore depends mostly on how much of the prompt is new to Ollama, rather than on the model's writing speed.

| Model's first word (median / 90th percentile) | 1b, 0.3.2 | 1b, 0.3.3 | 3b, 0.3.2 | 3b, 0.3.3 |
|---|---|---|---|---|
| Camera question | 6.61 / 8.36 s | 0.51 / 5.44 s | 11.14 / 14.14 s | 0.83 / 8.85 s |
| Scene comment | 1.09 / 1.52 s | 0.60 / 0.89 s | 1.76 / 2.32 s | 1.02 / 1.44 s |
| General question | 0.52 / 4.18 s | 0.50 / 2.26 s | 0.91 / 6.80 s | 0.86 / 4.13 s |

| Accuracy | 1b, 0.3.2 | 1b, 0.3.3 | 3b, 0.3.2 | 3b, 0.3.3 |
|---|---|---|---|---|
| Camera answers failing the check | 75% | 75% | 75% | **0%** |
| Comments failing the check | 19% | **88%** | 0% | 25% |
| Comments over 12 words | 13% | 13% | 63% | 0% |

- The 3b camera answers improved most: no invented objects (0.3.2: "a small Christmas tree in the corner", "one dog in the room").
- The new comment prompt backfired. Both models copied its example "1 more cup (2 now)": 1b produced lines like "2 chairs (2 now)", and 3b said "1 more cup appeared; there are two now" with one cup in view, which the check misses because "two now" has no object word.
- The check wrongly rejected "1 cell phone and 2 cups are no longer visible": the "no longer" was too far from "cell phone".
- 1b invents objects and actions with either prompt, so it isn't suitable for camera use on its own.
- The 90th percentiles are the requests whose prompt start was not cached. The camera context sits before the history, so a new scene makes Ollama re-read the history too.

## Changes in 0.3.2 (smaller language model)

The default model is now `llama3.2:1b` instead of `llama3.2:3b`. "First word" (model first token) was
the largest remaining segment at about 3.8 s, and a 1B model should start answering sooner on a CPU.
The risk is weaker instruction-following: watch `retry_rate` and `blocked_rate` (invented objects) and
answer quality, and compare against the 0.3.1 rows. The build label now includes the model
(`llm=llama3.2:1b`), so runs with `--model llama3.2:3b` are grouped separately.

## Comparing

Every log row now carries a `build` label (version, commit and key settings), so runs never get mixed up.
After a session, from the project folder:

```
python scripts/compare_runs.py
```

This prints each segment's median for every build found in `logs/`, with the change against the baseline.
To freeze a new reference point: `python scripts/compare_runs.py --save-baseline docs/perf/<name>.json`.

For a fair comparison, repeat the same kind of session as the baseline: about 15 camera changes with the
iPad camera (`--serve --watch --camera ipad`) and a set of spoken questions.

## Results

| Date | Build | Change to speech | Queue + sentence | First word | Speech recognition | Whisper timeouts |
|---|---|---|---|---|---|---|
| 2026-12-08 | 0.1 (baseline) | 11.98 s | 6.22 s | 3.50 s | 6.92 s | 38% |
| 2026-12-08 | 0.2.0+3d14ef4 (8 comments, 5 questions) | 11.18 s (mean 15.3 → 11.2 s, worst 27.8 → 15.9 s) | 4.33 s (worst 21.1 → 6.7 s) | 3.79 s | 5.15 s | 40% (2 of 5) |
| 2026-12-08 | 0.2.0+3d14ef4 (full run: 20 comments, 7 questions) | 8.00 s | 2.64 s | 3.66 s | 10.01 s | 57% (4 of 7) |
| 2026-12-08 | 0.3.0+2e29f68 (38 comments, no questions) | 6.94 s | 1.70 s | 3.54 s | – | – |
| 2026-12-08 | 0.3.1+b23bd10 (first 8 comments, read mid-session) | 7.97 s | 2.32 s | 3.79 s | – | – |
| 2026-12-08 | 0.3.1+b23bd10, llama3.2:3b (full run: 35 comments in 21 min, no questions) | 13.02 s | 3.99 s | 4.13 s | – | – |
| 2026-12-09 | 0.3.1+b23bd10, llama3.2:3b (13 comments in 23 min, no questions) | 8.45 s | 2.66 s | 4.00 s | – | – |
| 2026-12-09 | 0.3.2+63f41d3, llama3.2:1b (11 comments in 3 min, no questions) | 9.26 s | 1.50 s | 3.25 s | – | – |

Comment quality per build (camera):

| Build | Comments per minute | Comments reversing the previous one within 30 s | Answers retried / discarded |
|---|---|---|---|
| 0.2.0 | 0.9 | 53% | not checked |
| 0.3.0 | 2.4 | **78%** (the cell phone flicker) | 0% / 0% |
| 0.3.1 | 1.6 | **14%** (1 of 7: a person leaving while the laptop stayed) | 12% / 12% (1 of 8) |
| 0.3.1, llama3.2:3b (8 Dec, full run) | 1.7 | not computed | 31% / 20% (11 and 7 of 35) |
| 0.3.1, llama3.2:3b (9 Dec) | 0.6 | not computed | 0% / 0% (0 of 13) |
| 0.3.2, llama3.2:1b (9 Dec) | 4.1 (changes made quickly) | not computed | 18% / 9% (2 and 1 of 11) |

Notes on the 0.3.2 run (llama3.2:1b on 9 Dec, against llama3.2:3b on 8 and 9 Dec, camera only):

| Measure | 3b, 8 Dec (35) | 3b, 9 Dec (13) | 1b, 9 Dec (11) |
|---|---|---|---|
| Model first word, median / 90th percentile | 4.13 / 4.69 s | 4.00 / 4.55 s | 3.25 / 4.87 s |
| Change to speech, median / mean / worst | 13.0 / 15.0 / 28.1 s | 8.45 / 9.9 / 16.6 s | 9.26 / 12.2 / 26.8 s |
| Change to speech, comments not retried (median) | 10.7 s | 8.45 s | 8.7 s |
| Retried / discarded | 31% / 20% | 0% / 0% | 18% / 9% |
| Spoken comments with a wrong object, count or event | 6 of 28 (21%) | 1 of 13 (8%) | 4 of 10 (40%) |
| Median time between scene changes | 17 s | 16 s | 12 s |
| Frame to YOLO / YOLO time (median) | 48 / 102 ms | 35 / 96 ms | 44 / 88 ms |

- 1b's first word was 0.75–0.9 s faster at the median, but its slowest 10% were no faster.
- Retries drive the end-to-end time. A retried comment takes about 21 s, because the model is asked twice, and the comments queued behind it wait too. The 8 Dec 3b run retried 31% of comments, which is why its median (13.0 s) was worse than 1b's (9.26 s). The 9 Dec 3b run retried none.
- The scenes changed at a similar pace in all three runs (12–17 s apart), so pace doesn't explain the differences.
- 1b gets facts wrong about twice as often as 3b, and it also invents actions ("sitting down") and once echoed its own prompt layout. Most of these passed the grounding check, for two reasons. Counts written as digits ("1 person") aren't read, only words ("one person"), and 1b copies the digit style of its prompt. Actions and positions aren't checked (SyR-50). 3b invents actions too ("standing to the right"), but less often.
- Neither model's camera runs included spoken questions, so speech recognition and question-to-answer times weren't measured.

Notes on the 0.2.0 run:
- Merging queued comments removed the backlog: the worst change-to-speech fell from 27.8 s to 15.9 s and the mean by 27%. The median moved only 7%, because the remaining time is mostly the model.
- Text-to-speech start rose from 0.88 to 1.57 s (median). The sample is small (8) and spread out (0.6–1.9 s), so this needs a longer run before acting on it.
- Speech recognition was 26% faster, but 2 of 5 questions still hit the 10 s timeout. At about 5 s, `base.en` is far slower than expected for short questions, which points to long or noisy recordings rather than model size. Utterance length isn't logged yet, so this can't be confirmed from the logs.
- Model replies invented details that YOLO cannot see ("a second mouse" when one was detected; "standing in front of a door", and doors aren't a YOLO class). That is FMEA #29 occurring in practice.
