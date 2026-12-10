# Local Voice and Vision Assistant: System Requirements

As of 9 December 2026 · Owner: Agish George · Exported from the requirements doc; parents are in [stakeholder-requirements.md](stakeholder-requirements.md).

75 system requirements allocate the 39 stakeholder requirements and 6 design constraints to eight parts of the tool. Against version 0.4.3, 69 are met, 1 is partly met, 2 are not met and 3 are not measured.

## How to read

Each system requirement states what the tool must do in measurable terms, using the values in config.yaml for version 0.4.3.

- **ID:** SyR-01 to SyR-75, grouped by the part of the tool that implements them. The parts are shown in [docs/architecture.md](../architecture.md).
- **Parent:** the stakeholder requirements (StR) or design constraints (C) the requirement serves. "Added" marks the 6 requirements introduced by design with no stakeholder parent; the reason for each is given below.
- **Verification:** Test (unit or integration test in the repository), Log (analysis of measured runs), Inspection (code, config or documents) or Demonstration (run on the owner's PC and iPad).
- **Status:** against version 0.3.1. A system requirement can be met while its stakeholder parent is not; for example, the 10 s speech-recognition timeout works as specified, yet questions are still lost (StR-09).
- **Values:** numbers such as 2000 ms or 8 fps are current settings. Changing one in config.yaml changes the requirement, so update it here too.

## Voice input

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-01 | The system shall capture microphone audio as 16 kHz mono from the PC's default input device, or from a configured device. | StR-06 | Test | Met |
| SyR-02 | The system shall classify each audio frame as speech when the voice-activity probability exceeds 0.5. | StR-07 | Test | Met |
| SyR-03 | When 2000 ms of continuous non-speech follows speech, the system shall end the utterance and send it for recognition, including the 300 ms of audio before speech began. | StR-07 | Test | Met |
| SyR-04 | When an utterance reaches 30 s, the system shall end it and send it for recognition. | Added | Test | Met |
| SyR-05 | While the assistant is speaking, the system shall not treat incoming audio as a new question. | Added | Test | Met |
| SyR-06 | Where recording is enabled, the system shall save each utterance as a WAV file and be able to replay saved files through the pipeline. | StR-09 | Demonstration | Met |
| SyR-07 | The system shall transcribe speech on the PC with the faster-whisper base.en model, int8 on the CPU, with greedy decoding (beam size 1). | StR-01, StR-02, C-02 | Inspection | Met |
| SyR-08 | If transcription has not finished 10 s after the utterance ends, then the system shall abandon it and ask the user to repeat the question. | StR-09, StR-11 | Test | Met |
| SyR-09 | The system shall transcribe a 10 s utterance within a time to be agreed on the owner's PC. | StR-09 | Log | Not measured |
| SyR-10 | If transcription returns no words, then the system shall say "Sorry, I didn't catch that. Could you say it again?" and return to listening. | StR-09 | Test | Met |

SyR-09 is not measured because utterance length is not yet logged (see SyR-58).

## Language model and dialogue

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-11 | The system shall generate answers with the llama3.2:3b model served by Ollama on the same PC (localhost:11434). | StR-01, C-01 | Inspection | Met |
| SyR-12 | The system shall stream the model's output and pass each complete sentence to display and speech as soon as the sentence ends. | StR-11, StR-14 | Test | Met |
| SyR-13 | The system shall instruct the model to answer in short spoken sentences, with no markdown, lists, code or emoji. | StR-06 | Inspection | Met |
| SyR-14 | The system shall give the model up to the last 3 question-and-answer turns as conversation context, dropping the oldest first when the prompt would not fit the context window (SyR-68). | Added | Test | Met |
| SyR-15 | The system shall keep the model loaded in memory for 30 min after each request. | StR-11 | Inspection | Met |
| SyR-16 | The system shall limit an answer to 120 tokens; where comments are set to be written by the model, it shall limit a comment to 24 tokens and send the change only, not the full scene. | StR-11, StR-22 | Inspection | Met |
| SyR-17 | If the model has produced no text 10 s after the end of the question, then the system shall say "Give me a moment." once, and shall not say it before 10 s. | StR-08 | Test | Met |
| SyR-18 | If the model has produced no text 30 s after the end of the question, then the system shall apologise, cancel the request and return to listening. | StR-34 | Test | Met |
| SyR-19 | If the model stops producing text for 10 s after it has started, then the system shall say that it lost its train of thought and return to listening. | StR-34 | Test | Met |
| SyR-20 | The system shall use temperature 0 and seed 42 for every answer or comment that includes camera context, and temperature 0.3 otherwise. | StR-23, C-06 | Test | Met |
| SyR-70 | For a question about the camera (one with a seeing word, or naming a detectable object with words such as "how many", "is there" or "doing"), the system shall add the detector results and use a camera system prompt, the usual one followed by rules to answer in a full spoken sentence starting "I can see" or "I can't see" and to name only listed objects with their counts in words, at temperature 0; every other question shall get neither the detector results nor the camera rules. | StR-06, StR-17, StR-23 | Test; Log | Not measured |

## Speech output

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-21 | The system shall synthesise speech on the PC with Piper (en_GB alba medium voice), and if Piper is unavailable or fails, then it shall use the Windows SAPI voice. | StR-01, StR-06, StR-33 | Test | Met |
| SyR-22 | The system shall start speaking the first sentence while later sentences are still being generated. | StR-11 | Test | Met |
| SyR-23 | The system shall resample speech to the output device's sample rate, and if playback fails, then it shall log the error and continue. | StR-33 | Test | Met |

## iPad link

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-24 | The system shall serve the iPad page and its WebSocket over HTTPS on port 8443 on all network interfaces, and shall create a self-signed certificate if none exists. | StR-12, StR-16, C-04 | Demonstration | Met |
| SyR-25 | The iPad page shall capture microphone audio, resample it from 48 kHz to 16 kHz in the browser and stream it to the PC. | StR-12 | Demonstration | Met |
| SyR-26 | The iPad page shall play each speech clip from the PC and report when it starts; if no report arrives within 5 s, then the PC shall carry on. | StR-12, StR-33 | Test | Met |
| SyR-27 | The iPad page shall send camera frames at up to 4 fps, scaled to 640 px wide, as JPEG at quality 0.7, from the back camera by default, and shall skip a frame while the previous one is still being sent. | StR-13, StR-21, C-04 | Demonstration | Met |
| SyR-28 | The system shall show reply text sentence by sentence on the PC console and the iPad, and shall record when the iPad displays each sentence. | StR-14, StR-28 | Test | Met |
| SyR-29 | When a new connection arrives while a session is active, the system shall close the old session, release its resources and serve the new one. | StR-15 | Test | Met |
| SyR-30 | The system shall estimate the iPad-to-PC clock offset from ping exchanges, using the one with the shortest round trip, and convert iPad timestamps to PC time. | StR-28 | Test | Met |
| SyR-31 | The server shall report its state at /health and its current timing figures at /metrics. | StR-29 | Test | Met |

## Vision

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-32 | The system shall take frames from the PC webcam, the iPad camera or a video file, as selected at start-up. | StR-18 | Demonstration | Met |
| SyR-33 | The system shall always process the newest available frame and discard older ones. | StR-22 | Test | Met |
| SyR-34 | If the newest frame is more than 2 s old, then the system shall treat the camera view as unavailable; it shall report the camera as lost or restored only after the first frame has arrived. | StR-33 | Test | Met |
| SyR-35 | The system shall detect and track COCO objects with YOLO26n on the CPU at 480 px image size, at no more than 8 detections per second. | StR-02, StR-17, C-02, C-05 | Inspection; Log | Met |
| SyR-36 | While speech recognition or the model is working, the system shall limit detection to 1 frame per second. | StR-21 | Test | Met |
| SyR-37 | The system shall count a newly seen object only at confidence 0.5 or above, and shall keep counting an object it is already tracking down to confidence 0.3. | StR-20 | Test | Met |
| SyR-38 | The system shall count an object as gone only after it has been missing for 4 s. | StR-20 | Test | Met |
| SyR-39 | The system shall report a change in the scene only after the change has held for 2 s. | StR-20 | Test | Met |
| SyR-40 | The system shall speak at most one scene comment every 4 s, merging changes that arrive in the meantime into one comment. | StR-19, StR-20, StR-22 | Test | Met |
| SyR-41 | If a change reverses the previous spoken change within 30 s, then the system shall not speak it. | StR-20 | Test; Log | Partly met |
| SyR-42 | The system shall summarise the scene as object counts with a left, centre or right position, and shall add that summary to any question about the camera view, in the question itself after the conversation history, so that the system prompt and history stay unchanged between views. | StR-17 | Test | Met |
| SyR-43 | The system shall run one detection on a blank image at start-up, before processing real frames. | Added | Test | Met |
| SyR-44 | The system shall ignore any object classes listed in the configuration. | StR-20 | Test | Met |
| SyR-69 | When a scene change is confirmed, the system shall build the spoken comment from the detector's counts with fixed sentence templates, without the language model, grouping objects that appeared and objects that left ("A cup appeared.", "Two cups left; none now."); it shall speak only the sentences about arrivals and show sentences about departures as text only. | StR-19, StR-22, StR-23 | Test | Met |
| SyR-71 | While vision is running with the window setting on (the default), the system shall show on the PC the latest frame with a box, class name, confidence and tracking number for each detection, green for counted objects and grey for detections below the counting threshold, with the counts, YOLO time and frame rate; if the window cannot be opened, the system shall say so once and carry on without it. | StR-37 | Test; Demonstration | Met |
| SyR-72 | The iPad page shall let the user add a person by name from photos in the photo library, converting each to JPEG; the PC shall keep only a face fingerprint from the largest face in each photo, skip photos without a usable face, and report how many were used. | StR-38, StR-39 | Test | Met |
| SyR-73 | The system shall name a tracked person only when their face matches an enrolled person with a similarity of at least 0.42 and at least 0.05 more than any other person, checking each person track when it appears, then every 2 s while unknown and every 10 s once named, and at most 2 faces per frame. | StR-38 | Test; Log | Not measured |
| SyR-74 | When a person appears, the system shall wait up to 2 s for their face to be recognised before announcing, and if the name comes later shall announce it once ("Dad is here.", not repeated within 30 s); it shall use recognised names in template comments ("Dad appeared."), including merged ones, in the detector results given to camera questions, and on the camera window; the check shall reject an answer naming an enrolled person who is not recognised in view. | StR-38, StR-23 | Test | Met |
| SyR-75 | The system shall store face fingerprints only in faces/, excluded from git, delete a person's data on request from the iPad page or scripts/faces.py, and write "known person" instead of enrolled names in log files unless faces.log_names is set. | StR-39 | Test; Inspection | Met |

SyR-41 is partly met: 14% of comments in the 0.3.1 run still reversed the previous one within 30 s.

## Grounding check

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-45 | The system shall check each sentence of an answer or comment that uses the camera against the detected objects, recognising the 80 COCO class names and listed synonyms (for example phone for cell phone). | StR-23, C-05 | Test | Met |
| SyR-46 | The check shall reject a sentence that names a COCO object not detected, or an object the detector cannot see, such as a door, wall, window, furniture or decor. | StR-23 | Test | Met |
| SyR-47 | The check shall reject a sentence whose stated count differs from the detected count, including an object now counted as 0, whether the count is written in words ("one") or digits ("1"); it shall reject "another" or "more" for an object no longer in view, and a count followed by "now" ("there are two now") that differs from the count of the one object named in the sentence, and shall accept negated mentions such as "no cups" and counts of objects that left ("1 cup no longer in view"). | StR-23 | Test | Met |
| SyR-48 | The system shall run the check before a sentence is displayed or spoken. | StR-26 | Test | Met |
| SyR-49 | If a sentence fails the check, then the system shall ask the model once more, naming the rejected words and the detected objects; if the second answer also fails, then it shall discard it and say that the model described things the camera did not detect and ask the user to try again. | StR-24, StR-25 | Test | Met |
| SyR-50 | The check shall reject a sentence that states a position or action the detector did not report. | StR-23 | Test | Not met |
| SyR-51 | For a scene comment written by the model, the check shall accept the objects present both before and after the change. | StR-19, StR-23 | Test | Met |

SyR-50 is not met: positions and actions are not checked today (open point in the stakeholder requirements).

## Observability

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-52 | For each voice turn, the system shall log to logs/latency.csv the time of: end of speech, transcription done, camera context ready, model request, first token, first sentence, first audio, playback start, model done, text shown, reply shown and end of turn, with the derived durations, and Ollama's own prompt token count, prompt processing time and model load time. | StR-29 | Inspection | Met |
| SyR-53 | For each camera event, the system shall log to logs/vision_latency.csv: frame upload time, queue wait, frame to detector, detection time, change confirmation, camera context to first token, model first token, first audio, text display time and end-to-end time, and Ollama's own prompt token count, prompt processing time and model load time. | StR-28 | Inspection | Met |
| SyR-54 | Every log row shall carry a build label giving the version, code commit, language model, speech model, and detector image size and frame rate. | StR-30 | Inspection | Met |
| SyR-55 | The system shall log every retried and every blocked camera answer as an event, with the rejected words. | StR-27 | Test | Met |
| SyR-56 | The comparison script shall report the median and 95th percentile of each stage, the retry, block and speech-timeout rates for each build, and the change against a saved baseline. | StR-31 | Demonstration | Met |
| SyR-57 | The system shall print a status line to the console every 30 s and send detection figures to the iPad every 2 s. | StR-31 | Demonstration | Met |
| SyR-58 | For each utterance, the system shall log its length and the transcription time. | StR-09 | Inspection | Not met |

SyR-58 is not met: it is needed to explain the speech-recognition timeouts and to verify SyR-09.

## Reliability, delivery and documentation

| ID | Requirement | Parent | Verification | Status |
| --- | --- | --- | --- | --- |
| SyR-59 | If a log file cannot be opened or renamed, for example because Excel has it open, then the system shall write to a new timestamped file and warn once. | StR-32 | Test | Met |
| SyR-60 | If an existing log file has a different set of columns, then the system shall rename it and start a new file, so that formats are never mixed. | StR-30 | Test | Met |
| SyR-61 | The system shall read every tunable value (thresholds, timeouts, models, frame rates, phrases) from config.yaml, so that it can be changed without editing code. | Added | Inspection | Met |
| SyR-62 | The system shall install from a clone of the GitHub repository with one setup script on Windows with Python 3.10 to 3.13, run with python -m voice_assistant from Command Prompt or PowerShell, and update with git pull followed by a reinstall of its packages. | StR-03, StR-04, StR-05, C-03 | Demonstration | Met |
| SyR-63 | Each version shall pass all automated tests in the repository before it is pushed (118 tests at version 0.3.1). | Added | Test | Met |
| SyR-64 | After installation, the system shall send no data beyond the PC and the home network. | StR-01 | Inspection | Met |
| SyR-65 | The system shall accept typed questions, from the PC console in text mode and from a text box on the iPad page. | StR-10 | Demonstration | Met |
| SyR-66 | The repository shall contain architecture diagrams that map each function of the voice, iPad and vision paths to the tool that implements it. | StR-35 | Inspection | Met |
| SyR-67 | The repository shall contain a failure modes and effects analysis with risk priority numbers (severity × occurrence × detection), updated in each version that finds or fixes a fault. | StR-36 | Inspection | Met |
| SyR-68 | The system shall send every model request, for questions and for comments, with the same context window of 2048 tokens, and shall load the model with that window at start-up. | StR-11, StR-23 | Test | Met |

SyR-66 is met by [docs/architecture.md](../architecture.md); SyR-67 by [docs/FMEA.md](../FMEA.md). SyR-68 keeps Ollama from reloading the model when it switches between questions and comments; with SyR-14 it keeps the system prompt and camera rules inside the window, since Ollama drops the start of a prompt that is too long.

## Requirements added by design

Six requirements came from design decisions rather than a stakeholder need. Each should either be approved under the suggested parent or be removed.

| ID | What it adds | Why it was added | Suggested parent |
| --- | --- | --- | --- |
| SyR-04 | 30 s limit on one utterance | Stops background noise or a stuck microphone from holding a turn open indefinitely | StR-11 |
| SyR-05 | No listening while speaking | Stops the assistant hearing its own voice through the speaker and answering itself | StR-06 |
| SyR-14 | 3 turns of conversation history | Allows follow-up questions while keeping the prompt short enough for CPU speed | New StR on follow-up questions |
| SyR-43 | Warm-up detection at start-up | The first detection took 1.7 s on the CPU and distorted the 95th percentile of detection time | StR-28 |
| SyR-61 | All settings in config.yaml | Lets the owner tune and compare settings between runs without code changes | StR-31 |
| SyR-63 | Tests pass before each push | Protects the git pull and restart update path from regressions | StR-04 |

## Traceability

Every stakeholder requirement and design constraint is covered by at least one system requirement.

| Parent | Subject | System requirements |
| --- | --- | --- |
| StR-01 | Runs locally | SyR-07, 11, 21, 64 |
| StR-02 | CPU only | SyR-07, 35 |
| StR-03 | Code on GitHub | SyR-62 |
| StR-04 | Update with git pull | SyR-62 |
| StR-05 | Windows install | SyR-62 |
| StR-06 | Spoken questions and answers | SyR-01, 13, 21, 70 |
| StR-07 | Complete question captured | SyR-02, 03 |
| StR-08 | Holding phrase only after 10 s | SyR-17 |
| StR-09 | Understood first time | SyR-06, 08, 09, 10, 58 |
| StR-10 | Typed questions | SyR-65 |
| StR-11 | Conversational response time | SyR-08, 12, 15, 16, 22, 68 |
| StR-12 | iPad microphone and speaker | SyR-24, 25, 26 |
| StR-13 | iPad camera | SyR-27 |
| StR-14 | Reply text on the iPad | SyR-12, 28 |
| StR-15 | Connection takeover | SyR-29 |
| StR-16 | Encrypted Wi-Fi link | SyR-24 |
| StR-17 | Detect objects and answer | SyR-35, 42, 70 |
| StR-18 | Choice of camera source | SyR-32 |
| StR-19 | Comment on scene changes | SyR-40, 51, 69 |
| StR-20 | No repeated comments | SyR-37, 38, 39, 40, 41, 44 |
| StR-21 | Camera does not slow answers | SyR-27, 36 |
| StR-22 | Prompt, current comments | SyR-16, 33, 40, 69 |
| StR-23 | Only detected objects | SyR-20, 45, 46, 47, 50, 51, 68, 69, 70, 74 |
| StR-24 | Retry once | SyR-49 |
| StR-25 | Hallucination message | SyR-49 |
| StR-26 | Failed sentences not shown or spoken | SyR-48 |
| StR-27 | Retries and blocks logged | SyR-55 |
| StR-28 | Four camera metrics | SyR-28, 30, 53 |
| StR-29 | Stage timings for charts | SyR-31, 52 |
| StR-30 | Build label in logs | SyR-54, 60 |
| StR-31 | Comparison with baseline | SyR-56, 57 |
| StR-32 | Locked log file | SyR-59 |
| StR-33 | Device failures | SyR-21, 23, 26, 34 |
| StR-34 | Model timeout | SyR-18, 19 |
| StR-35 | Architecture diagrams | SyR-66 |
| StR-36 | FMEA with RPN | SyR-67 |
| StR-37 | Camera window | SyR-71 |
| StR-38 | Recognise household members | SyR-72, 73, 74 |
| StR-39 | Face data private and removable | SyR-72, 75 |
| C-01 | Ollama | SyR-11 |
| C-02 | Windows PC, CPU only | SyR-07, 35 |
| C-03 | GitHub repository | SyR-62 |
| C-04 | iPad for voice and camera | SyR-24, 27 |
| C-05 | COCO classes | SyR-35, 45 |
| C-06 | Temperature 0 with camera | SyR-20 |
