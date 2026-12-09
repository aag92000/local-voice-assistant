# Local Voice and Vision Assistant: Stakeholder Requirements

As of 9 December 2026 · Owner: Agish George · Exported from the requirements doc; derived system requirements are in [system-requirements.md](system-requirements.md).

## Purpose and scope

This specification lists 39 stakeholder requirements and 6 design constraints for the local voice and vision assistant (repository [aag92000/local-voice-assistant](https://github.com/aag92000/local-voice-assistant)). Status is assessed against version 0.3.1 and the measured logs of 8 December 2026.

Scope covers the whole tool: voice conversation, the iPad front end, camera vision, answer accuracy, observability, reliability, delivery and documentation. Technology the owner did not ask for (YOLO26, faster-whisper, Piper, FastAPI) is a design decision, not a stakeholder requirement, and is not listed.

How to read the tables:

- **Source** says where each requirement came from: **U** = the owner asked for it (with date); **I** = it follows from an issue the owner reported; **D** = derived from the Project 5 brief the owner chose to build (real-time multimodal assistant: streaming, latency budget, resilience).
- **Requirements** use EARS patterns: ubiquitous ("The assistant shall…"), event-driven ("When…"), state-driven ("While…") and unwanted behaviour ("If…, then…").
- **Status** is the current state with its evidence: Met, Partly met, Not met or Not measured.

## Stakeholders and operating context

The owner is both the main user and the developer; the other stakeholders' needs are derived, not stated.

| Stakeholder | Interest | Basis |
| --- | --- | --- |
| Owner and developer (Agish George) | Builds, runs, measures and improves the tool; source of every U requirement | Stated |
| Household user | Talks to the assistant and hears comments about the room, by PC or iPad | Stated (the owner in this role) |
| Portfolio reviewers and hiring managers | Judge the project as evidence of production-grade AI engineering | Derived from the Project 5 brief |
| People in the camera's view | Are detected, counted and described; their speech may be recorded | Derived; no requirement stated yet (see Open points) |

Operating context:

- **Host:** Windows PC, CPU only, Python with a virtual environment, run from Command Prompt or PowerShell.
- **Language model:** Ollama on the same PC: llama3.2:3b (llama3.2:1b was tried in 0.3.2 and 0.3.3, and invented objects too often).
- **Front ends:** the PC's own microphone, speaker and webcam, or an iPad in Safari over the home Wi-Fi (HTTPS) as microphone, speaker and camera.
- **Setting:** rooms in the owner's home; English speech.

## Design constraints

These are solutions the owner chose explicitly; they bind the design but are not needs in themselves.

| ID | Constraint | Source |
| --- | --- | --- |
| C-01 | The language model shall be run through Ollama. | U, 6 Dec |
| C-02 | The tool shall run on the owner's Windows PC, which has a CPU only (no GPU). | U, 6 Dec and 8 Dec |
| C-03 | All code shall be held in a GitHub repository under github.com/aag92000. | U, 6 Dec |
| C-04 | The iPad shall be usable as the voice front end and as the video capture device. | U, 7 Dec and 8 Dec |
| C-05 | Objects shall be checked against the COCO object classes. | U, 8 Dec |
| C-06 | The language model's temperature shall be 0 for every answer or comment that uses the camera. | U, 8 Dec |

## Stakeholder requirements

Of the 39 requirements, 30 are met, 5 are partly met, 1 is not met and 3 are not measured. The gaps are reliable speech recognition, overall response time, and grounded wording beyond object names.

### Platform and delivery

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-01 | The assistant shall run entirely on the owner's PC, with no cloud AI service. | U, 6 Dec; D | Inspection | Met | Ollama, Whisper, YOLO and Piper all run locally |
| StR-02 | The assistant shall be usable on a PC with a CPU only. | U, 8 Dec | Demonstration on the owner's PC | Partly met | Runs, but CPU load drives the speech and model delays (StR-09, StR-11) |
| StR-03 | All source code and documentation shall be kept in the owner's GitHub repository. | U, 6 Dec | Inspection | Met | aag92000/local-voice-assistant |
| StR-04 | When a new version is published, the owner shall be able to take it with one git pull and a restart. | U, 8 Dec | Demonstration | Met | Used for 0.2.0, 0.3.0 and 0.3.1 |
| StR-05 | The owner shall be able to install or reinstall the tool on Windows with documented steps that work in Command Prompt and PowerShell. | I, 6 and 7 Dec | Demonstration | Met | Setup script uses the installed Python; README commands carry no inline comments |

### Voice interaction

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-06 | The user shall be able to ask a question by voice and hear a spoken answer. | U, 6 Dec | Demonstration | Met | PC microphone and iPad modes |
| StR-07 | The assistant shall treat a question as finished only after about 2 s of silence, so that natural pauses do not cut it off. | U, 7 Dec | Test with recorded questions containing pauses | Met | 2 s rule in place and unit-tested; not yet confirmed on recordings |
| StR-08 | If the language model has not started answering 10 s after the question, then the assistant shall say a short holding phrase, and shall not say it earlier. | U, 7 Dec | Test | Met | "Give me a moment" at 10 s; unit-tested |
| StR-09 | When the user asks a question by voice, the assistant shall understand it without the user having to repeat it. | I, 8 Dec logs | Log analysis: share of questions lost | Not met | 4 of 7 questions (57%) hit the 10 s speech-recognition timeout on 8 Dec |
| StR-10 | The user shall be able to type a question instead of speaking. | D | Demonstration | Met | Text mode on the PC; text box on the iPad page |
| StR-11 | The assistant shall answer quickly enough for natural conversation (target to be agreed). | D; U, 8 Dec | Log analysis against the agreed target | Partly met | Question to first audio: median 11.4 s (7 questions, 8 Dec) |

### iPad front end

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-12 | The user shall be able to use an iPad browser as the microphone and speaker, with no app to install. | U, 7 Dec | Demonstration | Met | Safari page served by the PC |
| StR-13 | The user shall be able to use the iPad's back or front camera as the video source. | U, 8 Dec | Demonstration | Met | 640 px JPEG frames at 4 fps; camera flip button |
| StR-14 | The iPad shall show each question and reply as text while the reply is spoken. | U, 8 Dec; D | Demonstration; log of display time | Met | Text appears sentence by sentence; display time logged |
| StR-15 | When the iPad reconnects or a second device connects, the new connection shall take over without a server restart. | I, 7 Dec | Test | Met | Takeover unit-tested after the reconnect lock fault |
| StR-16 | The iPad link shall work over the home Wi-Fi with an encrypted connection, as the browser requires for microphone and camera. | D | Demonstration | Met | HTTPS with a self-signed certificate |

### Vision

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-17 | The assistant shall detect objects in the camera view and use them to answer the user's questions about the scene. | U, 8 Dec | Demonstration | Met | Detected objects, counts and positions passed to the model |
| StR-18 | The user shall be able to choose the PC webcam, the iPad camera or a video file as the camera source. | U, 8 Dec | Demonstration | Met | Selected by a start-up option |
| StR-19 | When objects appear or leave the view, the assistant shall comment on the change by voice. | U, 8 Dec | Demonstration | Met | Watch mode |
| StR-20 | While the scene is unchanged, the assistant shall not repeat a comment or announce that nothing is recognised. | U, 8 Dec | Log analysis: comments reversed within 30 s | Partly met | Reversals fell from 78% (0.3.0) to 14% (0.3.1) |
| StR-21 | While the assistant is answering a question, camera processing shall not slow the answer down. | I, 8 Dec logs | Log analysis with and without the camera | Not measured | Detection drops to 1 fps during answers; effect on answer time not yet isolated |
| StR-22 | When the scene changes, the comment shall describe the scene as it is now and arrive promptly (target to be agreed). | I, 8 Dec logs | Log analysis against the agreed target | Partly met | Queued changes are merged; change to first word: median 7.97 s (0.3.1) |
| StR-37 | The owner shall be able to see, on the PC, the camera picture with a box and the class name for each detected object. | U, 9 Dec | Demonstration | Not measured | Camera window built and tested in code (0.3.7); not yet seen on the owner's PC |
| StR-38 | The assistant shall recognise the members of the household by name in comments, camera answers and the camera window, after they have been added from photos on the iPad. | U, 9 Dec | Demonstration; log review | Not measured | Built and tested in code (0.4.0); accuracy on the owner's family not yet measured |
| StR-39 | Face data shall stay on the owner's PC, be removable per person, and log files shall say "known person" instead of names. | U, 9 Dec; D | Test; Inspection | Met | Only fingerprints stored, in faces/ (excluded from git); Delete on the iPad page or scripts/faces.py; logs redacted |

### Answer accuracy

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-23 | Answers and comments that use the camera shall describe only the objects and counts the detector reported. | U, 8 Dec | Test; log review of replies | Partly met | Object names and counts are checked; positions and actions are not |
| StR-24 | If an answer mentions an object or count the detector did not report, then the assistant shall discard it and ask the model once more, naming the error. | U, 8 Dec | Test | Met | Retry with feedback; unit-tested |
| StR-25 | If the second answer also fails the check, then the assistant shall tell the user that the language model hallucinated and ask them to try again. | U, 8 Dec | Test | Met | Fallback phrase spoken; unit-tested |
| StR-26 | A sentence that fails the check shall be neither spoken nor shown. | U, 8 Dec | Test | Met | Each sentence is checked before display and speech |
| StR-27 | Each retried or blocked answer shall be logged, so that the hallucination rate can be tracked across versions. | U, 8 Dec | Inspection of logs | Met | Retry and block rates in the comparison report |

### Observability and improvement

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-28 | The tool shall measure and log, for each camera event: frame transfer from the iPad to the detector, detection time for the last image, camera context to model response, and model response to display on the PC. | U, 8 Dec | Inspection of logs | Met | Columns uplink, wait, frame_to_yolo, detect, context_to_first_token, text_display |
| StR-29 | The tool shall log the time of each stage of every voice turn to a file the owner can chart. | U, 6 and 8 Dec | Inspection; chart produced | Met | Latency CSV files; charts made on 8 Dec |
| StR-30 | Each log record shall identify the build (version, code commit and model settings) that produced it. | U, 8 Dec | Inspection | Met | Build column, e.g. 0.3.1+commit stt=base.en yolo=480@8 |
| StR-31 | The owner shall be able to compare a run with a saved baseline and see which stages are the largest bottlenecks. | U, 8 Dec | Demonstration | Met | Comparison script and 8 Dec baseline; results table in the performance notes |

### Reliability

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-32 | If a log file is open in another program, such as Excel, then the assistant shall keep running and log to a new file. | I, 8 Dec | Test | Met | Falls back to a timestamped file with one warning |
| StR-33 | If the speaker, microphone or camera fails or disconnects, then the assistant shall keep running and report the problem. | I, 6 and 8 Dec | Test | Met | Playback errors caught; camera lost and restored messages |
| StR-34 | If the language model gives no answer within 30 s, then the assistant shall tell the user and return to listening. | D | Test | Met | Hard timeout with a spoken fallback; unit-tested |

### Documentation and safety analysis

| ID | Requirement | Source | Verification | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| StR-35 | The repository shall include architecture diagrams that map each logical function to the tool that implements it, for voice and for vision. | U, 7 and 8 Dec | Inspection | Met | [docs/architecture.md](../architecture.md): system context, function-to-tool table, voice, iPad link, vision, grounding and timing diagrams |
| StR-36 | The repository shall include a failure modes and effects analysis with risk priority numbers, updated when faults are found or fixed. | U, 7 Dec | Inspection | Met | [docs/FMEA.md](../FMEA.md), rows 1 to 37, latest updates for 0.3.0 and 0.3.1 |

## Open points

Four requirements cannot be fully verified until the owner sets a numeric target, and four scope questions are still open.

Targets to agree:

- [ ] StR-09: the share of spoken questions that must be understood first time (measured 43% on 8 Dec).
- [ ] StR-11: the maximum time from the end of a question to the first spoken word (measured median 11.4 s).
- [ ] StR-22: the maximum time from a scene change to the first word of the comment (measured median 7.97 s).
- [ ] StR-23: the acceptable rate of retried and blocked camera answers.

Questions to confirm:

- [ ] Should an unprompted camera comment that fails the check be dropped silently, rather than saying "the language model hallucinated, please try again"?
- [ ] Should the check also cover positions (left, centre, right) and actions, which it does not check today?
- [ ] What may be kept about people in the camera's view and their speech: saved audio, frames and reply text in the logs, and for how long?
- [ ] Is the assistant limited to English and to the home network, or should other languages or remote use be supported?
