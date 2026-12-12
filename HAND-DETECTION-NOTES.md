# Echo Arcade — Shared AI Hand Detection Engine

**Engine:** `Shared/hand-detection.js`  
**Runtime:** MediaPipe Tasks Vision, pinned SDK version `1.3.0`  
**Primary task:** Gesture Recognizer (21 hand landmarks + trained gesture labels)  
**Fallback:** Local calibrated YCbCr / motion / foreground tracker  
**Player capacity:** 1–4 player lanes, depending on the game page's existing `Hand.init({ max })` setting

---

## 1. What changed in this build

The earlier implementation was a classical computer-vision detector. It searched camera pixels for skin-like colours, foreground change, and motion, then tried to decide whether each connected blob was a hand. That design can be useful as a fallback, but colour similarity is not the same thing as understanding hand anatomy.

The new primary path uses a trained hand-and-gesture model. It provides a 21-point skeleton for each detected hand, handedness, and a gesture category. Echo Arcade uses those landmarks to locate the player's hand, estimate a stable control point, and verify a fist gesture. The detector no longer depends on a hand having a particular skin colour or contrasting with a calibrated room background when the AI model is available.

### Primary capabilities

- Trained palm/hand localization and 21 landmarks per detected hand.
- Trained gesture categories, including `Closed_Fist`, `Open_Palm`, and `Pointing_Up`.
- GPU delegate attempted first, with CPU inference fallback.
- Up to four requested hands, matching the four-player pages.
- Per-player horizontal lanes to keep cursors assigned to their existing game-player slots.
- Handedness-aware and motion-predicted association when a model returns multiple hands.
- Palm-centre cursor control for ordinary poses and index-tip control for pointing poses.
- One-Euro filtering to reduce jitter without making deliberate motion feel excessively delayed.
- Fist-click hysteresis: several confirmed frames are required to press, and an open pose is required to re-arm the gesture.
- Confidence, gesture, inference-time, and FPS diagnostics.
- 21-point skeleton rendering in the camera preview for visual calibration.
- Automatic fallback to the older camera-only classical detector if model files or runtime cannot load.

## 2. Model and runtime loading

The engine loads the JavaScript package and WASM runtime from a pinned CDN version and loads the model bundle from Google's public MediaPipe model storage.

- SDK: `@mediapipe/tasks-vision@1.3.0`
- Runtime entry: `vision_bundle.mjs`
- WASM directory: `.../tasks-vision@1.3.0/wasm`
- Model: `gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task`
- Primary CDN: jsDelivr
- Alternate CDN: unpkg

The model is initialized only after a player presses **Start camera**. This keeps pages that never use hand control from loading the model or consuming its memory. The first AI startup needs an internet connection to retrieve the SDK/WASM/model assets. Browsers may cache those resources after they have been fetched, but the project does not include a local copy of the model binary in this ZIP.

If both CDNs or the model host are unavailable, the engine starts the local classical-vision fallback rather than leaving hand controls unusable.

## 3. Detection pipeline

### Stage A — Camera frame

1. Request the front-facing camera at an ideal 640×480 and up to 30 FPS.
2. Keep camera frames inside the browser.
3. Mirror the preview so left/right movement matches the player's view.
4. Feed the live video element to the model recognizer using monotonically increasing timestamps.

### Stage B — Learned hand and gesture inference

The recognizer returns parallel arrays for detected hands. The engine reads:

- `landmarks`: normalized 2D positions of 21 key points.
- `worldLandmarks`: 3D hand geometry when supplied by the task.
- `handedness`: left/right classification and score.
- `gestures`: trained gesture categories and confidence scores.

The hand arrays are not treated as permanent player IDs. Their order can change, so Echo Arcade associates each detection to a player lane using location, recent movement, and handedness as supporting evidence.

### Stage C — Geometry validation

The engine calculates a palm reference from wrist and metacarpal landmarks, then checks the hand bounding span and geometry. It rejects malformed or degenerate landmark sets before they can move a cursor.

A secondary finger-flexion estimate is calculated from the four non-thumb fingers. It uses joint angles and fingertip-to-palm distances. This estimate is not a replacement for the trained gesture classifier; it is a cross-check to reduce single-frame gesture mistakes and to keep fist controls useful when the classifier is uncertain.

### Stage D — Player-lane association

The current game pages already define their player limit through `Hand.init({ max: 2 })` or `Hand.init({ max: 4 })`. The engine uses those existing values and does not rewrite the game rules.

- The camera view is divided into the same number of vertical lanes as active players.
- A hand is assigned by its palm centre, not by the extended fingertip, so pointing does not immediately move the hand into another player's lane.
- Unlocked lanes require repeated, spatially consistent detections before showing a cursor.
- Locked lanes favour the hand closest to a motion-predicted position.
- Handedness is a soft identity hint; it does not hard-lock a hand if the model briefly changes its classification.
- A short miss is tolerated. Longer loss hides the cursor and then releases the lane for a clean reacquisition.

For best multi-player behaviour, each player should remain in their own labelled camera lane. Four-player mode can request four hands, but actual throughput depends on the camera, CPU/GPU, browser, lighting, and how large the hands appear in the image.

### Stage E — Cursor anchor and smoothing

- For a detected `Pointing_Up` pose, the cursor uses the index fingertip.
- For other poses, the cursor uses a weighted palm anchor based on the wrist and metacarpal landmarks.
- The point is normalized into the player's own lane and mapped to the browser viewport.
- One-Euro filters smooth both axes. The speed-adaptive part of the filter reduces jitter while allowing faster movement to pass through with less lag.

### Stage F — Fist-click state machine

The trained `Closed_Fist` classification is preferred. Landmark flexion is the secondary signal. A click requires a short run of closed confirmations and can fire only once per closure.

The latch is released after a run of open-palm confirmations (or a clearly extended-finger geometry). This prevents a held fist from repeatedly activating the same control. Dwell-click behaviour stays in the existing shared UI layer.

### Stage G — Safe fallback

If model creation fails, model assets cannot be fetched, or three consecutive inference frames throw errors, the AI recognizer is closed and the classical detector takes over. The fallback retains:

- Brief room-background calibration.
- YCbCr skin likelihood combined with calibrated foreground difference and motion.
- Morphological mask cleanup and connected-component extraction.
- Player-zone isolation and temporal acquisition.
- Motion prediction, adaptive colour statistics, and One-Euro cursor filtering.
- Area/shape-based fist state with release latch.

This means the app still has a camera-control path when the AI files are unavailable, but the fallback is less robust than learned landmarks.

## 4. Player-facing setup

1. Open a game and select **Hand control**.
2. Press **Start camera** and grant camera permission.
3. Keep the hand clearly inside the camera view until its player-coloured cursor appears.
4. Move the palm to steer. Use an index-pointing pose for finer aiming.
5. Hold still over a button for dwell selection, or choose fist-click mode and close the hand once.
6. Re-open the palm before making another fist click.
7. Use **Recalibrate** if the hand has moved out of its lane or the tracker needs to be reset.

In fallback mode, the UI asks the players to keep hands out of view during the short room-background calibration. In AI mode, no empty-room calibration is required.

## 5. Performance and device scaling

The implementation requests a maximum of four hands because the game suite contains two-player and four-player modes. This is a requested model capacity, not a guarantee that every low-powered device can process four hands at a high frame rate.

The diagnostic output reports the selected delegate, recent inference time, and estimated inference FPS. If GPU initialization is unsupported, the engine retries with CPU. The game loop only processes the video at its existing frame cadence; inference time will vary by device and browser.

Recommended tuning order when a device feels slow:

1. Use one or two hands before using four-player mode.
2. Keep hands large enough in the camera frame to show clear finger separation.
3. Keep the camera stable and avoid severe motion blur.
4. Prefer the GPU delegate when it initializes reliably; CPU fallback is for compatibility.
5. Avoid running several camera-heavy browser tabs at once.

The model is not forced to run at a claimed fixed FPS. Actual performance is reported at runtime instead of inventing a benchmark.

## 6. Privacy and network behaviour

- Camera video is sent directly to the local browser-side MediaPipe task for inference; this project does not upload camera frames to an Echo Arcade server.
- First-time model setup downloads the runtime/WASM/model from public hosts.
- MediaPipe's published package privacy notice states that task inputs are processed on-device and are not sent to Google, while usage/performance metrics may be sent to Google.
- A browser may cache downloaded assets, but this ZIP does not contain the large model binary or MediaPipe WASM files.
- When the AI path cannot load, the fallback runs in the page using local JavaScript and canvas pixel processing.

For an environment requiring fully offline AI operation, the MediaPipe package, all matching WASM files, and the model binary must be bundled locally and the asset paths changed to local project-relative URLs. That binary bundle is not included in this build because network access was unavailable in the build environment to retrieve and verify those assets.

## 7. Troubleshooting

**AI model stays on “Loading”**  
Check the device connection and allow access to the public CDN/model hosts. If loading fails, the engine should switch to the classical fallback automatically.

**AI model starts but the cursor does not appear**  
Keep the full hand inside the camera view, bring it closer, hold it steady briefly, and avoid covering the fingertips. The preview skeleton can show whether the model has acquired a hand.

**Cursor feels jittery**  
Stabilize the camera, increase room lighting, and avoid very fast motion. The filter reduces noise but cannot remove blur or recover landmarks that the camera did not capture.

**Fist click fires too easily or not at all**  
Use a clear fully closed fist, then fully reopen the palm before the next click. Some hand orientations are harder for a front-facing 2D camera; keep the palm visible to the camera.

**Four-player mode is slow**  
Try fewer hands. Requesting four hands increases model workload and the camera may not capture four small/distant hands clearly.

**Fallback tracking is poor**  
Press Recalibrate with the room empty, keep the camera still, and use consistent lighting. This only affects the classical fallback.

## 8. Developer API

The existing public API is preserved for the eight game pages:

- `Hand.init(options)` — initialize with a game-specific `max` player count and callbacks.
- `Hand.button(className, label)` — create the existing hand-control settings button.
- `Hand.has(playerIndex)` — report whether that zero-based player currently has a visible tracked hand.
- `Hand.pos(playerIndex)` — return the player's screen position.
- `Hand.open()` — open hand-control settings.
- `Hand.stop()` — stop the camera stream and animation loop.
- `Hand.recalibrate()` — reset AI tracks or recalibrate the fallback, depending on the active engine.
- `Hand.isCalibrated()` — report whether the selected tracking path is ready.
- `Hand.diagnostics()` — return safe summary telemetry, not camera frames.
- `Hand.engineInfo()` — return engine/version/delegate/status/performance summary.
- `Hand.resetTracking()` — alias for the engine-aware recalibration action.

Player indices are zero-based in JavaScript. Game-specific `canClick`, `doClick`, and `repeat` callbacks remain owned by each game's existing integration code.

## 9. Validation performed for this ZIP

- JavaScript syntax checked with Node.js.
- Shared engine booted in a browser harness without page errors.
- All eight Arcade and Standalone game pages initialized with the shared detector.
- Existing player counts (2 or 4, matching each game) were preserved.
- Hand settings, Start camera, and Recalibrate controls remained present.
- Synthetic landmark tests distinguished open/closed finger geometry and verified fist latch/release behaviour.
- A mocked recognizer-output test acquired a hand, tracked 21 landmarks, latched/released a fist, and reacquired after a short loss.
- A four-hand mock test assigned one hand to each of the four player lanes.
- The actual MediaPipe runtime/model could not be live-initialized in the build environment because outbound asset downloads were unavailable.
- No real webcam accuracy benchmark was performed. Real-device tests are still needed to tune model confidence and responsiveness for the actual cameras used at the event.

## 10. Upstream references

- MediaPipe Hand Landmarker documentation: <https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker>
- MediaPipe Gesture Recognizer documentation: <https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer>
- MediaPipe Tasks Vision package: <https://www.npmjs.com/package/@mediapipe/tasks-vision>
- Gesture Recognizer model asset: <https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task>

The MediaPipe Tasks Vision package and model are provided under their upstream licensing terms (the package/model bundle is published under Apache 2.0). Review upstream notices before redistributing or modifying those assets.
