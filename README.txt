ECHO ARCADE (Crew Edition)
==============================
PRIVATE: this edition has the faces of the club's officers, advisers and
teachers built in. Share it only with the people shown, and get their
permission (and a parent/guardian's for students) before posting it
anywhere public. For public sharing use the Public Edition instead.

HOW TO PLAY
  Arcade/index.html   -> double-click to open the menu with all four games
  Standalone/         -> four separate game pages; keep the Shared/ folder beside it

Works offline in any modern browser.


HAND CONTROL / CAMERA
  Shared/hand-detection.js   -> one shared hand detection engine for all games
  Keep the full Echo-Arcade-Crew-Edition folder structure together; each game page
  loads this shared file using a relative path. Do not move a game HTML by itself.
  Shared/HAND-DETECTION-NOTES.md -> calibration, setup, limits, and developer API

  Press Start camera, keep hands out of view during the brief background
  calibration, then wave a hand to join. Recalibrate after moving the camera
  or changing the room lighting. Camera frames are processed locally.


AI HAND DETECTION
-----------------
The shared detector in Shared/hand-detection.js now uses MediaPipe Gesture
Recognizer as its primary engine (21 landmarks + trained gesture labels).
The AI runtime/model are loaded on first camera start and require internet;
if they cannot load, the calibrated local classical-vision fallback is used.
See Shared/HAND-DETECTION-NOTES.md for setup, privacy, troubleshooting,
performance notes and validation limits.
