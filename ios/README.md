# Heel (iPhone app)

Controller app for the Unitree Go2 through the hub (`go2hub/`). Contracts: `docs/PROTOCOL.md`.
Build (iPhone only, never a Simulator): `xcodegen generate && xcodebuild -project Heel.xcodeproj -scheme Heel -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build`.

## Drive screen
- **Sticks:** left = walk and turn, right = strafe. Stop / Hold to kill in the centre.
- **View button** (round, next to the camera menu) cycles the layout, kept across launches:
  1. camera + LiDAR picture-in-picture
  2. camera + second camera PiP (default: the rider phone's front camera, which looks backward)
  3. split screen: the two cameras side by side
  4. LiDAR + camera PiP
- **Tap the PiP** to swap it with the main view.
- **Camera menu:** which camera is the main one (dog camera, rider back / front, Watch cameras).
- **Top centre:** alerts only, then they fade (you took over, controller changed, Watch rule fired, report ready, link lost / back, zoom level, view). Nothing there when all is quiet.

## Rider camera zoom (rider phone back camera; Drive main view and full screen)
Works like the iPhone Camera app:
- **Pinch** to zoom, 0.5x to 15x. The rider phone switches ultrawide / wide / tele by itself, crops its 4K capture up to 2x around the point you pinch (full detail in the 1080p stream), then uses sensor zoom.
- **Drag** while zoomed to pan.
- **Double tap** to go back to 1x.
- A pill at the top centre shows the factor while it changes.

## Listen / Talk
Speaker and mic buttons under the camera menu (and on the rider camera full screen) when the dog has a mic / speaker (the rider phone): Listen = hear the dog, Talk = speak through the dog (pilot only; tap again to stop).

## Rider mode (Home > Rider)
The phone mounted on the dog's back: streams its back (forward) and front (backward) cameras, upright in any mount orientation, takes 4K stills on request, listens and speaks.
