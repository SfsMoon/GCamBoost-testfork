# Ideas for later

Parked ideas for the Pro Res Zoom port. The work log is in FINDINGS.md.

## 1. Fine-tune the SR decoder for text and our real degradation

- Start from 4xNomos8kSC: the wide layout (`pre2`) if the phone test passes, otherwise the 256² one.
- Training pairs must be made with the real encoder. The network's input is the 341² wide latent, not a bicubic downscale.
- Degradation: optical blur + HDR+ denoise + downscale to the latent + about 0.007 latent noise. Calibrate it from real captures (section 2).
- Data: LSDIR subset plus text-heavy images (signs, plates, documents, Cyrillic and Latin). Mix real pairs with synthetic ones.
- Training: traiNNer-redux, GAN + perceptual loss, fp16, batch 6–8, 64² → 256² patches. 30–60k iterations, one night on an RTX 4060 (8 GB).
  - The pairs are built in the container and sent as one archive with a ready config and run.bat / run.sh.
  - The output `.pth` goes through `make_precompiled.py`.
- Avoid OCR-only losses. A loss that only asks "make OCR read string X" teaches the network to invent confident wrong digits.

## 2. Real paired captures from printed targets

- A generated PDF: random Latin and Cyrillic text, digits, phone numbers, plate-like strings, several fonts and sizes, ArUco markers in the corners.
- Print, mount and shoot at 30x–100x. A4 fills the 100x frame at about 20 m.
- A "dump" stub decoder (bilinear upscale of the latent, no SR) records exactly what the decoder sees.
- Align the rendered page to the capture with a homography from the markers. This gives pixel-aligned real pairs.
- Uses:
  - calibrate the synthetic degradation (blur and noise);
  - extra training pairs;
  - a fixed test set scored by OCR character accuracy, so models are compared by numbers.
- 50–150 frames are enough. Every sheet gives hundreds of patches.

## 3. Text-specific restoration (vivo-style)

- Text detector, then a text-SR network on each rectified crop, then paste back.
- Must run with an OCR check before and after. If the reading changes, keep the plain SR result.
- It belongs in the module's post-processing hook (CPU/GPU TFLite, dynamic crops), not in the static TPU decoder.
- Do it only after section 1. It is the riskiest step.

## 4. Self-contained build ("own GCam mod")

- Preferred: keep Google's APK and signature.
  - The LSPosed module ships our decoder packages in its own assets.
  - The hook points GCam at the module's files and no longer copies them into the MDD storage.
  - No manual `install_stub.sh`, and nothing of Google's is redistributed.
- A re-signed, modded APK is possible, but:
  - it needs a renamed package and smali patches redone for every GCam update;
  - it may lose privileged or vendor access that the stock signed app has. Check that the Edge TPU vendor service and the HDR+ paths still work for a re-signed app before investing in it.
- Removing models for other chips only makes the APK smaller. GCam never loads them on Tensor G3, so speed and quality do not change.
