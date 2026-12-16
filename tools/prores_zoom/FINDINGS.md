# Findings: Pro Res Zoom ("centaur") model, GCam 11.3.038

## Where it lives

Not inside the APK. The APK has only MobileDataDownload manifests:

* `split_mdd_zoomplus_manifest_assets_module_p25.apk` → `assets/centaur_p25_manifest_config_default_variant.pb` (Pixel 10, Tensor G5)
* `split_mdd_zoomplus_manifest_assets_module_p26.apk` → `assets/centaur_p26_manifest_config_default_variant.pb` (Pixel 11)

There is no p23/p24 manifest, so a Pixel 8/9 never downloads anything.
Files come from `https://edgedl.me.gvt1.com/edgedl/mdi-serving/pixelcamera-centaur/<build>/<sha1>`
(p25 build `11422`, p26 build `19523`). They're public, no auth, SHA1 = file name.

## The 9 files (p25)

| sha1 (p25) | size | same on p26 | what it is |
|---|---|---|---|
| `fc68b16d…` | 895 MB | no | **UNet denoiser**: `sample[1,128,128,16]`, `encoder_hidden_states[1,77,1024]`, `timesteps[]` → `[1,128,128,8]`. TPU-compiled. Internal name `l8_c320_pixelsynth_model_soup_consistency_xid164763668_denoiser` |
| `a4f62875…` | 44 MB | no | **VAE decoder**: latents `[1,128,128,8]` → image `[1,1024,1024,3]`. TPU-compiled |
| `3721f30e…` | 21 MB | no | **VAE encoder**: image `[1,1024,1024,3]` → `[1,128,128,8]`. TPU-compiled |
| `31d53482…` | 9.5 MB | no | segmentation-like net, 640×640 uint8 in → multi-scale masks. TPU-compiled |
| `df87d79c…` | 2 MB | no | `[1,256,384,2]` → `[1,128,192,1]` (internal `MLPD_384x256_192x128`). TPU-compiled |
| `07847f86…` | 18 MB | **yes** | plain uint8 SSD-style detector (CPU/XNNPack). Not TPU-specific |
| `2be69bf8…` | 308 KB | **yes** | `.npy` float32 `[1,77,1024]`: precomputed text/conditioning embedding |
| `5f923d6a…` | 682 B | no | pipeline config: encoder → unet → decoder (`/data/local/tmp/gldm/*-graph-custom_op.tflite`) |
| `dee800d5…` | 144 B | **yes** | small float config (tiling/scales) |

Reading: a single-step (consistency-distilled) latent diffusion SR model.
Base width 320 and 1024-dim cross-attention with 77 tokens match a Stable
Diffusion 2.x-style UNet; latent has 8 channels, UNet input is 16 channels
(noisy latent + latent of the low-res crop). Around 900 MB of weights, which
fits ~0.9B params at int8.

## TPU blob format

The single `edgetpu-custom-op` holds: flatbuffer wrapper (version 25) →
**DGC0** package:

* **DWS0** workload: chip string **`buenos_b0`** (Tensor G5), ops
  `dwg_tpu_offload_async` / `dwg_barrier`, the TPU program bitstream.
* **DGD0** data: parameter blobs (`main_STAND_ALONE_params_Group_*`).

Not the Coral `DWN1` executable format, so there's no public schema. `dgc_dump.py`
walks it generically.

## What this means

* A G5 program can't run on G3 (different chip). It has to be recompiled.
* The on-device compiler exists on Pixel 8 Pro: `/vendor/lib64/libedgetpu_tflite_compiler.so`
  (+ `libedgetpu_litert.so`, `libdarwinn_hal.so`), but it needs a source TFLite graph.
* Source graphs aren't shipped. Possible way: rebuild the graphs (the architecture
  is SD2-like, so it's known roughly), pull the weights out of DGD0 (TPU layout +
  quantization), re-export TFLite, compile for G3.
