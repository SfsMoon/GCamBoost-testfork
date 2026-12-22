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

Internal names (from `dgc_inventory.py`):

* denoiser: `l8_c320_pixelsynth_model_soup_consistency_xid164763668_denoiser`
* VAE: `20250522_acat_search_c32_student_vae_latent_128x128x8_fp16_{encoder,decoder}` (fp16)
* segmentation: `picko_titan_100xzoom_v2_ih640iw640_20250527`
* small net: `20250320_MLPD_384x256_192x128_2M`

## TPU blob format

The single `edgetpu-custom-op` holds: flatbuffer wrapper (version 25) →
**DGC0** package:

* **DWS0** workload: chip string **`buenos_b0`** (Tensor G5), ops
  `dwg_tpu_offload_async` / `dwg_barrier`, the TPU program bitstream.
* **DGD0** data: parameter blobs (`main_STAND_ALONE_params_Group_*`).

Pixel 8 Pro models (p23 splits) use the same DGC0/DWS0/DGD0 family with chip
**`rio_a0`** (Tensor G3), wrapper version 16 and compiler `6.13.0`, but pack the
weights differently: DGD0 is empty, and the weights sit in a chunk table at
the DGC0 level. G5 builds use wrapper version 25 and keep the weights in DGD0.

Not the Coral `DWN1` executable format, so there's no public schema. `dgc_dump.py`
walks it generically.

## TPU chip codenames (from the split suffix each chip's models ship in)

| chip string | splits | device |
|---|---|---|
| `janeiro_a0` | p22 | Pixel 7 (Tensor G2) |
| `rio_a0` | p23, p24, tegu, comet | Pixel 8 (G3) **and** Pixel 9 (G4): p24 splits ship the `-p23` binaries |
| `buenos_a0` / `buenos_b0` | p25 | Pixel 10 (G5) |
| `santafe_a0` | p26 | Pixel 11 |

So G3 and G4 run the same TPU binaries: a working `rio_a0` build of the
centaur models would cover Pixel 8 Pro and Pixel 9 Pro.

## Rosetta pairs (same network, rio_a0 and buenos_b0 builds)

The small ones to start with: `siamese_fe` (0.25 / 0.57 MB), `siamese_end2end`,
`lancet_alpha_v2` (uint8 2x upscaler, ~1 MB), `cyclops_tpu` (small UNet, ~0.8 MB),
`midasnet_mobilenetv2_..._fp16` (fp16 weights, ~8 MB).

## Weights are stored the same way on G3 and G5

`pair_diff.py` on rio_a0 vs buenos_b0 builds of the same network:

| network | biggest shared run | share of rio build |
|---|---|---|
| siamese_fe | 101,972 B (float32 weights) | 50% |
| siamese_end2end | 101,972 + 23,570 + 22,592 + ... | 43% |
| lancet_alpha_v2 | 41,284 B, plus many 896 B blocks | 24% |
| cyclops_tpu | 233,472 B (uint8 weights, centred at 128) | 33% |

Each run shows up only in its own network, so it isn't shared runtime code.
The compiler writes the parameter bytes the same way for both chips; what differs
is the program (instruction stream) and the container layout around it.

Weight dtypes in the centaur blobs (byte statistics):

* UNet denoiser: 8-bit (bytes centred at 128), ~0.9B params
* VAE decoder/encoder: bf16 (high bytes 0x3d/0xbd)

## On-device compiler API (libedgetpu_tflite_compiler.so, Pixel 8 Pro)

Self-contained: needs only libc/libm/libdl/liblog. Exports:
`CompileTfliteFlatbuffer`, `CompileTfliteFlatbuffer2`, `LibEdgetpuTfliteCompilerFree`,
`CacheCleanup`, `GetConverterOpFilterVersion` (returns 7).

```c
int CompileTfliteFlatbuffer2(int input_fd, size_t input_size,   // mmap'ed model
                             const void* serialized_options, size_t options_size,
                             int flags,                          // legacy wrapper passes 0
                             int* out_fd, size_t* out_bytes,
                             char** out_status_string);          // "OK"
```

* Options: `platforms.darwinn.edgetpu_service.CompilerServiceOptions`
  (`model_token`, `cache_dir`, `plaintext_model_token`, `public_model_id`). The full
  `platforms.darwinn.compiler.CompilerOptions` / `code_generator.CompilerOptions`
  reflection data is in the binary as well.
* Knows chips `rio_a0`, `buenos_a0`, `buenos_b0`, `santafe_a0`, `santafe_b0`.
* Refuses with "This device does not support On-device compilation" when some
  device id is >= 31 and != 255.
* Setting the property `vendor.darwinn.dump_compiler_options` dumps the options in use.
* Logs to logcat under the tag `EdgeTpuTfliteCompiler`.

`tpu_compile.c` wraps it for Termux.

### Why it silently exits(1) with empty options

* `CompilerServiceOptions` (parse table header at 0x38e6768: max field 19, 18 fields,
  skipmap32 0xfff80008, so field 4 is absent) has a varint **field 3 = chip_type**
  (stored at +0x48).
* The compiler maps chip_type to an embedded config (`0x1247560`):
  0→v1, 3→v2, 4→v3, 5→v3_1, 11→v4, 14→v5, **16→v6**, 24→v7, 26→v8, 31→v9.
* The Pixel 8 Pro build embeds only **`v6_config.binarypb`**, so it can only target
  chip_type 16 (rio). Any other value (empty options → default) goes to a shared
  stub at `0x808450` that does `_exit(1)` with no message.
* So the options for rio are the 2 bytes `18 10` (`opts_rio.pb`).

The string fields are 1 `model_token`, 2 `cache_dir`, 14 `plaintext_model_token`, 15 `public_model_id`.

With `18 10` the compiler gets through compilation (about 1–2 s for small models). It then fails with
`INTERNAL: Failed to create a file descriptor of the compiled model. errno: Permission denied`
(file.cc:95). The output goes to `open(JoinPath(cache_dir, model_token + "_" + <hash>), O_RDWR|O_CREAT, 0600)`
(0x7f7770, called from 0x7f82e8). An empty `cache_dir` falls back to `/data/vendor/edgetpu/cache/`, which an
app cannot write to. The fix is to also pass field 2 = a writable directory: `opts_rio_termux.pb` is
`12 2b "/data/data/com.termux/files/home/tpu/cache/" 18 10`. The compiled file also stays in that directory.

## rio_a0 output of the on-device compiler (ground truth)

With `opts_rio_termux.pb` the P8P compiler produced `rio_a0` packages for two known models:
`efficientnet_lite0.tflite` (int8, 5.4 MB → 5,375,808 B) and `selfie_multiclass_256x256.tflite`
(float32, 16.4 MB → 8,519,360 B). The output is a raw `DGC0` package, not wrapped in a TFLite file
(`dgc_dump.py` now reads it directly):

* DWS0: chip `rio_a0`, compiler string `gchips.20260810.1.004` (GCam's p23 models say `6.13.0`),
  I/O names `images`/`Softmax`, `main_STAND_ALONE_inst_Group_0_0_0_0_0` and
  `main_STAND_ALONE_params_Group_0_0_0_0_0`, ops `dwg_tpu_offload_async` + `dwg_barrier`.
* DGD0 is empty (36 B). The DGC0 `f7` table holds `{offset, size}` sections: for enet
  `{8192, 165248}` (instructions) and `{173440, 5202368}` (parameters). They end exactly at EOF.

### rio_a0 weight packing (`rio_layout.py`)

* int8 is stored as `uint8 = int8 ^ 0x80`. float32 weights are converted to **fp16** (not bf16).
* **Layout A** (1x1 conv, input bytes a multiple of 16): groups of 8 output channels. For each
  16-byte input chunk the 8 channels follow each other (8 × 16 = 128 B). Each group has a header in
  front of it: 384 B for int8, 128 B for fp16.
* **Layout B** (small-input conv, depthwise, FC): groups of 32 output channels (16 for depthwise),
  4-byte input chunks, input padded to a multiple of 4. Each group has a 12 B/channel header (4 B/ch for FC).
* The int8 group header (384 B, 8 channels) holds:
  * the per-channel float32 requant multiplier `in_scale * w_scale / out_scale`, as 2 × (4 floats + 12 zero floats);
  * the raw int32 bias, in the same 4 + 12 pattern;
  * 32 × int32 `128`.
* Coverage: enet **99.97 %** of weight bytes match exactly (only the 3x3 stem conv and one 32→16
  conv, ~1.4 KB, are missing). For selfie, 57.5 % match (all fp16 1x1 convs). Still open:
  fp16 3x3 conv, fp16 depthwise, and the 1x1 convs inside its attention blocks.

## Centaur UNet (buenos_b0): first look with the rio decoder

The raw DGC0 package is 938,528,576 B. Its `f6` is a table of 26 `{u64 offset, u64 size}` sections,
from 89,400,960 B to EOF. (The vector length word reads 732, but there are only 26 entries; the
table bodies come right after the offsets.)

* Sections 0–24 hold only 8-bit weights (bytes centred on 128). Big sections alternate with
  repeating small ones of 3,287,040 / 824,320 / 207,360 B (= 2560×1284, 1280×644, 640×324),
  probably one small block per UNet level.
* Section 25 (68 MB, 73 % zero bytes) looks like the program / control data.
* The first 89 MB (after ~1.5 MB of DWS0/headers) is also mostly 8-bit weights.
* **No rio-style group headers anywhere**: not a single run of int32 `128`, and no float
  multiplier/bias blocks next to the weights. The weights are 8-bit, but requant data is
  stored elsewhere, or the model is weight-only quantized.
* Inside a section the bytes form **64-byte rows**. The magnitude autocorrelation peaks at
  multiples of 64. Column means are flat (cv ≈ 0.02–0.05), while row means vary a lot and change
  slowly (lag-1 corr ≈ 0.9). That reads as one row = 64 consecutive inputs of one output channel,
  with several rows per channel (e.g. 10 rows = 640 B in section 19).

Conclusion: the G5 packing is different from what the P8P compiler emits for rio, so the rio
decoder does not apply directly. A ground-truth G5 build of a known model is needed: the Pixel 10
`libedgetpu_tflite_compiler.so` (from a factory image's vendor partition) should run on the P8P
CPU with a buenos `chip_type`.

## Pixel 10 Pro compiler (G5 ground truth)

Source: factory image `blazer-cp4a.261205.008.b3`, `vendor.img` (ext4),
`/vendor/lib64/libedgetpu_tflite_compiler.so`. Size 78,952,904 B, sha256 `fc53225f…`.
Same compiler build `gchips.20260810.1.004` as on the P8P, with the same dependencies
(libc/libm/libdl/liblog).

* The chip_type → config jump table is the same as on the P8P
  (0 v1, 3 v2, 4 v3, 5 v3_1, 11 v4, 14 v5, 16 v6, **24 v7**, 26 v8, 31 v9).
* The only embedded config is **`v7_config.binarypb`** (7,566 B). So buenos (G5) = `chip_type 24`.
  (The P8P lib embeds only v6 = 16 = rio.)
* `opts_buenos_termux.pb` = `cache_dir ~/tpu/cache_g5/` + `chip_type 24` (`12 2e … 18 18`).
* `fetch_p10_compiler.py` builds the lib on the phone. It range-downloads only the vendor.img
  deflate stream (stops after ~421 MB), maps the file's ext4 blocks and checks the sha256.

## Weight packing does not depend on the chip

`enet_buenos.bin` (Pixel 10 compiler, `buenos_a0`, 6,109,824 B) has a 5,202,368 B parameter section
that is **byte-identical** to the one in `enet_rio.bin`. The two builds differ only in the program
and section layout. On `selfie_buenos.bin`, `rio_layout.py` gives the same 57.55 % as on rio.
So the missing rio-style headers in centaur are explained by its **quantization scheme**, not by
G5. `make_quant_tests.py` builds the same small net as int8 / a16w8 / dynw8 / fp16, and
`compile_all.sh` compiles them on the phone. The compiled builds show which scheme packs like centaur.

## Quantization-scheme tests, round 1 (`make_quant_tests.py`, compiled for rio and buenos)

Parameter section sizes for the same net (403,712 int8 weight bytes):
int8 465,920 · a16w8 422,144 · dynw8 525,312 · fp16 826,880.

* **int8** and **a16w8**: 8-bit weights (`^0x80`), layout B with 4-byte chunks, and runs of 32 × int32 `128` in
  the group headers (168 and 70 runs).
* **dynw8** (dynamic-range): the compiler **dequantizes the weights to fp16** (`w*scale`, exact). Groups of
  32 channels start with a 128 B header of 32 float32 biases, then 32 × I fp16 values in 4-byte chunks. No
  `128` runs, but the weights are 16-bit, so this does not match centaur.
* **fp16**: no `128` runs.
* None of them matches centaur's signature: magnitude autocorrelation peaking at multiples of 64, 8-bit,
  no headers.
* Centaur's DWS0 carries **no `gchips.*` compiler string**, and its TFLite description is "MLIR Converted",
  so it was most likely built with Google's internal (server-side) pipeline, not this compiler.
* The small centaur sections still factor as O×(I+4) (640×324, 1280×644, 2560×1284), but there are no
  int32 bias blocks in them.

Round 2 (`make_quant_tests2.py`) uses UNet-sized layers and per-tensor vs per-channel scales. The models
are shipped with zeroed weights plus a manifest, and `fill_weights.py` refills them on the phone with
`random.Random(seed).randbytes`. That keeps the zip at 149 KB, under the ~7 MB Drive connector limit.

## Quantization-scheme tests, round 2 (UNet-sized layers, per-channel vs per-tensor)

Parameter overhead over the raw 6,041,600 weight bytes: int8_pc 183,040 · int8_pt 26,880 ·
a16w8_pc 48,640 · **a16w8_pt 7,680**.

* **Per-tensor removes every int32 `128` run** (0 in int8_pt and a16w8_pt). Weights are still `^0x80`.
* a16w8_pt uses layout B everywhere (4-byte chunks, 32 channels). int8_pt uses layout A for the Linear
  layers (16-byte chunks) and B for the 3x3 conv.
* So "8-bit, no headers" in centaur fits **per-tensor** weight quantization.

### Centaur tiling (strong hypothesis, no ground truth yet)

* Even and odd bytes have the same distribution (std ≈ 10–21, mean ≈ 0 after −128), so the values are
  8-bit, not 16-bit. Bytes in the same pair have correlated magnitude (0.12–0.35), and the correlation
  drops for larger groups. So the chunk is 2 bytes per channel.
* Channel-consistency test (`centaur_tiling_probe.py`, per-input normalised): **groups of 32 output
  channels** win clearly in every section tested (0.92 / 0.88 / 0.76, against 0.33–0.73 for 8 / 64 / 128).
* 2-byte chunks × 32 channels = the observed **64-byte rows**.
* Small sections: O×I weights (2560×1280, 1280×640, 640×320) score best with the extra 4 B/channel
  at the **end** of the section. What those 4 bytes hold is unknown: they are not float32 or int32 bias.

## Centaur: tiling confirmed, 3x3 convs not found yet

* **B2 tiling confirmed** (32 output channels × 2-byte chunks = 64-byte rows). In section 6, the signed
  correlation is +0.02 at even byte lags (2, 4, 8, 16, 32) and ~0 at odd lags and at 64, while the magnitude
  correlation is largest at lag 64. So even bytes = input i, odd bytes = input i+1 for the same 32 channels,
  and the next row = the same 32 channels with the next 2 inputs. No other tiling produces this pattern.
* Sections 4/6/8/10/12 have a flat signed correlation at every multiple of 40,960 = 32 × 1280. That is the
  group stride of Linear layers with **I = 1280** (the same input across channel groups), not conv taps.
* The ODC compiler lays out a 3x3 conv differently from Linear: the 9 taps of one Cin chunk go in
  consecutive chunk rows (rio: input stride 1152 = 9 × 128; buenos is a different pattern again).
* No 3x3 tap profile was found in centaur under any of these input orders: ky,kx,cin (lag 32·Cin);
  cin,ky,kx (lag 1/63); tap-row-major (period-9 row profile); tap-split matrices (lag O·Cin).
  Signed correlations only decay smoothly with distance. Either the model has few 3x3 convs compared
  with its Linear / 1x1 layers, or they are stored in yet another transformed form.
* Next idea: section 25 (68 MB, 73 % zeros) and the DWS0 program probably carry per-layer descriptors
  (param offsets/sizes, dims 320/640/1280/2560). Parsing those would give the layer list and shapes without
  guessing.

## Centaur section 25 (program / execution plan)

* 68,426,112 B, 73 % zero bytes. It opens with a header
  (`393469, 0, 16, 0, 28, 500388, 28440, 66050128, 5, 32, 11095, …`), then a table of 6-word records
  `{0x80000000|n (n counting down from 7462), 0, 266280+k, 0, offset (+12/+20 per record), 0}`.
* Common u32 values look like on-chip memory addresses and tile shapes (`0, 40960, 81920, 82160`,
  repeated `12, 12, 12`), not offsets into the weight sections. Dimension counts: 1280 ×19,565 ·
  2560 ×5,568 · 1024 ×4,389 (cross-attention context dim) · 77 ×95 (text tokens) · 320 ×910 · 640 ×749.
* **This is not the format our compiler emits.** Our buenos programs (section at 8192) are a flatbuffer
  with file identifier **`DOVE`**. Every buenos_a0 build also carries the same 626,689 B blob
  (sha1 `ee5931711edc…`, probably microcode). Centaur (buenos_b0) contains **neither**. Together with the
  missing `gchips.*` string, this confirms centaur was built by a different (internal) toolchain.
  We have no ground truth for its program format, so reading the layer list out of section 25 would
  mean reverse-engineering an undocumented TPU ISA blind.

## What this means

* A G5 program can't run on G3 (different chip). It has to be recompiled.
* The on-device compiler exists on Pixel 8 Pro: `/vendor/lib64/libedgetpu_tflite_compiler.so`
  (+ `libedgetpu_litert.so`, `libdarwinn_hal.so`), but it needs a source TFLite graph.
* Source graphs aren't shipped. Possible way: rebuild the graphs (the architecture
  is SD2-like, so it's known roughly), pull the weights out of DGD0 (TPU layout +
  quantization), re-export TFLite, compile for G3.

## How GCam loads Pro Res Zoom (from base.apk dex)

- The MDD file group is `centaur`. It is populated from the URI in string flag `camera.centaur_manifest_config_file_name`. P10/P11 device configs set it to `asset:/centaur_p2{5,6}_manifest_config_default_variant.pb`, plus `camera.centaur_variant`. On husky the flag is empty, so the group is never registered. The log says `vwn: Nothing to download for file group: centaur`.
- There is a second populator for embedded assets: `asset:/mdd/centaur/<variant>/manifest_config.pb`.
- The controller is `tpy` ("ZoomPlusController"). It is gated by `tps.b()` = `enable_boba_jelly && boba_jelly_eligible`. It takes nine files by MDD file id, passes them as fds in a proto, and calls `NativeZoomPlus.nativeCreateZoomPlusPipelineResources`. The native code is in `libgcastartup.so`. If init fails, the original image is used.

| tqt field | file id | p25 file | role |
|---|---|---|---|
| 2 | F_089e43f1… | 31d53482 (10 MB, TPU) | 640² → multi-scale masks (detail/text detector?) |
| 3 | F_3c1154c7… | 5f923d6a (682 B) | pipeline config proto (encoder/unet/decoder) |
| 4 | F_3ea9d928… | 2be69bf8 (315 KB) | .npy [1,77,1024] f32: precomputed text embedding |
| 5 | F_0f1612d3… | fc68b16d (938 MB, TPU) | UNet |
| 6 | F_933722a6… | 3721f30e (22 MB, TPU) | encoder 1024² → latent 128²×8 |
| 12 | F_c2c6c487… | a4f62875 (46 MB, TPU) | decoder latent → 1024² |
| 13 | F_4d904ab2… | 07847f86 (19 MB, CPU tflite) | SSD detector (3 classes) |
| 14 | F_67621060… | df87d79c (2 MB, TPU) | [1,256,384,2] → [1,128,192,1] |
| 15 | F_38d013a9… | dee800d5 (144 B) | per-zoom table (10/15/20 … 150/190/230; 8/16/32/64) |

Five TPU models (built for G5) would need G3 replacements. The CPU model, the npy and the configs can be reused.

## Stub pipeline on the phone (first results)

- The MDD files are `/data/data/com.google.android.GoogleCamera/files/datadownload/shared/public/datadownloadfile_<n>`. `su` from Termux must run with `-M` (global mount namespace). Otherwise app data isolation hides other apps' `/data/data`.
- **GCam accepts plain (uncompiled) TFLite in place of the precompiled DGC custom-op models.** The EdgeTPU delegate sends them to the vendor on-device compiler (`Darwinn TFlite ODC successfully compiled`), and they run on the G3 TPU. So we do not have to wrap DGC packages ourselves.
- Every model output must be a normal arena tensor. A constant-folded output fails with `Failed to set custom allocation`.
- With `unet_lo`, encoder → unet → decoder all ran. The run then failed at `kepler_v2_processor.cc:1045 RET_CHECK runtime_params_->kepler_gan_runner != nullptr`. There is a "Kepler GAN" stage whose runner was not created; the suspect is the aux model, which had a constant output.
- Kepler GAN (GCam's own SR GAN, `kgv3`) must be enabled for `kepler_v2_processor`. The flags are `camera.kepler_v1_enabled`, `camera.kepler_version=2` and `camera.kepler_v2_model_asset_name=kepler_v2/p24`. The p24 asset (Pixel 9, same TPU generation as G3) loads fine.
- In this GCam version int/float flags are read through `j$.util.Optional` getters (`ksv.a/o`), which the old hook missed.
- `camera.centaur_focus_detection_override=4` (the P10 value) selects a focus detector that needs merged phase-detect (PD) data. On husky that data is empty (`CentaurPipelineManager::Merged PD is empty`). Keep the default 0. (This only logs an error. It was not the cause of the abort below.)
- `unordered_map::at: key not found` after encoder/unet/decoder: the abort is in `googlex/gcam/creative_camera/inference/inference_engine_tf_lite_impl.cc`, where the engine binds a DarwiNN buffer handle to every model input and output (`Failed to set buffer handle for input tensor:` is the neighbouring message). The UNet stubs did not use `encoder_hidden_states` and `timesteps` (the converter folded `0.0 * x` away), so the compiled executable had no such inputs and the lookup failed. **Every model input must feed an op.** `make_stub_pipeline.py` now asserts this.
- That fix was needed but not enough: the abort stayed. The caller is `wireless/android/camera/diffusion/kepler/picko/picko_segmenter.cc` (Kepler's person segmenter, which runs the seg model F_089e after the decoder, with signature keys `image` and `mid_person_probability_mask`). The original seg has **uint8 input (scale 0.018658448, zero point 114) and uint8 outputs (scale 1, zero point 0)**; our stub was float. The seg stub is now fully integer-quantized with the original I/O quantization (`stubs/centaur_stub4.zip`). The other four models are float in the original too.

## First end-to-end Pro Res Zoom on husky

- With the quantized seg stub all three UNet variants finish: `ZoomPlus.c(...) -> tqv`, and the gallery tags the result "Pro Zoom". With `unet_lo` and `unet_hi` the magenta 48x48 marker of our decoder is in the top-left corner of the final 3072x4080 JPEG (the 1024^2 decoder output spans the full width), and the image is saturated colour noise. With `unet_zero` the result is a very soft image of the scene and the marker is absent, so the native side does not simply decode the last UNet output; the scheduler semantics still need a dedicated test.
- Preview and result stop at 30x (the husky HAL maximum). The software viewfinder crop past that (`tqf`, GL uniform `croppingZoomFactor`, factor `boba_jelly_threshold / zoom`) is created only if `camera.enable_boba_jelly_vfe` is true (P10 sets it; default false). The HAL path uses the experimental request key `REQUEST_POST_PROC_ZOOM_TARGET_ZOOM_RATIO` = min(boba_jelly_level, zoom). `camera.enable_boba_jelly_pd` is also true on P10 but needs PD data husky does not provide.

## Scheduler calibration

- `sample` = concat(x_t [0:8], encoder latent z [8:16]); the UNet output is **v** (v-prediction). With `v = (sqrt(ab)*x_t - z)/sqrt(1-ab)` the photo shows the clean stub round trip with the marker; the epsilon version gives noise.
- Both the scaled_linear and the linear guess leave the same latent-sized grain (~10% noise). A DDIM simulation says a cosine-type native schedule explains that best. `unet_v_auto` needs no schedule: it estimates a, b in x_t = a*z + b*noise from the latent (a = <x_t,z>/<z,z>, b = std(x_t - a*z)).

## Real models: TAESD and Real-ESRGAN compact

- TAESD (`make_taesd_pipeline.py`) runs fully on the G3 TPU (`edgetpu-custom-op-2`). The on-device compile time grows fast with resolution:

  | variant | TAESD inside | encoder compile | decoder compile | result |
  |---|---|---|---|---|
  | h4 | 256² | 2.5 s | 1.4 s | photo in ~10 s; text visibly garbled |
  | h2 | 512² | 13 s | 136 s | photo ~2.5 min after the shot; readable text, soft at 1:1 |
  | h1 | 1024² | ? | ? | never finished ("processing HDR+" forever) |

- The ODC compile cache (`Successfully read from compilation cache`) persists across GCam restarts (`unet_v_auto` was read from it), so the compile cost is paid once per model file. The inference itself (encoder + 6 UNet steps + decoder + seg) takes about 1.5 s with h2.
- With `unet_v_auto` the "diffusion" is an identity in latent space, so the pipeline is a lossy codec around whatever the encoder/decoder do. At 30x (the current final-photo FOV) it can only lose detail compared to the plain shot; the gain belongs to >30x crops (at 100x the 48 MP 5x tele holds ~400 px of real detail across the frame).
- `make_esr_pipeline.py`: the latent carries a plain 256² YCbCr 4:2:0 picture (luma 2x2 space-to-depth in ch 0..3, Cb/Cr in 4/5, min/max in 6/7), and the decoder runs Real-ESRGAN compact x4 (`realesr-general-x4v3`, BSD-3) to 1024². `pth_load.py` reads the .pth without torch. CPU round trip on a test image: 28.8 dB (dn 1.0), 31.6 dB (dn 0.5); a DDIM simulation with the cosine schedule leaves 0.007 RMS latent error. Package: `stubs/centaur_esr.zip` (`esr/` = dn 1.0, `esrdn/` = dn 0.5).

## Original model, round 2: start with the VAE

The VAE is the better first target: its weights are **bf16** (exact values, no unknown quantization scales), it is
~50x smaller than the UNet, and a rebuild can be checked without any reference: decoder(encoder(photo)) must give
the photo back. It is also the part that limits our own pipelines (the 128²x8 latent).

* Unlike the UNet, both VAE packages use the `f7` `{offset, size}` section table (like the on-device compiler output),
  with a small DWS0 (2.9 KB) and no `DOVE` / `gchips` string.

  | model | program | bf16 params | third section |
  |---|---|---|---|
  | decoder `a4f62875…` | 876,545 B @ 8192 | 19,886,144 B @ 884,800 (9.94 M values) | 25,108,224 B @ 20,770,944 (83 % zero) |
  | encoder `3721f30e…` | 425,985 B @ 8192 | 10,430,976 B @ 434,240 (5.22 M values) | 11,049,024 B @ 10,865,216 |

* Nearly every 16-bit word has a bf16 high byte of 0x3b–0x3e / 0xbb–0xbe (|w| ≈ 0.008–0.5). A few non-weight words
  are interleaved (|value| > 8 as bf16), e.g. at the very start.
* **3x3 conv layout found**: rows of 64 values (32 output channels × 2 inputs, like the UNet's 64-byte int8 rows), and
  the 9 taps of one chunk are **9 consecutive rows in kernel row-major order**. Neighbouring-row correlation is
  ~0.23 inside a kernel row, ~0.15 across a kernel-row wrap (taps 2→3, 5→6) and ~0.07 into the next chunk. Signed
  autocorrelation peaks at lags 64/128/192 values (= kx±1, kx±2, ky±1).
* `centaur_vae_probe.py` marks 3x3 regions: the decoder starts with ~92k rows (≈6 M values) of mostly 3x3 convs,
  then ~50k rows without tap structure (1x1 / attention / something else), then mixed.
* Next: per-chunk channel-magnitude profiles to get each layer's Cin/Cout and boundaries, then fit an architecture
  and check it with the encoder→decoder round trip on CPU.
* Extracted weights stay on the phone / in scratch only, never in this (public) repo.

### VAE layer map (run map of the parameter sections)

`centaur_vae_probe.py --map` splits each parameter section into F (fp32) / Z (zero) / w (bf16) row runs. The F rows are
32 fp32 words whose low half only uses its top 3 bits, i.e. fp16 values stored as fp32 (the model name says fp16);
they hold per-channel GroupNorm scale (~0.8–1.0) / shift (~-0.2) and conv biases, and they sit in front of the
layer that uses them. The bf16 runs between them give each layer's size directly: a 3x3 conv is
`(Cout/32) * (Cin/2) * 9` rows.

* **GroupNorm with 8 groups** (corrected; an earlier note said 32). The repeated "Z pattern" blocks are block-diagonal
  matrices of exact 1.0 that sum the channels of each group (the GroupNorm statistics done as a matmul). Their block
  size is C/8 (32/16/8/4 for C = 256/128/64/32), so there are always 8 groups. There is one per channel width.
* So this is an **SD-style AutoencoderKL** (GroupNorm-32 + conv3x3 res blocks) with channels **32/64/128/256**
  ("c32") and an 8-channel 128² latent.
* Decoder, in storage order:
  * `8 × [F1 + w36]`: conv_in 8→256 (one fp32 bias row per 32-channel group, then 4 input pairs × 9 taps)
  * GroupNorm ones matrix for 256
  * `10 × [F + w9216]`: ten 3x3 convs 256→256 (F blocks of 16/24/40 rows: norm params)
  * `32 × [F1 + w1152]`: a 3x3 conv **256→1024**. Nearest-upsample + 3x3 conv rewritten by the compiler as a
    sub-pixel conv (4 output phases, then depth-to-space), which also explains why its taps don't show the plain
    3x3 neighbour pattern.
  * `w4608` 3x3 256→128, ones matrix for 128, `w2560` (= 2304 + 256: 3x3 128→128 plus a 128×128 1x1?),
    `w2304`, `w2304`
  * `16 × [w576 + F1]`: 3x3 128→512 = the next sub-pixel upsample
  * `w576` ×2 (3x3 64→64), small 32-channel layers (`w144` = 3x3 32→32), `16 × [F1 + w36]`
    (sub-pixel upsample 32→128?), 6 × `w144`, final `w19` (3x3 32→3, padded)
* Encoder: `w34` (conv_in 3→32), `w144` ×2 (32→32), `w288` (32→64), `w640` (= 576 + 64), `w1152` (64→128),
  ones matrix 128, `w2560` (= 2304 + 256), `w2304` ×2, `w4608` (128→256), ones matrix 256, `w10240` (= 9216 + 1024),
  `w9216` ×7, `w32` (1x1 256→8).
* Stage layer counts don't follow diffusers' `layers_per_block` pattern (the name says "acat_search": an
  architecture-search student), so the exact wiring (which conv has a 1x1 shortcut, how the downsampling is done)
  still has to be pinned down, from the F-block layout or by trial with the encoder→decoder round trip.

### VAE round 3: weight order, small layers, and a no-training test

* **Weight order is g_outer**: `for out-group (32 ch): for input chunk (P inputs): for tap: for sub-row (P/2)`.
  Explained variance of log block RMS by output/input channel is 0.1–0.28 for g_outer vs 0.01–0.05 for p_outer.
  P is per layer (2/4/8, found from the tap-energy cross pattern). Inside a chunk, input = sub_row*2 + pair: for the P4
  layers this gives a clearly stronger correlation between each input channel's weight norm and the GroupNorm γ
  in front of the layer (|r| 0.26–0.61 vs 0.03–0.38 the other way). For P8 the test is inconclusive (32 inputs only).
* **No conv biases.** F rows hold only GroupNorm γ/β and the biases of the grouped layers (conv_in, the up convs,
  the final conv). The copies of the previous γ in front of each new γ/β are padding (the last F block of the decoder is
  the same γ repeated 10x).
* **Small layers** (< 32 outputs) pack 16 slots per half-row as `slot = j + 4*o`: up3 (32→128, 16 groups of 8 outputs,
  tap-major rows, `o = o_lo + 4*half`), the decoder's final conv (32→3: 36 half-rows of 3 outputs × 4 j × 2, tap-major,
  bias 0.161/0.118/0.102), and the encoder conv_out (1x1 256→8). Checked by which slots share an input profile.
* **Sub-pixel ups are phase-major** (TF depth_to_space order). The tap energy of every output channel points to its
  sub-pixel (top-left heavy for phase 0, etc.), and up1/up2/up3 all split cleanly into 4 phase quarters.
* **Test without training:** freeze the original decoder and optimise only the latent so that it reproduces a photo.
  As a reference, TAESD (correct decoder, only 4 latent channels) reaches 30 dB in 250 steps and 34 dB in 1000. Our
  rebuilt decoder reaches 19–21 dB (22.7 at 256²). The pictures have the right structure but show a pixel grid and a
  colour cast. Wrong depth_to_space order drops it to 14 dB, so the test does see real errors, but most wiring
  variants (shortcut placement, 1x1 branch input, P8 input order) change it by < 1 dB.
* Activations show the open problem: the stream is ~5 std at 128², then 40 / 28 / 742 after the three up convs and 183
  after the raw-input 3x3 (d16). The 1024² residual blocks add only ~2, so they do almost nothing. Feeding the up convs
  a normalised stream makes the test worse. So the up-block wiring / scaling is still wrong.
* **Status:** roughly half of the decoder is pinned down. Even a perfect VAE only gives a codec like our TAESD/ESR
  pipelines; the zoom quality is in the UNet (938 MB int8, per-tensor scales unknown, graph not recoverable). This path
  is parked unless there is a way to read the program section (RISC-V control code + vector ops) for the real graph.

## Final photo past 30x, and a bigger upscaler

- `BobaCropHook` now narrows the crop for the final photo as well: the crop method is also called with the
  physical (tele) camera's result, whose CONTROL_ZOOM_RATIO is not the logical 30, so the "HAL at 30x" guard now
  uses the last CONTROL_ZOOM_RATIO GCam put in a capture request. Confirmed on husky: the saved photo follows the
  zoom past 30x. (`nativeConvertToGcamFrameMetadata` is never called from Java; per-frame metadata reaches native
  code through `NativeHdrPlusAndroidInterface.nativeAddPayloadFrame`.)
- CPU comparison (1024² test card, "30x" = 700 px of real detail, 0.007 RMS latent noise):

  | pipeline | PSNR vs input | look |
  |---|---|---|
  | 256² + compact x4 (`esr`) | 21.7 dB | watercolour, 16-22 px text garbled |
  | 256² + RealESRGAN_x4plus | 22.6 dB | sharper, oil-paint textures |
  | 256² + 4xNomos8kSC (RRDB, CC-BY-4.0) | 22.9 dB | most photographic, best small text |
  | TAESD at 512² (`h2`) | 21.0 dB | small text worse than any 256² + SR |
  | TAESD 512² + SR x4 → pool x2 | 18.5-19.5 dB | worse still |

  So a plain-pixel latent beats TAESD for text, and the upscaler is the lever. Round trip of the Nomos pipeline
  on kodim23: 32.0 dB (compact: 28.8 dB).
- `rrdb_tf.py` (RRDBNet in TF, old- and new-style keys, optional `phase_tail` that runs conv_up2/conv_hr/conv_last
  on the space_to_depth form so no tensor exceeds 512² spatially; exact to 1e-6). `make_esr_pipeline.py --arch rrdb
  --fp16 [--phase-tail]`. ~2.3-2.6 T ops per decode (vs ~0.15 T for compact).
- `build_sr_models.sh` + workflow `build-sr-models.yml` build `centaur_nomos.zip` (`nomos/`, `nomos_pt/`) as a CI
  artifact; the weights are downloaded at build time and not stored in the repo.
- Phone test of the fp16 Nomos decoder (2,037 ops, 708 of them DEQUANTIZE): the GCam process logs
  `libedgetpu_client: getConverterOpFilterVersion failed. Error code: -129` and
  `diffusion/inference/tflite_inference_runner.cc:332`, ZoomPlus returns after 2 s and the photo looks like the
  compact one. None of these errors appear in the working compact/TAESD runs, so the TPU service refused the model.
  Next package (`centaur_sr.zip`): float32 RRDB (`nomos`, `webphoto` = 4xNomosWebPhoto_esrgan) and the compact
  4xLSDIRCompactC (`lsdirc`, 0.6M params, CPU test 22.8 dB vs 21.7 dB for x4v3 and 22.9 dB for Nomos8kSC).
- Phone A/B (`run_stub_tests.sh`, same 100x scene): `esr` and `lsdirc` run (BURST cover saved). Both RRDB
  decoders fail the same way: the TPU compiler service starts a fresh compile ("Cache file doesn't exist"), the
  binder call `compileTfLiteSubgraph` returns after 13 s with `DEAD_OBJECT` (the compiler process died, most
  likely at its 4096 MB virtual-memory limit), "Node number 1329 (edgetpu-custom-op-2) failed to prepare", and
  GCam logs "Final image not found. Promoting already saved secondary original image to primary." So RRDB at
  256² is too big for the on-device compiler; float16 vs float32 does not matter.
- `lsdirc` on the phone is soft: 4xLSDIRCompactC is trained on mild degradations and keeps the optical blur of a
  100x crop (reproduced on CPU with a 320 px, sigma 0.8 blurred card). `--presharpen A` (3x3 unsharp mask before
  the upscaler) brings the edges back without x4v3's painted look. Package: `lsus1`, `lsus2`, `esr`.
- The unprocessed shot is kept: every Pro Res photo is a burst of `…BURST-01.COVER.jpg` (ZoomPlus result) and
  `…BURST-02.original.jpg`.

### Phone test of the compact decoders, and the wide latent

Same label, three shots (run 17): `esr` (x4v3) draws clean big letters but invents the small line
("SOFTENER - ASSOUPLISSANT" became blocks of fake glyphs); `lsus2` (LSDIRCompactC, unsharp 2) is the only one
where the small line reads right, at the cost of grain, a grey white and a visible 256^2 pixel step.
All ran on the TPU (~9 s per shot).

The 256^2 4:2:0 layout spends 2 of the 8 latent channels on two numbers (min, max). `--wide` packs the latent
flat instead: luma 341^2 (3x3 average of the 1024^2 input), Cb/Cr 85^2 (12x12 average), min/max in the last
341 values (341^2 + 2*85^2 + 341 = 128*128*8). That is 1.78x the luma samples. The decoder runs the x4 model
on 341^2 and brings the 1364^2 result to 1024^2 (bilinear to 2048^2, 2x2 average). Only RESHAPE is new in the
graphs (no TRANSPOSE). CPU simulation (LSDIRCompactC, 0.007 latent noise, blur 0.8):

| real detail | 256^2, us 2 | 341^2-ish (336), us 1 | 336, us 2 |
|---|---|---|---|
| 420 px | 19.16 dB | 23.85 dB | 22.76 dB |
| 600 px | 17.30 dB | 24.18 dB | 20.88 dB |

The smallest test text goes from broken to readable, with less halo. Packages: `wide1`, `wide15`, `wide2`.

Phone (run 18, a sticker with a phone number and a small address line): all of `wide*` ran fully on the TPU
(124/124 decoder nodes delegated). The first shot after an install takes ~75 s because the ODC compiles the
wide decoder for 67 s ("Too many instructions" warnings, peak RSS 1.4 GB); the result is cached by model id,
and the run itself is ~1.5 s. Even with the sticker 9% smaller in frame, `wide1` reads the phone number that
`lsus2` turns into blocks; `wide15` also reads "ОХОРОНА" on the logo and part of the address line. `wide15`
is the pick; unsharp 2 is not needed.

### Offline compile (Termux, tpu_offline_probe.sh) and the service cache

* `wide15` compiles in Termux too: encoder 5 s → 19.9 MB (the flat RESHAPE packing), decoder 59 s, peak RSS
  2.5 GB → 152 MB.
* Service cache entry (`/data/vendor/edgetpu/cache/<model_token>_1000`) = `u32 len` + header proto
  {1: compiler "gchips.20260810.1.004", 2: model_token, 3: 1, 5: body size, 7: trailer size, 8: 1}
  + the compiled package (byte size equal to the library output, starts `20 0e 00 00 "DGC0"`)
  + trailer = the CompilerServiceOptions the service used {1: model_token "14601883907229059904", 3: 16,
  9: ?, 11: 1, 14: "encoder", 15: public model id "txe6ycx4da##OJi94EcU", 16: 1, 17: 1, 18: 0}.
  The library's own cache file (`tpu_compile`, cache_dir in Termux) has the same layout with our options.
* `<entry>_checksum` (44-48 B) = proto {1: {1: u64, 2: u64}, 2: {1: u64, 2: u64}}: two 128-bit hashes.
* The RRDB decoders (`nomos`, `nomos_wide`) fail offline too, at 0.5 / 1 GB RSS, so not the 4 GB limit:
  `_exit(1)` from CHECK(`first_cut_size <= Size()`) (0x345eb84 in the P8P lib, an interval split called
  from the tensor sharding pass at 0xba2134, near "shard.tensor.Size() % z_dim == 0").
  `make_rrdb_probes.py` builds RRDB pieces with random weights to find the layer.

### The compiler under qemu, and RRDB in pieces

The P8P compiler library runs on x86 under `qemu-aarch64-static -L <root>` with linker64, libc, libm, libdl,
liblog and libc++ from the phone and `tpu_compile` built in Termux. It compiles, writes its cache file, and only
fails at the very end with "Could not dlopen ashmem related libraries" (the output fd); the cache file holds
the result. ~5-10x slower than on the phone. Probe results (random weights):

| piece | result | peak RSS |
|---|---|---|
| 1 dense block / 1 RRDB / 2 RRDB at 256^2 | ok (7.8 / 16 MB compiled) | 0.4-1.2 GB |
| 3 RRDB at 256^2, 4 RRDB at 256^2 | "unrecoverable compilation errors" | |
| 23 RRDB at 256^2 | CHECK(first_cut_size <= Size()) | |
| 1 RRDB at 341^2 / 2 RRDB at 341^2 | ok (17.5 / 42 MB) | 1.4 / 3.3 GB |
| x4 tail 256^2 -> 1024^2, 341^2 -> 1364^2 | ok | 0.6 / 1.2 GB |

So the limit is the size of one compiled piece. `rrdb_tf.build(cut_every=N)` puts a 1-pixel side branch through
CUMSUM and SIN (not taken by the Edge TPU delegate) after every N RRDBs, `t + 1e-12 * z` (with 0 the converter
folds the branch away), so the delegate has to split the graph there and compile each partition on its own.
CPU check on the wide latent: 4xNomos8kSC with unsharp 1 beats LSDIRCompactC/us1.5 by ~1.1 dB on text
(25.9 vs 24.8 dB at 420 px of real detail) with no dark halos.

### Precompiled decoders (no on-device compile)

GCam's own G3 TPU models (e.g. `lancet_alpha_v2-p23.tflite`) are a TFLite graph of one `edgetpu-custom-op-2`
(CUSTOM, version 1) whose custom_options are root { 0: [ { 0: int 16, 1: [ubyte] DGC0 } ] } with the DGC0
16-byte aligned. `dgc_pack.wrap` rebuilds lancet's custom_options byte for byte. A compiled DGC0 names its I/O
after the TFLite tensors it was compiled from (`serving_default_x:0`, `PartitionedCall:0`), so
`make_precompiled.py` renames every piece's I/O before compiling (`dgc_pack.rename_io`), compiles the pieces
under qemu (`odc_emu.sh`), cuts the package out of each cache file (`dgc_pack.cache_body`) and chains the pieces
as custom-op nodes by tensor name (`dgc_pack.assemble`, keeping the plain decoder's I/O names and signature).
The plain pieces run on CPU give exactly the whole net's output (max diff 0). 4xNomos8kSC at 256^2, 2 RRDBs per
piece: 13 pieces, ~2.5 min each under qemu, decoder 194 MB. The compact `lsus2` decoder compiled here is
5,319,856 B, the same as its entry in the phone's service cache.

Phone (run 19): both precompiled decoders load with no compile at all. The delegate takes each custom-op node on
its own ("Replacing 1 out of 13 node(s) with delegate (edgetpu-custom-op-2)" x13). 4xNomos8kSC at 256^2 runs in
~2.6 s (shutter to `ZoomPlus c` ~4.6 s). On a brick wall with a painted sign it is far cleaner than `lsus2`:
straight mortar lines and flat paint instead of grain and colour fringes. The wide build (341^2, 24 pieces of one
RRDB; piece 0 with the flat unpack is 156 MB) gives a 556 MB decoder.

## MDD drops replaced models; models now served through a hook

- After two days the 100x zoom was gone: GCam's Model download page showed Pro Zoom as not downloaded. The module and its flags were fine.
- MDD metadata (`shared_prefs/gms_icing_mdd_shared_files.xml`, `gms_icing_mdd_groups.xml`):
  - the five files our old `install_stub.sh` overwrote had file status 6;
  - the four untouched files kept status 4 (download complete);
  - the `centaur` group key had `downloaded` = false.
  - The shared files entry was rewritten at night (charging, Wi-Fi maintenance), so MDD's periodic maintenance re-checks the sha1 of the files (FileValidator `wdn`, InputStream read) and drops the group.
- GCam opens each centaur model for the native pipeline with `ParcelFileDescriptor.open(file, MODE_READ_ONLY)` (MobStore backend `xmt.c`, called from `tpz.a`).
- Fix:
  - `CentaurModelHook` hooks that framework method and returns `files/gcamboost_centaur/<same datadownloadfile_N>` when it exists;
  - `install_stub.sh` finds the original files by sha1, copies our models there (owner and SELinux label of `files/`), and never writes into MDD's folder; `install_stub.sh --off` removes them;
  - the MDD copies stay original, so verification passes.
- Phone test with the hook (run 20–21, about 57–65x):
  - all five overrides were logged, and the original MDD files stay untouched;
  - `pre_nomos` takes 4.4–4.5 s from shutter to `ZoomPlus c`; `pre2` (wide Nomos, 24 pieces) takes 6.9–7.0 s;
  - on the same label (the "Calibrate" key of a device panel), `pre2` reads cleanly where `pre_nomos` smears the letters. The focus also differed between the two shots, so the gap is partly focus, but it matches the +1.1 dB text gain the wide layout showed on CPU.

## The latent size is not fixed

- `make_biglatent_probe.py` builds plain-pixel stubs (no upscaler) with any latent size, plus a 48x48 marker. Phone run 22:
  - `big128` (control) and `big256` (latent [1,256,256,8], luma 512²) both finish with `ZoomPlus c` and the green marker in the photo;
  - the on-device compiler handles the bigger models in about 2 s;
  - from shutter to result: 3.8 s for `big128` and 4.7 s for `big256`.
- So GCam's native pipeline takes the latent shape from the models. The 128²x8 bottleneck was ours, not GCam's.
- Next probe (`centaur_big2.zip`): latent 512² (luma at the full 1024²), decoder output 2048², and encoder input 2048².
- Run 23 (`lat512`, `out2048`, `in2048`): no Pro Res result. `edgetpu_vendor_service` crashed in `CompileTfliteFlatbuffer2` (SIGSEGV at 0x10), so the failure was the on-device compiler, not GCam. The same crash reproduces under qemu:
  - a marker mask built with PAD crashes the compiler; the 48x48 corner is now replaced by slice + concat;
  - a decoder that depth-to-spaces straight to a 1024² output with no resize (latent 512², `lat512`) still fails (`_exit(1)`);
  - decoders with 2048² outputs (latent 256² or 512²), the 2048²-input encoder, and the 512² UNet all compile.
- `odc_emu.sh` is now the pre-flight check for every probe, before it goes to the phone.
- Run 24 (`big256o2048`, decoder compiled on the phone) hung the phone and soft-rebooted it:
  - after the shot, `edgetpu_vendor_service` started compiling the 2048²-output decoder (`DarwiNN compiler before CompileTfliteFlatbuffer2` with no "after");
  - 30 s later lowmemorykiller was killing every background app;
  - about 2 min later the system restarted.
  - The same compile under qemu takes about 170 s. Big models must be precompiled (`dgc_pack.py wrap`), never left to the on-device compiler.

## 2048² output and a 512² latent work

Phone run 25 (everything but the UNet, seg and aux precompiled with `odc_emu.sh`):

- `out2048` (latent 512²x8, i.e. the whole 1024² luma, and a 2048² output) and `big256o2048` both finish, 3.1 s from
  `ShotParams` to `ZoomPlus c`, no memory trouble. The markers are in the photo at half the size they had with a 1024² output.
- `in2048` (2048² encoder input) is refused: `ZoomPlus c` returns right after loading the last model, with no error in the
  log, and GCam saves the plain photo. The encoder input stays 1024².
- GCam does not stretch the square to 3:4. The 48 px marker is 191x191 px in the 3072x4080 photo with a 1024² output and
  95x95 with 2048², so the scale is 4080/1024 on both axes and only the left ~771 of 1024 columns reach the photo. A quarter
  of the square is lost (padding or cropped scene: not known yet, `make_biglatent_probe.py --roll` shows it).

## Upscaling mangles small text; back-projection fixes most of it

CPU test on rendered text with a known real resolution (px across the 1024² square), luma PSNR against the truth in dB:

| real px | plain stretch | pre2 (Nomos 341²) | LSDIR 512² | LSDIR 512² + back-projection at 1024² |
|---|---|---|---|---|
| 300 | 14.1 | - | 13.9 | 14.0 |
| 400 | 15.3 | 15.4 | 15.4 | 15.3 |
| 550 | 17.2 | - | 18.6 | 18.4 |
| 730 | 19.0 | 14.9 | 19.3 | 20.6 |
| 1000 | 20.8 | - | 18.5 | 21.4 |

- So `pre2` is worse than a plain stretch as soon as the camera resolves clearly more than 341 px, and it turns small text
  into shapes that look like letters.
- Back-projection (`make_precompiled.py --full 1.0`): reduce the upscaled picture to 1024², add back what is missing against
  the real 1024² luma from the latent. It needs the 512² latent. In this test it is never more than 0.1 dB below the stretch.
- One Nomos RRDB at 512² does not compile (`Running unified stack passes failed`), so Nomos would need tiles. Not tried.
