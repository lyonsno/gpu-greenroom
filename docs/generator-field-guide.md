# Generator Field Guide

Current shop guidance for preparing source plates, prompting image generators,
and comparing image-to-3D routes. This guide complements the queue and route
contract in the root README; it does not replace each model repository's setup
and backend documentation.

The rules below are empirical. Preserve the named route, version, and evidence
scope when applying them. A result from one source class or local port is not a
universal model claim.

## Before every run

Record enough information to replay and interpret the result:

- exact source image bytes, dimensions, and digest;
- complete prompt, seed, steps, guidance, and other generation settings;
- requested route and the effective runner, backend, device, and model version;
- output bytes and dimensions, including partial or failed output;
- source, prompt, settings, and output adjacent in the evidence sheet.

Greenroom completion proves that the effective command finished. It does not
prove that the source plate was suitable, the prompt isolated the intended
variable, or the output supports a scientific or production claim.

## Default resolution

Generate at 512 × 512 unless the task names a reason to go larger: a print or
display size, small legible text, a downstream route that needs more pixels, or
a comparison that is explicitly about resolution. The text-to-image routes
(`mflux_flux2_t2i`, `mflux_z_image_turbo_t2i`, `mflux_qwen_image_t2i`) default
to 512, matching the edit routes. A 1024 × 1024 image has four times the image
tokens of a 512 × 512 one and costs several times as much to generate.

## Source plates

Use a source plate at the target aspect ratio and resolution whenever source
geometry matters. In the observed `mflux` 0.16.9 edit route, each reference is
scaled directly to the requested dimensions without preserving aspect ratio,
cropping, or padding. A non-square source sent to a square run is therefore
anisotropically stretched before inference.

Treat these as first-class experimental variables:

- camera view and projection;
- framing and crop;
- lighting and background;
- shading and material contrast;
- reference order in a multi-reference run.

When exact camera authority is available upstream, render the desired camera
view into the source plate instead of asking the text prompt to transpose it.
For multi-reference routes, do not assume references are exchangeable: order
and position may carry different conditioning roles.

## FLUX and MFLUX prompting

Start with short, literal language. Five to twenty words has been a productive
working range in current assays, not a hard cap. Long prompts can overpower the
image prior; an observed roughly 90-word prompt materially displaced source
conditioning.

Prompts are causal interventions, not captions. Apply these checks after every
prompt edit:

1. Classify the edit as grammar-only, nuisance constraint, or target-semantic
   intervention.
2. Check it against known generator behavior before adopting it.
3. Ask whether any noun, species name, body part, material, mood, or camera term
   could directly select or overwrite the outcome being measured.
4. Rerun the previous prompt when an apparently cleaner rewrite changes target
   semantics.

Specific class names can dominate an emergent class. Specific body-part wording
can selectively rewrite that region. Use ordinary visual language in prompts;
keep assay jargon such as "biological tripod" in records rather than sending it
to the generator. Negative-clause laundry lists are not a neutral default and
should be introduced only when their effect is itself being tested.

Source authority is nonlinear. A crude or semantically ambiguous carrier can
be ignored or heavily regularized, while a plausible, overdetermined source may
be followed very closely. Do not infer a smooth response curve from one strong
or weak result.

### Sparse conditioning for connected parts

When the position of an opening, bearing or free edge matters and its final shape is open, try drawing just those landmarks. In the prompt, name the finished parts and describe what one part does as it passes through the landmarks. Leave some space for the generator to design the connection.

| Authoring question | Observation on FLUX.3 Klein reference-image runs |
| --- | --- |
| Can two sections suggest a body? | Two isolated rings on a basalt nozzle became prominent openings. With softened rings and a faint axial bridge, the housing extended along the bridge toward the rear coupling. On a piston, isolated sections could become washers. Softly connected sections produced a barrel and thinner rod, sometimes with a visible gap at the mount. |
| Can a mark belong to the same surface as another mark? | Four kiln sketches held the front mouth fixed and varied the rear arc and connecting fill. On each identical input, changing “runs from the wide refractory mouth to the taller narrow rear housing” to a one-piece pressed cowl that “flares around the firebrick mouth and draws together over a rounded rear shoulder” removed the rectangular chimney. The rear cue could become a rib or the curved end of the shell. The wording changed material and construction as well as verbs. |
| Does following a mark preserve its intended part? | A common heel at the right of the drawing was meant to carry two free tips, one upper-left and one lower-left. We shifted only the lower tip 55 pixels left. The prompt named a kiln component and left its shape open. With faint fill, both outputs enclosed a triangular recess, with a longer lip in the extended version. This pair demonstrates a change in reach. It leaves the proposed control over two separate tips unproven. |
| What does the faint fill between cross-sections control? | Three port marks became openings in both a compact casting (marks alone) and a branched manifold (faint fill). Moving the outboard ring lengthened the filled branch. In a separate stack of three sections, the offset middle ellipse became a small opening inside a housing with marks alone, and the narrow waist of the outside shell with fill. A round-inlet elbow kept its tilted riser with fill, but rounded the oblong outlet. Track what each ellipse became before treating it as a socket. |

![Four matched conditioning inputs above the two kiln outputs for each input, with both exact prompts printed at the top.](assets/flux3-kiln-cross-sections.jpg)

[Read the four fork sketches and outputs side by side, with the intended tips labeled.](assets/flux3-fork-landmarks.jpg)

To test a proposed control, hold the seed and prompt fixed, move one landmark, and compare the fixed end, the moved end and the material between them. Repeat that pair with a faint connecting surface if the identity of the part is ambiguous. To test the words, reuse the **exact conditioning bytes** across prompts. Record what each mark became in the output: a boundary, a rib, a hole, a separate fitting, or an edge of the intended part. A visible gap at a piston mount matters even when the cylinder looks convincing.

These are observations of single-view images on the four-step, 512-square FLUX.3 Klein WebGPU reference route. The illustrated kiln comparison used seed 11221, Kaminos revision `f21db1ba6635`, and the same four reference images in both rows. The basalt nozzle comparison used seed 11201. Whether the depicted parts can articulate in 3D is a separate question.

## Assay design

Use the same source, prompt, seed, and settings when comparing routes. When
testing source authority, hold prompt and seed fixed and use source plates with
matched camera, raster, framing, lighting, and preprocessing. When testing
prompt authority, hold the exact source bytes fixed.

One seed establishes one basin sample. Use multiple seeds to distinguish a
stable source-conditioned effect from stochastic basin selection. Paired same-
seed comparisons remain useful, but they do not by themselves establish a
general effect.

Add a control only when it can discriminate a live hypothesis, such as proving
that an external reference route is healthy. A ceremonial control that cannot
change the interpretation only consumes compute and creates false rigor.

## TRELLIS.2 and Stable Fast 3D

Use **TRELLIS.2 by default** for image-to-3D asset work. In our use of Stable Fast 3D (SF3D), meshes that look plausible from the input viewpoint often reveal a slant or deformation along the viewing direction when turned. On more complex subjects, relief and small forms frequently soften or merge enough to make the mesh unusable.

We use SF3D rarely. A simple, familiar shape that it reconstructs reliably can still justify a run. If considering such a result, turn it to profile and three-quarter rear views and check the silhouette and depth against the intended form. Reserve matched runs on both systems for a specific comparison that will change an asset decision.

TRELLIS.2 is sensitive to projected view and source lighting. Deliberate camera
or lighting variants can be useful assays, but label them as distinct source
conditions rather than route repeats.

Keep route failures separate from model-ceiling claims. The official CUDA route
has produced healthy reference geometry where Apple Silicon ports produced
degenerate output. MLX or MPS failure is evidence about that effective route
until the same source is exercised on the reference implementation.

Fur and other dense repeated structures are hostile cases for the current Mac
TRELLIS routes. They can produce malformed relief or extremely large meshes.
Prefer geometry-only generation or a headless render of the unsimplified result
for diagnosis before starting an expensive simplification path. Record the raw
vertex and face counts before attributing a hang to inference.

### TRELLIS2MLX cleanup-order assays

Do not treat the current Greenroom `trellis2mlx` default, which requests
`--simplify-first`, as a correctness authority. It is a legacy preview route.
On the Feature Animation 81412 witness at `trellis2mlx` commit `e1d987d`, the
ordinary simplify-first path amplified fine orientation and topology disorder
in an accepted raw mesh into severe missing and inverted regions. Replaying the
byte-identical raw checkpoint through `--reference-cleanup` instead produced
coherent geometry through UV generation, texturing, and PBR export.

The reference-derived route performs a coarse simplification to roughly three
times the target face count, cleanup, final simplification, and final cleanup
and orientation. Use a matched `--reference-cleanup` arm when quality is being
adjudicated or an existing TRELLIS2MLX result is being triaged. Preserve and
record the raw checkpoint digest, final artifact digest, requested and effective
cleanup route, target face count, texture size, and one-sided renders. Compare
front, profile, and rear views; inspect geometry and texture smearing as separate
failure surfaces.

When a preserved raw checkpoint is unavailable, a same-input, same-seed rerun is
still useful, but label it as a trajectory repeat. A different raw mesh cannot
establish finalizer causality. This witness does not establish global closure:
localized one-sided defects, texture smearing, and upstream raw-basin divergence
remain under investigation. Do not change production defaults or claim a
general fix from this result alone.

## Updating this guide

Add a rule when it has replayable evidence and changes how another user should
prepare, run, or interpret a job. Name the effective route and version when the
behavior may be implementation-specific. When later evidence disagrees, narrow
or supersede the rule; do not silently preserve the stronger wording.

## Apple Silicon Metal & WebGPU Pacing Guardrails (WindowServer Protection)

On Apple Silicon unified memory, macOS `WindowServer` shares the single GPU hardware
command queue and unified memory pool with every MLX, PyTorch MPS, and Dawn/WebGPU
workload. A single unchunked Metal command buffer that exceeds the macOS IOGPU hardware
watchdog (~5–10 seconds) triggers `kIOGPUCommandBufferCallbackErrorTimeout`, wedges
the `AGXG16X` driver at 100% perf state, and causes the userspace watchdog to terminate
`WindowServer`.

Apply these mandatory guardrails across all MLX, MPS, and WebGPU routes:

1. **No lazy-graph fuses across weight loading (`mx.eval()` per shard):**
   Never attach lazy `mx.transpose(...)`, `.astype(...)`, or delta reconstruction graphs
   across hundreds of layers in `__init__` and defer evaluation to Token 1 / Step 1.
   Call `mx.eval(...)` and `mx.clear_cache()` after each shard or transformer block during
   model initialization so Token 1 executes only the forward pass.
2. **O(1) CPU header hashes for checkpoint provenance:**
   Never dequantize model weights on the GPU merely to compute provenance hashes or verify
   shapes in `__init__`. Hash the safetensors header / file bytes on CPU in O(1) memory.
3. **Step-1 timing gate (`mx.eval()` / `torch.mps.synchronize()`):**
   Synchronize explicitly after Step 1 / Token 1 and log `step1_elapsed_ms` before
   entering a multi-step loop or benchmark.
4. **Chunk custom Metal compute kernels:**
   Cap custom `mx.fast.metal_kernel` dispatches to `<= 256k–512k` queries per `mx.eval()`
   with a `15 ms` sleep between chunks so `WindowServer` can interleave compositor frames.
5. **WebGPU WindowServer Breathing Rule (`onSubmittedWorkDone()` + `16 ms` yield):**
   Never run a synchronous `for (let i = 0; i < N; i++) step()` loop or uncapped headless
   `requestAnimationFrame` in Chromium/Playwright. Every multi-step WebGPU advance loop
   must `await device.queue.onSubmittedWorkDone()` and `await new Promise(r => setTimeout(r, 16))`
   every `1–4` steps, and enforce a Step-1 frame budget (`maxStepMs = 25 ms`).
   Avoid WGSL `select(a, b, cond)` when `a` or `b` is an expensive function call (`select`
   evaluates both branches eagerly in WGSL; use `if / else`).
6. **Pre-allocate WebGPU bind groups and dispose multi-variant scenes:**
   Never call `device.createBindGroup` or `device.createBuffer` inside per-step inner loops.
   In multi-variant Playwright captures, explicitly `.dispose()` geometries/textures/render
   targets, `await device.queue.onSubmittedWorkDone()`, and sleep `50 ms` before loading
   the next variant.
7. **Mandatory Greenroom admission for all Metal/WebGPU fixtures:**
   Pure CPU unit tests (`OMP_NUM_THREADS=1`, zero Metal/MPS/MLX/WebGPU) may run inline.
   Any script or test that initializes `mlx`, `torch.mps`, or headless Chromium
   `--enable-unsafe-webgpu`—even a 2-second `256x256` smoke—must run through
   `gpu-greenroom` (`--service-class quick` for `<= 15s` smokes, `normal` for full runs).
   Weight loaders for full models (`> 64 MiB`) should verify `os.environ.get("GREENROOM_JOB_ID")`
   (injected automatically by the Greenroom worker).
8. **Emergency stop (`gpu-greenroom panic`):**
   If a job causes desktop stutter or runaway GPU occupancy, run `gpu-greenroom panic` to
   atomically pause the queue and `SIGKILL` the active running child process group.

Keep implementation details in the owning generator README:

- [mlx-ideogram4](https://github.com/lyonsno/mlx-ideogram4) for FLUX/MFLUX;
- [trellis2mlx](https://github.com/lyonsno/trellis2mlx) for TRELLIS.2;
- the Stable Fast 3D runner repository for SF3D.

Keep queueing, lease, bump, route-identity, and receipt behavior in Greenroom's
root README. This document owns the cross-route operating layer between those
surfaces.
