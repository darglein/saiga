# S27f: Rendering efficiency

Status: Tier 1 implemented. Tier 2 was dropped by the user (2026-12-05); its section is kept as a record.

## Goal

The flight demo renders the same images for less GPU and CPU time. The work comes in two tiers:

- **Tier 1:** a performance gain with no visual change. The image is identical, or differs only where the existing work
  was provably invisible: helper and discarded pixels, casters that cannot shadow a visible receiver, rounding of the
  same arithmetic.
- **Tier 2:** a performance gain with an almost invisible difference. The difference lies below a pixel or a shadow
  texel, and the lavapipe goldens stay within their tolerance or are re-rendered in a dedicated commit with the measured
  difference.

Changes that alter the look noticeably are out of scope.

## Depends on

S27e (the flight demo with far content, impostors and the 1-degree shadow light step).

## Rules that apply

- R-TEST-2: changes to RenderScene, culling, terrain or streaming are measured before and after. The benchmarks of
  AGENTS.md apply, plus the afternoon crossing (Measurement).
- AGENTS.md:
  - Vulkan 1.3 core only, with no device extensions. GLSL extension directives that expose core features are allowed,
    e.g. `GL_EXT_demote_to_helper_invocation` for the core feature `shaderDemoteToHelperInvocation`.
  - CI on lavapipe; goldens only on lavapipe, in dedicated commits.
  - Test binaries about 1 s each.
- Frame-time numbers are reported, not gated (tech demos). Correctness gates stay: tests, the culling's CPU references,
  goldens, determinism.

## Baseline (RTX 5080 Laptop, 1920 x 1080, MSAA 4x, Release, averages)

| | flight demo 16:00 (sun at 18 deg) | flight demo 12:00 | crossing benchmark (noon) |
|---|---|---|---|
| GPU frame | 7.1 ms | 5.9 ms | 4.6 ms (median) |
| `shadow.cascades` | 3.24 ms | 1.58 ms | 1.18 ms |
| `scene.instances` | 2.77 ms | 3.31 ms | 2.73 ms |
| `scene.terrain` | 0.67 ms | 0.72 ms | 0.69 ms |
| `cull` | 0.10 ms | 0.10 ms | 0.09 ms |

Cascades at 16:00:

| | cascade 3 | all cascades |
|---|---|---|
| terrain triangles | 1.26 M | 2.06 M |
| instances | 139 k | 157 k |
| instance triangles | | 0.37 M |

Cascade 3 is fitted around the camera (an about 5 x 5 km square at 2.5 m texels) and renders every 2nd frame. The far
instances (0.4-1 M per frame) are nearly all impostor cards a few pixels large. CPU: the frame recording takes 0.7 ms
on average and about 3 ms at p99, with spikes on far-node installs.

## Scope

The items come from two read-only performance passes over the S27e code (GPU passes and shaders; CPU, culling and
submission), ranked by expected gain per effort. Every gain is an estimate until measured. Each item is measured on its
own and dropped if it does not pay off.

### Step 0: measurement

- GPU sub-sections:
  - `scene.instances.meshes` and `scene.instances.impostors` (the impostor pipeline classes 6 and 7);
  - `shadow.cascades.terrain` and `shadow.cascades.instances` per cascade (`shadow.cascade3...`).
- The crossing benchmark gains `--time-of-day h`, so the afternoon is measured as well as noon. The baseline adds the
  key `crossing_16` (RTX 5080 Laptop).
- An A/B image-equality check for Tier 1, as a test helper:
  - Render a fixed scene with the change switched off and on (a debug parameter during the stage), and require equal
    images on lavapipe.
  - Where the order of the GPU's atomics already makes images differ in the last bits, use the golden tolerance
    instead.

### Tier 1: same image

1. **Shadow casters against the receivers' footprint (the largest item: about half of `shadow.cascades` at a low
   sun).**
   - Today: a shadow view culls casters only against its light-space rectangle. Cascade 3's rectangle is centred on
     the camera, so terrain and instances behind and beside the camera are drawn.
   - Mechanism: in an orthographic light, a caster that shadows a visible receiver projects into the receivers'
     light-space footprint.
   - Change:
     - Build the main frustum truncated to `shadowDistance` and the shared depth slab, plus the normal-offset and
       PCF margin.
     - Project it to light xy, take the 2D convex hull, and add its edges as extra culling planes in three places: the
       CPU set test, `TerrainPass::selectForShadow`, and the count pass (`GpuCullView`: more planes in the std140 UBO).
     - A staggered cascade widens the frustum by a rotation margin (about 15 deg). It is refit when the camera has
       turned more than that since the fit, next to the existing position margin.
   - The far side of the depth slab stays unclipped: receivers beyond it compare at depth 1 today.
2. **Impostor fragments:**
   - The ray-sphere miss test before the frame fetches. About 21 % of a card's pixels lie outside the sphere's
     silhouette and still fetch 12 textures today.
   - `MeshRecord` read by index instead of copying 128 bytes per vertex and fragment. The count pass measured 13 % for
     the same copy.
   - The billboard shell test skips the depth fetch when coverage already fails.
3. **Helper and demoted invocations:**
   - Every sample after a discard takes an explicit LOD (`textureLod` / `textureGrad` with zero gradients for the
     single-mip shadow, BRDF and atlas maps).
   - After the last derivative, `if (helperInvocation()) return;` in the impostor and foliage fragment shaders.
   - The prerequisite is that each sampled texture has one mip. This is verified per texture, e.g. `BrdfLut`.
4. **Early depth for impostor casters:** `layout(depth_greater) out float gl_FragDepth` in the cascade variant of
   `shadow_impostor.frag`, with the written depth `max(reconstructed, gl_FragCoord.z)`. The reconstructed surface is
   never in front of the light-facing card. The atlas variant (linear depth) keeps its form. This targets the overlap
   of impostor casters along a low sun.
5. **Draw order for early depth:**
   - Impostor buckets in 3-4 distance bands per mesh, drawn near to far (the count pass knows the distance).
   - Terrain nodes sorted near to far before their upload.
6. **Shading details:**
   - The horizon maps: fetch only the map with a non-zero blend weight.
   - The terrain shadow vertex shader without the unused normal (`TERRAIN_NO_NORMAL`), in case the driver does not
     remove the four height lookups.
7. **CPU: far-node installs off the main thread.**
   - The conversion of a far base to `StaticInstance`s (map lookups per instance) and the set bounds run in the far
     pool job; the main thread re-applies only overlays that changed since.
   - The sink gets an rvalue / precomputed-bounds overload.
   - The upload batch copies large sources once into the staging memory, not resize + memcpy + memcpy.
   - Target: the install spikes of `frame/render/recording` p99.
8. **Small CPU items:**
   - Skip descriptor rewrites when the buffer handles are unchanged.
   - An experiment: a device-local, host-visible placement (`preferredFlags`) for the small per-frame tables the GPU
     reads per vertex: offsets, terrain nodes, the far frame. Kept only if measured faster.
9. **(Medium) a tighter impostor card:**
   - Fit the card to the mesh's bounding cylinder instead of its sphere, padded for the mip and alpha-to-coverage
     edge.
   - A tall tree fills well under half of the sphere's square today. This only pays off for cards above about 8 px.

### Tier 2: almost invisible

1. **Terrain casters at the cascade's texel size:**
   - A per-view minimum CDLOD level with spacing at most the texel (level 2 for cascade 3 at 1 m spacing) for nodes
     only cascade 3 needs.
   - No skirts in the shadow passes.
2. **Shadow filtering:** 3 x 3 bilinear PCF as 4 taps with adjusted offsets and weights. It is exact in theory; it
   differs by the hardware's sub-texel weight precision.
3. **Small impostors:**
   - Below about 6 px the frame weights sharpen continuously to the dominant frame (no pop), and below the same size
     the parallax depth fetch is skipped.
   - The same for impostor casters below about 8 cascade texels.
   - Foliage impostors use the SH specular like the foliage meshes they replace, saving the environment cube fetch.
4. **Cascade 3 updates less often:** after Tier 1.1 an interval of 4. With the 1-degree light step its content changes
   only through far moving casters and LOD changes.
5. **Shadow instance LOD by projected texel size:** the last geometric LOD for casters below about 8 texels in their
   cascade.

## Out of scope

- Re-rendering only part of a cascade (scrolled or cached cascades).
- Blending of shadow-light steps (the user declined the second set of maps).
- Forest layers on the terrain replacing far impostors.
- Changes to MSAA, the colour formats or the render resolution.
- Meshlets.

## Tests

- A/B image equality for every Tier 1 item that has a switch.
- The culling's CPU references (`test_vulkan_scene`, `test_vulkan_shadows`) follow Tier 1.1. New cases:
  - a caster behind the camera is not drawn into cascade 3;
  - a caster whose shadow reaches a visible receiver is drawn, also after a turn within the rotation margin and after
    a turn beyond it (a refit).
- `helperInvocation`: the impostor and foliage goldens stay equal.
- Tier 2: the goldens stay within tolerance, or are re-rendered in a dedicated commit with the measured mean difference
  in its message.
- Test-binary budgets unchanged.

## Verification

- Full ctest on lavapipe.
- The crossing at noon and at 16:00 before and after each item; the numbers go in Results.
- The flight demo looked at by the user at 16:00, especially the far shadows and the impostor edges.

## Deviations

- **Step 0's sub-sections show the real cost split.** The cascades' terrain casters cost 0.02-0.08 ms per cascade
  (not the 2 M triangles' weight the plan assumed); the cascades' instance casters and the impostor shader dominate.
  Splitting the 2.34 ms of impostors at noon:

  | part | time |
  |---|---|
  | vertex and raster | 0.52 ms |
  | reconstruction | 0.86 ms |
  | shading (`shadeSurface`) | 0.96 ms |

  These were measured by short-circuiting the fragment shader. The section names are nested
  (`scene.instances.meshes`, `shadow.cascades.c0.terrain`), and the section test sums direct children only.
- **Shadow compares keep `texture()` in fragment shaders.** Explicit zero gradients (`textureGrad`) for the shadow and
  atlas compares halved the PCF's rate on NVIDIA: `scene.terrain` went 0.65 -> 1.31 ms, and the impostors and foliage
  were slower too. The compares keep the implicit form. Their textures have one mip and equal min / mag filters, so the
  implicit LOD cannot change the result, also after the helper early-outs. The BRDF LUT takes `textureLod`.
- **Measured without a gain, reverted:**
  - the impostor distance bands (draw order): from the flight altitude the impostors barely overlap;
  - the device-local placement of the per-frame host tables.
- **Not done:**
  - The terrain front-to-back sort: the same overlap argument, and the terrain costs 0.65 ms.
  - The descriptor rewrite cache: a recreated buffer may reuse a destroyed one's handle value, so comparing handles is
    unsafe, for tens of microseconds.
  - The far conversion on the pool: `cpu_work` p99 is below 0.9 ms and the frame follows the GPU. The per-instance map
    lookups are memoized instead (one-entry memos), and the upload batch no longer zero-fills its payload.
  - The tighter impostor card: the crossing's impostors are a few pixels; it needs per-mesh bounding-cylinder data
    from the bake. Left for Tier 2's work on small impostors.
- **The receiver footprint's gain depends on the heading.** At 16:00 on the crossing's path the projected frustum spans
  nearly 180 degrees around the light direction, so little is culled (cascades 0-2 there draw trees seen from the side,
  overlapping along the low light: fill rate; Tier 2's coarser casters target it).

- **The sphere-miss early-out is not bit-exact in one place.**
  - A lane whose ray misses the sphere now returns coverage 0 before the frame fetches. Before, it carried the blended
    coverage of the frames.
  - That value feeds `fwidth(s.coverage)` of its quad neighbours, which sharpens the alpha-to-coverage edge.
  - At mip 0 the old value was about 0, since a missing ray lies outside the baked disc. At the coarse mips of
    few-pixel cards it was not.
  - So the alpha-to-coverage mask can differ at the silhouette quads of small MSAA impostors: a sub-pixel difference,
    Tier 2 in kind (local review).
- **Local review fixes:**
  - The footprint test now makes only the turn able to refit (interval 8) and checks a kept caster after a small turn.
  - New A/B image test `Shadows.ReceiverFootprintKeepsTheImage`: equal frames with the footprint on and off, also after
    a turn inside the staggered cascade's margin. It uses `RenderScene::setShadowReceiverFootprint`.
  - The GPU-vs-CPU culling reference covers a view with cone planes.
  - `frustumCone` gives up above 80-degree half angles instead of clamping.
  - The impostor casters' pipelines have no rasterizer depth bias (their `depth_greater` compares with the unbiased
    card).
  - The count pass reads the cull view in place.
  - A `static_assert` on the cascade sections, and a sampler comment that keeps the helper early-out's premise
    visible.

## Results

The crossing (RTX 5080 Laptop, 1920 x 1080, MSAA 4x, Release; means). The new baselines are `crossing` (noon) and
`crossing_16`.

| | noon: Step 0 | noon: final | 16:00: Step 0 | 16:00: final |
|---|---|---|---|---|
| GPU frame | 4.43 | **3.92 (-11 %)** | 5.91 | **5.68 (-4 %)** |
| `shadow.cascades` | 1.16 | 0.76 (-34 %) | 2.40 | 2.26 (-6 %) |
| cascade 0 / 1 / 2 / 3 | 0.19 / 0.24 / 0.37 / 0.34 | 0.15 / 0.19 / 0.28 / 0.14 | 0.74 / 0.65 / 0.67 / 0.33 | 0.66 / 0.61 / 0.64 / 0.34 |
| `scene.instances.impostors` | 2.37 | 2.29 | 2.55 | 2.50 |
| `scene.terrain` | 0.65 | 0.63 | 0.69 | 0.67 |
| frame interval median / p99 | 4.61 / 6.99 | 4.19 / 5.95 | 6.08 / 9.35 | 5.84 / 8.83 |

All goldens are unchanged (Tier 1). New test: `CascadesFit.ReceiverFootprintCullsCastersBehindTheCamera`. The full
ctest passes on lavapipe.

The remaining cost is the impostor shader (reconstruction and shading of up to a million few-pixel cards) and, at a
low sun, the alpha-tested casters of cascades 0-2. These are Tier 2's targets: small-impostor simplification, coarser
far casters, and the 4-tap PCF.

### Tier 2, first item: cheap impostor casters (switchable)

`LightingParameters::cheapImpostorCastersFrom` (environment file `cheapImpostorCastersFrom`, `set_lighting`
`cheap_impostor_casters_from`, the Lighting tab's Cascades section "cheap impostor casters"; 0..4, default 4 = off):
from that cascade on, impostor casters draw the card variant of `shadow_impostor` (`IMPOSTOR_CARD`, a third pipeline
set of `ShadowPipelineTable`). It discards by the coverage of the dominant frame only. It does not reconstruct the
surface or write `gl_FragDepth`, so the pass keeps early depth. The card's depth is the bounding sphere's centre
plane, which is the boundary of a round canopy's lit half. At the sphere's front, the card shadowed the impostor's own
lit faces: in the test tower's case 1448 pixels instead of 403. The atlas faces keep the full caster.

The flight demo at 16:00, paused (1920 x 1080, RTX 5080 Laptop, means over 300 frames):

| from cascade | GPU | `shadow` | c0 / c1 / c2 / c3 |
|---|---|---|---|
| 4 (off) | 6.03 | 2.42 | 0.88 / 0.48 / 0.68 / 0.38 |
| 3 | 5.79 | 2.19 | 0.88 / 0.48 / 0.68 / 0.15 |
| 2 | 5.33 | 1.73 | 0.88 / 0.48 / 0.23 / 0.15 |
| 1 | 5.00 | 1.42 | 0.87 / 0.17 / 0.23 / 0.15 |
| 0 | 4.33 | 0.79 | 0.25 / 0.17 / 0.22 / 0.15 |

Image difference from the full casters (0 vs 4, the same frame): a mean of 0.57/255. 1.8 % of the pixels differ by
more than 8/255 and 0.5 % by more than 16/255, scattered over the near forest's shadow edges. The far part shows no
visible difference. New test: `ImpostorShadows.CheapCasterInFarCascade`.
