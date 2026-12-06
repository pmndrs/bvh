# Handoff: pmndrs/bvh after the split (2026-11-10)

This repo was split out of `DennisSmolek/webgpu-ddgi`, where the code lived in `packages/bvh`. The full plan is [docs/internals/design/bvh-package-split.md](docs/internals/design/bvh-package-split.md): the decisions (D1–D8), the target layout, phases P0–P9, examples, docs and tasks BX.0–BX.20. Read it first.

## Rules the work runs under (from Dennis)

- **The core and three matter most.** Other tools of Dennis's need this BVH, and they shouldn't have to pull it out of the GI repo.
- **Engine-free core**, with three and Babylon behind subpaths. Babylon is "it works" only (D5). WebGL2 isn't a target.
- **Feature-forward WebGPU:**
  - `subgroups` first, with one declared fallback (tinybvh on the CPU);
  - no parallel GPU paths.
- **Faithful port first.** Ports of tinybvh's H-PLOC and HIPRT's LBVH stay as published. Any speed change is a measured lever, with a note on why and how to undo it.
- **Licensed code only.** Nothing is ported from repos without a licence (D8).
- **Hardware:**
  - RTX 3060 and M5 Pro are the targets;
  - the Intel UHD is for correctness only;
  - benches run on a loaded GPU;
  - no build may take minutes.
- **Correctness gates, not timing gates**, at this prototype stage.
- **Models:** Opus for code and review, Sonnet or Haiku for small tasks, docs and tests.
- **Git:** commit locally; pushing `main` is fine; no npm publish, tags or releases. Releases are Dennis's: he runs `.github/workflows/release.yml` by hand (`docs/internals/RELEASING.md`). Agents may run it only as a dry run.
- **Levers:** a flexible setting with a measured win may become the default (the 256 MiB cap).
- **The package ends at the hit** (2026-11-13). The library covers building, refitting, scene trees, the walk and spatial queries. A hit carries the triangle, instance, barycentrics, face normal and an opaque material number.
  - Anything that decides what a hit *looks like* goes in Dennis's separate path tracer repo, or in the shared tracing layer above us: sampling, random numbers, BSDFs, lights, accumulation, textures, and shading-normal or UV interpolation.
  - Physics-style queries (shapecast, closest point, boxes) stay here.
  - Check every consumer request against this rule. Per-triangle materials passed because the material is only a number.
  - `examples/three/pathtracer` is a demo of the walk. It and its pending compare page may move to the new repo.

## State: done enough for 0.1.0 (2026-11-18)

Dennis called it: the phases are done enough to publish and to move the other packages onto it. Everything is on `main` and pushed: P0-P2 and P4-P9 done, the web performance review's BVH1 and BVH2, and the wide-node experiment (`nodeFormat: 'bvh4' | 'cwbvh8'`, off by default, merged 2026-11-18; its RTX 3060 correctness pages pass, its speed there is not measured). Checked on Windows: lint, types, 906 unit tests, docs, the build, and the RTX pages listed in the merge commit.

**To publish (Dennis):**
1. Re-add the npm trusted publisher (added 2026-11-15; npm drops it after two days unused, so it has most likely lapsed).
2. Run "Release to npm" on `main` with `0.1.0` and `latest` (`docs/internals/RELEASING.md`). The `CHANGELOG.md` 0.1.0 section becomes the release notes.
3. Run the docs workflow by hand so the site matches the release.

**Then:** P3, ddgi and the other packages move onto the published package (`docs/internals/MIGRATING-FROM-DDGI.md`).

**Follow-ups, none blocking (later, in no order):**
- The M5 pass that was planned before the release, now after it: the correctness pages at the full profile, surface-ray sections 8 and 9 (the `triangleLeaves` and `quantizedDecode` defaults; a clear win for the other choice goes to 0.2), `bvh-hploc-profile`, `wgsl-f32-arithmetic`, `trace-cpu-agreement`, `compare/sdf`, `compile-times`, the movable-scene bake smoke, and `compare/gpu ?scene=furnished-room&full` for the tie rule.
- Wide nodes: the RTX 3060 speed runs (runbook section 2d); the gate is 1.3x on both machines.
- The review's BVH3-BVH5 (below).
- The docs domain `bvh.docs.pmnd.rs`; the old Mac worktree `~/Developer/bvh-worktrees/reflections-integration`.
- Open questions for Dennis: the homefig capsule test in `bench/query-parity.ts`, the `LICENSE` holder, an identity fast path for shapecasts and a `createWorker` option (0.2).

**Web performance review (2026-11-17, Windows; `docs/internals/WEB-PERFORMANCE-REVIEW.md`, results in `docs/internals/REVIEW-TRACKER.md`).** The review covers `main` at `23af802`.
- **BVH1, built:** the GPU top level uploads only the mesh records that changed, and writes its gather parameters only when they change. At 4,096 mesh slots, editing one mesh went from 131,088 bytes to 32, and an idle frame writes nothing.
- **BVH2, built:** `SceneTrees.update` no longer scans every mesh on a settled frame. It keeps a set of pending CPU poses and caches the deepest reachable tree. A changed mesh box rewrites only the mesh record, not every instance of that mesh. At 4,096 meshes on the RTX, a settled update went from 150 µs to about 5 on the CPU.
- **Checked on Windows:** 879 unit tests, lint, types, docs and the build. On the RTX, `bvh-top-level-gpu`, the `scene-trees-*` pages, `trace-inline` and `three-skinned` passed with no ray disagreements. The benchmark fixtures are `bench/bvh2-bookkeeping.ts` (Node) and `bench/bvh2-browser.js`.
- **Open, after 0.1.0:**
  - BVH3: count CPU ray crossings without building the hit list (CPU SDF and inside tests).
  - BVH4: share the quantization frame in H-PLOC's emit, measured against the 35.1 ms Sponza build. Step 3's `bvh-hploc-profile` gives the M5's baseline.
  - BVH5: a first-frame to steady-state readout in `vanilla/fast-first`, and shorter README routes.

## Memory and GPU speed against three-mesh-bvh (2026-11-30, Apple M5)

Dennis's priorities (2026-11-30): GPU speed first; GPU memory under 2x three-mesh-bvh's; a larger CPU tree is acceptable if each byte has a stated reason; CPU speed later.

- **Memory, like for like** (`docs/performance/memory.mdx`): the GPU walk's buffers are 1.66x three-mesh-bvh/webgpu's on Sponza (355.5 against 214.3 MiB). The "7x" set our GPU scene against its CPU tree. A CPU tree of ours is 5.6x its CPU tree with `corners: 'positions'` (`/three`'s default since 2026-12-01) and 9.1x with records; the page says what each byte is for.
- **The furnished room's closest hits from inside (0.85x): the triangle test.** Our watertight test costs more per triangle than their Möller-Trumbore, mostly T1's ordered edge functions. Branch `triangle-test-fast-path` uses them only near an edge (DIVERGENCES T1b): closest hits 1.03-1.07x on the M5, the room from inside 0.875x to 0.934x theirs, `trace-oracle` counts unchanged. **Waits for the RTX 3060 and Intel UHD** (WINDOWS-RUNBOOK section 15), then Dennis decides.
- **Measured and not taken** (M5): leaves of up to 4 (11% of Sponza's bytes, 0.92-0.96x closest hits), a 40-byte triangle record (12%, 0.93-0.96x). Tools: `compare/node/leaf-size.ts`, `compare/gpu ?leaf=N` and `?tree=tmbvh`.
- **CPU, built 2026-12-01** (M5; `compare/RESULTS.md`, "CPU ray walk and the three default"):
  - **Ray walk** (`src/query/mesh-ray-walk.ts`): `createCpuTracer`'s walk written out for one identity instance, nothing allocated per ray, no normal or material. Bit for bit the reference's hits (`mesh-ray-walk.test.ts`: signed zeros, NaN, ties, walk order); `createCpuTracer` still serves a ray cast from inside another ray's `accept`. Closest hits 2.2-2.6x the old rate on the 100k knot in one process. **Not run on the i9 or in Chrome**: the "three-mesh-bvh SAH 1.14-1.47x" rows are before it (runbook section 16).
  - **`/three` builds `corners: 'positions'` by default** (`BvhBoundsTreeOptions.corners`; `'records'` for the old tree): Sponza's tree 5.6x three-mesh-bvh's, not 9.1x. The tree reads corners live, as three-mesh-bvh does. A `layout` or file keeps its format. The core `CpuMeshBvh` default stays records (a core tree may have no source).
  - **32-byte CPU nodes, an option** (branch `cpu-quantized-nodes`, on top of `cpu-ray-walk`; `CpuMeshBvhOptions.nodeFormat: 'quantized'`, also on `/three`'s trees): Sponza 191.8 MiB, 3.8x three-mesh-bvh's. Same answers from every query (`quantized-cpu-nodes.test.ts`); M5, same process: rays 0.96-1.19x, box 0.98-1.02x, closest point 0.91-1.03x, sphere 0.87-0.93x (it still runs the generic shapecast), refit 1.4-1.6x the time. The 64-byte path measured level with the branch below it. **Dennis decides** whether `/three` should default to it.
  - **Smaller CPU items** (branch `cpu-small-queries`, on top of `cpu-quantized-nodes`; M5, one process against `cpu-ray-walk`): `raycastFirst` makes its hit directly (1.04-1.25x); `intersectsSphere` is a flat walk (2.8-4.0x; `fast-paths.test.ts` against the shapecast it replaced); `CpuSceneBvh.refitInstances` refits the top level in place (`refitTopLevel`, `src/trace/top-level.ts`): 3.2 against 19.8 ms at 10,000 objects and 70 against 269 ms at 100,000, where `ObjectBVH` takes 9.6 and 125 ms. `/three`'s `BvhSceneRaycaster.update()` still calls `setInstances`; a drift-triggered rebuild is not built.
  - **The full M5 `compare:node`** (2026-12-01, on `cpu-ray-walk`) is in `compare/RESULTS.md`: ours over three-mesh-bvh SAH 1.7-5.0x on CPU rays.
  - **Scene refit in `/three`, with a rebuild on drift** (branch `scene-raycaster-refit`, 2026-12-04, M5): `BvhSceneRaycaster.update()` calls `refitInstances` (`topLevelUpdate: 'rebuild'` undoes it). Ray time follows the top level's surface-area cost (`topLevelCost`; cost 2.2x, rays 2.2x slower), so `refitInstances` rebuilds past `rebuildAtCost` (default 1.5) times the built cost: 5.8 ms per update against 16.1 at 10,000 objects all moving, rays within 6% (`compare/RESULTS.md`). Not measured on the i9.
- **CPU, still to do:** (6) larger leaves as a CPU-only option (refit is 1.6-1.9x behind on the i9 even with shared positions: 3.6x the boxes). **Acknowledged, not planned:** build time against CENTER (a better tree, and 2.6x faster than its SAH); the SDF's parity sign (`sign: 'first-hit'` matches theirs).

## The build-out (2026-11-14, Windows laptop).

Dennis asked for full feature coverage as planned before more hand-offs. Everything below is on local `main` (not pushed): lint, typecheck, 842 unit tests, `docs:check`, `build` (licence checks) and `examples:build` pass. Every new GPU page and example passed on SwiftShader first, then in the clean run on the RTX 3060 and the Intel UHD (below; results in `docs/internals/WINDOWS-RUNBOOK.md`, section 9).

**Built** (each with tests, docs and a PARITY row; design notes in `docs/internals/design/`):
- **Babylon (P6):** `@pmndrs/bvh/babylon` (`bvhSceneFromBabylon`, `BabylonBvhPicker` returning `PickingInfo`, `deviceFromEngine`, `createTraceComputeShader`, `wgslForBabylon`); examples `babylon/picking` (WebGL too) and `babylon/gpu-trace`; `docs/engines/babylon.mdx`. `@babylonjs/core` 9.35.0 dev, peer `>=9.35.0 <10`.
- **SDF (8.10):** GPU inside test (`bvhIsInside`, three-ray parity vote or winding) and its `CpuMeshBvh` twin; `SdfGenerator`, `generateSdfCpu`; `/three` `generateSdfTexture`; `three/sdf`, `compare/sdf`; page `sdf-oracle`. On SwiftShader three-mesh-bvh's SDF was 1.7-2.8x faster: check on the RTX.
- **ClusteredBVH (8.9):** `clusterTraceScene` / `meshClusters` (three-mesh-bvh's cut on our layout, the walk unchanged), page `trace-clustered`; not in `SceneTrees` or the sync yet.
- **Parity on `/three` and the CPU:** scene shapecast (5.3), `computeBatchedBoundsTree` (5.5), `StaticGeometryGenerator` (6.3), three-mesh-bvh's serialize format (7.1), `getJSONStructure` (7.5), `updateSceneTreesAsync` / `updateAsync` (8.4), `getShapecastFn` with TSL hooks (8.6, page `three-shapecast`), `SkinnedMeshBVH` (3.4), `BatchedMesh` raycast without the `Mesh` patch.
- **Points and lines (3.2, 3.3):** `CpuPointsBvh`, `CpuSegmentsBvh` (centre split, three's threshold rules), `/three` `PointsBVH`, `LineSegmentsBVH`, `LineLoopBVH`, `LineBVH`; CPU only by design (`docs/internals/design/points-and-lines.md`).
- **PARITY: 45 have, 2 partial (4.3 `maxDepth`, 4.7 `onProgress`: accepted), 0 missing, 5 won't.**
- **API from the examples' gaps:** `GpuRays` and `TraceSource`; `SceneTrees.update(encoder, { timestampWrites })`, builder `prepare()`; build events (`onBuild` on `SceneTrees` and the pool); `meshHandles`; `SceneTrees.rebuild`, `placeTree` (`builtBy: 'app'`), `refine: false`; `MeshLayoutBuilder.fallback`; walk counters (`traceModuleWgsl({ counters: true })`).
- **Serialization:** `readSerializedHeader`, `isSerializedCurrent`, scene files (`serializeTraceScene`, 'PBVS' v1), geometry hash checked on load, baked trees into `SceneTrees` via `placeTree`, indexed bakes; `node/bake` and `pnpm examples:bake [--scene]`.
- **Memory levers (BX.20), the defaults since 2026-11-15 (the trim only with adopt), measured in Node and on the RTX 3060** (`docs/internals/design/memory.md`, "BX.20"): pool `idleTimeoutMs`, `deformingLayouts: 'compact'`, `parents: 'refit'`, `trim()` / `trimWhenRefined`, `refitBoxes: 'shared'`, `quantizeJobs: 'batched'`.
- **Indexed and quantized not-built items:** GPU LBVH writes indexed leaves (no CPU conversion), `CpuMeshBvh({ corners: 'positions' })`, adopt in every format, `positionsBuffer` (the app's positions), H-PLOC `quantizeOnEmit` (params word 12; `writeParents` is word 11), opt-in `quantizedDecode: 'folded'`.
- **WASM:** the Windows build is now byte-identical to Linux (`-fmacro-prefix-map`, `-fno-file-reproducible`), so the committed `.wasm` (SHA-256 `0043b9e5…`) was built here; it adds `tbvh_write_layout_as` (indexed and quantized output). Not yet built with the new flags on Linux/macOS: the next CI `--check` is the proof.
- **Examples:** `compare/skinned`, `compare/pathtracer`; three-mesh-bvh ports `shapecast`, `distancecast`, `characterMovement`, `physics`, `sculpt`, `selection`, `clippedEdges`, `collectTriangles`, `edgeIntersect`, `lineIntersection` (on `LineBVH`), `triangleIntersect`, `voxelize`, `batchedMesh`, `point-cloud`. Nothing in the plan's example lists is left unbuilt. SwiftShader screenshots show no canvas, so no page has been looked at by eye.
- **Docs:** `docs/builders/adding-a-builder.mdx`, `HISTORY.md`, README contents list, introduction rewritten, stale claims removed, `docs:site` fixed on Windows; publishing steps in `docs/internals/README.md`.
- **Benches:** surface-ray section 8 (indexed on quantized against quantized records, what the `triangleLeaves` default waits on) and section 9 (folded decode); `scene-trees-sponza` lever variants; `bvh-hploc-profile` emit against the quantize pass.
- **Windows:** README and docs kept LF (the docs test passes on CRLF checkouts); SwiftShader flags that work on Windows Chrome 157 in `tests/gpu/README.md`.

**The clean run:** `pwsh tools/windows-clean-run.ps1 -Commit main` pins a worktree (`..\bvh-clean-run`), waits until no downsampler process runs and the RTX is idle for 5 minutes, then runs every correctness page on the RTX and the Intel UHD, `scene-trees-sponza`, the surface-ray benches 3 times each and the examples; results in `bench/runs/<date>-<commit>/summary.md`. Then Dennis decides the defaults (below).

**Clean run done (2026-11-14/15, `6c32897`; runbook section 9):** every correctness page passed on both GPUs after two test fixes (`scene-trees-mid-swap` outgrew its 900 s timeout, 965 s on the RTX; `trace-cpu-agreement` met overlapping coplanar faces in Sponza on the Intel UHD, now counted as near ties). Section 8 answers the `triangleLeaves` question: indexed leaves on quantized nodes cost 5-17% on closest hits (packed 13-23%) and save 29% of the settled Sponza scene (458.6 to 327.1 MB at the default cap, measured on f32 nodes). The folded decode is 3-7% slower on instanced trees and 0-6% faster on merged ones. The default build cap holds Sponza's peak at 711 MB (uncapped 1,483). All 41 examples passed on the RTX and their screenshots draw.

**Lever run (2026-11-15, `c48fe00`; runbook section 10):** H-PLOC's quantized emit builds Sponza in 35.1 ms against 41.6 for the `f32` build plus the quantize pass, and takes 175 MB off an uncapped peak (1,482.6 to 1,307.3); at the default cap the peak is the same (613.2 and 613.5). Quantized nodes with indexed leaves settle at 236.4 MB against 366.5 with records (uncapped).

**Built 2026-11-15, after the defaults:** the new defaults above, checked on the RTX (`scene-trees-runtime`, `-deforming`, `-mid-swap` in 1,093 s, `bvh-hploc`, `three-trace`, `three-skinned`; Sponza with the library's own defaults, the page's `shipped` variant: 6 batches, peak 612.4 MB, settled 360.1, 0 disagreements); the examples HUD counts merged groups' trees (`three/pathtracer` showed 0) and `babylon/gpu-trace` traces at full size on a real GPU; `/three`'s `BvhBoundsTree` keeps indexed trees indexed (`corners: 'positions'`, no records copy; it reads the geometry's live positions, as three-mesh-bvh does); the API tidy: explicit exports in `src/trace/index.ts`, the shared batch helpers in `src/gpu-batch.ts`, `src/trace/layout.ts` folded into `src/gpu-layout.ts` (every package entry exports the same names as before).

**Decided by Dennis (2026-11-16)** (`docs/internals/DECISIONS-0.1.md`, the reasoning per item): every recommendation taken. SDF sign stays `'parity'`; `builtBy: 'app'` and `NO_MATERIAL` stay; `BvhBoundsTree.deserialize` keeps taking our bytes (documented as possibly removed later); `StaticGeometryGenerator` re-bakes on morph weights; scene files keep the JSON part and the positions-and-indices hash; points and lines stay CPU-only (a weakness to revisit after 0.1); `gpuQuantizeOnEmit` stays on and `adopt` with `false` throws; `positionsBuffer` turns weld and merge off; `triangleLeaves: 'records'` and `quantizedDecode: 'exact'` ship in 0.1.0 (the M5 run may still flip them in 0.2). Done the same day, as asked: **SDF speed** (runbook section 11): on the RTX 3060 three-mesh-bvh's SDF was 1.3-1.5x faster on a 100k knot and level on 1M, not the SwiftShader 1.7-2.8x; the closest point costs the same and the gap is the sign (its one first-hit ray against our vote of all-hit rays). The vote now casts its third ray only on a split (the same field bit for bit, 8-14% faster), so it is 1.2-1.3x, and `sign: 'first-hit'` (opt-in, closed outward-wound meshes) matches it; the identity-transform fast path was measured and not built (below). **Movable scene files** (`docs/internals/design/scene-files.md`): `'PBVM'` v1 holds the mesh trees, the merged static groups' trees and the instances (`buildMovableScene`, `serializeMovableScene`, `deserializeMovableScene`, `placeMovableScene`, `assembleMovableScene`, `SceneTrees.placeMergedTrees`); loaded before the first update nothing is built but the top level and the instances move; groups that don't match are built with a warning; `pnpm examples:bake --scene --movable` (static rule: a mesh used once is static); node/bake smoke passed on SwiftShader. Also fixed: `whenBuilt()` asked before an update that starts no build now resolves.

**Done 2026-11-16 overnight, on the RTX** (`119f431`..`42132e8`; the GPUs were shared with the downsampler suite from 22:20 to 23:35, so the timings that matter were taken after it stopped):
- **Identity fast path in the shapecast walk: measured, not built** (runbook section 12, `trace.md` "Spatial queries"). The bit-for-bit form was 4-14% slower on the RTX 3060 (the guard costs more than the 27 multiplies; without it a floor at `y = 0` gets `-0` normals). Reading an identity instance as merged is about 18% faster but changes ties, so it would need an opt-in option on every module that compiles queries: Dennis decides. `static: true` already gets that speed. `src/` is unchanged; `query-oracle` gained a `zeros-and-subnormals` case.
- **D3D12 compile times** (runbook section 13, new manual page `compile-times`, "Shader compile time" in `docs/performance/builds-and-tracing.mdx`): cold, 140-250 ms per walk pipeline, the SDF kernel 0.7 s, H-PLOC 0.33 s on the RTX and 1.4 s on the Intel UHD; warm 1-16 ms. Code new to the driver compiles within about 10% of cold.
- **Comparison re-run on the 2026-11-15 defaults** (`compare/RESULTS.md`, dated Windows section; `bench/results/compare-windows.*`; `docs/performance/comparison.mdx`): new `ours-positions` adapter and `compare/gpu ?nodeFormat=f32`. Finding: on the furnished room, closest hits from outside, quantized nodes give 0.51x three-mesh-bvh/webgpu against 0.96x on `f32` (a 46% loss on that ray set; the room is one 270k-triangle merged mesh in the suite). Explained 2026-11-17 (runbook section 14): not the grid (step 0.12 mm, decoded SAH +0.17%) but exact ties in closest-hit's child order. Quantized boxes turn ulp-close entries into ties, and the left-first rule enters the wrong root child. Experiment `7d6fda5` (ties beyond `tMin` go right) gives 4.4x there quantized, 2.5x on `f32`, Sponza from outside 1.06x, everything else level; gated on the RTX, the Intel UHD and SwiftShader. Dennis took it on 2026-11-17 (DECISIONS-0.1 item 8): `main` reverts the undo `e372387`, so the walk's code is `7d6fda5`'s, the gated one. Also fixed: `compare/gpu ?counts` counted ours as `f32` on quantized scenes.

**Still for Dennis:**
- Licence audit leftovers (`docs/internals/LICENCE-AUDIT.md`, 2026-11-15): `bench/query-parity.ts` reproduces homefig's capsule checks (homefig is not public; publish as is, or rewrite as a generic capsule test); the root `LICENSE` names Dennis Smolek (some pmndrs repos name Poimandres).
- A `createWorker` option on the pool and the top-level builder (with the worker entries in `exports`) would let esbuild users bundle the workers without knowing internal paths; additive, so it can wait for 0.2.
- Publishing the docs: Pages is on and first deployed (2026-11-15, `https://pmndrs.github.io/bvh/`); left: domain `bvh.docs.pmnd.rs`, CNAME `bvh.docs` to `pmndrs.github.io`, and whether to deploy on every push instead of by hand.
- npm releases: `0.1.0-alpha.0` is on npm (published by hand 2026-11-15, commit `9712461`, tag `v0.1.0-alpha.0`; `alpha` and `latest`). Later releases run `release.yml`; the trusted publisher is set up (2026-11-15; npm drops it if no release uses it within two days); left: blocking tokens (`docs/internals/RELEASING.md`, "One-time setup").

## Current state (2026-11-13)

Everything below was on `main` and pushed to origin on 2026-11-13. No release, tag or npm publish.

**Dennis's decisions**
- **Source of truth:** this repo, for BVH and walk code. webgpu-ddgi's copy is frozen until P3 (split point `d288adf`).
- **Commits:** local; pushing `main` is fine; no releases. Opus writes the code and does the reviews; Sonnet or Haiku take the mechanical tasks.
- **Walk API:** WGSL names `bvh*`; filter hook `bvhTrianglePasses(BvhCandidate)` (the candidate has `query` and `rayMask`; ddgi's materials stay in ddgi); 8-bit instance masks, compiled out with `rayMasks: false`.
- **Package scope:** every project that needs a BVH, not just ddgi (see Consumers).
- **Licence:** MIT, Dennis Smolek (`LICENSE`).
- **Build-peak cap:** `SceneTrees` `gpuMaxBatchBytes` defaults to 256 MiB; `Infinity` turns it off.
- **Defaults after the RTX 3060 run (2026-11-13; numbers in `docs/internals/WINDOWS-RUNBOOK.md`, section 7):**
  - `mergeStaticInstances` is **on** in `SceneTrees` and `buildTraceScene`. It only merges instances marked `static: true` (added before the first update, in `SceneTrees`); a scene that marks nothing is unchanged. RTX 3060: 1.16-1.67x; closest hits name the instanced tree's instance and triangle on 99.949-99.996% of rays (near-ties at a shared distance can pick another), any hits agree on every ray. Behaviour change: `static: true` now means merged, so moving, hiding or removing such an instance throws in `SceneTrees` and is skipped with a warning in the `/three` sync, and static instances that would merge must have distinct `instanceIndex` values (`mergeStaticGeometry` throws).
  - `nodeFormat: 'quantized'` is the **default for every scene and walk option** (`DEFAULT_NODE_FORMAT` in `src/gpu-layout.ts`): `SceneTrees`, `assembleTraceScene`, `buildTraceScene`, `traceModuleWgsl`, `batchKernelWgsl`, `TraceBatchKernel.create` (the places where the library makes both sides). **Options default to quantized; data must say what it is:** `TraceSceneBuffers` and `BvhTraceNodes` sources must name their formats (types and a run-time check, `traceSourceFormats`; `BvhTraceNodes` reads an upload's from its buffers), `GpuMeshRefit.setTree` with a `nodeWordOffset` needs `nodeFormat` (`meshRefitPlacement` gives it), and `refitOnCpu` refuses quantized nodes. Mesh builders still write `f32` trees (a scene quantizes them), `CpuMeshBvh` and `CpuSceneBvh` stay `f32`, and CPU data that names no format (`MeshBvh`, layouts, `TraceSceneData`, files) is `f32`. `gpuTreeOutputs: 'adopt'` needs `nodeFormat: 'f32'`. Deforming meshes pay the 64-byte `f32` copy by default now (96 bytes per node in all). RTX 3060: closest 1.02-1.22x, any 0.98-1.03x.
  - `triangleLeaves` stays `'records'` (kept after the clean run, below). `assembleTraceScene` with no `triangleLeaves` takes its trees' format (indexed trees give an indexed scene; a records/indexed mix throws), so defaults on both sides agree; with no `nodeFormat` it quantizes `f32` trees and places quantized ones, and only an explicit `'f32'` with quantized trees throws.
  - The 40-byte hit record stays the default. It costs 6-12% on the RTX 3060 (0.88-0.94x the 24-byte rate; the M5 measured 0.96-1.15x); shadow and occlusion users should pass `hitNormal: false`.
  - `anyHitOrder` stays `'far'`: `'larger'` is 1.11-1.48x on instanced trees and 1.03-1.07x on merged air rays, but 0.80-0.87x on merged surface rays, and merged trees are the default now.
- **Which GPUs decide (2026-11-15):** the RTX 3060 and the M5 decide speed and memory defaults; the Intel UHD is the fallback, held to correctness only (it passes every page), its timings decide nothing. Where the two targets disagree today (quantized nodes: RTX 0.99-1.21x, M5 3-7% slower; the 40-byte hit record: RTX 6-12% slower, M5 0.96-1.15x) the defaults already stand.
- **Defaults after the clean run (2026-11-15; runbook sections 9 and 10).** No default changed:
  - `triangleLeaves` stays `'records'`. On quantized nodes indexed `vec4` costs 5-17% of closest-hit rate on the RTX (packed 13-23%) for about 130 MB on Sponza (366.5 to 236.4 MB settled, uncapped). Indexed `vec4` is the documented memory option; packed only when its further 11 MB matter. Provisional until the M5 times section 8 (Open).
  - `quantizedDecode` stays `'exact'`. Folded is 3-7% slower on instanced trees and 0-6% faster on merged ones on the RTX: no clear gain, and choosing per tree kind would add a walk to test. Provisional until the M5 times section 9 (Open).
  - `gpuMaxBatchBytes` stays 256 MiB: on D3D12 it holds Sponza's peak at 711 MB (1,483 uncapped); 128 MiB would save 130 MB more in 13 batches.
  - `positionsBuffer` stays opt-in: it turns merging off, and merged trees are 1.2-1.7x on the RTX.
  - The 40-byte hit record and `anyHitOrder: 'far'` stay; section 9 repeats section 7's numbers.
- **Defaults turned on (2026-11-15):** in `SceneTrees`, `gpuQuantizeOnEmit` for quantized scenes (the same nodes word for word; Sponza's build 41.6 to 35.1 ms; an uncapped peak 1,482.6 to 1,307.3 MB, the capped one unchanged; a copying scene still packs `f32` trees from a builder that ignores the flag), and the BX.20 levers as `docs/internals/design/memory.md` recommended them: `refitBoxes: 'shared'`, `parents: 'refit'`, `deformingLayouts: 'compact'`, `quantizeJobs: 'batched'`, `trimWhenRefined` with adopt (not copy), and `idleTimeoutMs` 30 s for the pool a `SceneTrees` makes (`SCENE_WORKER_IDLE_TIMEOUT_MS`; pools the app makes keep `Infinity`). Each old value still turns its lever off.
- **Accepted as built (2026-11-13):** the former "Needs Dennis" list. The design departures are rows A1-A4 of `docs/internals/DIVERGENCES.md` (section 7) (indexed vertex base in a per-mesh header; the 65,536-source cap; the quantized frame in the tree's first node slot; `parentOffset`), and the design docs state them. The three-mesh-bvh differences are notes in `docs/internals/PARITY.md` (`/three` ranges and three r187's `NaN` hit, skinning limits, CPU scene raycast, `strategy` and `maxDepth`, shapecast, `bvhcast`, `OrientedBox`, `ExtendedTriangle`, closest point, utilities, the helper). three's `NaN`-distance behaviour is recorded, not filed upstream.
- **Scope rule applied to parity (2026-11-13):** PARITY 8.7 `sampleTrianglePoint` and 8.8b `ndcToCameraRay` are won't (renderer work, above the hit); 8.8a `intersectRayTriangle` and `closestPointToTriangle` are geometry, in scope (built since, see "GPU spatial queries").
- **Wasm reference:** the Linux build; a Windows build differs in 2 `__FILE__` separator bytes (`docs/internals/design/bvh-builders.md`).

**On `main`** (lint, typecheck, build and the licence check pass; every correctness page passes on the Apple M5)
- **GPU core, `GPU_LAYOUT_VERSION` 2 (unreleased):** ported refit kernels and the Metal watertight fix `bvhEdgeFunction` (rays through shared edges 4,513 per 2M to 0); `BvhHit.normal` and `BvhHit.material`; GPU page runner `pnpm test:gpu`, `pnpm test:gpu:page <name>` (`tests/gpu/README.md`).
- **`mergeStaticInstances`** (on by default since 2026-11-13, for instances marked static): merged world-space tree, exact hit identity (triangle word 11 = source instance, flag bit 1 flips the face, instance bit 3 marks merged; app flags may use bit 0 only). M5 under the radiance-cache bench lock: Sponza surface rays 1.85x closest-hit, 1.36x any-hit; Bistro interior 1.22x and 1.11x. RTX 3060 Laptop (2026-11-13): Sponza 1.44-1.67x closest, 1.24-1.48x any; Bistro interior 1.19-1.20x and 1.16-1.35x. Pages `trace-bench-surface-*`; rows in `bench/results/trace.csv`.
- **`SceneTrees`** (`src/scene/`): GPU H-PLOC trees first, tinybvh trees from `@pmndrs/bvh/worker` swapped in per mesh; growable storage; `GpuTopLevel`; runtime add/remove, merged static groups, deforming meshes. Sponza: first trees 100-118 ms, all tinybvh trees about 370 ms.
- **Build-peak cap:** capped H-PLOC batches built one after another on one scratch pool, stored between updates. Sponza on the M5: peak 1,483 to 711 MiB, settled 470 to 459, first trees 171 to 166 ms. RTX 3060 and Intel not run. Breakdown: `docs/internals/design/memory.md`; the other levers are BX.20.
- **Indexed leaves** (off by default, the memory option: kept off after the clean run, 2026-11-15; `docs/internals/design/indexed-leaves.md`): `triangleLeaves: 'records' | 'indexed'`, `positionLayout: 'vec4' | 'packed'`; 16-byte triangles, per-mesh 16-byte header, library-owned positions (exact-bit weld on; `weld: false`; opt-in `weldTolerance`), merged groups via a side table (capped at 65,536 sources), format in header word 7. Sponza 448.1 to 318.0 MiB beyond geometry (306.7 packed), Bistro exterior 210.1 to 155.5. M5 speed (indicative): `vec4` 0.83-0.99x records, packed 0.75-0.92x; RTX 3060: `vec4` 0.92-0.97x, packed 0.82-0.95x.
- **Quantized nodes** (the default for scenes and walks since 2026-11-13; `docs/internals/design/compressed-nodes.md`, option A): `nodeFormat: 'f32' | 'quantized'`; 32-byte nodes, per-mesh grid, frame slot before the root, outward rounding, CPU and GPU quantizers bit-identical, deforming meshes refit an `f32` copy and re-quantize, bits 8-15 of header word 7. Sponza 448.1 to 355.5 MiB (225.5 with indexed), Bistro exterior 210.1 to 169.9 (115.3); SAH +0.01-0.66%; M5 speed 0.93-0.97x `f32` (indicative); RTX 3060 closest 1.02-1.22x, any 0.98-1.03x.
- **`CpuMeshBvh`** (`src/query/`, root export): the one CPU walk (`raycast`, `raycastFirst`, `traverse`, `refit`, checked `serialize`), plus `CpuSceneBvh`.
  - **Shapecast and `bvhcast`:** `shapecast` with three-mesh-bvh's contract, `intersectsBox`/`Sphere`/`Geometry`, `bvhcast` (dual walk step for step), engine-free `ExtendedTriangle`/`OrientedBox` (bit-for-bit with three-mesh-bvh). `bench/query-parity.ts` (homefig capsule controller, three-bvh-csg): full agreement, 0.93x and 0.94x its time.
  - **Closest point:** `closestPointToPoint`, `closestPointToGeometry`; `bench/closest-point.ts` (2026-11-13, after the CPU query pass): 0.32x three-mesh-bvh's time for points in the open, 0.36x near surfaces, 1.03x geometry against geometry. On slivers (squared sine at most 1e-7) `closestPointToPoint` keeps the nearer of three's point and the edges' (the GPU oracle's sliver case; three's regions cancel there).
  - **Debug helpers:** `getBVHExtremes`, `validateBounds`, `estimateMemoryInBytes`; `/three` has `BVHHelper`/`MeshBVHHelper` (segment counts tested in Node, not yet looked at in a browser).
  - **Scene queries:** `CpuSceneBvh` (scene raycast, `intersectsFrustum`/`intersectsBox`).
- **`@pmndrs/bvh/three`** (three is a peer, `>=0.187.0 <0.188.0`; `docs/internals/three.md`): `bvhSceneFromObject3D`, `SceneTreesObject3DSync`, `BvhTraceNodes` (binds through `threeInternals`, checked at run time), `computeBoundsTree` with three-mesh-bvh's options, `acceleratedRaycast`, `geometry.boundsTree` as `BvhBoundsTree` (`MeshBVH` alias; `GenerateMeshBvhWorker.generate` over the worker pool).
- **The `/three` gaps (2026-11-12):**
  - **Draw ranges and groups:** off a multiple of 3, ending mid-triangle or overlapping, they match three's `Mesh.raycast` step for step, in the sync and in `acceleratedRaycast` (shifted trees).
  - **GPU skinning:** with a `renderer`, the sync poses `SkinnedMesh` and morph meshes with `BvhPosePass` into `SceneTrees.setPose`, and moves top-level boxes with `SceneTrees.setDeformBounds`. Page `three-skinned` (M5): 0 disagreements over 16,384 rays at 4 frames.
  - **Scene raycast:** `BvhSceneRaycaster` + `raycastScene` return three's `intersectObject(root, true)`; `intersectsFrustum(frustum, layers)`.
- **Parity** (`docs/internals/PARITY.md`, 52 rows): 33 have, 8 partial, 6 missing, 5 won't (after the GPU queries).
- **Packaging and CI:** `tsc` builds `dist/`; `scripts/verify-artifacts.mjs` checks the licence text, worker URLs and `/three`; ESLint keeps the core engine-free (only `src/three` imports three). `.github/workflows/ci.yml` has a `wasm` job (rebuilds on Linux and macOS, `--check`, uploads the `.wasm`) and a SwiftShader GPU job (`--allow-software`; gates `bvh-lbvh-fallback`, `trace-inline`, `trace-oracle`, `query-oracle`, `sdf-oracle`, `trace-clustered`, `three-shapecast`, all at `profile=ci`; 15 minute limit). Neither has ever run on GitHub, because nothing has been pushed.
- **Docs:** `docs/internals/DIVERGENCES.md` (49 rows: K1-K9 the walk against tinybvh's kernel, section 6; A1-A4 the as-built departures from our design docs, section 7; 8 not ported; 7 open items), `docs/internals/MIGRATING-FROM-DDGI.md` (P3), `docs/internals/MIGRATING-FROM-REFLECTIONS-BRANCH.md`, `docs/internals/three.md`, `docs/internals/design/trace.md`, `docs/internals/WINDOWS-RUNBOOK.md` (the next pass on the RTX 3060 and Intel).

**Landed since 2026-11-12 midday** (all on `main`)
- **Comparison suite** (`compare/`, `compare/RESULTS.md`, `docs/performance/comparison.mdx`; `pnpm compare:node`): one adapter interface over @pmndrs/bvh, three-mesh-bvh, three, bvh-tree, Babylon, bvh.js and Rapier; compare pages `raycast`, `build`, `tree-quality`, `queries`, `scene`, `gpu` in the examples site. Apple M5, indicative.
  - **Wins:** Sponza CPU closest-hit 580k rays/s (three-mesh-bvh 0.57-0.75x, bvh-tree 0.12x); tree SAH cost 90 against 122/141/205; GPU 0.96-1.12x three-mesh-bvh/webgpu closest and 1.25-1.28x any-hit on Sponza and the knot; scene trees ahead of `ObjectBVH` at 10k objects.
  - **Losses:** see Open.
- **Docs site:** 34 MDX pages in `docs/`, type-checked snippets (`pnpm docs:snippets`, `docs:check`), TypeDoc at `/api`, new README; internals moved to `docs/internals/`. The docs workflow builds on push and PR and deploys only on manual dispatch.
- **three.js examples** (`examples/`, Vite site; `pnpm examples:dev`, `examples:build`, `examples:smoke`): raycast, pathtracer, skinned, instances, load-gltf, inspector.
- **Per-triangle materials and `setPoseCpu`:** `MeshInput.triangleMaterials` (records flags bits 16-31, indexed per-mesh table, merged side table); `SceneTrees.setPoseCpu` is a CPU refit for deforming meshes, with or without subgroups.
- **`/three` fold is the default:** multi-material meshes fold into one tree in the scene builder, the sync and the scene raycaster; `multiMaterial: 'groups'` splits them. `/three` also augments three's types in three-mesh-bvh's shape (`boundsTree`, `computeBoundsTree`, `firstHitOnly`).
- **Perf follow-ups:** `anyHitOrder: 'far'` (default) `| 'larger' | 'near'`, compiled into the one walk (`'larger'` is 1.73x three-mesh-bvh on outside any-hit rays, was 0.32x; costs 0.78x on merged surface rays); CPU refit 2.8-3.6x faster; tinybvh WASM heap released after big builds (`releaseAboveBytes`, pool `recycleAboveBytes`; 1,707 to 391 MiB retained).
- **CPU query pass (2026-11-13; `compare/RESULTS.md`, "compare/queries" and the refit note; M5 under load average 8-10, indicative):** `intersectsBox`, `closestPointToPoint` and `CpuMeshBvh.refit` profiled, then made flat walks over the typed arrays: no `OrientedBox`, closures or `Box3` per query and node, triangle tests on plain numbers through scratch arrays (V8 boxes number arguments of calls it doesn't inline), an axis-aligned box testing node boxes on its aligned axes only, one refit pass writing records and boxes (nodes last to first when children follow parents), validation as two straight scans. Same answers bit for bit, ties included (`src/query/fast-paths.test.ts`). Same process against the old code: box 3.1-3.3x, closest point 2.6-3.3x, refit 2x. `refitOnCpu`'s format pre-pass unrolled (12-14% of a call to 4-7%), same protection. `bench/results/compare.csv` is this run.
- **CI:** `profile=ci` for `trace-oracle` and `trace-inline` on the SwiftShader job (all variants and cases, about a tenth of the rays; pass rules unchanged; per-phase timings in the report).
- **reflections** now runs on bvh `main` and reads `dist/`: run `pnpm build` after any source change it needs.

**pathtracer's requests, pmndrs/bvh#1** (done on the Windows laptop on branch `x2-pathtracer-requests`; Dennis merged it, PR #2, `5ab13a5`, 2026-11-14)
- **Item 1, a CPU walk that rounds like the GPU: measured, not built** (DIVERGENCES T4, `trace.md` "The oracle and the CPU walk"). No CPU arithmetic can be bit-exact against a GPU that rounds division and `sqrt` within an ulp and fuses `dot()`, and the ray setup divides. New manual pages: `wgsl-f32-arithmetic` (how a GPU rounds each op; RTX 3060 D3D12: `dot()` = `fma(z, fma(y, x * x))`, `1.0 / x` 1 ulp off on 13% of inputs, written products and sums not fused) and `trace-cpu-agreement` (GPU against the doubles walk ray for ray; RTX 3060: the GPU's instance and triangle on all 98,304 Sponza primary rays in both layouts, any hits equal everywhere, seam rays name either neighbour on about 29%). An f32 mode reached 14% bit-exact (a D3D12 model 76-86%); it is on local branch `x2-item1-f32-experiment`.
- **Item 2, workers under Vite** (merged from `x2-item2-workers`): worker entries post `{ ready: true }` and get no build before it, so `'auto'` builds inline with nothing lost when a worker can't load (merged groups' moved geometry included); `BvhWorkerPool.inlineReason`; `createMeshBvhBuilder` is a pool of one (it no longer detaches shared glTF buffers with `transferInput`); the top-level builder falls back the same way. Cause: the URL was right; Vite dev refused a linked checkout's worker (403, outside `server.fs.allow`) or pre-bundled the package so the worker path pointed into `.vite/deps`. Docs: Workers, "Bundlers and dev servers".
- **Item 3:** `sharedEdgeRays` and `SHARED_EDGE_RAY_CATEGORIES` exported from `oracle-fixtures.ts`; the oracle's seam cases trace the same rays bit for bit.
- **Item 4:** `whenBuilt`/`whenRefined` JSDoc and docs say builds start in `update`; a test pins it. Docs only, no timer.
- **Item 5, indirect batches: a design note, not built** (`trace.md`, "Indirect batches"): pathtracer's tracer also does SoA rays, cones and its surface table, so it would keep its kernel.

**GPU spatial queries** (P8, PARITY 8.5 have, 8.6 partial, 8.8a have; 2026-11-13; `src/trace/query-wgsl.ts`, `docs/tracing/gpu-queries.mdx`, design in `docs/internals/design/trace.md`, "Spatial queries")
- **API:** `traceModuleWgsl({ queries: true })` adds `bvhClosestPoint(point, maxDistance) -> BvhClosestHit` (distance, instance, triangle, material, barycentrics, point, normal), `bvhIntersectsSphere`, `bvhIntersectsBox`, `bvhIntersectsOrientedBox`, each with `*Masked` unless `rayMasks: false`; `{ shapecast: wgsl }` compiles the caller's hooks (`bvhShapecastBounds` score, `bvhShapecastKeep` on pop, `bvhShapecastTriangle` with world corners) into `bvhShapecast()`. `ClosestPointBatchKernel` / `closestPointKernelWgsl` (16-byte queries in, 48-byte `CLOSEST_POINT_RECORD_WORD` records out, one mask per batch, refuses other formats). Helpers `bvhIntersectRayTriangle` (the walk's watertight test, not a copy) and `bvhClosestPointToTriangle` in every module, binding-free in `triangleGeometryWgsl()`. `/three`: `BvhTraceNodes` options `queries` and `shapecast`, TSL `closestPoint` / `closestPointMasked` (`bvhClosestPointHitStruct`).
- **How:** one shapecast walk template stamped per hook set (the ray walk's shape plus a score stack); queries stay in world space and each instance is inverted once on entry (mesh boxes become padded world boxes, corners are moved), so scaled, rotated and mirrored instances give world distances. Every node and triangle format and merged scenes work through the walk's own loaders. Off by default: without the options the module is the ray walk alone.
- **Checked:** `tests/gpu/pages/query-oracle` (`profile=ci` in the SwiftShader job) against `CpuMeshBvh` per instance in world space: M5 full profile 0 mismatches over 9 variants (f32/quantized, records/indexed/packed, merged, no masks, triangle materials); `three-trace` checks TSL `closestPoint` bit for bit against the batch kernel. `trace-oracle`, `trace-inline` pass. Ray walk unchanged (every declaration the same text); Sponza surface bench `profile=quick`, three alternating pairs: new/old median 1.007.
- **Review fixes (2026-11-13):** a caller's `bvhShapecastTriangle` may now call other walks (the shapecast re-reads its quantized frame after each leaf; `bvhTrianglePasses` and the bounds/keep hooks must not, documented, ray walk unchanged); box padding scales with the transform's terms, not the result (a far-from-origin instance let corners out); `bvhClosestPointToTriangle` measures degenerate triangles and slivers (thinner than about 1:3000) to their edges instead of NaN or a wrong region; `TraceBatchKernel` and `ClosestPointBatchKernel` refuse buffers too small for `count`. `query-oracle` gained the far scene, degenerate triangles, a mask-0 instance, `maxDistance` Infinity/0/-1, a nested `bvhTraceAny` check against the CPU walk and a corner-padding check; M5 full profile 0 mismatches. SwiftShader `profile=ci` locally: `query-oracle` 43 s next to `trace-oracle` 84 s, `trace-inline` 15 s (the CI job's four pages about 2.4 min before the runner's slowdown).
- **CPU finding (for the `src/query` owner):** `CpuMeshBvh.closestPointToPoint` (three's region algorithm, in doubles) picks a wrong region on slivers degenerate only up to rounding (a collinear triangle under a general transform): in the oracle's first try it gave 2.2e-3 for a point lying on such a sliver (the GPU: 1.2e-7) and a distance 0.3% too long in another case. The GPU treats slivers as edges; the oracle keeps its degenerate triangles exact to stay comparable.
- **Not done:** an SDF (8.10, unblocked, needs an inside test); shapecast hooks as TSL callbacks (`getShapecastFn`'s form); `intersectsRange` / `contained` in the GPU shapecast; GPU closest point between meshes; Windows and Intel runs of `query-oracle`; no timing of the queries yet.

**Wide-node experiment** (built on the Mac on branch `claude/wide-bvh-684631`, merged into main 2026-11-18 on Windows; `docs/internals/design/wide-nodes.md`)
- **What:** `nodeFormat: 'bvh4' | 'cwbvh8'`, experimental, scenes only, off by default.
  - tinybvh's collapse (Ylitie 2017 §4.2), `BVH4_GPU` and `BVH8_CWBVH` layouts and walks, ported to TypeScript and WGSL (`src/wide-nodes.ts`, `src/trace/wgsl-wide.ts`).
  - Each `f32` tree is collapsed when a scene is assembled or a `SceneTrees` tree arrives.
  - Planes are decoded exactly, so hits equal the binary walk's (ties apart).
  - `wideStack: 'private' | 'workgroup'` for CWBVH.
- **Works with:** `SceneTrees`, merged groups, indexed leaves, GPU and CPU poses, `/three`, and the CPU walk.
  - In `SceneTrees`, H-PLOC's first trees are collapsed on the GPU (`src/gpu-wide-collapse.ts`) and tinybvh's in the workers.
  - Deforming meshes are refit on the GPU (`setPose`, drift rebuilds included): the binary tree's `f32` copy is refit, then every wide node is packed again (`src/gpu-wide-refit.ts`). The pack follows a refit map from each wide slot to its box in the binary tree; the GPU collapse writes it for deforming meshes, and `wideRefitMap` makes it for tinybvh's trees.
  - CPU poses (`setPoseCpu`) repack tinybvh's trees on the CPU (`refitWide`) and GPU-collapsed ones with the GPU pack.
- **Gates on the M5:**
  - `trace-oracle` full (every wide variant, the L1 and L7 ones included: 0 of 2M shared-edge slips; seams at most records').
  - `trace-wide-compile` (largest kernel 43.9 KB).
  - `scene-trees-mid-swap` (132 wide states with GPU-collapsed first trees, 0 disagreements).
  - `bvh-wide-collapse` (the GPU collapse: hits equal f32's).
  - `bvh-wide-refit` (the GPU refit's nodes and records equal the CPU's word for word, for CPU- and GPU-collapsed trees).
  - `scene-trees-deforming` with BVH4 and CWBVH, records and indexed (GPU poses, the swap, a drift rebuild and CPU poses: 0 disagreements).
- **Planes:** every plane is the tightest the `f32` decode allows, searched both ways, on the CPU and the GPU alike (2026-11-14; before, the GPU could land one step tighter than the CPU, both valid).
- **Memory, Sponza:** nodes 185.1 → 74.5 MiB (BVH4) → 40.5 MiB (CWBVH).
- **Collapse time, Sponza, one core:** 1.35 s (BVH4), 1.83 s (CWBVH).
- **Speed, M5 quiet pass** (2026-11-14 at `11d19f6`, every app closed, load 1.2-2.2; three runs per scene; design note section 8; rows in `bench/results/trace.csv`). Closest hit on incoherent rays (surface and air grid), wide over f32:
  - merged trees, Sponza: BVH4 1.27-1.34x, BVH4 folded 1.34-1.43x; CWBVH 0.98-1.02x, folded 1.06-1.11x;
  - merged trees, Bistro interior: CWBVH 1.39-1.41x, folded 1.45-1.46x, workgroup stack 1.36-1.38x; BVH4 1.03-1.25x, folded 1.05-1.28x;
  - instanced trees: 0.55-0.92x nested, 0.88-0.97x with BVH4's single loop;
  - every answer equals f32's, ties apart (0 differing of about 33.3M per run).
- **Levers (timed):** L1 (`wideDecode: 'folded'`) is faster on every row, 1.01-1.08x for BVH4 and 1.03-1.13x for CWBVH. L7 (`wideWalk: 'single'`, BVH4) is 1.06-1.48x the nested walk on incoherent instanced rays but still below f32 there, and slower on primary rays and merged trees (0.66-0.96x).
- **The gate** (≥1.3x on both the M5 and the RTX 3060) is met on the M5 only per scene, on merged trees: CWBVH (any variant) on Bistro interior, BVH4 folded on Sponza. No format meets it on both scenes. Choosing a format is Dennis's call; no default has changed.
- **Precision timing:** the "Quiet pass" section below; the RTX 3060 runs are in runbook section 2d.
- **Timed pages** now hold the shared GPU lock (`/tmp/rt-gpu.lock`) and record the machine's load (`tests/gpu/README.md`, "Timed pages").
- **Merged into main (2026-11-18):** the formats sit beside main's newer work. `traceModuleWgsl` refuses `queries`, `shapecast` and `counters` with a wide format (they read binary nodes), and `quantizedDecode` stays for quantized nodes (`wideDecode` is the wide one). `SceneTrees` refuses `placeTree` and `placeMergedTrees` in a wide scene, and `gpuTreeOutputs: 'adopt'`. Wide trees follow `trim` (`GpuMeshRefit.moveTree` moves the pack's target), share the refit box pool, and keep compact pose layouts. New page variants: `scene-trees-deforming` wide `levers`, `scene-trees-mid-swap` `wide-cwbvh8-capped-levers`.

## Quiet pass (precision timing; run with every app closed)

For the session that runs the maintainer's quiet pass (pathtracer `docs/QUIET-PASS.md`). Nothing else may run: no browser, no other agent jobs. The load check can't see an open Chrome window.

**What it measures:** the wide-node experiment (`docs/internals/design/wide-nodes.md`, section 8): `bvh4`, `bvh4-single` (lever L7, the single-loop walk), `bvh4-folded` and `cwbvh8-folded` (lever L1, the folded plane decode), `cwbvh8` and `cwbvh8-workgroup` against `f32`, on primary, surface and air-grid rays, closest and any hit, instanced and merged trees. One page run times all of them, about 4-5 minutes each. The runner takes the shared GPU lock (`/tmp/rt-gpu.lock`) itself and records the load.

**Setup:**

```bash
cd ~/Developer/bvh
git checkout main
pnpm install
export BVH_ASSETS_DIR=~/Developer/webgpu-ddgi-radiance-cache/assets
export BVH_MANIFESTS_DIR=~/Developer/webgpu-ddgi-radiance-cache/scenes/manifests
export BVH_PAGE_QUERY='skip=hit-record,leaves,nodes,any-order'
mkdir -p ~/quiet-pass/bvh
```

**Runs:** three per scene, one at a time.

```bash
for run in 1 2 3; do pnpm test:gpu:page trace-bench-surface-sponza --json ~/quiet-pass/bvh/wide-sponza-$run.json; done
```

```bash
for run in 1 2 3; do pnpm test:gpu:page trace-bench-surface-bistro-interior --json ~/quiet-pass/bvh/wide-bistro-$run.json; done
```

A run that fails with "DevTools call Runtime.evaluate timed out" is a runner hiccup, not a result: run it again under the same name. Any other failure means a wide answer differed from `f32`. Stop and report it.

**Report:**

```bash
node --experimental-transform-types --no-warnings tools/wide-summary.ts ~/quiet-pass/bvh/wide-sponza-*.json ~/quiet-pass/bvh/wide-bistro-*.json --markdown
```

It prints, per scene, the load of each run and whether it counted as quiet, answers differing from `f32` (must be 0), and every ratio as min..max of the three runs' medians:

- `wide_<format>_over_f32/<tree>/<set>/<mode>`, where `<format>` is `bvh4`, `bvh4-single`, `bvh4-folded`, `cwbvh8`, `cwbvh8-folded` or `cwbvh8-workgroup`; `<tree>` is `instanced` or `merged`; `<set>` is `primary`, `surface` or `air-grid`; `<mode>` is `closest` or `any`;
- `l7_bvh4-single_over_bvh4/<tree>/<set>/<mode>`: the L7 A/B, single loop over nested;
- `l1_bvh4-folded_over_bvh4/...` and `l1_cwbvh8-folded_over_cwbvh8/...`: the L1 A/B, folded over exact decode.

Report those tables, plus which format and tree reach 1.3x closest-hit on `surface` and `air-grid` (the gate) on both scenes. To keep the rows:

```bash
node --experimental-transform-types --no-warnings tests/gpu/pages/trace-bench/surface-to-csv.ts ~/quiet-pass/bvh/wide-*.json --append
```

Then commit `bench/results/trace.csv`.

**Done once** (2026-11-14 at `11d19f6`, by the pathtracer's quiet-pass session): the numbers are in design note section 8 and the rows in `bench/results/trace.csv`. Run it again only for a change that could move the walks' speed.

**Consumers** (survey of ~/Developer, 2026-11-11)
- **ddgi and its rc-\* copies:** on the frozen copy; they switch at P3.
- **reflections:** now on bvh `main`, reading `dist/` (see the build note above). After the next `pnpm build` it gets quantized scene nodes by default; its `assembleTraceScene` and `traceModuleWgsl` defaults agree, so only code that reads `nodes` with the 64-byte stride needs `nodeFormat: 'f32'` (`docs/internals/MIGRATING-FROM-REFLECTIONS-BRANCH.md`, section 6).
- **Denoiser, upscaler, ddgi-research:** use three-mesh-bvh `/webgpu`; can switch through `/three`.
- **pathtracer** (pmndrs/pathtracer): its trace core (P1.1, `6ecd315`) builds on bvh through a `link:` dependency; its requests are pmndrs/bvh#1 (its TASKS X2). Under Vite dev it needs the bvh checkout in `server.fs.allow` (or `optimizeDeps.exclude` once installed) to get workers.
- **three-bvh-csg, homefig, drei, three-gpu-pathtracer:** the CPU features they use exist (shapecast, `bvhcast`, `ExtendedTriangle`, closest point); none has switched.

**Open** (rewritten 2026-11-14 after the build-out; the 2026-11-13 list is in git history)
- **M5: the surface-ray page's sections 8 and 9** (`?skip=hit-record,leaves,any-order`, 3 runs each on Sponza and Bistro interior), which settle the provisional `triangleLeaves` and `quantizedDecode` defaults; also `bvh-hploc-profile` for the quantized emit. If folded decode is clearly faster on merged trees there, reconsider it (merged trees are the default).
- **D3D12 compile times: done** (runbook 13): 140-250 ms per walk pipeline cold, SDF 0.7 s, H-PLOC 0.33 s on the RTX and 1.4 s on the Intel UHD; warm 1-16 ms. Still needs the M5. SDF against three-mesh-bvh: done (runbook 11). Intel UHD timings are not wanted (correctness only).
- **pmndrs/bvh#1 on the Mac:** `wgsl-f32-arithmetic` and `trace-cpu-agreement` on the M5, and `trace-oracle` once. The built package's workers were checked in production builds (2026-11-15, a scratch app on the packed tarball, Chrome): webpack 5 ships both worker files and every build ran on a worker; esbuild ships neither, so the pool builds inline (`inlineReason` set, `worker: 'always'` rejects) until the two worker files are added as entry points (`docs/workers/workers.mdx`, "Bundlers and dev servers"). A `createWorker` option on the pool and the top-level builder, with the worker entries in `exports`, would remove that dependence on dist paths: not done. Webpack and esbuild dev servers are still untested.
- **CI on GitHub (2026-11-15, `7c6eaf4`, run 43679369273): all four jobs pass**: lint, typecheck, test and build; the SwiftShader GPU pages, seven of them now (`sdf-oracle`, `trace-clustered` and `three-shapecast` joined); and `pnpm bvh:wasm --check` on ubuntu-latest and macos-latest, so the Windows-built `.wasm` reproduces there byte for byte with the prefix-map flags. Since then every action is on its Node 24 release (checkout 7, setup-node 7, pnpm/action-setup 6, cache 6, upload-artifact 7, upload-pages-artifact 5, deploy-pages 5), so the Node.js 20 warnings are gone. The GPU pages job now uses the runner image's own Google Chrome instead of `browser-actions/setup-chrome` (its v2 installs Chrome for Testing, and the pages ran 1.7 to 2.2 times slower under it), and its timeout is 30 minutes (a hang guard; the job has taken 6.5 to 15). Still noted: `ubuntu-latest` moves to Ubuntu 26 from 2026-10-19. The docs workflow builds on every push; its deploy job runs only when the workflow is run by hand, and Pages is on since 2026-11-15 (source GitHub Actions): until the domain is set the site is `https://pmndrs.github.io/bvh/`, and the build takes its address and `BASE_PATH` from the Pages settings.
- **Publishing the docs** (Dennis; steps above).
- **Not built, by decision:** GPU points and lines (design note); `ClusteredBVH` inside `SceneTrees` and the sync; per-node `refit(nodeIndices)` on `BvhBoundsTree` (the `sculpt` port refits the whole tree); a CPU copy of `SceneTrees`' trees (no SAH per tree in overlays); LBVH skipping its parents output (H-PLOC only); `onProgress` from tinybvh (needs a WASM callback).
- **Old worktree** `~/Developer/bvh-worktrees/reflections-integration` on the Mac: Dennis removes it.
- **Where others still win** (2026-11-16, RTX 3060 and i9-11900H, on the 2026-11-15 defaults; `compare/RESULTS.md`): the furnished room's GPU closest hits from outside (0.51x three-mesh-bvh, quantized nodes; 0.96x on `f32`); CPU refit, three-mesh-bvh 2.2-2.5x faster (1.6-1.9x against `corners: 'positions'`); memory 5.5-8.9x theirs on Sponza; CPU rays on x86, Rapier 1.10-1.25x and three-mesh-bvh SAH 1.14-1.47x on the knot and the room (ours led on the M5; one run, not explained); bvh.js builds scene trees about 3x faster; `ObjectBVH` updates 2.3x faster.
- **Wide nodes (experimental, off by default): the RTX 3060 has not run them.** The gate needs 1.3x closest-hit on incoherent rays on both the M5 and the RTX 3060; runbook section 2d has the commands (`trace-oracle` for the wide variants on NVIDIA, `trace-wide-compile`, then three runs per scene of `trace-bench-surface-sponza` and `-bistro-interior`).
