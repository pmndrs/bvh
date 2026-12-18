# Changelog

The release workflow uses the section for the version it publishes as that GitHub Release's notes. A version with no
section here gets GitHub's generated notes instead. The longer story, by date, is in [HISTORY.md](HISTORY.md).

## Unreleased

## 0.1.5

- **Wide any-hit walks no longer leave several loops at once on a hit** (#34; pathtracer #30). The flag + `break` of #31 still
  compiled to a three-level loop exit in the DXIL (DXC threads the flag tests back into it), which made the CWBVH8 any-hit walk
  2.5-3x slower than the binary one on Chrome / D3D12. A hit now clears the loop state (`bits`, `ngroup.y`, `stackSize`) so every
  loop ends through its own exit, and the functions return `blocked` once. CWBVH8 shadow / AO rays go from ~0.3x to ~0.9x of the
  binary walk on an RTX 3060 Laptop (Chrome, D3D12); hits are unchanged.

## 0.1.4

- **`stackStorage: 'function' | 'private'`** (`TraceModuleOptions`, `TraceBatchKernel`; pathtracer #50, P1.11). `'private'` moves the
  walks' own stack (binary walk, both levels; BVH4 `'single'`; the wide formats' top-level walks) from a function-scope array to
  one module-private array per query kind (`bvhStackClosest`, `bvhStackAny`), because WGSL zero-fills a function-scope array at
  every call and Tint writes that fill out (`array<uint, 64> stack = {};` in MSL). The walk resets `stackSize` itself and
  never reads an entry it has not pushed, so the hits are identical. **Default `'function'`: every generated kernel is
  byte-identical to before** (35 option sets, closest / any / module, diffed). The nested wide mesh walks already had module-private
  stacks; the counted walk and the GPU queries keep theirs. On the M5 Pro (provisional, load 2-3 at the lock) it is a wash, 0.93-1.07x per row (medians of 3 quick rounds, Sponza), because
  Metal does not seem to pay for the fill; D3D12 is where it can matter, so the default waits for the RTX 3060 row
  (WINDOWS-RUNBOOK section 17).
- **Closest-hit box tests keep 3 ulp of slack after a hit** (pathtracer #61, P5.rc6): once the walk holds a hit, the boxes' far
  bound was that hit's `t` unpadded, so a triangle one ulp nearer across a shared edge could lose its box to the slab test's own
  rounding (`(box - origin) * inverseDirection` lands a few ulp above the true entry) and the walk returned the farther one.
  The bound is now `t * BVH_BOX_EXIT_PADDING` (1.0000004, the same slack the exit side has) in every closest-hit walk (binary,
  folded, BVH4, CWBVH8, top level, and the CPU walks); the triangle test still keeps `[tMin, tMax]` and the hit exact. It is a
  conservative box test: it may visit a few more nodes, never fewer. The `tMin` / `tMax` slack that makes a hit exactly AT
  either bound findable (#4, #7, 0.1.2) is unchanged. The trace oracle re-traces every hit with `tMax` one float below its `t`
  and fails if anything nearer is still found. **Answers can change** where two triangles tie within an ulp: the nearer is
  now the one returned.
- **Wide any-hit walks have no early exit** (pathtracer issue #30). A hit in the triangle-group test (`bvhTrianglesAny`,
  BVH4 and CWBVH), the CWBVH mesh walk (`bvhMeshAny`) or the wide top level (`bvhWalkAny`) sets `blocked` and clears that
  loop's state (`bits`, `ngroup.y`, `stackSize`), so each loop ends through its own exit and the function returns `blocked`
  once. The cause, from the DXIL: after inlining, the old `return true` left three nested loops in one jump, and DXC on
  D3D12 compiles that badly. The flag + `break` of the previous entry did not help: DXC threads the flag tests back into the
  same jump. On the RTX 3060 (Chrome D3D12) the CWBVH8 any-hit walk goes from 2.4-3x slower than the binary walk to about
  level with it. Answers are unchanged (hit or miss, same rays).
- **Any-hit rays visit the larger child first by default** (`anyHitOrder: 'larger'`, in place of `'far'`), wherever
  that walk exists: binary nodes, `f32` or quantized. The wide formats and `quantizedDecode: 'folded'` keep `'far'`
  (`defaultAnyHitOrder` says which a module gets). Answers are unchanged; only the work per ray changes. On the RTX
  3060 (issue #25) larger-first was 3.4x far-first on rays entering the furnished room and 1.02-1.49x on instanced
  and air-grid rays through Sponza and Bistro. The one loss: shadow rays from surfaces through a merged tree run at
  0.82-0.88x, so a pass like that can set `anyHitOrder: 'far'`. The CPU tracer's default stays `'far'` (unmeasured).
- **`/three` builds quantized nodes by default** (`nodeFormat: 'quantized'` in `computeBoundsTree`, `new BvhBoundsTree` and
  `GenerateMeshBvhWorker`; `'f32'` gives the old 64-byte nodes). With shared positions it holds 0.66-0.68x the bytes of
  `'f32'` nodes (Sponza 191.8 MiB against 284.4); the answers are the same. On the i9 (issue #25) rays run at 0.89-1.07x
  and box and sphere queries at 0.97-1.09x; closest-point queries are 4-17% slower and a refit takes about 1.4 times as
  long. A given `layout` (a file, `MeshBVH.deserialize`) keeps its own format, so a three-mesh-bvh file keeps its exact boxes.
- **`CpuMeshBvh.traverseNodes` gives the root the union of its children's boxes** as the walk reads them, not the stored
  bounds. Quantized child boxes are rounded outward and could reach a few ulps past the bounds, so `validateBounds` failed
  on a correct quantized tree, and so did three-mesh-bvh's own `validateBounds` on a tree written by `MeshBVH.serialize`.
  For f32 nodes nothing changes.

## 0.1.3

- **`SceneTrees.trimTriangles()`** packs the triangle buffer as `trim()` packs the node buffer: at the next quiet update
  (nothing building or waiting, no capped-load reserve left) the placed trees' records, with an indexed tree's header
  and a merged group's side tables, move to the front of a buffer of their exact size, and the old one is freed at the
  update after. The records are copied as they are (`onTrianglesWritten` does not fire); `version` changes and
  placements read before from `meshStatus` are stale, as after `trim()`. `triangleTrimCount` counts them, and
  `GpuMeshRefit.moveTriangles(triangleWordOffset)` is how a deforming mesh's refit follows. For pmndrs/gi#21: a
  small mesh added after a load doubled Sponza's 262 MiB of triangles to 525 MiB, which nothing could give back.
- **`BvhSceneRaycaster.update()` refits the scene's top level** when objects only moved, in place of rebuilding it,
  and rebuilds when the set of objects that can be hit changed or the refitted tree's cost has passed `rebuildAtCost`
  (default 1.5) times the built one. `topLevelUpdate: 'rebuild'` gives the old behaviour.
- **`CpuSceneBvh.refitInstances(instances, { rebuildAtCost })` rebuilds once the refitted top level is slow.** Ray time
  follows the top level's surface-area cost (`CpuSceneBvh.topLevelCost`, `topLevelCost`), so past 1.5 times the built
  cost it rebuilds and returns `false`; `rebuildAtCost: Infinity` keeps the refit-only behaviour. Apple M5, 10,000
  objects all moving each frame: 5.8 ms per update against 16.1 ms rebuilding every time, rays within 6% of a fresh
  tree's; without the rebuilds rays were 3.7 times slower after 120 frames.
- **`CpuSceneBvh.refitInstances(instances)`**: for instances that only moved, the top level keeps its shape and its
  records and boxes are rewritten in place (three-mesh-bvh's `ObjectBVH.refit`). Apple M5: 3.2 ms against 19.8 ms for
  `setInstances` at 10,000 objects, 70 ms against 269 ms at 100,000. It rebuilds and returns `false` when the set of
  instances that can be hit changed. `refitTopLevel` is the function under it.
- **`CpuMeshBvh.intersectsSphere` walks the tree directly** in place of a shapecast with callbacks: 2.8-4.0x the rate
  on an Apple M5, the same answers.
- **`CpuMeshBvh.raycastFirst` builds its one hit directly**, without a hit list: 1.04-1.25x the rate on an Apple M5.
- **`nodeFormat: 'quantized'` on CPU trees** (`CpuMeshBvh` and `/three`'s `computeBoundsTree`, `MeshBVH` and worker;
  off by default): 32-byte nodes instead of 64. With `corners: 'positions'` Sponza's tree is 191.8 MiB instead of
  284.4 (3.8x three-mesh-bvh's instead of 5.6x). Every query gives the 64-byte tree's answer; on an Apple M5 raycasts
  and box queries are level, closest point 0.91-1.03x, sphere queries 0.87-0.93x, and a refit takes 1.4-1.6x the time.
  `traverse` and `shapecast` callbacks see boxes rounded outward onto the mesh's grid.
- **`/three` trees read the geometry's positions**: `computeBoundsTree`, `new BvhBoundsTree` / `MeshBVH`,
  `GenerateMeshBvhWorker.generate` and `MeshBVH.deserialize` of three-mesh-bvh's data now build trees with
  `corners: 'positions'`: 16 bytes per triangle instead of a 48-byte copy of its corners (Sponza 284.4 MiB instead of
  459.7), refits 0.7-0.95x the time, the same answers bit for bit. **Behaviour change:** like three-mesh-bvh, the tree
  reads corners live, so after editing positions call `refit()` before querying the tree directly
  (`acceleratedRaycast` already falls back to three's raycast until then); and `boundsTree.serialize()` writes an
  indexed file, which loads with the same geometry. Pass `corners: 'records'` for the old tree. A `layout` or one of
  our files keeps the format it is in. The core `CpuMeshBvh` default is unchanged.
- **CPU raycasts on a mesh tree allocate nothing per ray**: `CpuMeshBvh.raycast`, `raycastFirst`, `intersectRay` and
  everything on them (`/three`'s `acceleratedRaycast`, `rayCrossings`, `isPointInside`) run the same walk written out
  for one mesh (`src/query/mesh-ray-walk.ts`). The same hits bit for bit; closest hits 2.2-2.6x the old rate on a 100k
  knot (Apple M5, one process). `createCpuTracer` and `CpuSceneBvh` are unchanged.
- **Merging after the first update, for scenes that stream in.** **Behaviour change:** a static instance added with
  (or before) a mesh whose builds start in a later update now merges, into a new group of its own (one per mask per
  update); before, only the first update merged and later statics stayed instances. A group that is built is never
  rebuilt for late statics. Small groups are combined on a budget: when `MERGED_GROUP_FAN_IN` (4) settled groups of
  one mask share a size tier (`floor(log4(triangles))`), they are combined into one, built as a new group and placed
  in the update that removes them (on the GPU top level, once the shape holds its record), one combination at a
  time; a member that leaves one of them drops the combination. Each triangle is rebuilt once per tier it climbs:
  O(T log T) for a stream of T triangles. An instance of a mesh that already has (or had) a tree never merges, so
  nothing traced on its own is ever hidden by a merge. With an instance source the merge reads the snapshot of each
  update that reports a set change (shared with the shape build). Movable scene files streamed in after the first
  update merge their statics into new groups too. New: `counts.groupsCombined`, `SceneTrees.mergedGroups`. **Group numbers now have
  gaps** once groups are combined or go (they are never reused): walk `mergedGroups`, not `0` to
  `counts.mergedGroups - 1`. The CPU
  top level now takes a source's reported changes when it rebuilds (they stayed set before; nothing read them).
- **Merged static instances leave their groups instead of throwing.** **Behaviour change:** `setTransform`,
  `setInstance` (visibility, `contributesToGi`, mask or material), `removeInstance` and `replaceMesh` on a merged
  instance (or its merged-away mesh) no longer throw: the instance leaves its group. The group's next version (its
  world-space triangles without it, copied bit for bit) is built as a new generation of its mesh (GPU first, tinybvh as
  the fallback), one version at a time. Rays see the instance where it merged until the first update that has the
  group's new tree, the instance's own mesh tree (a merged-away mesh is built from the geometry it now keeps) and its
  record in the top level's shape; that update places the tree and traces the instance on its own, so it is never
  seen twice. It is missing only when its own mesh's builds fail (then it has no tree, as any instance of a mesh whose
  builds failed). A group's next version that gets no tree (GPU refused, tinybvh failed or too deep) is tried once
  more; then the group keeps its placed version, its leaving instances seen where they merged, until another of its
  instances leaves (`counts.regroupsFailed`, `groupStatus(g).nextVersionFailed`, one `warn`). A group every member
  leaves goes. A merged-away mesh that gets a new instance builds a tree
  of its own instead of throwing. No opt-out: the throws only ever stopped a call the caller meant (code that needs to
  know uses `instanceStatus`), and nothing in the package relied on them (`/three`'s sync never moves or removes
  merged objects). The cost a wrong `static: true` now has is a rebuild of its group instead of an error.
  With an instance source, `update(encoder, { staticChanged })` names the static slots that changed (an update that
  names a slot still merged takes one snapshot, to learn the mesh the slot uses now; the switch waits for that mesh's
  tree); removed slots and
  unnamed changes are found in the set change's snapshot (the latter reported once through `warn`). New:
  `SceneInstanceStatus.leaving`, `counts.unmerged`, `counts.regroups`; `instanceStatus` knows a removed instance until
  its group's switch. `whenBuilt` waits for a group's next version that can start. Merged groups' world-space
  geometry stays on the CPU (a regroup slices it): a records scene's group geometry is copied into tinybvh's worker
  instead of moved, which keeps it on the main thread with `refine: true` or without `subgroups`; an indexed scene's
  welded copy (with flags of its own) still moves. **Merged-away meshes keep the caller's arrays by reference** (the
  default) and read them when their instance leaves, perhaps long after the first update: don't change or reuse those
  arrays while the mesh is merged away. New `SceneTreesOptions.copyMergedGeometry` (default false) copies them at the
  merge instead, so the caller may reuse its arrays, for about 12 bytes per vertex plus the index bytes of every
  merged-away mesh (roughly 100 MB on Sponza); with `transferGeometry` the copy is what moves when the instance leaves. A group's
  version stays on the main thread: about 23-27 bytes per triangle plus 12 per vertex (170-190 MB for Sponza's group),
  two versions while a regroup builds. `/three`'s sync now reuses a merged-away mesh for a new object of its geometry
  (it added a second mesh, and the first kept its geometry for good).
- **Merged static instances through an instance source**: `SceneTrees` with an `instanceSource` merges static
  instances when asked (`mergeStaticInstances: true`; it stays off by default with a source, and no longer throws).
  The source's snapshot marks static slots in a new optional `static` array. The GPU top level keeps the merged
  groups' records in a table of its own beside the source's (`GpuTopLevelOptions.mergedRecords`: records name
  `2 * slot` for a source slot, `2 * slot + 1` for its own) and empties merged source slots' records through a bit per
  slot (`GpuTopLevel.setSourceSlotMerged`), so a merged instance is never traced twice. No readback and no extra
  submit: the merge reads the snapshot the update takes anyway, shared with the shape build. The gather of a top
  level without `mergedRecords` is the same WGSL text as before. `GpuTopLevel.inShape(slot, table)` says whether the
  shape in use holds a record (an arrived shape counts once swapped in), and `GpuTopLevel.swapArrivedShape` swaps an
  arrived shape in before the update (SceneTrees does, at the start of its update). `StaticMergeSource` gains `firstVertex` and `vertexCount`.
- **A merged group's mesh-table entry gives way to a chosen handle**: `addMesh(geometry, { handle })` with a handle a
  merged group's entry holds moves the entry to a free slot (at the next update) instead of refusing the handle.
  Merged groups' meshes are no longer mesh handles (`groupStatus`, `mergedGroups` and events' `group` name them).
- **A mesh with no instance at the first update keeps building** when that update merges: before, it was taken for
  merged away (no tree, and `addInstance` on it threw).

## 0.1.2

- **No node room for swaps that never come**: with `refine: false` a GPU tree is final, so the node buffer no longer
  grows by an extra eighth for tinybvh's swaps when GPU trees make it grow.
- **`SceneTrees.topLevelCounters`**: the GPU top level's counters (shapes built, quality checks and rebuilds, last
  build and snapshot times, refits, refit repairs) and its latest relative SAH cost; null on the CPU top level.
- **A failed placement no longer stalls the frame**: an update whose placement passes a device limit (or that reports a
  failed tinybvh build) still writes CPU poses, refits deforming meshes, calls `onTrianglesWritten` and brings the top
  level up to date (moves, removed meshes) on the trees that are placed, then throws. Before, it threw first, so every
  later update skipped all of that while the trees stayed queued.
- **A reshaped mesh's box reaches shape builds at once**: after `replaceMesh`, top-level shapes take the union of the
  old tree's box and the new geometry's until the new tree is placed.
- **GPU trees stay by default** ([#8](https://github.com/pmndrs/bvh/issues/8)): `SceneTrees`' `refine` now defaults
  to `false`. The GPU's H-PLOC trees trace as fast as tinybvh's, so tinybvh builds only the meshes the GPU gives no
  usable tree, and the swap's second build of every mesh and its node-buffer headroom are gone. **Behaviour change:**
  pass `refine: true` for the swap as before; `holdRefinements: true` still turns it on by itself. Without `subgroups`
  (or with `gpuFirstTrees: false`) tinybvh builds every mesh, as before.
- **A deforming mesh whose layout readback failed** ([#8](https://github.com/pmndrs/bvh/issues/8)): its GPU tree is
  refused (the refit needs the layout) and the mesh falls back to tinybvh, with a warning and a `fallbackReason`.
  Before, the tree was placed and, without the swap, the mesh never took a pose.
- **Hits at exactly `tMin`** ([#7](https://github.com/pmndrs/bvh/issues/7)): a ray traced with `tMin` at a hit's own
  `t` finds that hit again, in every walk (binary, wide, CPU). The box tests take `tMin` lowered by 2^-12 of its
  magnitude, the lower side's twin of #4's `tMax`; the triangle test keeps `[tMin, tMax]` exact. The trace oracle
  re-traces every hit at its own `t` as `tMin` too.
- **The caller's own instance table** ([#10](https://github.com/pmndrs/bvh/issues/10)): `instanceSource` on
  `SceneTrees` and `GpuTopLevel` lets the GPU top level's gather read an app's own GPU instance table (an engine's
  scene copy) through two WGSL functions the app gives, with its bindings in groups 1 and up, instead of the table
  `addInstance` and `setTransform` fill. A moved instance is then written once, by the app, with no packing or
  inversion on the CPU; `update(encoder, { instancesChanged, instanceSetChanged })` says what changed, and the CPU
  sees the instances only through the source's `snapshot()`, when a top-level shape is built or checked. Without
  `subgroups` the CPU top level rebuilds from a snapshot at each update that reports a change. The default is
  unchanged: the gather reads the table the class keeps, through the same two functions, and still copies the
  world-to-object rows into the records as integers.
- **Mesh handles of your own**: `addMesh(geometry, { handle })` takes a handle the caller chooses (refused when in
  use), so an app's instance table can name its own mesh slots.
- **Mesh boxes before trees**: top-level shapes built before a mesh's tree is placed use the box of the geometry given
  to `addMesh` (a deforming mesh's deform box), not an empty one at the origin.
- **Per-pass timestamps**: `update(encoder, { topLevelTimestampWrites, meshRefitTimestampWrites })` times the top
  level's refit pass and the deforming meshes' refit pass alone; `update` returns which it recorded.
- **New geometry for a mesh** ([#9](https://github.com/pmndrs/bvh/issues/9)): `SceneTrees.replaceMesh(mesh, geometry,
  options)` reshapes an existing mesh in place, as ddgi re-uploads a mesh slot. Its instances stay; rays see its current
  tree until the new geometry's first tree is placed (`onTree` with `reshaped: true`), and the top level keeps its
  shape. Late trees of older geometry are dropped by their generation, a mesh reshaped again while it builds keeps only
  its newest geometry, and a deforming mesh's refit takes the new tree's shape (`options.deforming` can also start or
  stop a mesh deforming). Meshes merged away into static groups refuse it.

## 0.1.1

Fixes from pmndrs/gi's and the path tracer's move onto 0.1.0.

- **Faster walk inside big kernels on Chrome D3D12** ([#3](https://github.com/pmndrs/bvh/issues/3)): the walk's
  loops (binary, wide and the spatial queries) are now `for` loops with a literal bound, the one shape Tint's
  `PreventInfiniteLoops` doesn't give a 64-bit counter. With those counters, a path tracer's megakernel that inlines
  the walk ran 3.3-3.7x slower on an RTX 3060 under DXC's Shader Model 6.6+. Same traversal, same hits; each kernel
  grows by about 130 bytes. The path tracer's `rtBoundWalkLoops` post-process is no longer needed (it leaves this
  walk alone).
- **Hits at exactly `tMax`** ([#4](https://github.com/pmndrs/bvh/issues/4)): a ray traced with `tMax` set to a hit's
  own `t` now finds that hit again, in both walks. Before, a box's entry distance could round past `tMax`: on the
  RTX 3060, 18% of the thin-box oracle's hits and 5% of the random instanced scene's were lost that way, by closest
  hit and any hit alike. The box tests now take the caller's `tMax` grown by 1 + 2^-12 until the walk finds a hit
  of its own (the triangle test's `t` can be off from the box planes by many ulps when the triangle is big and the
  hit close, so the box exit's 3-ulp padding was not enough); the triangle test still keeps `[tMin, tMax]` exact,
  and boxes cost no extra work. The trace oracle now re-traces every hit this way, in every variant.
- **`SceneTreesOptions.onTrianglesWritten`** ([#5](https://github.com/pmndrs/bvh/issues/5)): once per update that
  wrote triangle records (a tree placed, a swap, a drift rebuild, a CPU pose of a records mesh), with the update's
  encoder and each mesh's or merged group's range, so an app can write per-triangle flags of its own (alpha-tested
  or see-through triangles) in the same frame. The twin of ddgi's `requestTriangleFlags`.

## 0.1.0

The first release on `latest`. A BVH for WebGPU that doesn't depend on any engine. GPU and CPU builders write one
shared GPU layout, and a WGSL walk and its CPU port trace it.

- **Builders:** tinybvh 1.9.1 in WebAssembly on the CPU, GPU H-PLOC and GPU LBVH in WGSL, and a chooser that picks one
  and says why. Without the `subgroups` feature, tinybvh builds every tree.
- **Scenes:** `SceneTrees` keeps a whole scene on one device. GPU trees come first and tinybvh's are swapped in from
  a worker pool. The top level is built on the GPU, and meshes and instances can come and go. GPU refits handle moving
  instances and skinned or morphed meshes. Big meshes can be cut into clusters. An update with nothing changed costs a
  few microseconds on the CPU, and a changed mesh uploads only its own record.
- **Tracing and queries:** the WGSL walk handles closest and any hits, with masks and a triangle filter, and ray
  batches. When a ray reaches two boxes at exactly the same distance, the closest-hit walk takes the right one first
  unless the ray starts inside both (tinybvh always takes the left): rays from outside a closed model were up to 4.4x
  faster on the RTX 3060, the rest level. GPU closest point, sphere and box tests and your own shapecast. Signed
  distance fields filled on the GPU; the default sign is a ray vote that is right for any closed mesh, and
  `sign: 'first-hit'` is three-mesh-bvh's faster one-ray sign for closed, outward-wound meshes. On the RTX 3060 our SDF
  is 1.2-1.3x three-mesh-bvh's time on a 100k mesh with the vote and the same with first-hit.
- **CPU queries:** raycast, shapecast, `bvhcast`, closest point and frustum culling, with three-mesh-bvh's contracts,
  and trees over points and lines.
- **Serialization and baking:** build trees or whole scenes once, in Node or at build time, and load them later with
  no build. A scene file is either a snapshot (the top level baked too, loads as a copy) or movable (mesh trees, the
  merged static groups' trees and the instances; it loads into `SceneTrees` with no tree built, and its instances can
  move). `pnpm examples:bake --scene [--movable]` bakes either.
- **three.js** (`@pmndrs/bvh/three`, three 0.187): scenes from `Object3D`, GPU skinning, `BvhTraceNodes` for TSL, and
  three-mesh-bvh's CPU API as drop-ins. Against three-mesh-bvh 0.9.18: 45 features matched, 2 partly, 5 left out on
  purpose (`docs/internals/PARITY.md`).
- **Babylon.js** (`@pmndrs/bvh/babylon`, Babylon 9): picking that returns `scene.pick`'s result, scenes from meshes,
  and the walk in a `ComputeShader`.
- **Defaults:** quantized nodes, merged static instances, triangle records in the leaves, and a 256 MiB cap on the GPU
  build's peak memory. The memory levers that measured as wins are on.
- **Experimental, off by default:** wide nodes for scenes (`nodeFormat: 'bvh4'` or `'cwbvh8'`), with the same hits as
  the binary walk. On the M5 they are up to 1.4x faster on some merged scenes and slower on instanced ones; not yet
  timed on the RTX 3060 (`docs/internals/design/wide-nodes.md`).
- **Startup:** each walk pipeline takes about 0.15-0.25 s to compile the first time on Windows (the SDF kernel 0.7 s,
  the GPU builder 0.3-1.4 s), and about 10 ms once Chrome has cached it. Create kernels early and with the async calls
  (Builds and tracing, "Shader compile time").
- **Checked on:** an RTX 3060 and an Intel UHD on Windows, an Apple M5, and SwiftShader in CI. Every GPU result is
  checked against the CPU walk.

Docs: https://pmndrs.github.io/bvh/

## 0.1.0-alpha.0

A first publish, by hand, to claim the package name and check the release path. Same code as 0.1.0's start, on the
`alpha` tag.
