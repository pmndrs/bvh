/**
 * `SceneTrees`: a scene's mesh trees and top level on one `GPUDevice`, kept up
 * to date as meshes and instances come and go. Ported from ddgi-core's
 * `platform/trace/ray-queries.ts` (its tree half: T2.12's fast first trees,
 * T3.2's runtime meshes), made engine-free: meshes and instances come in
 * through this class's own small API instead of ddgi's scene copy, or (an
 * app that keeps its instances on the GPU itself, `instanceSource`) the
 * instances from the app's own table, as ddgi's came from its scene copy.
 *
 * - **First trees from the GPU.** On a device with subgroups, every mesh an
 *   {@link SceneTrees.update} brings (the whole scene at load, a few at a time
 *   while it runs) is built with H-PLOC in one batch (gpu-first-trees.ts), so
 *   rays see it a few frames later.
 * - **GPU trees stay; tinybvh is the fallback.** By default (`refine: false`)
 *   tinybvh builds, in the worker pool (`@pmndrs/bvh/worker`), only the meshes
 *   the GPU gave no usable tree. Without subgroups (or with
 *   `gpuFirstTrees: false`) every mesh waits for tinybvh: the declared fallback.
 * - **tinybvh swaps in, with `refine: true`.** Every mesh is then also built
 *   by tinybvh, biggest first. Each tree replaces the mesh's GPU tree as it
 *   arrives: only that mesh's range and its mesh-table entry change, so
 *   nothing recompiles and the top level keeps its shape. A mesh's first tree
 *   is whichever arrives first.
 * - **One node buffer, one triangle buffer, one top level**, the three
 *   storage buffers `traceModuleWgsl` binds ({@link SceneTrees.buffers}).
 *   Node and triangle buffers grow by doubling (growable-storage.ts); a
 *   growth bumps {@link SceneTrees.version}, so bind groups are made again
 *   (nothing recompiles).
 * - **New geometry for a mesh** ({@link SceneTrees.replaceMesh},
 *   pmndrs/bvh#9), as ddgi re-uploads a mesh slot: the mesh's generation is
 *   bumped and its builds start at the next update, as a new mesh's do. Its
 *   instances are untouched, and rays keep seeing its current tree until the
 *   new version's first tree is placed, in place of it: only the mesh's range
 *   and its mesh-table entry change, so the top level needs no new shape. A
 *   tree of an older version that comes late is dropped by its generation;
 *   a mesh reshaped again while its builds run keeps only its newest version.
 * - **The top level** is `GpuTopLevel` (refit on the GPU, shapes from a
 *   worker) on a device with subgroups, and the CPU top level
 *   (`buildTopLevel`, rebuilt on this thread when something changed) without.
 * - **Merged static instances** (`mergeStaticInstances`, on by default): at
 *   the first update, the instances added so far with `static: true` are
 *   merged (static-merge.ts; nothing else is); later, those that arrive with
 *   a mesh whose builds start in that update merge into new groups of their
 *   own, and small groups of one size tier are combined four at a time
 *   ({@link MERGED_GROUP_FAN_IN}, one combination in flight). Each
 *   group's world-space mesh is built the same way as any mesh (GPU tree first,
 *   tinybvh's from a worker later: the merged Sponza takes 1.5 s, so it never
 *   runs on the main thread), unless the app gave the groups' trees
 *   ({@link SceneTrees.placeMergedTrees}: a movable scene file's). A merged
 *   instance that moves, hides, changes, is reshaped or removed leaves its
 *   group: the group's next version (its world-space geometry without it,
 *   sliced bit for bit) is built as a new generation of its mesh, one version
 *   at a time, and rays see the instance where it merged until the update
 *   that places that version, which also traces the instance on its own (its
 *   merged-away mesh's tree is in by then, and the top level's shape holds
 *   its record): never twice (missing only if its own mesh's builds fail,
 *   as any instance of such a mesh). A version that gets no tree is tried
 *   once more; then the group keeps its placed version until another of its
 *   instances leaves. A group every member leaves goes, in that update.
 * - **The app's own instance table** (`instanceSource`, pmndrs/bvh#10): the
 *   GPU top level's gather reads every instance from the app's GPU table
 *   through WGSL the app gives (`GpuTopLevelInstanceSource`), so a moved
 *   instance costs no CPU work here. `addInstance` and its kin throw; each
 *   update says whether instances moved or came and went; the CPU sees the
 *   instances only through the source's snapshot, when a top-level shape is
 *   built or checked (or, the CPU top level, rebuilt). Such a scene counts
 *   every mesh as used, and merges the slots its snapshot marks `static`
 *   only when asked (`mergeStaticInstances: true`): the GPU top level then
 *   keeps the groups' records in its own table beside the app's
 *   (`mergedRecords`) and empties the merged slots' records.
 *
 * **GPU build outputs** (`gpuTreeOutputs`, the P9 peak-memory lever):
 *
 * - `'copy'` (default; ddgi's path): each GPU tree is copied from its batch's
 *   output buffers into the scene's buffers, and the outputs are freed at the
 *   next update. For one update both are alive: on Sponza (ddgi, RTX 3060)
 *   1.16 GB, 666 MB of it outputs.
 * - `'adopt'`: when the scene's buffers are empty (the load), the load batch's
 *   output buffers *become* the scene's node and triangle buffers, with no
 *   copy, and its parents buffer is freed at once. Each GPU tree's range is
 *   freed at its swap; tinybvh's tree goes into the same range when it fits,
 *   or into the batch's spare node room. tinybvh trees that arrive before the
 *   load batch wait for it (so the buffers are still empty when it comes).
 *   Peak is about the outputs alone; the node buffer keeps the batch's size
 *   (one node per triangle) after the swaps. A deforming mesh's own batch
 *   (built apart, it reads its layout back) waits while the main load batch
 *   builds, so the main one is adopted; trees that arrive with the adopted
 *   batch are placed into its buffers at the next update. Indexed scenes
 *   adopt too: their GPU builds leave each mesh's leading units (its header,
 *   a merged group's side tables) free before its triangles
 *   (`GpuTreeRequest.triangleLeading`), and the scene writes them at the
 *   adoption. Quantized scenes adopt batches whose nodes H-PLOC wrote
 *   quantized itself (`gpuQuantizeOnEmit`, the default).
 *
 * **A cap on the GPU batches' bytes** (`gpuMaxBatchBytes`, 256 MiB by default,
 * `Infinity` for none: the P9 build-peak lever; docs/internals/design/bvh-builders.md,
 * "Build peak memory"). The
 * load's H-PLOC build is the biggest memory number (Sponza: 1,483 MB at peak,
 * scratch and outputs of one batch of 5.74M triangles, against 470 MB
 * settled). With a cap, an update's meshes are built in batches of at most
 * that many bytes, one after another on one scratch pool (every capped build
 * of the scene, in one queue), and each batch starts once the previous one's
 * outputs were let go. So the peak is about the storage plus one batch.
 *
 * - **Batches go on without updates.** When a capped batch's stats are read,
 *   its trees are copied into the scene's buffers at once, in a submit of
 *   their own, and its outputs freed (or, adopting, the first batch becomes
 *   the buffers), so the next batch starts without waiting for an update.
 *   The trees are only *stored* then: the next update places them (top
 *   level, events), as it does any tree. So `frame(); await whenBuilt();
 *   frame()` works with a cap as without one.
 * - **Room for them is reserved.** The first growth of a capped load also
 *   sets room aside for the meshes whose GPU build is still to come
 *   (triangles exactly, nodes at the stored GPU trees' nodes per triangle):
 *   later batches go into it with no growth. The room of a mesh that is
 *   removed, refused, or gets tinybvh's tree first is given back.
 * - **Growing between updates** happens only when it is safe: when the
 *   storages hold nothing yet (the load), or the last update recorded
 *   nothing into them (no copies, growth, identity pass or refit that its
 *   encoder, maybe not submitted yet, still has to run). Otherwise, and when
 *   the room runs out, the batch waits for the next update as uncapped
 *   batches do, and the batches behind it wait with it; `whenBuilt`, and the
 *   update, then take tinybvh's tree for the meshes behind it rather than
 *   wait for an update that may not come. That update copies the batch out
 *   in a submit of its own and lets its outputs go at once, so a stall costs
 *   one update, not two. A growth between updates bumps
 *   {@link SceneTrees.version} then, not in an update. (The contract this
 *   rests on: the caller submits each update's encoder before the next
 *   update.)
 *
 * A mesh bigger than the cap builds alone in its batch. While later batches
 * wait, their meshes' geometry stays with the GPU build, so it is copied into
 * the worker rather than moved (`transferGeometry`, merged groups). Undo:
 * `gpuMaxBatchBytes: Infinity`.
 *
 * Call {@link SceneTrees.update} once per frame, before anything traces, with
 * the frame's encoder; it records copies and passes, and the caller submits.
 */

import { checkTriangleFlags, packedTriangleFlags, triangleMaterialCodes } from '../mesh-input.ts';
import { compactPoseLayout, refitLayoutToPose, type PoseLayout } from '../refit-cpu.ts';
import {
    BVH_NODE_BYTES,
    checkInstanceMask,
    INSTANCE_FLAG,
    INSTANCE_MASK_SHIFT,
    materialCode,
    materialFromFlags,
    NO_MATERIAL,
    TOP_LEVEL_HEADER_BYTES,
    TOP_LEVEL_HEADER_WORDS,
    TRACE_STACK_SIZE,
    TRIANGLE_BYTES,
    INDEXED_TRIANGLE_BYTES,
    INDEXED_TRIANGLE_WORDS,
    MAX_MERGED_SOURCES,
    MAX_REFERENCE_INDEX,
    MESH_HEADER_WORD,
    indexedLeadingUnits,
    positionStrideFloats,
    writeIndexedMeshHeader,
    QUANTIZED_NODE_BYTES,
    DEFAULT_NODE_FORMAT,
    type NodeFormat,
    type PositionLayout,
    type TriangleLeaves,
    type GpuLayoutMeshBvh,
} from '../gpu-layout.ts';
import type { MeshBvh, MeshBvhBuildOptions, MeshGeometry } from '../trace/mesh-bvh.ts';
import { nodeQuantizerFor, type QuantizeJob, type QuantizeMesh } from '../gpu-quantize.ts';
import { quantizeNodes } from '../quantized-nodes.ts';
import { convertToWide, isWideNodeFormat, refitWide, reorderTriangles, wideNodeBytes, wideRefitMap, type WideMeshTree, type WideNodeFormat, type WideRefitMap } from '../wide-nodes.ts';
import { WIDE_MESH_STACK_SIZE } from '../trace/wgsl-wide.ts';
import { GpuWideCollapse, type WideCollapseOutput, type WideCollapseRun } from '../gpu-wide-collapse.ts';
import { weldPositions } from '../indexed-leaves.ts';
import { meshGeometryHash } from '../serialize.ts';
import { meshRefitPlacement, type TraceSceneMeshPlacement } from '../trace/scene-assembly.ts';
import type { MeshRefitVertices } from '../gpu-mesh-refit.ts';
import { DeformingTrees, type DeformingTreeCounts } from './deforming-trees.ts';
import { combineStaticGroups, MERGED_INSTANCE_INDEX, mergeStaticGeometry, writeMergedIndexedIdentity, writeMergedTriangleIdentity, type StaticMergeGroup } from '../trace/static-merge.ts';
import type { TraceSceneInstance } from '../trace/scene-assembly.ts';
import { buildTopLevel, IDENTITY_TRANSFORM, type Mat4, type TraceInstance } from '../trace/top-level.ts';
import {
    checkInstanceSnapshot,
    GpuTopLevel,
    MAX_MERGED_RECORDS_SOURCE_SLOT,
    TOP_LEVEL_MESH_ENTRY_WORDS,
    type GpuTopLevelCounters,
    type GpuTopLevelInstance,
    type GpuTopLevelInstanceSnapshot,
    type GpuTopLevelInstanceSource,
} from '../trace/top-level-gpu.ts';
import type { TraceSceneBuffers } from '../trace/trace-gpu.ts';
import { countTriangles } from '../trace/triangle-packing.ts';
import { createBvhWorkerPool, type BvhWorkerPool, type BvhWorkerPoolOptions } from '../worker/pool.ts';
import { GpuFirstTrees, type FirstTreeBuilder, type GpuBuiltTree, type GpuTreeBatchResult, type GpuTreeBuilds, type GpuTreeOutputs, type GpuTreeRequest } from './gpu-first-trees.ts';
import { GrowableStorage } from './growable-storage.ts';
import { GpuMergedIdentity } from './merged-identity-gpu.ts';

/**
 * Levels kept free on the trace stack for the top level and the instance
 * marker. A GPU tree deeper than {@link GPU_TREE_MAX_DEPTH} waits for
 * tinybvh's rather than risk a scene that can't be traced.
 */
const TOP_LEVEL_STACK_RESERVE = 16;
export const GPU_TREE_MAX_DEPTH = TRACE_STACK_SIZE - 1 - TOP_LEVEL_STACK_RESERVE;

/**
 * Room asked for when placing GPU trees makes the node buffer grow. tinybvh's
 * trees replace them soon after and can have more nodes (Sponza: 0.6% more in
 * all, more for single meshes). Without room the first replacement that didn't
 * fit its old range doubled the buffer: Sponza's nodes went from 193 MB to
 * 386 MB (ddgi T2.12). Only GPU trees ask, and only when tinybvh's will
 * replace them (`refine: true`): with `refine: false`, the default, a GPU tree is
 * final, nothing swaps in, and the room would only be held.
 */
const GPU_TREE_NODE_HEADROOM = 1 / 8;

/**
 * `gpuMaxBatchBytes` when it is left out: 256 MiB. On Sponza (Apple M5) it
 * takes the load's peak from 1,483 to 711 MiB (−771 MiB) and settles 11 MiB
 * lower; the first trees cost about +165 ms at 60 Hz as first measured, when
 * each batch waited for two updates, and nothing now (166 ms against 171)
 * that batches go on between updates. docs/internals/design/bvh-builders.md,
 * "Build peak memory".
 */
export const DEFAULT_GPU_MAX_BATCH_BYTES = 256 * 1024 * 1024;

/**
 * `idleTimeoutMs` of a worker pool a `SceneTrees` makes for itself: 30 s.
 * Pools the app makes keep `WORKER_IDLE_TIMEOUT_MS` (`Infinity`). P9 lever 4a
 * (docs/internals/design/memory.md, "BX.20").
 */
export const SCENE_WORKER_IDLE_TIMEOUT_MS = 30_000;

const INITIAL_NODES = 1024;

/**
 * Merged groups of one mask and one size tier (`floor(log4(triangles))`)
 * that are combined into one, once that many have settled (see
 * `SceneTrees.combineGroups`): 4, so each triangle is rebuilt once per tier
 * it climbs, and a mask keeps at most 3 groups per tier.
 */
export const MERGED_GROUP_FAN_IN = 4;
/** Attempts at a merged group's next version before it keeps its placed version (until another of its instances leaves). */
const MAX_REGROUP_ATTEMPTS = 2;
const GROUP_FAN_IN = MERGED_GROUP_FAN_IN;
/** A mesh handle's box in the top level's shape builds once its mesh is gone: as before any was set. */
const EMPTY_MESH_BOUNDS: readonly number[] = [0, 0, 0, 0, 0, 0];
const INITIAL_TRIANGLES = 2048;
const USAGE = { COPY_SRC: 0x4, COPY_DST: 0x8, STORAGE: 0x80 } as const;

/** Which builder made a tree: the GPU's H-PLOC, tinybvh, or the app ({@link SceneTrees.placeTree}). */
export type TreeBuilder = 'gpu' | 'tinybvh' | 'app';

/** How GPU build outputs reach the scene's buffers; see the file comment. */
export type GpuTreeOutputsMode = 'copy' | 'adopt';

export interface SceneTreesOptions {
    /** Prefix for GPU object labels. */
    readonly label?: string;
    /** First trees from the GPU (H-PLOC) on a device with subgroups. Default true; false: tinybvh only. */
    readonly gpuFirstTrees?: boolean;
    /**
     * How GPU trees reach the scene's buffers: `'copy'` (default) or `'adopt'`
     * (see the file comment). Any node and triangle format: a quantized scene
     * adopts H-PLOC batches that wrote quantized nodes themselves
     * ({@link gpuQuantizeOnEmit}, the default), and an indexed
     * scene's builds leave room for each mesh's header.
     */
    readonly gpuTreeOutputs?: GpuTreeOutputsMode;
    /**
     * Quantized scenes: H-PLOC writes the first trees' nodes quantized in its
     * emit pass (`HplocOptions.quantizeOnEmit`), so a batch holds 32-byte
     * nodes and a frame slot per mesh instead of 64-byte nodes, and no
     * quantize pass runs as the trees are copied in. The trees are the same,
     * bit for bit. Deforming meshes' builds stay `f32` (their refit needs an
     * `f32` copy). Default true (since 2026-11-15: Sponza's build 41.6 to
     * 35.1 ms on the RTX 3060, an uncapped peak 1,482.6 to 1,307.3 MiB);
     * false runs the quantize pass instead. `gpuTreeOutputs: 'adopt'` needs
     * it. A copying scene still takes `f32` trees from a first-tree builder
     * that doesn't write quantized nodes, and packs them on the way in.
     * Ignored by `f32` scenes.
     */
    readonly gpuQuantizeOnEmit?: boolean;
    /**
     * Indexed scenes: the app's own positions buffer, bound as the walk's
     * positions (`buffers.positions`) instead of the scene's copy, which is
     * then never made (docs/internals/design/indexed-leaves.md, option A). It
     * must hold every mesh's vertices as `f32`, in the {@link positionLayout}
     * stride (`'vec4'`: 16 bytes per vertex, `'packed'`: 12), each mesh's from
     * the `vertexBase` given to `addMesh`, with exactly the bits of the
     * geometry given there (the trees are built from that geometry; the walk
     * reads this buffer), and `STORAGE` usage. Its vertices are the meshes'
     * own, so the scene neither welds them (`weld` is false, and true
     * throws), nor merges static instances (`mergeStaticInstances` is false,
     * and true throws: a merged group's world-space vertices are not in it),
     * nor takes deforming meshes (their refit writes its pose into the
     * scene's copy). The app keeps the buffer alive and unchanged while the
     * scene uses it. Default: none (the scene's copy).
     */
    readonly positionsBuffer?: GPUBuffer;
    /**
     * Cap each GPU build batch's bytes (inputs, scratch and outputs) and build
     * the batches one after another (see the file comment). Default 256 MiB
     * ({@link DEFAULT_GPU_MAX_BATCH_BYTES}). `Infinity` turns the cap off: one
     * batch for all of an update's meshes, as big as the device allows (the
     * path before the cap).
     * The batches go on between updates (each is copied out in its own
     * submit), but their trees reach rays at the next {@link SceneTrees.update},
     * as any tree does.
     */
    readonly gpuMaxBatchBytes?: number;
    /**
     * The worker pool for tinybvh builds, or options for one this scene makes
     * (and disposes). A pool the scene makes ends workers idle for
     * {@link SCENE_WORKER_IDLE_TIMEOUT_MS} (30 s) unless the options set
     * `idleTimeoutMs`: 256 MiB of tinybvh memory back once a load is over,
     * for a few milliseconds of worker start on the next build.
     */
    readonly workers?: BvhWorkerPool | BvhWorkerPoolOptions;
    /**
     * Move each mesh's geometry arrays into the worker instead of copying them
     * (the caller's arrays are empty afterwards). Default false. Merged groups'
     * geometry is the scene's own: a welded copy (indexed scenes) moves, and
     * the world-space arrays a later regroup slices are copied. A merged-away
     * mesh's arrays move when its instance leaves and its tree builds: the
     * caller's own by default, the scene's copy with
     * {@link copyMergedGeometry} (the caller's arrays then stay whole).
     */
    readonly transferGeometry?: boolean;
    /**
     * Copy a merged-away mesh's geometry at the update that merges it
     * (`mergeStaticInstances`: load-time and later groups, `addInstance`'s or
     * an instance source's), so the caller may change or reuse its arrays from
     * then on. Default false: the mesh keeps the caller's arrays **by
     * reference** for as long as it is merged away, and builds its own tree
     * from them when its instance leaves, perhaps long after the first update:
     * **don't change or reuse the arrays of a merged-away mesh** then. The copy
     * costs about 12 bytes per vertex plus the index bytes (plus 4 bytes per
     * triangle of flags and the materials, when the mesh has them) for every
     * merged-away mesh, kept on the main thread while it is merged away:
     * roughly 100 MB on Sponza. An indexed scene that welds already keeps its
     * own positions and indices (the weld's), so only its flags and materials
     * are copied. With {@link transferGeometry} the copy is what moves into the
     * worker when the instance leaves.
     */
    readonly copyMergedGeometry?: boolean;
    /**
     * Merge static instances (see the file comment). Default true (false
     * with an {@link instanceSource}, whose snapshot marks its static slots:
     * `GpuTopLevelInstanceSnapshot.static`). Instances added with
     * `static: true` (or so marked) merge at the update that starts their
     * mesh's builds (the first update, or a later one into new groups); an
     * instance of a mesh that already has (or had) a tree never merges.
     * Every other instance is untouched. `false` keeps static instances as
     * ordinary ones.
     */
    readonly mergeStaticInstances?: boolean;
    /**
     * Default false, the GPU-only mode (pmndrs/bvh#8: the GPU's H-PLOC trees
     * trace as fast as tinybvh's): with a GPU builder, tinybvh builds only the
     * meshes the GPU can't give a usable tree (too big, too deep, a batch that
     * failed, a deforming mesh whose layout readback failed), and the GPU trees
     * stay. Each mesh's geometry is kept until its GPU tree is placed (for that
     * fallback). True: every mesh is also built by tinybvh, and its tree
     * replaces the GPU's (the swap), for a second build of every mesh and
     * node-buffer headroom. `holdRefinements: true` turns it on when it is
     * left out. Without a GPU builder (no subgroups, `gpuFirstTrees: false`)
     * tinybvh builds every mesh either way: the declared fallback.
     */
    readonly refine?: boolean;
    /**
     * tinybvh's trees wait instead of replacing a mesh's GPU tree, until
     * {@link SceneTrees.releaseRefinements}. A mesh with no tree yet still takes
     * tinybvh's. For tools that check a scene mid-swap. Default false. It
     * needs the swap, so it turns `refine` on unless `refine: false` is given.
     */
    readonly holdRefinements?: boolean;
    /**
     * Trees deeper than this are refused, with a `fallbackReason`: a GPU tree leaves the mesh to tinybvh, a tinybvh
     * tree leaves it on the tree it has (or none). Default {@link GPU_TREE_MAX_DEPTH}, which keeps every placed tree
     * within the trace stack.
     */
    readonly gpuMaxDepth?: number;
    /** `'auto'` (default): the GPU top level with subgroups, the CPU one without. `'cpu'`: always the CPU top level. */
    readonly topLevel?: 'auto' | 'cpu';
    /**
     * The app's own GPU instance table as the top level's instances
     * (pmndrs/bvh#10; see `GpuTopLevelInstanceSource`): for an app that keeps
     * every instance's transform on the GPU anyway, so a moved instance is
     * written once, by the app, and never packed or inverted here.
     *
     * - The GPU top level's gather calls the source's WGSL for each record
     *   (its bindings in groups 1 and up); its refit stays on the GPU.
     * - {@link SceneTrees.addInstance}, `setTransform`, `setInstance` and
     *   `removeInstance` throw. Each {@link SceneTrees.update} says instead
     *   whether instances moved, hid or changed (`instancesChanged`) or came
     *   and went (`instanceSetChanged`).
     * - The CPU sees the instances only through `snapshot()`: when a
     *   top-level shape is built (a set change) or its quality checked (at
     *   most every `QUALITY_CHECK_INTERVAL_MS` while instances move), never
     *   per frame for moves. It may be called between frames (a build asked
     *   for while another runs goes when that one ends); one that throws is
     *   reported through `warn`, thrown from the next update, and asked for
     *   again with the next reported change.
     * - The CPU top level (no subgroups, or `topLevel: 'cpu'`) has no gather:
     *   it calls `snapshot()` and rebuilds the top level on this thread at
     *   every update that reports a change (or places a tree), as it rebuilds
     *   for `setTransform` without a source. The WGSL is not used there.
     * - Mesh handles are the mesh slots the WGSL returns; choose them with
     *   `addMesh(geometry, { handle })` to use your own. The scene doesn't
     *   know which meshes the app's instances use, so it counts every mesh
     *   as used (`whenBuilt` waits for each one's first tree, and every placed
     *   tree's depth counts in the trace-stack check), `removeMesh` doesn't
     *   refuse a mesh the app still names (its instances get empty boxes:
     *   rays skip them), and a later `addMesh` may reuse a removed handle.
     * - Static instances merge only with `mergeStaticInstances: true` (false
     *   by default here): the slots the snapshot marks `static`, by the rules
     *   `addInstance`'s follow, from the snapshot the update takes anyway (one
     *   per update, shared with the shape build). The GPU top level keeps the
     *   groups' records in a table of its own beside the app's
     *   (`GpuTopLevelOptions.mergedRecords`), and empties the merged slots'
     *   records, so no instance is traced twice. Source slots must be below
     *   2^31 then. {@link SceneTrees.instanceStatus} takes a source slot.
     *
     * Default none: instances come through `addInstance`, as before.
     */
    readonly instanceSource?: GpuTopLevelInstanceSource;
    /** Read the GPU top level's refit stats back (counters, warnings). Default false: no readbacks frame after frame. */
    readonly diagnostics?: boolean;
    /**
     * Time each GPU build batch's compute pass with timestamp queries, where
     * the device has `timestamp-query`: `counts.gpuBuildTimestampMs` sums them
     * (`counts.gpuBuildMs` is submit-to-stats wall time either way). Default
     * false: one small query set and readback per batch when on.
     */
    readonly timestamps?: boolean;
    /** Where problems are reported once (a GPU build that failed, a refit repaired). Default `console.warn`. */
    readonly warn?: (message: string) => void;
    /** Called when a tree is placed (a mesh's first, or a swap). */
    readonly onTree?: (event: SceneTreeEvent) => void;
    /**
     * Called as each mesh's builds go: a build requested, started (a GPU
     * batch submitted, a worker taking the tinybvh build) and finished, per
     * mesh and builder (see {@link SceneBuildEvent}). `onTree` says when a
     * finished tree is placed.
     */
    readonly onBuild?: (event: SceneBuildEvent) => void;
    /**
     * The hook for per-triangle data of the app's own (pmndrs/bvh#5): called
     * once at the end of each update that wrote triangle records, with the
     * update's encoder and every mesh (or merged group) whose records it wrote,
     * where they are now (see {@link SceneTrianglesWrittenEvent}). Those
     * records hold the flags the mesh was added with (`MeshInput.triangleFlags`,
     * the merged groups' identity), so an app that keeps flags of its own
     * (alpha-tested or see-through triangles, worked out from its materials)
     * records its pass that rewrites them into `event.encoder` here: it runs
     * after every write of the update and before anything the frame traces.
     * Not called on an update that wrote no triangle record.
     */
    readonly onTrianglesWritten?: (event: SceneTrianglesWrittenEvent) => void;
    /** Builds the first trees instead of the GPU H-PLOC, whatever the device's features: for unit tests in Node. */
    readonly firstTreeBuilder?: FirstTreeBuilder;
    /**
     * The triangle format (docs/internals/design/indexed-leaves.md): `'records'` (the
     * default, 48 bytes per triangle) or `'indexed'` (16 bytes per triangle,
     * plus the scene's own positions, `buffers.positions`, or the app's,
     * {@link positionsBuffer}). The walk that reads the scene must be built
     * with the same `triangleLeaves` and `positionLayout`.
     */
    readonly triangleLeaves?: TriangleLeaves;
    /** Indexed: `'vec4'` (the default, 16 bytes per vertex) or `'packed'` (12) positions. */
    readonly positionLayout?: PositionLayout;
    /**
     * The node format (docs/internals/design/compressed-nodes.md): `'quantized'`
     * (the default, `DEFAULT_NODE_FORMAT`: 32 bytes per node, plus a 32-byte
     * frame slot per mesh before its root) or `'f32'` (64 bytes per node). The
     * walk that reads the scene must be built with the same `nodeFormat`
     * ({@link SceneTrees.nodeFormat}; the walk's default is quantized too). tinybvh trees come
     * quantized from the workers (deforming meshes' come `f32`: their refit
     * keeps an `f32` copy, and they are packed when placed); GPU trees are
     * built `f32` and packed by a compute pass on their way into the storage
     * (or written quantized by H-PLOC, {@link gpuQuantizeOnEmit}). Independent of `triangleLeaves`.
     * A coordinate of magnitude 2^100 or more, or a non-finite one, makes a quantized box empty on that axis (hits there are lost).
     *
     * Experimental (docs/internals/design/wide-nodes.md): `'bvh4'` and
     * `'cwbvh8'`. GPU first trees are H-PLOC's (CWBVH's with leaves of at
     * most 3 triangles), collapsed on the GPU after each batch; tinybvh's
     * are collapsed in the workers. Deforming meshes are refit on the GPU
     * ({@link SceneTrees.setPose}): their binary tree, then their wide nodes
     * packed again through the collapse's refit map; CPU poses
     * ({@link SceneTrees.setPoseCpu}) refit the binary tree on the CPU and
     * repack the wide nodes (on the CPU for tinybvh's trees, with the GPU pack
     * for GPU-collapsed ones). Needs `gpuTreeOutputs: 'copy'`.
     */
    readonly nodeFormat?: NodeFormat;
    /**
     * Indexed: weld each mesh's vertices by exact bits when it is added (not
     * deforming meshes'). It changes no coordinate, so rays see the same
     * triangles, and saves position memory. Default true.
     */
    readonly weld?: boolean;
    /**
     * Quantized scenes: how GPU trees are packed on their way into the
     * storage. `'per-tree'` records one quantize pass per tree,
     * each with its own mesh table and uniform; `'batched'` gathers every tree
     * an update (or a capped batch's own copy) places and records one pass,
     * with one job per batch's node buffer. Same nodes bit for bit; fewer
     * buffers, bind groups and passes (P9, docs/internals/design/memory.md).
     * Default `'batched'` since 2026-11-15 (Sponza: 7 passes, not 132).
     */
    readonly quantizeJobs?: 'per-tree' | 'batched';
    /**
     * Trim the node buffer whenever the scene is quiet (no build running or
     * waiting, every tree placed) and the buffer holds more than its trees:
     * the trees are packed to the front of a buffer of their exact size (see
     * {@link SceneTrees.trim}). Default: true with `gpuTreeOutputs: 'adopt'`
     * (the batch's one node per triangle goes: Sponza settles at 448.1 MiB,
     * not 613.6), false with `'copy'` (the buffer keeps its growth room;
     * a trim would save about 10 MiB for a copy of every node).
     */
    readonly trimWhenRefined?: boolean;
    /**
     * Deforming meshes' refits: `'per-mesh'` gives each its own
     * primitive-box buffer (32 bytes per triangle); `'shared'` gives them one,
     * sized for the largest deforming mesh, used in turn (every refit is
     * recorded one after another in the update's pass). Same boxes, same trees.
     * Default `'shared'` since 2026-11-15.
     */
    readonly refitBoxes?: 'per-mesh' | 'shared';
    /**
     * What a deforming mesh keeps on the CPU for {@link SceneTrees.setPoseCpu}
     * once its tree is placed: `'full'` keeps the tree's layout
     * as it came (nodes, 48-byte records, parents); `'compact'` keeps the
     * nodes and parents and 4 bytes per triangle (its original triangle, and
     * the flags and padding words only where any is non-zero), and rebuilds
     * the records a pose needs (`compactPoseLayout`). Same poses bit for bit.
     * Default `'compact'` since 2026-11-15.
     */
    readonly deformingLayouts?: 'full' | 'compact';
    /**
     * Which trees carry parents (4 bytes per node; only a refit reads them).
     * `'always'`: every GPU batch writes its parents output and
     * every tinybvh tree comes with its parents array. `'refit'` (P9 lever 7):
     * GPU batches are built without the parents output (deforming meshes'
     * read-back layouts get theirs from their nodes, on the CPU), and tinybvh
     * builds of meshes that don't deform leave their parents out. Same trees.
     * Default `'refit'` since 2026-11-15.
     */
    readonly parents?: 'always' | 'refit';
}

/** A tree was placed: a mesh's (or merged group's) first, or a swap. */
export interface SceneTreeEvent {
    /** The mesh handle, or null for a merged group. */
    readonly mesh: number | null;
    /** The merged group's index, or null. */
    readonly group: number | null;
    readonly builtBy: TreeBuilder;
    /** The tree it replaced: `'gpu'` for a swap, null for a first tree. With {@link reshaped}, the old geometry's tree (whichever builder made it). */
    readonly replaced: TreeBuilder | null;
    /** The first tree of new geometry ({@link SceneTrees.replaceMesh}), in place of the old geometry's tree (`replaced`). Not a swap. A mesh reshaped before it had a tree gets a plain first tree. */
    readonly reshaped: boolean;
    /** Why the mesh's first tree didn't come from the GPU (no subgroups, refused, too deep, tinybvh was faster, ...), or null. */
    readonly fallbackReason: string | null;
    readonly triangleCount: number;
    /** Milliseconds from the update that started the mesh's builds to this placement. */
    readonly ms: number;
}

/** One mesh's (or merged group's) triangle records that an update wrote ({@link SceneTrianglesWrittenEvent}). */
export interface SceneWrittenTriangles {
    /** The mesh handle, or null for a merged group. */
    readonly mesh: number | null;
    /** The merged group's index, or null. */
    readonly group: number | null;
    /**
     * `'placed'`: a tree was placed (a first tree, a swap to a refined one, a
     * drift rebuild, the app's own tree), and every record of the range is new.
     * `'pose'`: a CPU pose ({@link SceneTrees.setPoseCpu}) rewrote the records
     * in place (records format only: indexed meshes' poses move positions, not
     * records). GPU refits keep each record's flags word and are not named.
     */
    readonly reason: 'placed' | 'pose';
    /** The range in {@link SceneTrianglesWrittenEvent.triangles}, in triangles, in tree order. */
    readonly triangleOffset: number;
    readonly triangleCount: number;
}

/**
 * What an update wrote into the triangle buffer ({@link SceneTreesOptions.onTrianglesWritten}).
 * Each record names its triangle (`originalIndex`, and a merged record its
 * source instance), so a pass over a range can find each triangle's own data.
 */
export interface SceneTrianglesWrittenEvent {
    /** The update's encoder: a pass recorded here runs after every write of the update. */
    readonly encoder: GPUCommandEncoder;
    /** The triangle buffer as of this update ({@link SceneTrees.buffers}`.triangles`; it may have grown). */
    readonly triangles: GPUBuffer;
    /** The records' format: 48-byte records (flags at word 7) or 16-byte indexed triangles (flags in the top bits of word 3). */
    readonly triangleLeaves: TriangleLeaves;
    /** Each written mesh or group once, in no particular order. */
    readonly written: readonly SceneWrittenTriangles[];
}

/**
 * One build of one mesh (or merged group) by one builder ({@link SceneTreesOptions.onBuild}).
 * Each build reports `'requested'`, then `'started'`, then `'finished'`, in that order, and a
 * build that ends before it starts (too big for a GPU batch, cancelled while queued) skips `'started'`.
 */
export interface SceneBuildEvent {
    /**
     * `'requested'`: the update that brings the mesh asked for the build (a
     * drift rebuild: the update that found it due). `'started'`: the GPU
     * batch holding the mesh was submitted (a capped batch can wait in the
     * queue), or a worker (or the calling thread) took the tinybvh build.
     * `'finished'`: the build ended (see `outcome`); a built tree is placed
     * at a later update (`onTree`), unless a better one came first.
     */
    readonly phase: 'requested' | 'started' | 'finished';
    /** The mesh handle, or null for a merged group. */
    readonly mesh: number | null;
    /** The merged group's index, or null. */
    readonly group: number | null;
    readonly builder: TreeBuilder;
    /** A deforming mesh's rebuild from its pose (drift, or {@link SceneTrees.rebuild}) rather than one of its first builds. */
    readonly rebuild: boolean;
    readonly triangleCount: number;
    /** Milliseconds since the build was requested (0 for `'requested'`). */
    readonly ms: number;
    /**
     * `'finished'` only: `'built'` (a tree came back), `'refused'` (the
     * builder gave no usable tree: too big, too deep, a GPU batch that
     * failed), `'failed'` (tinybvh threw) or `'cancelled'` (the mesh was
     * removed, or the build dropped).
     */
    readonly outcome?: 'built' | 'refused' | 'failed' | 'cancelled';
    /** `'finished'` and not built: why. */
    readonly reason?: string;
    /** `'finished'` GPU builds with `timestamps: true` (and `timestamp-query`): the batch's pass in milliseconds, shared by its meshes; else null. */
    readonly gpuMs?: number | null;
}

/** One mesh's (or merged group's) tree, for tools and tests. */
export interface SceneMeshStatus {
    /** Which builder's tree rays see now, or null (none yet, or a mesh only merged instances use). */
    readonly builtBy: TreeBuilder | null;
    /** Why no GPU tree was (or will be) used, or null. */
    readonly fallbackReason: string | null;
    /** The mesh's triangles live in merged group `mergedInto` (and it has no tree of its own). */
    readonly mergedInto: number | null;
    /** Where the tree sits in {@link SceneTrees.buffers}, when placed. */
    readonly placement: TraceSceneMeshPlacement | null;
    readonly maxDepth: number;
    /** Added as deforming ({@link SceneTrees.setPose}, {@link SceneTrees.rebuild}). */
    readonly deforming: boolean;
}

/** One instance's merge state ({@link SceneTrees.instanceStatus}). */
export interface SceneInstanceStatus {
    /** The merged static group whose triangles rays see it through (or will, before the group's first tree), or null. */
    readonly mergedInto: number | null;
    /**
     * It leaves that group (`'changed'`: moved, hidden, re-masked,
     * re-materialed or reshaped; `'removed'`): rays see it merged until the
     * update that places the group's tree without it. Null while it stays.
     */
    readonly leaving: 'changed' | 'removed' | null;
}

/** Counts, for tools and stats. */
export interface SceneTreeCounts {
    readonly meshes: number;
    readonly instances: number;
    readonly mergedGroups: number;
    /** Instances in merged groups (or waiting for their group's first tree), leaving ones included. With an instance source, its slots. */
    readonly mergedInstances: number;
    /** Merged instances that have left their groups (moved, changed or removed), counted at their group's switch. */
    readonly unmerged: number;
    /** Merged groups' trees placed after a group's first: new versions without the instances that left. */
    readonly regroups: number;
    /** Combinations placed: groups combined into one (statics that arrived after the first update; see `MERGED_GROUP_FAN_IN`). */
    readonly groupsCombined: number;
    /**
     * Merged groups' next versions that got no tree (the GPU refused them and tinybvh failed or gave one too deep). Each
     * is tried once more; then the group keeps its placed version until another of its instances leaves.
     */
    readonly regroupsFailed: number;
    readonly onGpuTrees: number;
    readonly onTinybvhTrees: number;
    /** Meshes on a tree the app placed ({@link SceneTrees.placeTree}). */
    readonly onAppTrees: number;
    readonly waitingForFirstTree: number;
    readonly tinybvhBuilding: number;
    readonly gpuTreesBuilt: number;
    readonly gpuTreesRefused: number;
    readonly swaps: number;
    readonly lastGpuBuildMs: number;
    /** GPU build batches whose stats were read. */
    readonly gpuBatches: number;
    /** The sum of every GPU batch's time from its submit to its stats on the CPU. */
    readonly gpuBuildMs: number;
    /** The sum of every GPU batch's compute pass from timestamp queries (`timestamps: true` on a device with `timestamp-query`), or null when none was timed. */
    readonly gpuBuildTimestampMs: number | null;
}

/**
 * The GPU top level's counters ({@link SceneTrees.topLevelCounters}), as
 * `GpuTopLevel.counters` holds them, and the refit tree's latest relative SAH
 * cost (`GpuTopLevel.latestRelativeCost`: from the last quality check, or the
 * diagnostics readback when on).
 */
export interface SceneTopLevelCounters extends Readonly<GpuTopLevelCounters> {
    readonly latestRelativeCost: number;
}

/** Options of one {@link SceneTrees.update}. */
export interface SceneTreesUpdateOptions {
    /**
     * Supply a tree synchronously for a static group rebuilt because members
     * left. Called only for binary trees with record leaves, before starting
     * the replacement builds. The world-space geometry is borrowed for this
     * call only. Do not mutate it, transfer it, or call back into the scene.
     * Return a tree for exactly this geometry (as for {@link SceneTrees.placeTree})
     * or null to use normal builds. Throws and incompatible formats or depths
     * warn and fall back. Placement still waits for the leaving members.
     * A closure can share a triangle budget across groups in this update.
     */
    readonly buildRegroup?: (geometry: MeshGeometry, group: number) => GpuLayoutMeshBvh | null;
    /**
     * Timestamps around everything the update records into the encoder (tree
     * copies, quantize and identity passes, refits, growth copies, the top
     * level): `beginningOfPassWriteIndex` is written by a tiny compute pass
     * before the update's first command, `endOfPassWriteIndex` by one after
     * its last (each only when given). The caller resolves the query set. Not
     * in the bracket: GPU builds and capped batches' copies, which go in
     * submits of their own (`timestamps` times the builds).
     */
    readonly timestampWrites?: GPUComputePassTimestampWrites;
    /**
     * With `SceneTreesOptions.instanceSource`: instances in the app's table
     * moved, were hidden or shown, or changed since the last update, so the
     * top level is refit (or, the CPU top level, rebuilt from a snapshot).
     * Without a source, true throws: `setTransform` and `setInstance` say it.
     */
    readonly instancesChanged?: boolean;
    /**
     * With `SceneTreesOptions.instanceSource`: instances came or went since
     * the last update, so a new top-level shape is built from a snapshot.
     * Without a source, true throws: `addInstance` and `removeInstance` say it.
     */
    readonly instanceSetChanged?: boolean;
    /**
     * With `SceneTreesOptions.instanceSource` and merged static instances:
     * the source slots marked static that moved, were hidden or shown,
     * re-masked, re-materialed or given another mesh since the last update.
     * Each one that is merged leaves its group: rays see it where it merged
     * until the update that places its group's tree without it (and its own
     * mesh's tree, if it had none), and from that update on as your table has
     * it (with the mesh your table names for it then: an update that names
     * a slot still merged takes one snapshot, shared with the rest of the
     * update, to learn it). Slots that aren't merged, or already leaving, are
     * ignored, and take no snapshot. Removed slots need no naming:
     * the snapshot of the set change says they went. A merged slot that
     * changes without being named here is seen at the next set change's
     * snapshot (reported once through `warn`); until then rays keep seeing it
     * where it merged. Without a source, a non-empty list throws.
     */
    readonly staticChanged?: ArrayLike<number>;
    /**
     * Timestamps around the GPU top level's gather-and-refit pass alone
     * (the host's own "top-level refit" timer), written only when the update
     * records that pass ({@link SceneTreesUpdateResult.topLevelPass}): not on
     * an update where nothing moved, nor with the CPU top level. Can be given
     * with `timestampWrites` (other query indices). The caller resolves them.
     */
    readonly topLevelTimestampWrites?: GPUComputePassTimestampWrites;
    /** Timestamps around the deforming meshes' refit pass alone, written only when the update records it ({@link SceneTreesUpdateResult.meshRefitPass}). */
    readonly meshRefitTimestampWrites?: GPUComputePassTimestampWrites;
}

/** What one {@link SceneTrees.update} recorded, for timestamps given per pass. */
export interface SceneTreesUpdateResult {
    /** The GPU top level's gather-and-refit pass (and `topLevelTimestampWrites` with it). */
    readonly topLevelPass: boolean;
    /** The deforming meshes' refit pass (and `meshRefitTimestampWrites` with it). */
    readonly meshRefitPass: boolean;
}

/** GPU bytes the scene's trees hold. */
export interface SceneTreesMemory {
    readonly nodes: number;
    readonly nodesInUse: number;
    readonly triangles: number;
    readonly trianglesInUse: number;
    readonly topLevel: number;
    /** Indexed scenes: the positions buffer (0 for records). Part of `resident`. */
    readonly positions: number;
    /** Deforming meshes' refits (their topology, scratch and stats). */
    readonly meshRefits: number;
    /** GPU trees in their batches' buffers until copied out (copy mode), or until every tree of an adopted batch swapped (only its parents, freed at once). */
    readonly gpuBuildOutputs: number;
    /** Batches still building: their inputs, scratch and outputs, until their stats are read and the scene counts the outputs. */
    readonly gpuBuilding: number;
    /** Room in the node and triangle buffers set aside for capped GPU batches still to come (part of `nodes` and `triangles`, not of `nodesInUse` or `trianglesInUse`). */
    readonly reserved: number;
    /** Buffers replaced this update (growths, adoptions), freed at the next. */
    readonly retired: number;
    /** What stays: nodes, triangles, the top level and refits. */
    readonly resident: number;
    /** What goes away soon: outputs, batches building, retired buffers. */
    readonly transient: number;
    readonly total: number;
    /** The largest `total` seen since the scene was made (sampled at each update and each batch's start and end). */
    readonly peak: number;
}

/** When the scene got its trees, in milliseconds from the first update that had meshes. */
export interface SceneTreesTimeline {
    /** Every mesh with instances had a first tree on the GPU (placed by an update), or null. */
    readonly firstTreesMs: number | null;
    /** Every tinybvh tree was placed, or null. */
    readonly tinybvhTreesMs: number | null;
}

export interface SceneMeshOptions {
    /**
     * With `SceneTreesOptions.positionsBuffer`, required: the mesh's first
     * vertex in that buffer (its vertex `v` is the buffer's vertex
     * `vertexBase + v`). Not allowed otherwise.
     */
    readonly vertexBase?: number;
    /**
     * The mesh deforms ({@link SceneTrees.setPose}): its tree is refit from each
     * pose on the GPU and rebuilt when the refit drifts. `bounds` is the box
     * every pose stays in (`[min, max]`, object space), which the top level
     * uses so a pose never changes it; `true` uses the rest pose's box. Its
     * instances never merge.
     */
    readonly deforming?: boolean | { readonly bounds: ArrayLike<number> };
    /**
     * The mesh's handle, chosen by the caller instead of the lowest free one:
     * for an app whose own GPU instance table names its own mesh slots
     * (`instanceSource`), so the table and the snapshot need no mapping. A
     * non-negative integer whose mesh-table entry fits a storage binding, and
     * not in use (a removed mesh's handle is free again). Refused with a
     * RangeError otherwise. Without it, `addMesh` takes the lowest free
     * handle, which may be one a later call wants to choose: choose every
     * handle, or none (merged static groups take free ones at the first
     * update too).
     */
    readonly handle?: number;
}

export interface SceneInstanceDescriptor {
    readonly mesh: number;
    readonly objectToWorld: Mat4;
    /** Returned in `BvhHit.instance`. Default: the instance's handle. */
    readonly instanceIndex?: number;
    readonly visible?: boolean;
    readonly contributesToGi?: boolean;
    /** 0-255; default 0xff. */
    readonly mask?: number;
    /** Per-instance material index (0-65534), written as `material + 1` in the record's flags bits 16-31. */
    readonly material?: number;
    /** Never moves: merged with `mergeStaticInstances` if it is added no later than the update that starts its mesh's builds. */
    readonly static?: boolean;
}

/** What {@link SceneTrees.setInstance} can change. */
export interface SceneInstanceChange {
    readonly visible?: boolean;
    readonly contributesToGi?: boolean;
    readonly mask?: number;
    readonly material?: number | null;
}

/**
 * A tree for one static group the first update merges ({@link SceneTrees.placeMergedTrees}): built from the group's
 * world-space geometry (`mergeStaticGeometry`'s `groups[g].geometry`), with that geometry's `meshGeometryHash`.
 */
export interface SceneMergedTree {
    readonly tree: GpuLayoutMeshBvh;
    readonly geometryHash: readonly [number, number];
}

/** Where a mesh's tree sits. Numbers only: it must never hold a tree's arrays (they would stay on the heap). */
interface PlacedTree {
    readonly nodeOffset: number;
    readonly nodeCount: number;
    readonly triangleOffset: number;
    readonly triangleCount: number;
    /** Indexed: units before `triangleOffset` that belong to the tree (its header, a merged group's side tables); 0 for records. */
    readonly triangleLeading: number;
    readonly maxDepth: number;
    readonly bounds: readonly number[];
    /** `'gpu'` or `'tinybvh'` (an app's tree is written as tinybvh's is, and is as final: see `app`). */
    readonly source: 'gpu' | 'tinybvh';
    /** The app placed it ({@link SceneTrees.placeTree}). */
    readonly app: boolean;
    readonly generation: number;
}

/** A merged-away mesh's geometry in arrays of the scene's own (`copyMergedGeometry`); `welded`: positions and indices already are. */
function copyCallerArrays(geometry: MeshGeometry, welded: boolean): MeshGeometry {
    const materials = geometry.triangleMaterials;
    return {
        positions: welded ? geometry.positions : geometry.positions.slice(),
        indices: welded || !geometry.indices ? geometry.indices : geometry.indices.slice(),
        triangleFlags: geometry.triangleFlags ? geometry.triangleFlags.slice() : geometry.triangleFlags,
        ...(materials ? { triangleMaterials: ArrayBuffer.isView(materials) ? (materials as Uint16Array | Uint32Array).slice() : Array.from(materials) } : {}),
    };
}

interface MeshSlot {
    readonly slot: number;
    /** Deforms: refit from poses, never merged. */
    readonly deforming: boolean;
    generation: number;
    /** The merged group this slot builds, or -1 for a mesh the caller added. */
    readonly group: number;
    /** A merged group's mesh: the version this generation builds (its sources and their keys); null for a mesh the caller added. */
    merge: GroupVersion | null;
    /** Kept until the builds start. Indexed: welded (unless deforming or `weld: false`). */
    geometry: MeshGeometry | null;
    /** `geometry`'s positions and indices are the scene's own (the weld's), not the caller's. */
    readonly weldedArrays: boolean;
    /** Indexed: where the mesh's positions sit in the positions buffer, once the builds started. */
    vertices: { offset: number; count: number } | null;
    readonly triangleCount: number;
    readonly bounds: Float32Array;
    /** Indexed, unmerged: each original triangle's material code (`triangleMaterials`), for the table before its header; else null. */
    readonly materialCodes: Uint16Array | null;
    /** Deforming meshes: what a CPU pose ({@link SceneTrees.setPoseCpu}) needs; null for the others. */
    readonly cpuPose: CpuPose | null;
    gpu: 'none' | 'building' | 'built' | 'refused';
    tinybvh: 'none' | 'building' | 'built' | 'failed';
    /** The app gave the mesh's tree before its builds started ({@link SceneTrees.placeTree}): none start. */
    ownTree: boolean;
    fallbackReason: string | null;
    /** Only merged instances use it: it has no tree of its own. */
    mergedInto: number | null;
    users: number;
    startedAt: number;
    abort: AbortController | null;
}

/** A deforming mesh's CPU pose state. */
interface CpuPose {
    /** The mesh's own indices (a copy: the geometry may move into a worker), or null for a triangle list. */
    readonly indices: Uint16Array | Uint32Array | null;
    readonly vertexCount: number;
    /** The placed tree's layout on the CPU (tinybvh's, or a GPU tree's read back; its pose layout with `deformingLayouts: 'compact'`), or null before one arrives. Wide scenes: the binary tree. */
    layout: GpuLayoutMeshBvh | PoseLayout | null;
    /** Wide scenes: the placed tree's wide form, which a pose repacks ({@link refitWide}); null for a GPU-collapsed tree. */
    wide: WideMeshTree | null;
    /** Wide scenes, a GPU-collapsed tree: its refit map (the pose's triangle order, and the GPU pack's slots). */
    wideMap: WideRefitMap | null;
    /** The latest CPU pose, or null. */
    positions: Float32Array | null;
    /** A CPU pose moved the mesh's top-level box off its deform box. */
    moved: boolean;
}

interface InstanceSlot {
    readonly slot: number;
    readonly mesh: number;
    objectToWorld: Float64Array;
    readonly instanceIndex: number;
    visible: boolean;
    contributesToGi: boolean;
    mask: number;
    material: number | null;
    readonly static: boolean;
}

/** A merged group's mesh in {@link SceneTrees}' own bookkeeping: a key no mesh handle can be (handles are never negative). */
function groupKey(group: number): number {
    return -1 - group;
}

/**
 * One version of a merged group's world-space mesh: what a build of it is
 * made from, and which merged instance each of its sources is (`keys`, in
 * source order: an instance handle, or with an instance source a source slot).
 */
interface GroupVersion {
    readonly merge: StaticMergeGroup;
    readonly keys: readonly number[];
}

interface MergedGroup {
    /** The group's number (`SceneTreeEvent.group`, {@link SceneTrees.groupStatus}); never reused. Its mesh is `groupKey(id)`. */
    readonly id: number;
    /** The slot of its record in the top level's instance table (the top level's own table, with an instance source). */
    readonly instanceSlot: number;
    /** Its mesh's entry in the top level's mesh table: a free mesh handle, moved elsewhere when `addMesh` asks for that handle. */
    tableSlot: number;
    readonly mask: number;
    /** The version rays see (its placed tree's), or null before the group's first tree is placed. */
    placed: GroupVersion | null;
    /** Every member is leaving: the group goes, with no new version, once its leavers can be traced on their own. */
    dissolving: boolean;
    /** A combination: the groups whose members it holds, removed in the update that places its first tree (then empty). */
    replaces: number[];
    /** The combination in flight that will take this group's place, or null. */
    replacedBy: number | null;
    /** The generation of its mesh whose version got no tree (seen once), and the failed attempts since its last placed tree or leave. */
    failedGeneration: number;
    attempts: number;
}

/** An instance merged into a group (or waiting for its group's first tree), by key: its instance handle, or a source slot. */
interface MergedMember {
    readonly key: number;
    /** The mesh it was merged from. */
    readonly mesh: number;
    /** The mesh it is traced with once it leaves: `mesh`, or with an instance source the one the snapshot names now. */
    leaveMesh: number;
    readonly instanceIndex: number;
    /** The group whose mesh holds its triangles. */
    group: number;
    /** With an instance source: the snapshot's record flags and transform when it merged (a later snapshot that differs: it changed). */
    readonly flags: number;
    readonly objectToWorld: Float64Array | null;
    /**
     * It leaves its group at the group's next version: `'changed'` (moved,
     * hidden, re-masked, re-materialed or reshaped: traced on its own from
     * then on) or `'removed'` (gone); null while it stays.
     */
    leaving: 'changed' | 'removed' | null;
}

type ArrivedTree =
    /** tinybvh's tree, or (`app`) one the app placed: written from the CPU, final. */
    | {
          readonly source: 'tinybvh';
          readonly slot: number;
          readonly generation: number;
          /** The tree as it is placed (wide scenes: its wide nodes, and CWBVH's triangle order). */
          readonly bvh: MeshBvh;
          readonly app?: boolean;
          /** Wide scenes: the binary tree it was collapsed from, and the wide tree. */
          readonly wide?: { readonly binary: MeshBvh; readonly tree: WideMeshTree };
      }
    | {
          readonly source: 'gpu';
          readonly slot: number;
          readonly generation: number;
          readonly built: GpuBuiltTree;
          /** A deforming mesh's drift rebuild: it replaces whatever tree the mesh has, tinybvh's too. */
          readonly rebuild: boolean;
          /** Already in the scene's buffers at these offsets (a capped batch copied out, or adopted, between updates); the next update only places it. */
          readonly stored?: StoredAt;
          /** Wide scenes: the tree collapsed on the GPU (its batch's collapse job, and where the tree sits in its output). */
          readonly wide?: { readonly run: WideCollapseRun; readonly count: WideCollapseOutput };
      };
type GpuArrivedTree = Extract<ArrivedTree, { source: 'gpu' }>;

/** Where a tree stored between updates sits: its offsets, and (indexed) its leading units before the triangles. */
interface StoredAt {
    readonly nodeOffset: number;
    readonly triangleOffset: number;
    readonly triangleLeading: number;
}

/**
 * Room set aside in a storage for trees still to come (a capped load's later
 * batches): ranges marked in use that hold nothing. A tree takes its range
 * out of them; what is not needed any more is given back to the storage.
 */
class StorageReserve {
    private ranges: { offset: number; count: number }[] = [];

    get units(): number {
        return this.ranges.reduce((total, range) => total + range.count, 0);
    }

    /** The reserved ranges (for tests and growth plans). */
    get all(): readonly { readonly offset: number; readonly count: number }[] {
        return this.ranges;
    }

    /** Sets `count` more units aside, if the storage has them free. */
    add(storage: GrowableStorage, count: number): void {
        if (count <= 0) return;
        const offset = storage.allocate(count);
        if (offset !== null) this.ranges.push({ offset, count });
    }

    /** A range of `count` units out of the reserve (it stays in use, now the tree's), or null. */
    take(count: number): number | null {
        if (count <= 0) return null;
        const index = this.ranges.findIndex((range) => range.count >= count);
        if (index < 0) return null;
        const range = this.ranges[index];
        const offset = range.offset;
        range.offset += count;
        range.count -= count;
        if (range.count === 0) this.ranges.splice(index, 1);
        return offset;
    }

    /** Puts a range {@link take} gave back (a plan that failed). */
    giveBack(offset: number, count: number): void {
        this.ranges.push({ offset, count });
    }

    /** Frees every unit past the first `keep`, the last ranges first. */
    shrink(storage: GrowableStorage, keep: number): void {
        let excess = this.units - Math.max(0, keep);
        while (excess > 0 && this.ranges.length > 0) {
            const last = this.ranges[this.ranges.length - 1];
            const freed = Math.min(excess, last.count);
            storage.release(last.offset + last.count - freed, freed);
            last.count -= freed;
            if (last.count === 0) this.ranges.pop();
            excess -= freed;
        }
    }
}

/**
 * GPU trees' quantize work gathered for one encoder (`quantizeJobs: 'batched'`),
 * by source buffer (a batch's `f32` nodes): {@link flush} records one job per
 * source, all in one compute pass.
 */
class PendingQuantize {
    private readonly bySource = new Map<GPUBuffer, QuantizeMesh[]>();

    add(source: GPUBuffer, mesh: QuantizeMesh): void {
        const meshes = this.bySource.get(source) ?? [];
        meshes.push(mesh);
        this.bySource.set(source, meshes);
    }

    /** Records the gathered jobs into `encoder` in one pass, writing `target`; returns them (destroy after the submit). */
    flush(device: GPUDevice, encoder: GPUCommandEncoder, target: GPUBuffer, label: string): QuantizeJob[] {
        if (this.bySource.size === 0) return [];
        const quantizer = nodeQuantizerFor(device);
        const jobs = [...this.bySource].map(([source, meshes]) => quantizer.prepare(source, target, meshes, label));
        this.bySource.clear();
        const pass = encoder.beginComputePass({ label });
        for (const job of jobs) job.dispatch(pass);
        pass.end();
        return jobs;
    }
}

/** A pool of free slot numbers, lowest first. */
class SlotPool {
    private next = 0;
    private readonly free: number[] = [];
    take(): number {
        if (this.free.length > 0) {
            this.free.sort((a, b) => b - a);
            return this.free.pop()!;
        }
        return this.next++;
    }
    /** Whether `slot` is free (never taken, or given back). */
    isFree(slot: number): boolean {
        return slot >= this.next || this.free.includes(slot);
    }
    /** Takes `slot` itself, which must be free ({@link isFree}); the slots skipped below it become free. */
    takeThis(slot: number): void {
        if (slot >= this.next) {
            for (let skipped = this.next; skipped < slot; skipped++) this.free.push(skipped);
            this.next = slot + 1;
            return;
        }
        this.free.splice(this.free.indexOf(slot), 1);
    }
    give(slot: number): void {
        this.free.push(slot);
    }
}

function geometryBounds(positions: Float32Array): Float32Array {
    const bounds = new Float32Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
    for (let at = 0; at < positions.length; at += 3) {
        for (let axis = 0; axis < 3; axis++) {
            const value = positions[at + axis];
            if (value < bounds[axis]) bounds[axis] = value;
            if (value > bounds[3 + axis]) bounds[3 + axis] = value;
        }
    }
    return bounds;
}

function describe(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

export class SceneTrees {
    /** Makes the scene and compiles its kernels (the GPU builder first: the first trees wait on it). */
    static async create(device: GPUDevice, options: SceneTreesOptions = {}): Promise<SceneTrees> {
        const scene = new SceneTrees(device, options);
        await scene.prepare();
        return scene;
    }

    readonly device: GPUDevice;
    /** `'gpu'` (the GPU top level, refit) on a device with subgroups; `'cpu'` otherwise or when asked. */
    readonly topLevelPath: 'gpu' | 'cpu';
    readonly gpuTreeOutputs: GpuTreeOutputsMode;

    private readonly label: string;
    private readonly warn: (message: string) => void;
    private readonly onTree: ((event: SceneTreeEvent) => void) | null;
    private readonly onBuild: ((event: SceneBuildEvent) => void) | null;
    private readonly onTrianglesWritten: ((event: SceneTrianglesWrittenEvent) => void) | null;
    /** Mesh slots whose triangle records this update wrote, and why (`onTrianglesWritten`); a placement wins over a pose. */
    private readonly trianglesWritten = new Map<number, 'placed' | 'pose'>();
    private readonly pool: BvhWorkerPool;
    private readonly ownsPool: boolean;
    private readonly transferGeometry: boolean;
    private readonly copyMergedGeometry: boolean;
    private readonly mergeStatic: boolean;
    private readonly gpuMaxDepth: number;
    /** Every mesh is also built by tinybvh (`refine`, default false: GPU trees stay, tinybvh builds what the GPU refuses). */
    private readonly refine: boolean;
    private refinementHold: ((meshSlot: number) => boolean) | null;
    private firstTrees: FirstTreeBuilder | null;
    private firstTreesReady = false;
    private noGpuReason: string | null;

    private readonly nodes: GrowableStorage;
    private readonly triangles: GrowableStorage;
    /** The scene's triangle format, its triangles' unit, and (indexed) the positions and their layout. */
    readonly triangleLeaves: TriangleLeaves;
    readonly positionLayout: PositionLayout;
    private readonly triangleBytes: number;
    /** The scene's node format, its nodes' unit, and the slots before each root (the frame slot when quantized). */
    readonly nodeFormat: NodeFormat;
    private readonly nodeBytes: number;
    /** `nodeFormat` when it is a wide format (trees collapsed on arrival), else null. */
    private readonly wideFormat: WideNodeFormat | null;
    /** Wide scenes: the GPU collapse of the first trees (made in prepare), or null. */
    private wideCollapse: GpuWideCollapse | null = null;
    /** Wide scenes: each batch's collapse job, freed with the batch's outputs. */
    private readonly wideRuns = new Map<GpuTreeOutputs, WideCollapseRun>();
    private readonly nodeLeading: number;
    /** Quantize passes recorded into the caller's encoder (GPU trees placed), freed at the next update. */
    private quantizeJobsToRelease: QuantizeJob[] = [];
    /** `quantizeJobs: 'batched'`: one quantize pass per encoder, not per tree. */
    private readonly batchQuantize: boolean;
    /** {@link trim} was asked for, or `trimWhenRefined`: the node buffer is packed at the next quiet update. */
    private trimAsked = false;
    private readonly trimWhenRefined: boolean;
    /** Node buffer trims done ({@link trim}, `trimWhenRefined`). */
    private trims = 0;
    /** {@link trimTriangles} was asked for: the triangle buffer is packed at the next quiet update. */
    private triangleTrimAsked = false;
    /** Triangle buffer trims done ({@link trimTriangles}). */
    private triangleTrims = 0;
    /** `deformingLayouts: 'compact'`: deforming meshes keep {@link PoseLayout}s, not whole layouts. */
    private readonly compactPoseLayouts: boolean;
    /** `parents: 'refit'`: only trees a refit uses carry parents. */
    private readonly parentsForRefitOnly: boolean;
    private readonly weld: boolean;
    /** Indexed triangles: each mesh has leading units (a header) and positions somewhere. */
    private readonly indexed: boolean;
    /** The scene's own positions (indexed, without {@link appPositions}), else null. */
    private readonly positions: GrowableStorage | null;
    /** The app's positions buffer (`positionsBuffer`), or null. */
    private readonly appPositions: GPUBuffer | null;
    /** H-PLOC writes quantized nodes (`gpuQuantizeOnEmit`; quantized scenes only). */
    private readonly quantizeOnEmit: boolean;
    /** Removed meshes' position ranges, freed at the next update. */
    private releasePositionsAtUpdate: { offset: number; count: number }[] = [];
    /** Indexed: position ranges of a reshaped mesh's older versions, which its placed tree still reads; freed once its current version's tree is placed. */
    private readonly olderPositions = new Map<number, { offset: number; count: number }[]>();
    private readonly gpuTopLevel: GpuTopLevel | null;
    /** The app's own instance table (`instanceSource`), or null: instances come through `addInstance`. */
    private readonly instanceSource: GpuTopLevelInstanceSource | null;
    /** An instance source's changes reported to updates and not yet handed to the GPU top level (an update that throws early keeps them). */
    private sourceChanges = { moved: false, setChanged: false };
    private cpuTopLevel: GPUBuffer;
    private cpuTopLevelStale = true;
    private cpuTopLevelInstanceCount = 0;
    private readonly retiredTopLevel: GPUBuffer[] = [];
    private readonly identity: GpuMergedIdentity;
    /** Deforming meshes' refits and drift rebuilds; null without subgroups (they keep the pose their tree was built in). */
    private readonly deforming: DeformingTrees | null;
    private posesSkipped = 0;
    private posesSkippedWarned = false;
    private cpuPoseLayoutWarned = false;
    /** CPU poses written ({@link setPoseCpu}). */
    private cpuPoses = 0;
    /** Meshes whose latest CPU pose still needs a placed tree and layout. */
    private readonly pendingCpuPoses = new Set<number>();
    private deepestMeshStale = true;
    private deepestMesh = 0;
    /** Staging buffers of CPU poses copied in the last update's encoder, freed at the next update. */
    private retiredStaging: GPUBuffer[] = [];

    private readonly meshSlots = new SlotPool();
    private readonly instanceSlots = new SlotPool();
    private readonly meshes = new Map<number, MeshSlot>();
    private readonly instances = new Map<number, InstanceSlot>();
    private readonly placed = new Map<number, PlacedTree>();
    /** Merged static groups by number; group `g`'s mesh is `groupKey(g)` in {@link meshes}. */
    private readonly groups = new Map<number, MergedGroup>();
    private nextGroup = 0;
    /** Groups by the slot of their top-level record. */
    private readonly groupRecords = new Map<number, number>();
    /** The groups the first update made, in plan order ({@link placeMergedTrees}). */
    private firstGroups: number[] = [];
    /** Merged instances by key: instance handle, or (instance source) source slot. */
    private readonly members = new Map<number, MergedMember>();
    /** Instance source: the slots whose records the top level empties (merged), as `GpuTopLevel.setSourceSlotMerged` has them. */
    private readonly sourceEmptied = new Set<number>();
    /** Groups with members leaving whose next version is still to start (one version builds at a time). */
    private readonly regroupAsked = new Set<number>();
    /** Merged instances that left their groups, and group trees placed after a group's first (`counts`). */
    private unmerged = 0;
    private regroups = 0;
    private combined = 0;
    /** A group was made, placed, left or removed since the last look for groups to combine: idle updates look at none. */
    private combineDirty = false;
    /** Groups with a next version in flight (not their first), the only ones whose version can fail. */
    private readonly versionsBuilding = new Set<number>();
    private regroupsFailed = 0;
    /** Groups a combination placed in this update took the place of: removed after the placements. */
    private replacedGroups: MergedGroup[] = [];
    private sourceChangeWarned = false;
    /** Instance source, merging: the snapshot taken in the update running now (one per update, shared with the top level's shape build). */
    private updateSnapshot: GpuTopLevelInstanceSnapshot | null = null;
    private inUpdate = false;
    private snapshotFailureWarned = false;
    /** Trees for the groups the first update merges (placeMergedTrees), or null. */
    private mergedTreesToPlace: readonly SceneMergedTree[] | null = null;
    /** Meshes added since the last update: their builds start at the next. */
    private newMeshes: number[] = [];
    /** Instances whose top-level entry must be written (or removed) at the next update. */
    private readonly dirtyInstances = new Set<number>();
    private arrived: ArrivedTree[] = [];
    private pendingTinybvh = 0;
    private readonly liveOutputs = new Set<GpuTreeOutputs>();
    private outputsToRelease: GpuTreeOutputs[] = [];
    /** GPU builds still running; their bytes count in `memory.gpuBuilding`. */
    private readonly buildsRunning = new Set<GpuTreeBuilds>();
    /** Meshes whose geometry a capped GPU build still has to upload: not moved into a worker. */
    private readonly gpuReadsGeometryLater = new Set<number>();
    private readonly maxBatchBytes: number | undefined;
    /** Room set aside for capped batches still to come (`gpuMaxBatchBytes`). */
    private readonly reserve = { nodes: new StorageReserve(), triangles: new StorageReserve() };
    /** The nodes per triangle the node reserve is sized at: the GPU trees' last seen. */
    private reserveNodesPerTriangle = 1;
    /**
     * The last update recorded something into the node or triangle buffer
     * (copies, a growth, the identity pass, a refit) that its encoder still
     * has to run: growing between updates would lose it.
     */
    private encoderWritesStorage = false;
    /** Ranges of trees removed between updates: freed at the next update (frames recorded before may still trace them). */
    private releaseAtUpdate: PlacedTree[] = [];
    /** Capped batches' outputs that only an update can let go (their trees could not be stored between updates): the batches behind them wait. */
    private readonly outputsWaitingForUpdate = new Set<GpuTreeOutputs>();
    private gpuBatches = 0;
    private gpuBuildMs = 0;
    private gpuBuildTimestampMs: number | null = null;
    private readonly timestamps: boolean;
    /** A one-thread pipeline for the timestamp passes around an update (`SceneTreesUpdateOptions.timestampWrites`), made at its first use. */
    private bracketPipeline: GPUComputePipeline | null = null;
    private buildFailure: Error | null = null;
    private builtWaiters: (() => void)[] = [];
    private refinedWaiters: (() => void)[] = [];
    private gpuTreesBuilt = 0;
    private gpuTreesRefused = 0;
    private swaps = 0;
    private lastGpuBuildMs = 0;
    private updates = 0;
    private loadStartedAt: number | null = null;
    private firstTreesAt: number | null = null;
    private tinybvhTreesAt: number | null = null;
    private peakBytes = 0;
    private versionBase = 0;
    private traceBuffersCache: { version: number; buffers: TraceSceneBuffers } | null = null;
    private prepared = false;
    private disposed = false;

    private constructor(device: GPUDevice, options: SceneTreesOptions) {
        this.device = device;
        this.label = options.label ?? 'bvh';
        this.warn = options.warn ?? ((message) => console.warn(message));
        this.onTree = options.onTree ?? null;
        this.onBuild = options.onBuild ?? null;
        this.onTrianglesWritten = options.onTrianglesWritten ?? null;
        this.gpuTreeOutputs = options.gpuTreeOutputs ?? 'copy';
        const maxBatchBytes = options.gpuMaxBatchBytes ?? DEFAULT_GPU_MAX_BATCH_BYTES;
        if (!(maxBatchBytes > 0)) throw new RangeError(`gpuMaxBatchBytes must be a positive number of bytes (Infinity: no cap), got ${maxBatchBytes}`);
        this.maxBatchBytes = maxBatchBytes === Infinity ? undefined : maxBatchBytes;
        this.transferGeometry = options.transferGeometry ?? false;
        this.copyMergedGeometry = options.copyMergedGeometry ?? false;
        this.appPositions = options.positionsBuffer ?? null;
        if (this.appPositions && options.mergeStaticInstances === true) {
            throw new RangeError("SceneTrees: positionsBuffer can't merge static instances (a merged group's world-space vertices are not in the app's buffer); leave mergeStaticInstances out or false");
        }
        this.instanceSource = options.instanceSource ?? null;
        // With an instance source merging is asked for (the source's snapshot marks the static slots); left out, it is off, as before.
        this.mergeStatic = options.mergeStaticInstances ?? (!this.appPositions && !this.instanceSource);
        this.gpuMaxDepth = options.gpuMaxDepth ?? GPU_TREE_MAX_DEPTH;
        this.timestamps = options.timestamps ?? false;
        // GPU-only by default (pmndrs/bvh#8); holding refinements asks for the swap.
        this.refine = options.refine ?? options.holdRefinements === true;
        this.refinementHold = options.holdRefinements ? () => true : null;
        const workers = options.workers;
        if (workers && 'build' in workers) {
            this.pool = workers;
            this.ownsPool = false;
        } else {
            this.pool = createBvhWorkerPool({ idleTimeoutMs: SCENE_WORKER_IDLE_TIMEOUT_MS, ...(workers ?? {}) });
            this.ownsPool = true;
        }
        const wideFormat = isWideNodeFormat(options.nodeFormat) ? options.nodeFormat : null;
        if (options.gpuFirstTrees === false) {
            this.firstTrees = null;
            this.noGpuReason = 'GPU first trees are off (gpuFirstTrees: false)';
        } else if (options.firstTreeBuilder) {
            this.firstTrees = options.firstTreeBuilder;
            this.noGpuReason = null;
        } else if (GpuFirstTrees.isSupported(device)) {
            // Wide scenes: H-PLOC's trees are collapsed on the GPU (gpu-wide-collapse.ts); CWBVH's leaves are at most 3 triangles.
            this.firstTrees = new GpuFirstTrees(device, { label: this.label, triangleLeaves: options.triangleLeaves, ...(wideFormat === 'cwbvh8' ? { maxLeafPrimitives: 3 } : {}) });
            this.noGpuReason = null;
        } else {
            this.firstTrees = null;
            this.noGpuReason = 'the device has no subgroups, so there is no GPU builder (tinybvh is the fallback)';
        }
        this.triangleLeaves = options.triangleLeaves ?? 'records';
        if (this.triangleLeaves !== 'records' && this.triangleLeaves !== 'indexed') throw new RangeError(`triangleLeaves must be 'records' or 'indexed', got ${String(this.triangleLeaves)}`);
        this.positionLayout = options.positionLayout ?? 'vec4';
        const indexed = this.triangleLeaves === 'indexed';
        this.indexed = indexed;
        if (this.gpuTreeOutputs !== 'copy' && this.gpuTreeOutputs !== 'adopt') throw new RangeError(`gpuTreeOutputs must be 'copy' or 'adopt', got ${String(this.gpuTreeOutputs)}`);
        if (this.appPositions) {
            if (!indexed) throw new RangeError("SceneTrees: positionsBuffer needs triangleLeaves: 'indexed' (records carry their corners)");
            if (options.weld === true) throw new RangeError("SceneTrees: positionsBuffer can't weld (the trees must name the app's own vertices); leave weld out or false");
            if ((this.appPositions.usage & USAGE.STORAGE) === 0) throw new RangeError('SceneTrees: positionsBuffer needs STORAGE usage');
        }
        this.weld = options.weld ?? !this.appPositions;
        this.triangleBytes = indexed ? INDEXED_TRIANGLE_BYTES : TRIANGLE_BYTES;
        this.nodeFormat = options.nodeFormat ?? DEFAULT_NODE_FORMAT;
        this.wideFormat = wideFormat;
        if (this.nodeFormat !== 'f32' && this.nodeFormat !== 'quantized' && !wideFormat) throw new RangeError(`nodeFormat must be 'f32', 'quantized', 'bvh4' or 'cwbvh8', got ${String(this.nodeFormat)}`);
        // Wide scenes copy the GPU collapse's nodes out of its own buffer, so a batch's buffers are never the storage.
        if (wideFormat && this.gpuTreeOutputs === 'adopt') throw new RangeError(`SceneTrees: nodeFormat: '${wideFormat}' needs gpuTreeOutputs: 'copy' (the wide collapse writes its own nodes)`);
        // An adopted batch's nodes are the storage, so a quantized scene adopts only batches that wrote quantized nodes.
        this.quantizeOnEmit = this.nodeFormat === 'quantized' && (options.gpuQuantizeOnEmit ?? true);
        if (this.nodeFormat === 'quantized' && this.gpuTreeOutputs === 'adopt' && !this.quantizeOnEmit) {
            throw new RangeError("SceneTrees: gpuTreeOutputs: 'adopt' with quantized nodes needs gpuQuantizeOnEmit (an adopted batch's nodes are the storage); leave it out or true");
        }
        this.nodeBytes = wideFormat ? wideNodeBytes(wideFormat) : this.nodeFormat === 'quantized' ? QUANTIZED_NODE_BYTES : BVH_NODE_BYTES;
        const quantizeJobs = options.quantizeJobs ?? 'batched';
        if (quantizeJobs !== 'per-tree' && quantizeJobs !== 'batched') throw new RangeError(`quantizeJobs must be 'per-tree' or 'batched', got ${String(quantizeJobs)}`);
        this.batchQuantize = quantizeJobs === 'batched';
        this.trimWhenRefined = options.trimWhenRefined ?? this.gpuTreeOutputs === 'adopt';
        const deformingLayouts = options.deformingLayouts ?? 'compact';
        if (deformingLayouts !== 'full' && deformingLayouts !== 'compact') throw new RangeError(`deformingLayouts must be 'full' or 'compact', got ${String(deformingLayouts)}`);
        this.compactPoseLayouts = deformingLayouts === 'compact';
        const parents = options.parents ?? 'refit';
        if (parents !== 'always' && parents !== 'refit') throw new RangeError(`parents must be 'always' or 'refit', got ${String(parents)}`);
        this.parentsForRefitOnly = parents === 'refit';
        this.nodeLeading = this.nodeFormat === 'quantized' ? 1 : 0;
        this.nodes = new GrowableStorage(device, `${this.label} trace nodes`, this.nodeBytes, INITIAL_NODES);
        this.triangles = new GrowableStorage(device, `${this.label} trace triangles`, this.triangleBytes, indexed ? INITIAL_TRIANGLES * 3 : INITIAL_TRIANGLES);
        this.positions = indexed && !this.appPositions ? new GrowableStorage(device, `${this.label} trace positions`, positionStrideFloats(this.positionLayout) * 4, INITIAL_TRIANGLES) : null;
        this.topLevelPath = options.topLevel !== 'cpu' && GpuTopLevel.isSupported(device) ? 'gpu' : 'cpu';
        this.gpuTopLevel =
            this.topLevelPath === 'gpu'
                ? new GpuTopLevel(device, {
                      label: this.label,
                      buildIn: this.pool.usesWorkers ? 'worker' : 'main',
                      diagnostics: options.diagnostics,
                      warn: this.warn,
                      ...(this.instanceSource ? { instanceSource: this.mergeStatic ? this.sharedSnapshotSource(this.instanceSource) : this.instanceSource, mergedRecords: this.mergeStatic } : {}),
                  })
                : null;
        // An empty top level: the header says 0 nodes, so every ray misses.
        this.cpuTopLevel = this.createTopLevelBuffer(TOP_LEVEL_HEADER_BYTES);
        device.queue.writeBuffer(this.cpuTopLevel, 0, new Uint32Array(TOP_LEVEL_HEADER_WORDS));
        this.identity = new GpuMergedIdentity(device, this.label);
        const refitBoxes = options.refitBoxes ?? 'shared';
        if (refitBoxes !== 'per-mesh' && refitBoxes !== 'shared') throw new RangeError(`refitBoxes must be 'per-mesh' or 'shared', got ${String(refitBoxes)}`);
        // Wide scenes: the refit packs the wide nodes after the binary refit (gpu-wide-refit.ts).
        this.deforming = DeformingTrees.isSupported(device) ? new DeformingTrees(device, { label: this.label, refitBoxes, wideFormat }) : null;
    }

    /** Compiles the GPU builder, the top level and the merged-identity pass, all at once. */
    private async prepare(): Promise<void> {
        await Promise.all([this.prepareFirstTrees(), this.gpuTopLevel?.prepare(), this.firstTrees ? this.identity.prepare() : undefined, this.deforming?.prepare()]);
        this.prepared = true;
    }

    /** If the GPU builder fails to compile, meshes wait for tinybvh (the fallback always stays). */
    private async prepareFirstTrees(): Promise<void> {
        if (!this.firstTrees) return;
        try {
            await this.firstTrees.prepare();
            // A custom first-tree builder (tests) has no device to collapse on: wide scenes then wait for tinybvh.
            if (this.wideFormat) {
                if (!(this.firstTrees instanceof GpuFirstTrees)) throw new Error(`nodeFormat '${this.wideFormat}' collapses GPU first trees on the GPU, which needs the built-in H-PLOC builder`);
                this.wideCollapse = await GpuWideCollapse.create(this.device, { format: this.wideFormat, triangleLeaves: this.triangleLeaves, label: `${this.label} wide collapse` });
            }
            this.firstTreesReady = true;
        } catch (error) {
            this.firstTrees = null;
            this.noGpuReason = `the GPU builder could not be compiled: ${describe(error)}`;
            this.warn(`@pmndrs/bvh: ${this.noGpuReason}; mesh trees come from tinybvh only`);
        }
    }

    // -----------------------------------------------------------------------
    // What an app binds
    // -----------------------------------------------------------------------

    /**
     * The buffers `traceModuleWgsl` binds (`bvhTraceNodes`, `bvhTraceTriangles`,
     * `bvhTraceTopLevel`, and with `triangleLeaves: 'indexed'` the fourth,
     * `bvhTracePositions`; null for records).
     */
    get buffers(): { readonly nodes: GPUBuffer; readonly triangles: GPUBuffer; readonly topLevel: GPUBuffer; readonly positions: GPUBuffer | null } {
        return { nodes: this.nodes.buffer, triangles: this.triangles.buffer, topLevel: this.topLevelBuffer, positions: this.positions?.buffer ?? this.appPositions };
    }

    /**
     * Increments whenever one of {@link buffers} is replaced: make bind groups
     * again then. Usually in an update; with `gpuMaxBatchBytes` also between
     * updates, when a capped batch grows the buffers on its own (the old ones
     * stay valid until the next update).
     */
    get version(): number {
        return this.versionBase + this.nodes.version + this.triangles.version + (this.positions?.version ?? 0) + (this.gpuTopLevel?.version ?? 0);
    }

    /** The buffers as `TraceBatchKernel` takes them; the same object until {@link version} changes. */
    get traceBuffers(): TraceSceneBuffers {
        const version = this.version;
        if (this.traceBuffersCache?.version !== version) {
            const { nodes, triangles, topLevel, positions } = this.buffers;
            this.traceBuffersCache = {
                version,
                buffers: {
                    nodes,
                    triangles,
                    topLevel,
                    positions,
                    triangleLeaves: this.triangleLeaves,
                    positionLayout: this.positionLayout,
                    nodeFormat: this.nodeFormat,
                    byteLength: nodes.size + triangles.size + topLevel.size + (positions?.size ?? 0),
                    destroy: () => {},
                },
            };
        }
        return this.traceBuffersCache.buffers;
    }

    private get topLevelBuffer(): GPUBuffer {
        return this.gpuTopLevel ? this.gpuTopLevel.buffer : this.cpuTopLevel;
    }

    // -----------------------------------------------------------------------
    // Meshes and instances
    // -----------------------------------------------------------------------

    /**
     * Adds a mesh. Its trees are built from the next {@link update}. The
     * geometry is read then (and copied into the worker, unless
     * `transferGeometry`). Returns the mesh's handle. A mesh whose only
     * instance merges (`mergeStaticInstances`) keeps the arrays, by reference,
     * while it is merged away, and builds its own tree from them when that
     * instance leaves its group: don't change them until then, or set
     * `copyMergedGeometry` (the scene keeps a copy from the merge on).
     */
    addMesh(geometry: MeshGeometry, options: SceneMeshOptions = {}): number {
        this.checkLive();
        const triangleCount = countTriangles(geometry);
        checkTriangleFlags(geometry.triangleFlags, triangleCount, 'SceneTrees.addMesh');
        const materialCodes = triangleMaterialCodes(geometry.triangleMaterials, triangleCount, 'SceneTrees.addMesh');
        if (triangleCount === 0) throw new RangeError('SceneTrees.addMesh: the mesh has no triangles');
        const deforming = options.deforming !== undefined && options.deforming !== false;
        const vertices = this.appVerticesOf(geometry, options, deforming);
        if (options.handle !== undefined) this.checkChosenHandle(options.handle);
        // A drift rebuild reads the pose from the GPU: it gets the flags and materials from a buffer of its own.
        const flags = deforming && this.deforming && (geometry.triangleFlags || geometry.triangleMaterials) ? packedTriangleFlags(geometry, triangleCount, 'SceneTrees.addMesh') : null;
        let slot: number;
        if (options.handle === undefined) slot = this.meshSlots.take();
        else if (this.meshSlots.isFree(options.handle)) this.meshSlots.takeThis((slot = options.handle));
        // A merged group's mesh-table entry sits there: it moves to another free one, and the handle is the mesh's.
        else this.moveGroupTableSlot((slot = options.handle));
        const state = this.newMeshSlot(slot, -1, geometry, triangleCount, deforming, materialCodes);
        state.vertices = vertices;
        this.meshes.set(slot, state);
        const box = typeof options.deforming === 'object' ? options.deforming.bounds : state.bounds;
        if (state.deforming && this.deforming) this.deforming.meshAdded(slot, triangleCount, box, flags);
        // Shapes built before the mesh's tree is placed take its box from here (a deforming mesh's: the box every pose stays in).
        this.gpuTopLevel?.setMeshBounds(slot, state.deforming && this.deforming ? box : state.bounds);
        this.newMeshes.push(slot);
        return slot;
    }

    /** `SceneMeshOptions.handle`: a free handle whose mesh-table entry fits a storage binding. */
    private checkChosenHandle(handle: number): void {
        const limit = Math.floor(Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize) / (TOP_LEVEL_MESH_ENTRY_WORDS * 4));
        if (!Number.isInteger(handle) || handle < 0 || handle >= limit) throw new RangeError(`SceneTrees.addMesh: handle must be an integer from 0 to ${limit - 1} (the mesh table's binding), got ${handle}`);
        // A merged group's mesh-table entry gives way (moveGroupTableSlot); a mesh's handle doesn't.
        if (!this.meshSlots.isFree(handle) && !this.groupAtTableSlot(handle)) throw new RangeError(`SceneTrees.addMesh: handle ${handle} is in use`);
    }

    private groupAtTableSlot(tableSlot: number): MergedGroup | undefined {
        for (const group of this.groups.values()) if (group.tableSlot === tableSlot) return group;
        return undefined;
    }

    /**
     * A merged group's entry in the top level's mesh table moves from
     * `tableSlot` (which the caller takes as a mesh handle) to another free
     * slot: its tree and box are set there, and its record is written again,
     * all reaching the GPU at the next update (rays see the group throughout).
     */
    private moveGroupTableSlot(tableSlot: number): void {
        const group = this.groupAtTableSlot(tableSlot)!;
        group.tableSlot = this.meshSlots.take();
        const key = groupKey(group.id);
        const placed = this.placed.get(key);
        this.gpuTopLevel?.setMeshTree(tableSlot, null);
        this.gpuTopLevel?.setMeshBounds(group.tableSlot, placed?.bounds ?? this.meshes.get(key)!.bounds);
        if (placed) this.gpuTopLevel?.setMeshTree(group.tableSlot, placed);
        this.dirtyInstances.add(group.instanceSlot);
        this.cpuTopLevelStale = true;
    }

    /** With `positionsBuffer`: where the mesh's vertices are in it (checked against the buffer's size); else null, and `vertexBase` is refused. */
    private appVerticesOf(geometry: MeshGeometry, options: SceneMeshOptions, deforming: boolean): { offset: number; count: number } | null {
        const base = options.vertexBase;
        if (!this.appPositions) {
            if (base !== undefined) throw new RangeError('SceneTrees.addMesh: vertexBase needs the scene to have a positionsBuffer');
            return null;
        }
        if (deforming) throw new RangeError("SceneTrees.addMesh: a scene with a positionsBuffer can't take deforming meshes (their refit writes the pose into the scene's own positions)");
        if (base === undefined || !Number.isInteger(base) || base < 0) throw new RangeError(`SceneTrees.addMesh: with a positionsBuffer, vertexBase must be a non-negative integer, got ${String(base)}`);
        const count = geometry.positions.length / 3;
        const stride = positionStrideFloats(this.positionLayout) * 4;
        if ((base + count) * stride > this.appPositions.size) {
            throw new RangeError(`SceneTrees.addMesh: vertices ${base} to ${base + count - 1} don't fit the positionsBuffer (${this.appPositions.size} bytes, ${stride} per vertex)`);
        }
        return { offset: base, count: Math.max(1, count) };
    }

    /**
     * A deforming mesh's new pose: its moved vertices on the GPU (the mesh's
     * own indices and triangle order, `STORAGE` usage; `COPY_SRC` too for drift
     * rebuilds). The next update refits its tree from them, before anything
     * traces. Without subgroups the pose is skipped (counted in
     * `deformingCounts.posesSkipped`, with one warning) and rays see the pose
     * the tree was built in: give such devices the pose on the CPU with
     * {@link setPoseCpu} instead.
     */
    setPose(mesh: number, vertices: MeshRefitVertices): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.setPose: no mesh ${mesh}`);
        if (!state.deforming) throw new RangeError(`SceneTrees.setPose: mesh ${mesh} was not added as deforming`);
        if (!this.deforming) {
            this.posesSkipped++;
            if (!this.posesSkippedWarned) {
                this.posesSkippedWarned = true;
                this.warn(
                    '@pmndrs/bvh: SceneTrees.setPose was skipped: the device has no subgroups, so there is no GPU refit and the mesh is traced in the pose its tree was built in. ' +
                        'Give the pose on the CPU with SceneTrees.setPoseCpu(mesh, positions) instead (deformingCounts.posesSkipped counts the skipped poses).',
                );
            }
            return;
        }
        this.deforming.posed(mesh, vertices);
        // The latest pose wins: a CPU pose given before is not written again, and the top level gets the deform box back.
        if (state.cpuPose) {
            state.cpuPose.positions = null;
            this.pendingCpuPoses.delete(mesh);
            if (state.cpuPose.moved) {
                state.cpuPose.moved = false;
                const box = this.deforming.deformBox(mesh);
                if (box) this.moveTopLevelBox(mesh, box);
            }
        }
    }

    /**
     * A deforming mesh's new pose on the CPU: `positions` holds `x, y, z` per
     * vertex in the mesh's own numbering (as many vertices as the geometry it
     * was added with; its indices and triangle order are kept). The next
     * {@link update} refits the mesh's tree on the CPU (`refitLayoutToPose`),
     * writes its nodes (re-quantized with `nodeFormat: 'quantized'`) and its
     * corners (indexed: its vertices in the positions buffer) through the
     * update's encoder, and moves the mesh's top-level box to the posed
     * tree's root box. With or without subgroups: the path for devices
     * without them, where {@link setPose} is skipped, and for poses an app
     * computes on the CPU. A tree that arrives later (a swap, a rebuild) gets
     * the latest pose too. It costs a pass over the triangles and an upload
     * of the mesh's nodes and triangles per pose, so it suits small meshes or
     * a few poses a second. `positions` is read at the update; it must not
     * change before then. With subgroups a later {@link setPose} replaces it;
     * without them `setPose` is skipped, so this pose (or a later `setPoseCpu`) stays.
     */
    setPoseCpu(mesh: number, positions: Float32Array): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.setPoseCpu: no mesh ${mesh}`);
        if (!state.deforming || !state.cpuPose) throw new RangeError(`SceneTrees.setPoseCpu: mesh ${mesh} was not added as deforming`);
        if (positions.length !== state.cpuPose.vertexCount * 3) {
            throw new RangeError(`SceneTrees.setPoseCpu: mesh ${mesh} has ${state.cpuPose.vertexCount} vertices, the pose ${positions.length / 3}`);
        }
        state.cpuPose.positions = positions;
        this.pendingCpuPoses.add(mesh);
        // The latest pose wins: a GPU pose given before is not refit again.
        this.deforming?.unposed(mesh);
    }

    /**
     * A deforming mesh's new deform box: the box (`[minX, minY, minZ, maxX,
     * maxY, maxZ]`, object space) every pose from now on stays in, which the
     * top level holds for its instances. For poses that leave the box given at
     * {@link addMesh} (a skinned character walking: `@pmndrs/bvh/three`'s sync
     * sets it from the skeleton each update). Every instance of the mesh is
     * refit into the top level at the next {@link update}. Without subgroups
     * (poses are skipped) it does nothing.
     */
    setDeformBounds(mesh: number, bounds: ArrayLike<number>): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.setDeformBounds: no mesh ${mesh}`);
        if (!state.deforming) throw new RangeError(`SceneTrees.setDeformBounds: mesh ${mesh} was not added as deforming`);
        for (let k = 0; k < 3; k++) {
            if (!(bounds[k] <= bounds[k + 3])) throw new RangeError(`SceneTrees.setDeformBounds: [${Array.from(bounds).join(', ')}] is not a box`);
        }
        if (!this.deforming?.setDeformBox(mesh, bounds)) return;
        this.moveTopLevelBox(mesh, bounds);
    }

    /** Deforming meshes' refits, drift rebuilds, poses skipped without subgroups, and CPU poses written ({@link setPoseCpu}). */
    get deformingCounts(): DeformingTreeCounts & { readonly posesSkipped: number; readonly cpuPoses: number } {
        return { ...(this.deforming?.counts ?? { refitting: 0, refits: 0, driftRebuilds: 0 }), posesSkipped: this.posesSkipped, cpuPoses: this.cpuPoses };
    }

    /** A deforming mesh's latest refit cost over its built tree's (NaN before a sample, or without subgroups). */
    driftRatio(mesh: number): number {
        return this.deforming?.driftRatio(mesh) ?? NaN;
    }

    private newMeshSlot(slot: number, group: number, geometry: MeshGeometry, triangleCount: number, deforming = false, materialCodes: Uint16Array | null = null): MeshSlot {
        const previous = this.retiredGenerations.get(slot) ?? 0;
        // Indexed: the exact-bit weld (no coordinate moves). A deforming mesh's pose is copied vertex for vertex, so it stays unwelded.
        let welded = this.triangleLeaves === 'indexed' && this.weld && !deforming ? weldPositions(geometry) : geometry;
        // A merged group's welded copy gets flags of its own: the weld keeps the input's flags array, and the copy may move
        // into a worker while the group's version (which a regroup slices) keeps its own.
        if (group >= 0 && welded !== geometry && welded.triangleFlags) welded = { ...welded, triangleFlags: welded.triangleFlags.slice() };
        return {
            slot,
            deforming,
            generation: previous + 1,
            group,
            merge: null,
            geometry: welded,
            weldedArrays: welded !== geometry,
            vertices: null,
            triangleCount,
            bounds: geometryBounds(geometry.positions),
            materialCodes: this.triangleLeaves === 'indexed' ? materialCodes : null,
            cpuPose: deforming ? { indices: geometry.indices ? geometry.indices.slice() : null, vertexCount: geometry.positions.length / 3, layout: null, wide: null, wideMap: null, positions: null, moved: false } : null,
            gpu: 'none',
            tinybvh: 'none',
            fallbackReason: null,
            mergedInto: null,
            users: 0,
            startedAt: 0,
            abort: null,
            ownTree: false,
        };
    }

    /** Generations of removed slots, so a reused slot never takes a late tree of its old mesh. */
    private readonly retiredGenerations = new Map<number, number>();

    /** Removes a mesh no instance uses. Its tree's range is freed; a build still running is cancelled or ignored. */
    removeMesh(mesh: number): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.removeMesh: no mesh ${mesh}`);
        if (state.users > 0) throw new RangeError(`SceneTrees.removeMesh: mesh ${mesh} is still used by ${state.users} instance(s)`);
        state.abort?.abort();
        // Its ranges are freed at the next update: a capped batch stored between updates must not reuse them while a frame recorded before may still trace them.
        const tree = this.placed.get(mesh);
        if (tree) {
            this.releaseAtUpdate.push(tree);
            this.forgetTree(mesh);
        }
        if (state.vertices && this.positions) this.releasePositionsAtUpdate.push(state.vertices);
        // A reshaped mesh's older positions, which its placed tree read (replaceMesh).
        for (const range of this.olderPositions.get(mesh) ?? []) this.releasePositionsAtUpdate.push(range);
        this.olderPositions.delete(mesh);
        this.deforming?.meshRemoved(mesh);
        this.pendingCpuPoses.delete(mesh);
        this.meshes.delete(mesh);
        this.newMeshes = this.newMeshes.filter((slot) => slot !== mesh);
        this.retiredGenerations.set(mesh, state.generation);
        // A later mesh on this handle must not lend its shapes this one's box.
        this.gpuTopLevel?.setMeshBounds(mesh, EMPTY_MESH_BOUNDS);
        this.meshSlots.give(mesh);
        this.cpuTopLevelStale = true;
        this.reconcileReserve();
        this.notifyWaiters();
    }

    /**
     * Gives an existing mesh new geometry (another shape, another triangle
     * count), as `addMesh` gives a new one: its builds start at the next
     * {@link update}, GPU first, then tinybvh's, and are reported to `onBuild`
     * as any mesh's. The mesh keeps its handle and its instances, which are
     * untouched: rays keep seeing its current tree until the new geometry's
     * first tree is placed, and then see the new one in the same update.
     * Only the mesh's range and its top-level mesh entry change, so no new
     * top-level shape is built. `onTree` reports that tree with
     * `reshaped: true` (and `replaced`, the old geometry's tree), and
     * `onTrianglesWritten` names its records as any placement's. `whenBuilt`
     * and `building` wait for it, as for a new mesh's first tree.
     *
     * A tree of the old geometry that arrives later (a GPU batch, a tinybvh
     * build, an app's tree from {@link placeTree}) is dropped. Its tinybvh
     * build is cancelled. A mesh reshaped again before its new tree is
     * placed keeps only its newest geometry waiting: an older one's builds
     * are cancelled or ignored.
     *
     * `options.deforming` left out keeps the mesh's kind (a deforming mesh's
     * deform box becomes the new geometry's box); given, it says whether the
     * new geometry deforms, as in `addMesh`, so a mesh can start or stop
     * deforming. The old geometry's refit stops at once: its tree keeps the
     * pose it was last refit to, and its top-level box, until the new tree
     * replaces it. A deforming new geometry's refit takes the new tree's shape
     * when it is placed: poses given from now on are the new geometry's
     * ({@link setPose}, {@link setPoseCpu}) and wait for it. With `positionsBuffer`, `vertexBase`
     * is required, as in `addMesh`: rays read the old tree's vertices at the
     * old base until the new tree is placed, so give the new vertices
     * elsewhere, or keep the old ones until `onTree` says it is in.
     *
     * A mesh merged away into a static group (only its merged instance used
     * it) can be reshaped too: its merged instance leaves the group, as when
     * it moves ({@link setTransform}), and rays see it merged, with its old
     * geometry, until the update that places both the group's tree without it
     * and the mesh's first tree of the new geometry. Reshaped before the
     * first update, a mesh merges with its new geometry. Throws a RangeError
     * for geometry `addMesh` would refuse. The geometry is read at the next
     * update, as `addMesh`'s is.
     */
    replaceMesh(mesh: number, geometry: MeshGeometry, options: SceneMeshOptions = {}): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        const where = 'SceneTrees.replaceMesh';
        if (!state || state.group >= 0) throw new RangeError(`${where}: no mesh ${mesh}`);
        const triangleCount = countTriangles(geometry);
        checkTriangleFlags(geometry.triangleFlags, triangleCount, where);
        const materialCodes = triangleMaterialCodes(geometry.triangleMaterials, triangleCount, where);
        if (triangleCount === 0) throw new RangeError(`${where}: the mesh has no triangles`);
        // Left out, the mesh keeps its kind; given, the new geometry deforms or not (gi's updateMesh can switch it).
        const asked = options.deforming;
        const deforming = asked === undefined ? state.deforming : asked !== false;
        const vertices = this.appVerticesOf(geometry, options, deforming);
        const flags = deforming && this.deforming && (geometry.triangleFlags || geometry.triangleMaterials) ? packedTriangleFlags(geometry, triangleCount, where) : null;

        // Checked: from here on nothing throws. The mesh's merged instances leave their groups (their triangles there are the old
        // geometry's), whether the mesh is still merged away or got a tree of its own again for another instance.
        for (const member of [...this.members.values()]) if (member.mesh === mesh) this.leave(member, 'changed');
        state.mergedInto = null;
        // The old version's builds are cancelled, or dropped by their generation when they come.
        state.abort?.abort();
        this.retirePositions(state);
        const next = this.newMeshSlot(mesh, -1, geometry, triangleCount, deforming, materialCodes);
        next.generation = state.generation + 1;
        next.users = state.users;
        next.vertices = vertices;
        this.meshes.set(mesh, next);
        if (this.deforming) {
            // The old geometry's refit goes now: its tree keeps the pose it was last refit to (and its top-level box) until
            // the new tree replaces it. The new geometry's refit, if it deforms, has no tree until then (treePlaced).
            if (state.deforming) this.deforming.meshRemoved(mesh);
            if (deforming) this.deforming.meshAdded(mesh, triangleCount, typeof asked === 'object' ? asked.bounds : next.bounds, flags);
        }
        this.pendingCpuPoses.delete(mesh);
        // Top-level shapes built from now on take the union of the box of the tree rays see (the old geometry's, until the
        // new tree replaces it) and the new geometry's: right while the old tree is traced, and not too small once the
        // new one lands. The refit's box (the mesh table) stays the placed tree's; placing the new tree sets both to its own.
        const newBox = deforming && this.deforming ? (typeof asked === 'object' ? asked.bounds : next.bounds) : next.bounds;
        const traced = this.placed.get(mesh)?.bounds;
        this.gpuTopLevel?.setMeshBounds(mesh, traced ? Array.from({ length: 6 }, (_, k) => (k < 3 ? Math.min(traced[k], newBox[k]) : Math.max(traced[k], newBox[k]))) : newBox);
        if (!this.newMeshes.includes(mesh)) this.newMeshes.push(mesh);
        this.reconcileReserve();
    }

    /**
     * Indexed, the scene's own positions: a reshaped mesh's old version's
     * range. Kept while its placed tree reads it (freed once the new
     * version's tree is placed), else freed at the next update.
     */
    private retirePositions(state: MeshSlot): void {
        if (!this.positions || !state.vertices) return;
        if (this.placed.get(state.slot)?.generation === state.generation) {
            const older = this.olderPositions.get(state.slot) ?? [];
            older.push(state.vertices);
            this.olderPositions.set(state.slot, older);
        } else {
            this.releasePositionsAtUpdate.push(state.vertices);
        }
    }

    /**
     * Adds an instance of a mesh. It becomes visible to rays once its mesh has
     * a tree and (GPU top level) a shape holds it. A mesh merged away into a
     * static group (only its merged instance used it) gets a tree of its own
     * again, built from the next update, for this instance; the merged one
     * stays merged.
     */
    addInstance(descriptor: SceneInstanceDescriptor): number {
        this.checkLive();
        this.checkOwnInstances('addInstance');
        const mesh = this.meshes.get(descriptor.mesh);
        if (!mesh || mesh.group >= 0) throw new RangeError(`SceneTrees.addInstance: no mesh ${descriptor.mesh}`);
        const slot = this.instanceSlots.take();
        const mask = checkInstanceMask(descriptor.mask, descriptor.instanceIndex ?? slot);
        checkMaterial(descriptor.material);
        this.unmergeAway(descriptor.mesh);
        this.instances.set(slot, {
            slot,
            mesh: descriptor.mesh,
            objectToWorld: Float64Array.from({ length: 16 }, (_, k) => descriptor.objectToWorld[k]),
            instanceIndex: descriptor.instanceIndex ?? slot,
            visible: descriptor.visible !== false,
            contributesToGi: descriptor.contributesToGi !== false,
            mask,
            material: descriptor.material ?? null,
            static: descriptor.static === true,
        });
        mesh.users++;
        if (mesh.users === 1) this.deepestMeshStale = true;
        this.dirtyInstances.add(slot);
        this.cpuTopLevelStale = true;
        return slot;
    }

    /**
     * Moves an instance. A merged static instance leaves its group (see
     * {@link SceneInstanceStatus.leaving}): rays see it where it merged until
     * the update that places its group's tree without it, and from that
     * update on as an ordinary instance, at its latest transform.
     */
    setTransform(instance: number, objectToWorld: Mat4): void {
        const state = this.instanceState(instance, 'setTransform');
        const member = this.members.get(instance);
        if (member) this.leave(member, 'changed');
        for (let k = 0; k < 16; k++) state.objectToWorld[k] = objectToWorld[k];
        this.dirtyInstances.add(instance);
        this.cpuTopLevelStale = true;
    }

    /**
     * Hides, shows, re-masks or re-materials an instance. A merged static
     * instance whose state this changes leaves its group, as with
     * {@link setTransform}.
     */
    setInstance(instance: number, change: SceneInstanceChange): void {
        const state = this.instanceState(instance, 'setInstance');
        const mask = change.mask === undefined ? state.mask : checkInstanceMask(change.mask, state.instanceIndex);
        const visible = change.visible ?? state.visible;
        const contributesToGi = change.contributesToGi ?? state.contributesToGi;
        if (change.material !== undefined && change.material !== null) checkMaterial(change.material);
        const material = change.material === undefined ? state.material : change.material;
        // Its visibility, mask and material are baked into its group's triangles and record: a change takes it out.
        const member = this.members.get(instance);
        if (member && (mask !== state.mask || visible !== state.visible || contributesToGi !== state.contributesToGi || material !== state.material)) this.leave(member, 'changed');
        state.material = material;
        state.mask = mask;
        state.visible = visible;
        state.contributesToGi = contributesToGi;
        this.dirtyInstances.add(instance);
        this.cpuTopLevelStale = true;
    }

    /**
     * Removes an instance. A merged static instance leaves its group: rays
     * see it where it merged until the update that places its group's tree
     * without it, and its handle is free again from then on.
     */
    removeInstance(instance: number): void {
        const state = this.instanceState(instance, 'removeInstance');
        const member = this.members.get(instance);
        if (member) this.leave(member, 'removed');
        this.instances.delete(instance);
        const mesh = this.meshes.get(state.mesh);
        if (mesh) {
            mesh.users--;
            if (mesh.users === 0) this.deepestMeshStale = true;
        }
        this.dirtyInstances.add(instance);
        this.cpuTopLevelStale = true;
        this.notifyWaiters();
    }

    private instanceState(instance: number, where: string): InstanceSlot {
        this.checkLive();
        this.checkOwnInstances(where);
        const state = this.instances.get(instance);
        if (!state) throw new RangeError(`SceneTrees.${where}: no instance ${instance}`);
        return state;
    }

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------

    /** True while a mesh with instances waits for its first tree, or (GPU top level) a shape is being built. */
    get building(): boolean {
        return this.meshesWaitingForFirstTree() > 0 || this.newMeshes.length > 0 || (this.gpuTopLevel?.building ?? false);
    }

    /** True while tinybvh trees are still being built (each replaces a GPU tree, or is a mesh's first). */
    get refining(): boolean {
        return this.pendingTinybvh > 0 || this.arrived.some((tree) => tree.source === 'tinybvh');
    }

    /** Whether first trees come from the GPU, and if not, why. */
    get gpuFirstTrees(): { readonly enabled: boolean; readonly reason: string | null } {
        return { enabled: this.firstTrees !== null, reason: this.firstTrees ? null : this.noGpuReason };
    }

    /** Whether tinybvh builds run in workers. */
    get usesWorkers(): boolean {
        return this.pool.usesWorkers;
    }

    get counts(): SceneTreeCounts {
        let onGpuTrees = 0;
        let onTinybvhTrees = 0;
        let onAppTrees = 0;
        for (const tree of this.placed.values()) {
            if (tree.app) onAppTrees++;
            else if (tree.source === 'gpu') onGpuTrees++;
            else onTinybvhTrees++;
        }
        let meshes = 0;
        for (const mesh of this.meshes.values()) if (mesh.group < 0) meshes++;
        return {
            meshes,
            instances: this.instances.size,
            mergedGroups: this.groups.size,
            mergedInstances: this.members.size,
            unmerged: this.unmerged,
            regroups: this.regroups,
            groupsCombined: this.combined,
            regroupsFailed: this.regroupsFailed,
            onGpuTrees,
            onTinybvhTrees,
            onAppTrees,
            waitingForFirstTree: this.meshesWaitingForFirstTree(),
            tinybvhBuilding: this.pendingTinybvh,
            gpuTreesBuilt: this.gpuTreesBuilt,
            gpuTreesRefused: this.gpuTreesRefused,
            swaps: this.swaps,
            lastGpuBuildMs: this.lastGpuBuildMs,
            gpuBatches: this.gpuBatches,
            gpuBuildMs: this.gpuBuildMs,
            gpuBuildTimestampMs: this.gpuBuildTimestampMs,
        };
    }

    get timeline(): SceneTreesTimeline {
        const since = (at: number | null) => (at === null || this.loadStartedAt === null ? null : at - this.loadStartedAt);
        return { firstTreesMs: since(this.firstTreesAt), tinybvhTreesMs: since(this.tinybvhTreesAt) };
    }

    /** A mesh's tree: which builder made it, why not the GPU, where it is. */
    meshStatus(mesh: number): SceneMeshStatus {
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.meshStatus: no mesh ${mesh}`);
        return this.statusOf(state);
    }

    /**
     * An instance's merge state: `mergedInto` is the static group rays see it
     * through, or null; `leaving` says it leaves that group at the group's
     * next tree. With an instance source, `instance` is a source slot (any
     * slot: one the scene never merged is null).
     */
    instanceStatus(instance: number): SceneInstanceStatus {
        const member = this.members.get(instance);
        // A removed instance still in its group (leaving) is known until its group's switch.
        if (!this.instanceSource && !this.instances.has(instance) && !member) throw new RangeError(`SceneTrees.instanceStatus: no instance ${instance}`);
        return { mergedInto: member ? member.group : null, leaving: member?.leaving ?? null };
    }

    /** The merged groups' numbers ({@link groupStatus}, `SceneTreeEvent.group`), oldest first. */
    get mergedGroups(): readonly number[] {
        return [...this.groups.keys()];
    }

    /**
     * A merged group's tree, by group number ({@link mergedGroups}). Numbers
     * are never reused, so they have gaps once groups are combined or go: the
     * first update's are 0 to `counts.mergedGroups - 1` until then.
     * `nextVersionFailed`: its next version got no tree in either attempt, so
     * rays see the group as it was (its leaving instances where they merged)
     * until another of its instances leaves.
     */
    groupStatus(group: number): SceneMeshStatus & { readonly sourceInstances: readonly number[]; readonly nextVersionFailed: boolean } {
        const entry = this.groups.get(group);
        if (!entry) throw new RangeError(`SceneTrees.groupStatus: no merged group ${group}`);
        const state = this.meshes.get(groupKey(group))!;
        const version = entry.placed ?? state.merge!;
        const nextVersionFailed = entry.attempts >= MAX_REGROUP_ATTEMPTS && this.versionFailed(entry, state);
        return { ...this.statusOf(state), sourceInstances: version.merge.sources.map((source) => source.instanceIndex), nextVersionFailed };
    }

    private statusOf(state: MeshSlot): SceneMeshStatus {
        const tree = this.placed.get(state.slot);
        return {
            builtBy: tree ? builtBy(tree) : null,
            fallbackReason: state.fallbackReason,
            mergedInto: state.mergedInto,
            placement: tree ? { nodeOffset: tree.nodeOffset, nodeCount: tree.nodeCount, triangleOffset: tree.triangleOffset, triangleCount: tree.triangleCount } : null,
            maxDepth: tree?.maxDepth ?? 0,
            deforming: state.deforming,
        };
    }

    get memory(): SceneTreesMemory {
        const nodes = this.nodes.byteLength;
        const triangles = this.triangles.byteLength;
        const topLevel = this.gpuTopLevel ? this.gpuTopLevel.memoryBytes : this.cpuTopLevel.size;
        const meshRefits = this.deforming?.memoryBytes ?? 0;
        const positions = this.positions?.byteLength ?? 0;
        let gpuBuildOutputs = 0;
        for (const outputs of this.liveOutputs) gpuBuildOutputs += outputs.bytes;
        const retired = this.nodes.retiredByteLength + this.triangles.retiredByteLength + (this.positions?.retiredByteLength ?? 0) + this.retiredTopLevel.reduce((sum, buffer) => sum + buffer.size, 0) + this.identity.pendingBytes;
        const resident = nodes + triangles + topLevel + positions + meshRefits;
        let gpuBuilding = 0;
        for (const builds of this.buildsRunning) gpuBuilding += builds.buildingBytes;
        const transient = gpuBuildOutputs + gpuBuilding + retired;
        const total = resident + transient;
        if (total > this.peakBytes) this.peakBytes = total;
        const reservedNodes = this.reserve.nodes.units * this.nodeBytes;
        const reservedTriangles = this.reserve.triangles.units * this.triangleBytes;
        return {
            nodes,
            nodesInUse: this.nodes.usedBytes - reservedNodes,
            triangles,
            trianglesInUse: this.triangles.usedBytes - reservedTriangles,
            topLevel,
            positions,
            meshRefits,
            gpuBuildOutputs,
            gpuBuilding,
            reserved: reservedNodes + reservedTriangles,
            retired,
            resident,
            transient,
            total,
            peak: this.peakBytes,
        };
    }

    private samplePeak(): void {
        void this.memory;
    }

    /**
     * Resolves once every mesh with instances has its first tree (or none is
     * coming) and no top-level shape is building. They reach the GPU at the
     * next {@link update}.
     *
     * **Builds start in {@link update}, not in `addMesh`.** A mesh added since
     * the last update counts as waiting, so awaiting this with no update to
     * come never resolves. Call `update` once after adding meshes (and keep
     * calling it once per frame), then await:
     *
     *     frame();                  // update(encoder) + submit: starts the builds
     *     await trees.whenBuilt();  // every mesh with instances has a tree
     *     frame();                  // places them
     *
     * After that one update it needs no more, with `gpuMaxBatchBytes` too (its
     * batches go on between updates). Only when a capped batch has to wait for
     * an update (see the file comment) do the meshes behind it count once
     * tinybvh's tree is in. A frame loop that is already running needs nothing
     * extra: its next update starts the builds.
     */
    async whenBuilt(): Promise<void> {
        if (this.meshesWaitingForFirstTree() > 0 || this.newMeshes.length > 0 || this.regroupsToStart()) await new Promise<void>((resolve) => this.builtWaiters.push(resolve));
        await this.gpuTopLevel?.whenIdle();
    }

    /** Resolves once every tinybvh build has finished (held trees still wait for {@link releaseRefinements}). Like {@link whenBuilt}, it needs an {@link update} after `addMesh` to start them. */
    async whenRefined(): Promise<void> {
        if (this.pendingTinybvh > 0 || this.newMeshes.length > 0) await new Promise<void>((resolve) => this.refinedWaiters.push(resolve));
        await this.whenBuilt();
    }

    /**
     * Lets tinybvh trees held by `holdRefinements` replace GPU trees from the
     * next update: all of them, or only the meshes `which` accepts (by mesh
     * handle; merged groups by `-1 - group`).
     */
    /** Turns `holdRefinements` on or off from now on (off releases every held tree at the next update). */
    setHoldRefinements(hold: boolean): void {
        this.refinementHold = hold ? () => true : null;
    }

    releaseRefinements(which?: (mesh: number) => boolean): void {
        const held = this.refinementHold;
        if (!held) return;
        if (!which) {
            this.refinementHold = null;
            return;
        }
        const key = (slot: number) => {
            const group = this.meshes.get(slot)?.group ?? -1;
            return group >= 0 ? -1 - group : slot;
        };
        this.refinementHold = (slot) => held(slot) && !which(key(slot));
    }

    /**
     * Rebuilds a deforming mesh's tree now, with the GPU builder (H-PLOC),
     * from its latest GPU pose ({@link setPose}), rather than waiting for the
     * drift rule: the next update starts it (one rebuild per update, so
     * several asked at once go one after another), and the update after its
     * batch comes back places it (as a drift rebuild is: `onBuild` events with
     * `rebuild: true`, `deformingCounts.driftRebuilds` counts it). Returns
     * false, and does nothing, when there is nothing to rebuild from: no GPU
     * builder (no subgroups), no GPU pose yet, or no tree placed yet; true
     * when it is asked (again, while it is asked or building, too).
     */
    rebuild(mesh: number): boolean {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.rebuild: no mesh ${mesh}`);
        if (!state.deforming) throw new RangeError(`SceneTrees.rebuild: mesh ${mesh} was not added as deforming (only a deforming mesh's tree changes with its pose)`);
        if (!this.deforming || !this.firstTreesReady || !this.firstTrees) return false;
        return this.deforming.requestRebuild(mesh);
    }

    private checkAppTree(state: MeshSlot, layout: GpuLayoutMeshBvh, where: string): void {
        if (this.wideFormat) throw new RangeError(`${where}: the experimental ${this.wideFormat} scenes take only the trees they build and collapse themselves`);
        if (layout.triangleCount !== state.triangleCount) throw new RangeError(`${where}: the tree has ${layout.triangleCount} triangles, the mesh ${state.triangleCount}`);
        const leaves = layout.triangleLeaves ?? 'records';
        if (leaves !== this.triangleLeaves) throw new RangeError(`${where}: the tree has ${leaves} triangles, the scene holds ${this.triangleLeaves}`);
        const nodes = layout.nodeFormat ?? 'f32';
        if (nodes === 'quantized' && this.nodeFormat === 'f32') throw new RangeError(`${where}: a quantized tree needs a quantized scene (this one is f32)`);
        if (nodes === 'quantized' && state.deforming) throw new RangeError(`${where}: a deforming mesh needs an f32 tree (its refit keeps an f32 copy)`);
        if (this.triangleLeaves === 'indexed' && this.weld && !state.deforming) {
            throw new RangeError(`${where}: this indexed scene welds each mesh's vertices, which an app's indexed tree doesn't know; make the scene with weld: false`);
        }
        if (layout.maxDepth > this.gpuMaxDepth) throw new RangeError(`${where}: the tree is ${layout.maxDepth} levels deep, more than gpuMaxDepth (${this.gpuMaxDepth})`);
    }

    /**
     * Places a tree the app built itself (a worker's own GPU device, a file,
     * any builder writing the GPU layout) as the mesh's tree from the next
     * update, in place of whatever it has. It is final, as tinybvh's tree is:
     * a GPU tree or tinybvh's that comes later for the mesh is dropped, a
     * tinybvh build still running is cancelled, and (given before the first
     * update that brings the mesh) no builds start for it at all. A deforming
     * mesh's drift rebuilds still replace it. `onTree` reports it with
     * `builtBy: 'app'`, as do `meshStatus` and `counts.onAppTrees`.
     *
     * The layout must be the mesh's (built from the geometry given to
     * {@link addMesh}, with its triangle flags and materials) in the scene's
     * triangle format; `f32` nodes are quantized here for a quantized scene,
     * and a quantized tree needs a quantized scene. A deforming mesh needs an
     * `f32` tree (its refit works on one). An indexed scene welds each mesh's
     * vertices unless `weld: false` (or the mesh deforms), and an indexed tree
     * built on the mesh's own vertices doesn't name the welded ones: such a
     * scene refuses it. Throws a RangeError for these and for a tree deeper
     * than `gpuMaxDepth`. The layout's arrays are read at the update; keep them
     * unchanged until then.
     *
     * A baked file is `placeTree(mesh, deserializeLayout(bytes, { geometry }))`
     * with the geometry given to `addMesh`: `deserializeLayout` refuses a file
     * baked from other geometry when it was written with its own
     * (`serializeLayout(layout, { geometry })`).
     */
    placeTree(mesh: number, layout: GpuLayoutMeshBvh): void {
        this.checkLive();
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) throw new RangeError(`SceneTrees.placeTree: no mesh ${mesh}`);
        if (state.mergedInto !== null) throw new RangeError(`SceneTrees.placeTree: mesh ${mesh} was merged away into static group ${state.mergedInto}; it has no tree of its own`);
        const where = `SceneTrees.placeTree (mesh ${mesh})`;
        this.checkAppTree(state, layout, where);
        // Builds not started yet never start; a tinybvh build running is cancelled (its tree would only replace this one).
        if (this.newMeshes.includes(mesh)) state.ownTree = true;
        state.abort?.abort();
        // Any other CPU-written tree still waiting for the mesh (a held refinement, an earlier placeTree) goes: this one is newer.
        this.arrived = this.arrived.filter((tree) => tree.source !== 'tinybvh' || tree.slot !== mesh);
        this.arrived.push({ source: 'tinybvh', slot: mesh, generation: state.generation, bvh: layout as MeshBvh, app: true });
        this.notifyWaiters();
    }

    /**
     * Trees for the static groups the first update will merge, in the order
     * it makes them: the order of `mergeStaticGeometry`'s groups over this
     * scene's meshes and static instances (in the order they were added), as
     * `buildMovableScene` bakes them. Given before the first update, each
     * group takes its tree as a mesh takes one from {@link placeTree}: no
     * build starts for it, and `groupStatus(g).builtBy` is `'app'`.
     *
     * The groups are only known at the first update. If they don't match the
     * trees there (another number of groups, or a group whose world-space
     * geometry hashes differently: other meshes, transforms or static
     * instances than the bake's), the trees are dropped, the groups are built
     * as usual, and `warn` says why. The format checks are {@link placeTree}'s,
     * made here (a RangeError): the scene's triangle format, quantized trees
     * only in a quantized scene, no weld in an indexed scene, a depth within
     * `gpuMaxDepth`.
     *
     * Returns false, and keeps nothing, when there are no first-update groups
     * to give trees to: `mergeStaticInstances: false`, or the first update is
     * past (static instances added from then on merge into new groups, which
     * build their own trees).
     */
    placeMergedTrees(trees: readonly SceneMergedTree[]): boolean {
        this.checkLive();
        const where = 'SceneTrees.placeMergedTrees';
        if (this.updates > 0 || !this.mergeStatic) return false;
        if (this.wideFormat && trees.length > 0) throw new RangeError(`${where}: the experimental ${this.wideFormat} scenes take only the trees they build and collapse themselves`);
        trees.forEach(({ tree }, group) => {
            const leaves = tree.triangleLeaves ?? 'records';
            if (leaves !== this.triangleLeaves) throw new RangeError(`${where}: group ${group}'s tree has ${leaves} triangles, the scene holds ${this.triangleLeaves}`);
            if ((tree.nodeFormat ?? 'f32') === 'quantized' && this.nodeFormat === 'f32') throw new RangeError(`${where}: group ${group}'s tree is quantized, and this scene is f32`);
            if (this.indexed && this.weld) throw new RangeError(`${where}: this indexed scene welds each group's vertices, which a baked indexed tree doesn't know; make the scene with weld: false`);
            if (tree.maxDepth > this.gpuMaxDepth) throw new RangeError(`${where}: group ${group}'s tree is ${tree.maxDepth} levels deep, more than gpuMaxDepth (${this.gpuMaxDepth})`);
        });
        this.mergedTreesToPlace = trees.length > 0 ? [...trees] : null;
        return true;
    }

    /** The first update, after the merge: the trees placeMergedTrees gave become the groups' trees, if they are the groups'. */
    private placeMergedTreesNow(): void {
        const trees = this.mergedTreesToPlace;
        this.mergedTreesToPlace = null;
        if (!trees) return;
        const groups = this.firstGroups.map((id) => ({ id, group: this.meshes.get(groupKey(id))!.merge!.merge }));
        const mismatch = (): string | null => {
            if (trees.length !== groups.length) return `${trees.length} trees for ${groups.length} merged groups`;
            for (const [index, { group }] of groups.entries()) {
                const { tree, geometryHash } = trees[index];
                const triangles = group.sourceInstances.length;
                if (tree.triangleCount !== triangles) return `group ${index} has ${triangles} triangles, its tree ${tree.triangleCount}`;
                const hash = meshGeometryHash(group.geometry);
                if (hash[0] !== geometryHash[0] || hash[1] !== geometryHash[1]) {
                    return `group ${index}'s world-space geometry is not the one its tree was baked from (other meshes, transforms or static instances)`;
                }
            }
            return null;
        };
        const reason = mismatch();
        if (reason !== null) {
            this.warn(`SceneTrees.placeMergedTrees: the trees don't match the static groups the first update merged (${reason}); building the groups instead`);
            return;
        }
        groups.forEach(({ id }, index) => {
            const state = this.meshes.get(groupKey(id))!;
            this.queueGroupTree(state, trees[index].tree);
        });
    }

    private queueGroupTree(state: MeshSlot, tree: GpuLayoutMeshBvh): void {
        // Placement writes the source identities into the records. Leave the app's tree untouched.
        const bvh = (this.indexed ? tree : { ...tree, triangles: tree.triangles.slice(0) }) as MeshBvh;
        this.arrived.push({ source: 'tinybvh', slot: state.slot, generation: state.generation, bvh, app: true });
        state.ownTree = true;
    }

    // -----------------------------------------------------------------------
    // The frame
    // -----------------------------------------------------------------------

    /**
     * Brings the buffers up to date: starts builds for meshes added since the
     * last update, places trees that arrived (writes, and copies recorded in
     * `encoder`), and brings the top level up to date. Call once per frame
     * before anything traces; the caller submits `encoder`, **before the next
     * update** (the next update frees what this frame's commands still read,
     * and a capped batch stored between updates relies on it: see the file
     * comment).
     *
     * **When it throws, it throws at the end**, after recording the whole
     * update on the trees that are placed: CPU poses, mesh refits,
     * `onTrianglesWritten`, the top level (moves gathered, removed meshes'
     * entries gone). The error is the first of:
     *
     * 1. starting a new mesh's builds needed the positions buffer past a device
     *    limit (nothing of it recorded; the mesh starts at a later update);
     * 2. a tinybvh build failed (reported once);
     * 3. placing the trees that arrived needed the node or triangle buffer past
     *    a device limit (both growths are checked before either happens, and a
     *    failed placement records nothing of its own; the trees stay queued, so
     *    the next update throws again, and each runs the rest as this one did);
     * 4. a `RangeError` of the top level (one too deep for the trace stack, or
     *    past a device limit), when nothing above failed.
     *
     * The encoder holds that frame's work (and maybe tree copies and growth
     * copies, whose old buffers are destroyed at the next update): **submit
     * it anyway**, as after any update.
     *
     * `options.timestampWrites` times what the update records (see
     * {@link SceneTreesUpdateOptions}). Its two passes are recorded however
     * the update ends, a throw included, so the pair is always complete. `topLevelTimestampWrites` and `meshRefitTimestampWrites`
     * time those passes alone; the result says which were recorded.
     */
    update(encoder: GPUCommandEncoder, options: SceneTreesUpdateOptions = {}): SceneTreesUpdateResult {
        this.checkLive();
        if (!this.prepared) throw new Error('@pmndrs/bvh: SceneTrees is not prepared; make it with SceneTrees.create');
        if (!this.instanceSource && (options.instancesChanged || options.instanceSetChanged)) {
            throw new RangeError('SceneTrees.update: instancesChanged and instanceSetChanged are for a scene with an instanceSource; this one learns of changes from addInstance, setTransform, setInstance and removeInstance');
        }
        if (options.staticChanged && options.staticChanged.length > 0 && !this.instanceSource) {
            throw new RangeError('SceneTrees.update: staticChanged is for a scene with an instanceSource; this one learns of changes to merged instances from setTransform, setInstance and removeInstance');
        }
        // Kept until the top level takes them, so an update that throws before it loses no change.
        if (options.instancesChanged) this.sourceChanges.moved = true;
        if (options.instanceSetChanged) this.sourceChanges.setChanged = true;
        if (options.instancesChanged || options.instanceSetChanged) this.cpuTopLevelStale = true;
        const bracket = options.timestampWrites;
        if (bracket?.beginningOfPassWriteIndex !== undefined) this.timestampPass(encoder, { querySet: bracket.querySet, beginningOfPassWriteIndex: bracket.beginningOfPassWriteIndex });
        this.inUpdate = true;
        try {
            return this.updateNow(encoder, options);
        } finally {
            this.inUpdate = false;
            this.updateSnapshot = null;
            if (bracket?.endOfPassWriteIndex !== undefined) this.timestampPass(encoder, { querySet: bracket.querySet, endOfPassWriteIndex: bracket.endOfPassWriteIndex });
        }
    }

    /** A one-thread pass that only writes a timestamp (an empty pass may not be recorded on every backend). */
    private timestampPass(encoder: GPUCommandEncoder, timestampWrites: GPUComputePassTimestampWrites): void {
        this.bracketPipeline ??= this.device.createComputePipeline({
            label: `${this.label} update timestamp`,
            layout: 'auto',
            compute: { module: this.device.createShaderModule({ label: `${this.label} update timestamp`, code: '@compute @workgroup_size(1) fn bvhUpdateTimestamp() {}' }), entryPoint: 'bvhUpdateTimestamp' },
        });
        const pass = encoder.beginComputePass({ label: `${this.label} update timestamp`, timestampWrites });
        pass.setPipeline(this.bracketPipeline);
        pass.dispatchWorkgroups(1);
        pass.end();
    }

    private updateNow(encoder: GPUCommandEncoder, options: SceneTreesUpdateOptions): SceneTreesUpdateResult {
        this.updates++;
        // The frame the last update recorded into was submitted: its writes into the storages are on the queue.
        this.encoderWritesStorage = false;
        for (const job of this.quantizeJobsToRelease.splice(0)) job.destroy();
        for (const tree of this.releaseAtUpdate.splice(0)) {
            this.nodes.release(tree.nodeOffset - this.nodeLeading, tree.nodeCount + this.nodeLeading);
            this.triangles.release(tree.triangleOffset - tree.triangleLeading, tree.triangleCount + tree.triangleLeading);
        }
        for (const range of this.releasePositionsAtUpdate.splice(0)) this.positions?.release(range.offset, range.count);
        // Refit stats copied in earlier updates: the drift rule reads them.
        this.deforming?.pollStats();
        this.nodes.releaseRetired();
        this.triangles.releaseRetired();
        this.positions?.releaseRetired();
        for (const buffer of this.retiredTopLevel.splice(0)) buffer.destroy();
        for (const buffer of this.retiredStaging.splice(0)) buffer.destroy();
        this.identity.releaseRetired();
        // The caller has submitted the frame that copied these GPU trees out (or dropped them).
        for (const outputs of this.outputsToRelease) this.releaseOutputs(outputs);
        this.outputsToRelease = [];

        // A failure from here on is thrown at the end, after the rest of the update has run on the trees that are placed:
        // moves, poses, a removed mesh and the top level must not wait for a tree that can't be placed. The first one wins.
        let failure: unknown = null;
        if (this.mergeStatic) {
            try {
                // A source's merged slots that changed or went leave their groups (before the merge, so its snapshot is shared).
                if (this.instanceSource) this.followSource(options.staticChanged, this.sourceChanges.setChanged);
                // Static instances of the meshes whose builds start now merge into new groups (the first update: every mesh's).
                const made = this.planMerges();
                if (this.updates === 1) {
                    this.firstGroups = made;
                    this.placeMergedTreesNow();
                }
            } catch (error) {
                failure = error;
            }
            // Groups with members leaving start their next version (built from this update on, as new geometry is); a
            // group whose start fails stays asked for, and is tried again at the next update.
            failure ??= this.startRegroups();
            // Small groups of one size tier are combined, one combination at a time (tried again at a later update).
            try {
                this.combineGroups();
            } catch (error) {
                failure ??= error;
            }
        }
        if (this.newMeshes.length > 0) {
            this.loadStartedAt ??= performance.now();
            try {
                // A positions growth past a device limit throws with nothing changed and the meshes still new.
                this.startBuilds(encoder, options.buildRegroup);
            } catch (error) {
                failure = error;
            }
        }
        if (this.buildFailure) {
            failure ??= this.buildFailure;
            this.buildFailure = null;
        }
        // A top-level shape that has arrived is swapped in now, so the switch gates below (inShape) see the shape this update's
        // refit uses: a shape whose swap fails is dropped, and nothing is switched against it.
        if (this.gpuTopLevel) failure ??= this.gpuTopLevel.swapArrivedShape(this.deepestPlacedMesh());
        const arrived = this.takeArrived();
        if (arrived.length > 0) {
            try {
                // All or nothing: a placement that fails records nothing, and its trees stay queued for the next update.
                this.placeTrees(encoder, arrived);
                this.cpuTopLevelStale = true;
            } catch (error) {
                failure ??= error;
            }
        }
        // The groups a combination placed above replaces go, and groups every member left go, in an update where those
        // members can be traced on their own (after the placements above).
        for (const group of this.replacedGroups.splice(0)) this.removeGroup(group);
        this.dissolveGroups();
        // A placement above may let a group's next version start (leaves asked while the one placed built): it starts in
        // this update, so nothing the scene asked for itself waits for an update the caller may not make (whenBuilt).
        if (this.regroupsToStart()) {
            failure ??= this.startRegroups();
            try {
                this.startBuilds(encoder, options.buildRegroup);
            } catch (error) {
                failure ??= error;
            }
        }
        // An update that started no build (every tree the app's) has nothing to report later: a whenBuilt waiting since
        // before it resolves here.
        this.notifyWaiters();
        // A trim moves trees: after the placements above, before anything below writes into a tree.
        if ((this.trimAsked || this.trimWhenRefined) && this.quiet()) this.trimNodes(encoder);
        // The triangle trim waits for the reserve too: a capped load's set-aside room is in use but holds no tree.
        if (this.triangleTrimAsked && this.quiet() && this.reserve.triangles.units === 0) this.packTriangles(encoder);
        // CPU poses, after the trees placed above (their copies and growths are in the encoder before these).
        this.writeCpuPoses(encoder);
        // Poses and trees placed above, refit before anything traces; then a drift rebuild if one is due.
        const meshRefitPass = this.deforming?.encode(encoder, { nodes: this.nodes.buffer, triangles: this.triangles.buffer, positions: this.positions?.buffer ?? null }, this.updates, options.meshRefitTimestampWrites) ?? false;
        if (meshRefitPass) this.encoderWritesStorage = true;
        this.startDriftRebuild();
        // Every write into the triangle records is in the encoder now: the app's pass goes after them.
        this.reportTrianglesWritten(encoder);
        this.syncInstances();
        let topLevelPass = false;
        try {
            topLevelPass = this.updateTopLevel(encoder, options.topLevelTimestampWrites);
        } catch (error) {
            failure ??= error;
        }
        this.noteTimeline();
        this.samplePeak();
        if (failure !== null) throw failure;
        return { topLevelPass, meshRefitPass };
    }

    /**
     * Trims the node buffer at the next quiet update (no GPU build running, no
     * tree waiting to be placed, no tinybvh build left, nothing reserved): the
     * placed trees are packed to the front of a new buffer of their exact size,
     * in that update's encoder, and the old buffer is freed at the update
     * after. The growth room goes (and, with `gpuTreeOutputs: 'adopt'`, the
     * load batch's one node per triangle), so a later tree makes the buffer
     * grow again. Trees move: {@link version} changes (make bind groups
     * again), and placements read before ({@link meshStatus}) are stale. The
     * scene's deforming meshes follow by themselves. `trimWhenRefined` asks
     * for it whenever the scene is quiet and the buffer has room to give.
     * {@link trimTriangles} does the same for the triangle buffer.
     */
    trim(): void {
        this.checkLive();
        this.trimAsked = true;
    }

    /** Node buffer trims done so far. */
    get trimCount(): number {
        return this.trims;
    }

    /**
     * Trims the triangle buffer at the next quiet update, as {@link trim}
     * trims the node buffer: the placed trees' triangle records (an indexed
     * tree's header and a merged group's side tables with them) are packed to
     * the front of a new buffer of their exact size, in that update's
     * encoder, and the old buffer is freed at the update after. A capped
     * load's reserve waits it out (the room is in use but holds no tree yet).
     *
     * The growth room goes, so the next tree makes the buffer grow again.
     * Records move but are not rewritten (their flags, materials and merged
     * identities are copied as they are), so `onTrianglesWritten` does not
     * fire for a trim. {@link version} changes (make bind groups again), and
     * placements read before ({@link meshStatus}) are stale. The GPU top
     * level's mesh table, the CPU top level and deforming meshes' refits
     * follow by themselves. Indexed scenes keep their positions buffer as
     * it is: only the triangle buffer is packed.
     */
    trimTriangles(): void {
        this.checkLive();
        this.triangleTrimAsked = true;
    }

    /** Triangle buffer trims done so far ({@link trimTriangles}). */
    get triangleTrimCount(): number {
        return this.triangleTrims;
    }

    /** Nothing building, waiting or reserved: trees can move. */
    private quiet(): boolean {
        return this.buildsRunning.size === 0 && this.arrived.length === 0 && this.newMeshes.length === 0 && this.pendingTinybvh === 0 && this.reserve.nodes.units === 0 && this.outputsWaitingForUpdate.size === 0;
    }

    /** Packs every placed tree's node range (its frame slot first, quantized) to the front of a buffer of their size, and moves their placements. */
    private trimNodes(encoder: GPUCommandEncoder): void {
        // Nothing to give back (`trimWhenRefined` looks at every quiet update), or no tree yet (an empty scene keeps its first size).
        if (this.placed.size === 0 || this.nodes.byteLength <= Math.max(this.nodeBytes, this.nodes.usedBytes)) {
            if (this.placed.size > 0) this.trimAsked = false;
            return;
        }
        const ranges = [...this.placed.values()].map((tree) => ({ offset: tree.nodeOffset - this.nodeLeading, count: tree.nodeCount + this.nodeLeading }));
        // Only the placed trees may hold ranges (anything else would be left behind); otherwise a later quiet update tries again.
        if (this.nodes.usedBytes !== ranges.reduce((total, range) => total + range.count, 0) * this.nodeBytes) return;
        this.trimAsked = false;
        const moved = this.nodes.compact(encoder, ranges);
        this.encoderWritesStorage = true;
        this.trims++;
        this.movePlacedTrees((tree) => ({ ...tree, nodeOffset: moved.get(tree.nodeOffset - this.nodeLeading)! + this.nodeLeading }));
    }

    /** Packs every placed tree's triangle range (its leading units first) to the front of a buffer of their size, and moves their placements. */
    private packTriangles(encoder: GPUCommandEncoder): void {
        // Nothing to give back, or no tree yet (an empty scene keeps its first size).
        if (this.placed.size === 0 || this.triangles.byteLength <= Math.max(this.triangleBytes, this.triangles.usedBytes)) {
            if (this.placed.size > 0) this.triangleTrimAsked = false;
            return;
        }
        const ranges = [...this.placed.values()].map((tree) => ({ offset: tree.triangleOffset - tree.triangleLeading, count: tree.triangleCount + tree.triangleLeading }));
        // Only the placed trees may hold ranges (anything else would be left behind); otherwise a later quiet update tries again.
        if (this.triangles.usedBytes !== ranges.reduce((total, range) => total + range.count, 0) * this.triangleBytes) return;
        this.triangleTrimAsked = false;
        const moved = this.triangles.compact(encoder, ranges);
        this.encoderWritesStorage = true;
        this.triangleTrims++;
        // A tree's leading units move with its records, so the offset past them moves by the same amount.
        this.movePlacedTrees((tree) => ({ ...tree, triangleOffset: moved.get(tree.triangleOffset - tree.triangleLeading)! + tree.triangleLeading }));
    }

    /**
     * After a trim packed a buffer: gives each placed tree its new place, and
     * the mesh table, deforming refits and CPU top level that point at it.
     */
    private movePlacedTrees(move: (tree: PlacedTree) => PlacedTree): void {
        for (const [slot, tree] of [...this.placed]) {
            const placed = move(tree);
            if (placed.nodeOffset === tree.nodeOffset && placed.triangleOffset === tree.triangleOffset) continue;
            this.placed.set(slot, placed);
            this.gpuTopLevel?.setMeshTree(this.tableSlot(slot), placed);
            this.deforming?.treeMoved(slot, { ...this.refitPlacement(slot, placed) });
        }
        this.cpuTopLevelStale = true;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        for (const mesh of this.meshes.values()) mesh.abort?.abort();
        if (this.ownsPool) this.pool.dispose();
        this.gpuTopLevel?.dispose();
        this.identity.dispose();
        this.deforming?.dispose();
        for (const job of this.quantizeJobsToRelease.splice(0)) job.destroy();
        this.nodes.destroy();
        this.triangles.destroy();
        this.positions?.destroy();
        this.cpuTopLevel.destroy();
        for (const buffer of this.retiredTopLevel.splice(0)) buffer.destroy();
        for (const buffer of this.retiredStaging.splice(0)) buffer.destroy();
        for (const outputs of this.liveOutputs) outputs.destroy();
        this.liveOutputs.clear();
        for (const run of this.wideRuns.values()) run.destroy();
        this.wideRuns.clear();
        for (const resolve of this.builtWaiters.splice(0)) resolve();
        for (const resolve of this.refinedWaiters.splice(0)) resolve();
    }

    // -----------------------------------------------------------------------
    // Merging
    // -----------------------------------------------------------------------

    /**
     * Merges the static instances of the meshes whose builds start at this
     * update (the first update: every mesh) into new world-space group meshes,
     * and returns the new groups' numbers. The instances are `addInstance`'s,
     * or an instance source's as its snapshot has them (marked by `static`;
     * looked at in the first update and in updates that report a set change).
     * Only meshes that never had a tree and start building now are looked at,
     * so no instance that merges was ever traced on its own: it shows up when
     * its group's first tree is placed, as a new instance does with its
     * mesh's. Instances already merged (or leaving) count as their meshes'
     * users, and never merge again.
     */
    private planMerges(): number[] {
        const fresh = new Set(this.newMeshes);
        const meshSlots = [...this.meshes.values()].filter(
            (mesh) => mesh.group < 0 && mesh.geometry !== null && fresh.has(mesh.slot) && mesh.gpu === 'none' && mesh.tinybvh === 'none' && !this.placed.has(mesh.slot),
        );
        if (meshSlots.length === 0) return [];
        if (this.instanceSource && this.updates > 1 && !this.sourceChanges.setChanged) return [];
        const indexOf = new Map(meshSlots.map((mesh, index) => [mesh.slot, index]));
        // A deforming mesh's instances never merge: a merged range is never refit.
        const mergeable = (mesh: number) => !this.meshes.get(mesh)!.deforming;
        const inputs: { readonly key: number; readonly instance: TraceSceneInstance; readonly flags: number; readonly objectToWorld: Float64Array | null }[] = [];
        if (this.instanceSource) {
            const snapshot = this.mergeSnapshot();
            if (!snapshot?.static) return [];
            for (let index = 0; index < snapshot.slots.length; index++) {
                const mesh = snapshot.meshSlots[index];
                const meshIndex = indexOf.get(mesh);
                if (meshIndex === undefined) continue;
                const slot = snapshot.slots[index];
                const flags = snapshot.flags[index];
                const material = materialFromFlags(flags);
                const objectToWorld = snapshot.objectToWorld.slice(index * 16, index * 16 + 16);
                inputs.push({
                    key: slot,
                    flags,
                    objectToWorld,
                    instance: {
                        meshIndex,
                        instanceIndex: snapshot.instanceIndices[index],
                        objectToWorld,
                        visible: (flags & INSTANCE_FLAG.visible) !== 0,
                        contributesToGi: (flags & INSTANCE_FLAG.contributesToGi) !== 0,
                        mask: (flags >>> INSTANCE_MASK_SHIFT) & 0xff,
                        material: material === NO_MATERIAL ? undefined : material,
                        static: snapshot.static[index] !== 0 && slot <= MAX_MERGED_RECORDS_SOURCE_SLOT && mergeable(mesh) && !this.members.has(slot),
                    },
                });
            }
        } else {
            for (const instance of this.instances.values()) {
                const meshIndex = indexOf.get(instance.mesh);
                if (meshIndex === undefined) continue;
                inputs.push({
                    key: instance.slot,
                    flags: 0,
                    objectToWorld: null,
                    instance: {
                        meshIndex,
                        instanceIndex: instance.instanceIndex,
                        objectToWorld: instance.objectToWorld,
                        visible: instance.visible,
                        contributesToGi: instance.contributesToGi,
                        mask: instance.mask,
                        material: instance.material ?? undefined,
                        static: instance.static && mergeable(instance.mesh) && !this.members.has(instance.slot),
                    },
                });
            }
        }
        if (!inputs.some((input) => input.instance.static)) return [];
        let plan: ReturnType<typeof mergeStaticGeometry>;
        try {
            plan = mergeStaticGeometry(
                meshSlots.map((mesh) => mesh.geometry!),
                inputs.map((input) => input.instance),
                { triangleLeaves: this.triangleLeaves },
            );
        } catch (error) {
            // addInstance's instances: the app's mistake, thrown from the update as before. A source's: reported, nothing merged.
            if (!this.instanceSource) throw error;
            this.warn(`@pmndrs/bvh: SceneTrees: the instance source's static instances could not be merged: ${describe(error)}`);
            return [];
        }
        const made: number[] = [];
        for (const merge of plan.groups) {
            const keys = merge.sources.map((source) => inputs[source.inputIndex].key);
            const { id } = this.newGroup({ merge, keys });
            merge.sources.forEach((source, index) => {
                const input = inputs[source.inputIndex];
                const mesh = meshSlots[source.meshIndex].slot;
                this.members.set(keys[index], { key: keys[index], mesh, leaveMesh: mesh, instanceIndex: source.instanceIndex, group: id, flags: input.flags, objectToWorld: input.objectToWorld, leaving: null });
                if (this.instanceSource) this.setSourceEmptied(keys[index], true);
                else this.dirtyInstances.add(keys[index]);
            });
            made.push(id);
        }
        plan.meshNeeded.forEach((needed, index) => {
            if (needed) return;
            const mesh = meshSlots[index];
            const at = plan.groups.findIndex((candidate) => candidate.sources.some((source) => source.meshIndex === index));
            if (at < 0) return;
            // Its geometry stays: should its instance leave the group, the mesh gets a tree of its own from it. The caller's
            // arrays by reference, or (copyMergedGeometry) a copy, so the caller may reuse its own from now on.
            if (this.copyMergedGeometry) mesh.geometry = copyCallerArrays(mesh.geometry!, mesh.weldedArrays);
            mesh.mergedInto = made[at];
            this.newMeshes = this.newMeshes.filter((slot) => slot !== mesh.slot);
            // A tree the app placed for it has nothing left to serve.
            this.arrived = this.arrived.filter((tree) => tree.slot !== mesh.slot);
        });
        return made;
    }

    /**
     * A new merged group of `version`: its mesh (`groupKey(id)`, built from
     * this update on), a free mesh-table slot and a record in the top level.
     * `replaces`: the groups it takes the place of when its first tree is
     * placed (a combination; see {@link combineGroups}).
     */
    private newGroup(version: GroupVersion, replaces: number[] = []): MergedGroup {
        const id = this.nextGroup++;
        const key = groupKey(id);
        const group: MergedGroup = { id, tableSlot: this.meshSlots.take(), instanceSlot: this.instanceSlots.take(), mask: version.merge.mask, placed: null, dissolving: false, replaces, replacedBy: null, failedGeneration: 0, attempts: 0 };
        this.groups.set(id, group);
        this.groupRecords.set(group.instanceSlot, id);
        this.combineDirty = true;
        const state = this.newMeshSlot(key, id, version.merge.geometry, version.merge.sourceInstances.length);
        state.merge = version;
        this.meshes.set(key, state);
        this.gpuTopLevel?.setMeshBounds(group.tableSlot, state.bounds);
        this.newMeshes.push(key);
        this.dirtyInstances.add(group.instanceSlot);
        return group;
    }

    /**
     * The combination policy (merging after the first update): statics that
     * arrive later merge into new groups of their own, one per mask per
     * update, so a scene that streams in never rebuilds a big group for a
     * few new triangles. Small groups are then combined on a budget, by size
     * tier (tier `floor(log4(triangles))`): when {@link GROUP_FAN_IN} settled
     * groups of one mask share a tier, they are combined into one group of
     * the next tier, built as a new group, and placed in the update that
     * removes them (rays see them until then, it then). One combination is in
     * flight at a time. Each triangle is rebuilt once per tier it climbs, so
     * a stream of T triangles costs O(T log T) rebuilt triangles in all, and
     * a mask keeps at most 3 groups per tier. A settled group: its current
     * version placed, no build or tree of it pending, no member leaving.
     * Indexed scenes keep each group within `MAX_MERGED_SOURCES` sources.
     */
    private combineGroups(): void {
        if (!this.combineDirty) return;
        this.combineDirty = false;
        for (const group of this.groups.values()) if (group.replaces.length > 0) return;
        const tiers = new Map<string, MergedGroup[]>();
        for (const group of this.groups.values()) {
            if (!this.settled(group)) continue;
            const triangles = group.placed!.merge.sourceInstances.length;
            const key = `${group.mask}/${Math.floor(Math.log2(Math.max(1, triangles)) / 2)}`;
            tiers.set(key, [...(tiers.get(key) ?? []), group]);
        }
        for (const groups of tiers.values()) {
            if (groups.length < GROUP_FAN_IN) continue;
            const parts = groups.slice(0, GROUP_FAN_IN);
            const triangles = parts.reduce((total, group) => total + group.placed!.merge.sourceInstances.length, 0);
            const sources = parts.reduce((total, group) => total + group.placed!.merge.sources.length, 0);
            if (triangles > MAX_REFERENCE_INDEX || (this.indexed && sources > MAX_MERGED_SOURCES)) continue;
            const merge = combineStaticGroups(parts.map((group) => ({ group: group.placed!.merge })))!;
            const combined = this.newGroup({ merge, keys: parts.flatMap((group) => group.placed!.keys) }, parts.map((group) => group.id));
            for (const group of parts) group.replacedBy = combined.id;
            return;
        }
    }

    /** A group that can be combined: its current version placed, nothing of it building or waiting, no member leaving, not combined already. */
    private settled(group: MergedGroup): boolean {
        if (group.dissolving || group.replacedBy !== null || group.replaces.length > 0 || this.regroupAsked.has(group.id)) return false;
        const state = this.meshes.get(groupKey(group.id))!;
        if (!this.hasCurrentTree(state) || group.placed !== state.merge || state.gpu === 'building' || state.tinybvh === 'building') return false;
        if (this.arrived.some((tree) => tree.slot === state.slot)) return false;
        return group.placed!.keys.every((key) => !this.members.get(key)?.leaving);
    }

    /** A combination in flight is dropped (a member of a group it takes in is leaving): its mesh and record go, and the groups stay. */
    private cancelCombination(group: MergedGroup): void {
        for (const id of group.replaces) {
            const replaced = this.groups.get(id);
            if (replaced) replaced.replacedBy = null;
        }
        group.replaces = [];
        this.removeGroup(group);
    }

    /**
     * A merged instance leaves its group (moved, changed, reshaped or
     * removed). Its triangles stay in the group's placed tree, so rays see it
     * where it merged, until the update that places the group's next version
     * (without it): then it is traced on its own, in the same update
     * ({@link groupPlaced}). That version starts at the next update, or once
     * the version building now is placed (one at a time, so a stream of
     * changes never keeps a group from settling). A changed instance's mesh,
     * if merged away, gets a tree of its own; without an instance source its
     * record goes into the top level now, emptied, so a shape holds it by
     * then.
     */
    private leave(member: MergedMember, reason: 'changed' | 'removed', mesh = member.leaveMesh): void {
        if (member.leaving === 'removed') return;
        // The mesh it is traced with from the switch: its own, or (an instance source) the one the snapshot names now.
        if (reason === 'changed') {
            member.leaveMesh = mesh;
            this.unmergeAway(mesh);
        }
        const group = this.groups.get(member.group);
        this.combineDirty = true;
        // A new leave: a group that gave up on its next version tries again.
        if (group) group.attempts = Math.min(group.attempts, MAX_REGROUP_ATTEMPTS - 1);
        this.regroupAsked.add(member.group);
        if (member.leaving === reason) return;
        member.leaving = reason;
        // A combination that would take its group in is dropped: the group's own next version goes first.
        const replacedBy = this.groups.get(member.group)?.replacedBy;
        if (replacedBy !== undefined && replacedBy !== null) this.cancelCombination(this.groups.get(replacedBy)!);
        if (!this.instanceSource) this.dirtyInstances.add(member.key);
        this.regroupAsked.add(member.group);
        this.cpuTopLevelStale = true;
    }

    /**
     * A mesh merged away (only a merged instance used it), or left without a
     * tree when that instance went, is needed again: its builds start at the
     * next update, from the geometry it kept. A mesh with a tree, or one
     * coming, needs nothing.
     */
    private unmergeAway(mesh: number): void {
        const state = this.meshes.get(mesh);
        if (!state || state.group >= 0) return;
        state.mergedInto = null;
        if (state.geometry === null || this.hasCurrentTree(state) || this.treeComing(state)) return;
        this.newMeshes.push(mesh);
    }

    /** The members whose triangles a group's mesh holds (or will, for a group not placed yet). */
    private membersOf(group: number): MergedMember[] {
        const members: MergedMember[] = [];
        for (const member of this.members.values()) if (member.group === group) members.push(member);
        return members;
    }

    /** A group's current version (not its first) got no tree, and none is coming: its builds were refused or failed. */
    private versionFailed(group: MergedGroup, state: MeshSlot): boolean {
        if (group.placed === null || this.hasCurrentTree(state) || group.placed === state.merge) return false;
        return state.gpu !== 'building' && state.tinybvh !== 'building' && !this.treeComing(state);
    }

    /**
     * Groups whose next version just failed (seen once per generation): counted,
     * reported once per group through `warn`, and asked to start again (at most
     * {@link MAX_REGROUP_ATTEMPTS} attempts in all; then the group keeps its
     * placed version, and rays see its members where they merged, the leaving
     * ones included, until another of its instances leaves).
     */
    private noteFailedVersions(): void {
        for (const id of this.versionsBuilding) {
            const group = this.groups.get(id)!;
            const state = this.meshes.get(groupKey(group.id));
            if (!state || state.generation === group.failedGeneration || !this.versionFailed(group, state)) continue;
            group.failedGeneration = state.generation;
            group.attempts++;
            this.regroupsFailed++;
            if (group.attempts === 1) this.warn(`@pmndrs/bvh: SceneTrees: merged group ${group.id}'s next version got no tree (${state.fallbackReason ?? 'its builds failed'}); it is tried once more, and rays see the group as it was meanwhile`);
            this.regroupAsked.add(group.id);
        }
    }

    /**
     * Starts the next version of each group with members leaving whose current
     * version is placed: the kept sources' world-space geometry, sliced bit
     * for bit from the current version (`combineStaticGroups`), built as a
     * new generation of the group's mesh, as `replaceMesh` builds new geometry.
     * A group every member leaves gets no version: it goes ({@link dissolveGroups}).
     *
     * Each group on its own: one whose start throws stays asked for (it is
     * tried again at the next update) and the others start. Returns the first
     * failure, for the update to throw at its end.
     */
    private startRegroups(): unknown {
        let failure: unknown = null;
        this.noteFailedVersions();
        for (const id of [...this.regroupAsked]) {
            const group = this.groups.get(id);
            const state = group && this.meshes.get(groupKey(id));
            if (!group || !state) {
                this.regroupAsked.delete(id);
                continue;
            }
            // The version building (or waiting to be placed) goes first; one that got no tree is tried again (once).
            const retry = this.versionFailed(group, state);
            if (!this.hasCurrentTree(state) && !retry) continue;
            if (retry && group.attempts >= MAX_REGROUP_ATTEMPTS) {
                // Given up: the group keeps its placed version until another of its instances leaves (leave() asks again).
                this.regroupAsked.delete(id);
                continue;
            }
            try {
                const version = state.merge!;
                const stays = version.keys.map((key) => !this.members.get(key)?.leaving);
                if (!stays.some(Boolean)) group.dissolving = true;
                else if (retry || !stays.every(Boolean)) {
                    const kept = new Set(version.merge.sources.filter((_, index) => stays[index]));
                    const merge = combineStaticGroups([{ group: version.merge, keep: (source) => kept.has(source) }])!;
                    this.newGroupVersion(group, state, { merge, keys: version.keys.filter((_, index) => stays[index]) });
                }
                this.regroupAsked.delete(id);
            } catch (error) {
                failure ??= new Error(`@pmndrs/bvh: SceneTrees: merged group ${id}'s next version could not start (tried again at the next update): ${describe(error)}`);
            }
        }
        return failure;
    }

    /** A group's next version: a new generation of its mesh, whose builds start at this update (or the next). Nothing changes if it throws. */
    private newGroupVersion(group: MergedGroup, state: MeshSlot, version: GroupVersion): void {
        const next = this.newMeshSlot(state.slot, group.id, version.merge.geometry, version.merge.sourceInstances.length);
        state.abort?.abort();
        this.retirePositions(state);
        next.generation = state.generation + 1;
        next.merge = version;
        this.versionsBuilding.add(group.id);
        this.meshes.set(state.slot, next);
        // Shapes built meanwhile take the union of the traced tree's box and the new version's, as replaceMesh's do.
        const traced = this.placed.get(state.slot)?.bounds;
        this.gpuTopLevel?.setMeshBounds(group.tableSlot, traced ? Array.from({ length: 6 }, (_, k) => (k < 3 ? Math.min(traced[k], next.bounds[k]) : Math.max(traced[k], next.bounds[k]))) : next.bounds);
        if (!this.newMeshes.includes(state.slot)) this.newMeshes.push(state.slot);
        this.reconcileReserve();
    }

    /**
     * Whether a group's arrived tree waits rather than being placed now: a
     * new version is placed only in an update where every member it leaves
     * out can be traced on its own (its mesh has a tree, gets one in this
     * update, or has none coming; and the top level's shape holds its record),
     * so no member is ever traced twice, or not at all, across the switch.
     * A refinement of the version in place never waits.
     */
    private groupTreeWaits(state: MeshSlot, placedNow: ReadonlySet<number>): boolean {
        if (this.placed.get(state.slot)?.generation === state.generation) return false;
        // A combination's first tree: its record must be in the shape rays use, as the groups it replaces go then.
        const group = this.groups.get(state.group)!;
        if (group.replaces.length > 0 && this.gpuTopLevel && !this.gpuTopLevel.inShape(group.instanceSlot, 'own')) return true;
        const keys = new Set(state.merge!.keys);
        for (const member of this.membersOf(state.group)) {
            if (!keys.has(member.key) && !this.leaverReady(member, placedNow)) return true;
        }
        return false;
    }

    /** A leaving member can be traced on its own from this update: see {@link groupTreeWaits}. */
    private leaverReady(member: MergedMember, placedNow: ReadonlySet<number>): boolean {
        if (member.leaving === 'removed') return true;
        const mesh = this.meshes.get(member.leaveMesh);
        if (mesh && !this.hasCurrentTree(mesh) && !placedNow.has(mesh.slot) && this.treeComing(mesh)) return false;
        if (!this.gpuTopLevel) return true;
        return this.gpuTopLevel.inShape(member.key, this.instanceSource ? 'source' : 'own');
    }

    /** A tree of the mesh's current geometry is still to come: builds to start or running, or one arrived and waiting. */
    private treeComing(state: MeshSlot): boolean {
        if (this.newMeshes.includes(state.slot) || state.gpu === 'building' || state.tinybvh === 'building') return true;
        return this.arrived.some((tree) => tree.slot === state.slot && tree.generation === state.generation);
    }

    /** A member's leave is done: it is traced on its own (or gone) from this update. */
    private finishLeave(member: MergedMember): void {
        this.members.delete(member.key);
        this.unmerged++;
        if (this.instanceSource) this.setSourceEmptied(member.key, false);
        else this.dirtyInstances.add(member.key);
        // A merged-away mesh only it used is merged away no more: it keeps its geometry and no tree, and builds when an
        // instance uses it again (addInstance, a source's snapshot, replaceMesh), or goes with removeMesh.
        const mesh = this.meshes.get(member.mesh);
        if (mesh && (member.leaving === 'removed' || member.leaveMesh !== member.mesh)) mesh.mergedInto = null;
        this.cpuTopLevelStale = true;
    }

    /**
     * Removes each group every member left, in the first update where they
     * can all be traced on their own: its tree and record go, and they come
     * back as ordinary instances, in that update.
     */
    private dissolveGroups(): void {
        for (const group of [...this.groups.values()]) {
            if (!group.dissolving) continue;
            const members = this.membersOf(group.id);
            if (!members.every((member) => this.leaverReady(member, new Set()))) continue;
            for (const member of members) this.finishLeave(member);
            this.removeGroup(group);
        }
    }

    /** A group's mesh, record and table slot go (its ranges are freed at the next update, as a removed mesh's are). */
    private removeGroup(group: MergedGroup): void {
        const key = groupKey(group.id);
        const state = this.meshes.get(key)!;
        state.abort?.abort();
        const tree = this.placed.get(key);
        if (tree) {
            this.releaseAtUpdate.push(tree);
            this.forgetTree(key);
        }
        if (state.vertices && this.positions) this.releasePositionsAtUpdate.push(state.vertices);
        for (const range of this.olderPositions.get(key) ?? []) this.releasePositionsAtUpdate.push(range);
        this.olderPositions.delete(key);
        this.meshes.delete(key);
        this.newMeshes = this.newMeshes.filter((slot) => slot !== key);
        this.retiredGenerations.set(key, state.generation);
        this.gpuTopLevel?.setMeshBounds(group.tableSlot, EMPTY_MESH_BOUNDS);
        this.meshSlots.give(group.tableSlot);
        this.groups.delete(group.id);
        this.groupRecords.delete(group.instanceSlot);
        this.versionsBuilding.delete(group.id);
        this.combineDirty = true;
        this.dirtyInstances.add(group.instanceSlot);
        this.regroupAsked.delete(group.id);
        this.cpuTopLevelStale = true;
        this.reconcileReserve();
        this.notifyWaiters();
    }

    /**
     * An instance source's changes to merged slots: the slots the update
     * names (`staticChanged`) leave their groups; with a set change, the
     * snapshot says which merged slots are gone (removed) or no longer as they
     * merged (changed: reported once through `warn`, since `staticChanged`
     * should have named them), and which merged-away meshes other slots now
     * use (they get trees of their own).
     */
    private followSource(staticChanged: ArrayLike<number> | undefined, setChanged: boolean): void {
        // Merged slots named for the first time: the snapshot says which mesh each is traced with from its switch (one
        // snapshot in such an update, shared with the rest of it; slots already leaving or not merged take none).
        const named: MergedMember[] = [];
        for (let index = 0; index < (staticChanged?.length ?? 0); index++) {
            const member = this.members.get(staticChanged![index]);
            if (member && !member.leaving) named.push(member);
        }
        if (named.length === 0 && (!setChanged || this.members.size === 0)) return;
        const snapshot = this.mergeSnapshot();
        if (!snapshot) {
            // No snapshot (reported): they leave for the meshes they merged from.
            for (const member of named) this.leave(member, 'changed');
            return;
        }
        const at = new Map<number, number>();
        snapshot.slots.forEach((slot, index) => at.set(slot, index));
        for (const member of named) {
            const index = at.get(member.key);
            if (index === undefined) this.leave(member, 'removed');
            else this.leave(member, 'changed', snapshot.meshSlots[index]);
        }
        if (!setChanged) return;
        for (const member of [...this.members.values()]) {
            const index = at.get(member.key);
            if (index === undefined) {
                this.leave(member, 'removed');
                continue;
            }
            // A leaving slot given yet another mesh since: its switch waits for that one.
            if (member.leaving === 'changed' && snapshot.meshSlots[index] !== member.leaveMesh) this.leave(member, 'changed', snapshot.meshSlots[index]);
            if (member.leaving) continue;
            const same =
                snapshot.meshSlots[index] === member.mesh &&
                snapshot.instanceIndices[index] === member.instanceIndex &&
                snapshot.flags[index] === member.flags &&
                (snapshot.static?.[index] ?? 0) !== 0 &&
                member.objectToWorld!.every((value, k) => snapshot.objectToWorld[index * 16 + k] === value);
            if (same) continue;
            if (!this.sourceChangeWarned) {
                this.sourceChangeWarned = true;
                this.warn(`@pmndrs/bvh: SceneTrees: source slot ${member.key} was merged and changed without staticChanged naming it; it leaves its group, and rays saw it where it merged until now`);
            }
            this.leave(member, 'changed', snapshot.meshSlots[index]);
        }
        for (let index = 0; index < snapshot.slots.length; index++) {
            if (!this.members.has(snapshot.slots[index])) this.unmergeAway(snapshot.meshSlots[index]);
        }
    }

    // -----------------------------------------------------------------------
    // Builds
    // -----------------------------------------------------------------------

    /** Starts the GPU batch for the new meshes, then their tinybvh builds, biggest first. */
    private startBuilds(encoder: GPUCommandEncoder, buildRegroup: SceneTreesUpdateOptions['buildRegroup']): void {
        const now = performance.now();
        const all = this.newMeshes.map((slot) => this.meshes.get(slot)!).filter((state) => state.geometry !== null);
        // Indexed: the positions go in first, while the geometry is still here (tinybvh's build may move it into a worker).
        // A growth past the device limit throws here with nothing changed and the meshes still new, so a later update retries them.
        if (this.positions) this.placePositions(all, encoder);
        this.newMeshes = [];
        if (buildRegroup && !this.wideFormat && !this.indexed) {
            for (const state of all) {
                if (state.ownTree || state.group < 0 || !this.versionsBuilding.has(state.group)) continue;
                const where = `SceneTrees.update buildRegroup (group ${state.group})`;
                try {
                    const tree = buildRegroup(state.geometry!, state.group);
                    if (tree === null) continue;
                    this.checkAppTree(state, tree, where);
                    this.queueGroupTree(state, tree);
                } catch (error) {
                    this.warn(`${where}: building normally after ${describe(error)}`);
                }
            }
        }
        // Meshes the app gave a tree before their builds started (placeTree) build nothing.
        for (const state of all) {
            if (!state.ownTree) continue;
            state.geometry = null;
            state.startedAt = now;
        }
        const states = all.filter((state) => !state.ownTree);
        const builder = this.firstTreesReady ? this.firstTrees : null;
        for (const state of states) {
            state.startedAt = now;
            state.gpu = builder ? 'building' : 'none';
            // GPU-only (refine: false): tinybvh builds only what the GPU refuses (gpuRefused starts it then).
            state.tinybvh = this.refine || !builder ? 'building' : 'none';
            if (!builder) state.fallbackReason = this.noGpuReason ?? 'the GPU builder is not ready';
        }
        if (builder && states.length > 0) {
            const request = (state: MeshSlot): GpuTreeRequest => ({ slot: state.slot, generation: state.generation, geometry: state.geometry!, ...this.adoptLeading(state.slot, state.triangleCount) });
            // Deforming meshes' trees are read back too (the refit needs their shape), so they get a batch of their own.
            // Split by the mesh's own flag, not by the GPU refit: without subgroups a CPU pose (setPoseCpu) needs the layout as much.
            const others = states.filter((state) => !state.deforming).map(request);
            // Wide scenes: their GPU collapse writes the refit map too (gpuBatchFinished).
            const deforming = states.filter((state) => state.deforming).map(request);
            if (others.length > 0) this.startGpuBuilds(builder, others, { readLayouts: false, rebuild: false });
            if (deforming.length > 0) this.startGpuBuilds(builder, deforming, { readLayouts: true, rebuild: false });
        }
        // tinybvh after the GPU build has started: the GPU's writeBuffer has copied the arrays by now,
        // so moving them into a worker is safe (keep this order). GPU-only (refine: false): only the
        // meshes the GPU won't build; the others keep their geometry for a fallback (gpuRefused).
        const bySize = [...states].sort((a, b) => b.triangleCount - a.triangleCount);
        for (const state of bySize) if (this.refine || !builder) this.startTinybvhBuild(state);
    }

    /** An adopting indexed scene's GPU request: the mesh's leading units left free in its batch, for its header at the adoption. */
    private adoptLeading(slot: number, triangleCount: number): { triangleLeading?: number } {
        return this.gpuTreeOutputs === 'adopt' && this.indexed ? { triangleLeading: this.leadingOf(slot, triangleCount) } : {};
    }

    /** Starts GPU builds. `rebuild` marks a deforming mesh's drift rebuild: refused, the mesh keeps refitting its tree. Returns whether anything started. */
    private startGpuBuilds(builder: FirstTreeBuilder, requests: readonly GpuTreeRequest[], kind: { readonly readLayouts: boolean; readonly rebuild: boolean }): boolean {
        // Builds whose layouts are read back (deforming meshes: the refit's f32 copy) stay f32.
        const quantizeOnEmit = this.quantizeOnEmit && !kind.readLayouts;
        const report = this.buildReporter('gpu', kind.rebuild, requests);
        const refuse = (slot: number, generation: number, reason: string): void => {
            report.finished(slot, generation, 'refused', reason);
            if (kind.rebuild) this.deforming?.rebuildRefused(slot);
            else this.gpuRefused(slot, generation, reason);
        };
        let builds: GpuTreeBuilds;
        try {
            builds = builder.build(requests, {
                readLayouts: kind.readLayouts,
                // `parents: 'refit'`: no batch writes parents; a deforming mesh's read-back layout gets them from its nodes.
                ...(this.parentsForRefitOnly ? { parents: false } : {}),
                ...(quantizeOnEmit ? { quantizeOnEmit: true } : {}),
                maxBatchBytes: this.maxBatchBytes,
                cancelled: () => this.disposed,
                onMemoryChange: () => this.samplePeak(),
                timestamps: this.timestamps,
                onBatchStart: (members) => {
                    for (const { slot, generation } of members) report.started(slot, generation);
                },
            });
        } catch (error) {
            this.warn(`@pmndrs/bvh: the GPU mesh tree build failed, so ${kind.rebuild ? 'the mesh keeps its refit tree' : 'the meshes wait for tinybvh'}: ${describe(error)}`);
            for (const { slot, generation } of requests) refuse(slot, generation, `the GPU build failed: ${describe(error)}`);
            return false;
        }
        for (const { slot, generation, reason } of builds.notBuilt) refuse(slot, generation, reason);
        for (const slot of builds.readsGeometryLater ?? []) this.gpuReadsGeometryLater.add(slot);
        let left = builds.batches.length;
        if (left > 0) this.buildsRunning.add(builds);
        this.samplePeak();
        for (const batch of builds.batches) {
            void batch.then((result) => {
                if (--left === 0) {
                    this.samplePeak();
                    this.buildsRunning.delete(builds);
                }
                this.gpuBatchFinished(result, kind.rebuild, this.maxBatchBytes !== undefined, report, quantizeOnEmit ? 'quantized' : 'f32');
            });
        }
        return builds.batches.length > 0;
    }

    /**
     * The `onBuild` events of one call's builds: `'requested'` for each now,
     * then `'started'` and `'finished'` as they come, once each. A builder
     * that never says a build started (a custom first-tree builder or worker
     * pool) gets the build's `'started'` just before a `'finished'` that
     * built a tree. The mesh is named as it was asked for, so a removed
     * mesh's builds still finish (as `'cancelled'`). Nothing after `dispose`.
     */
    private buildReporter(builder: TreeBuilder, rebuild: boolean, requests: readonly { readonly slot: number; readonly generation: number }[]): BuildReporter {
        const listener = this.onBuild;
        if (!listener) return { started: () => {}, finished: () => {} };
        const requestedAt = performance.now();
        const builds = new Map<number, { readonly generation: number; readonly mesh: number | null; readonly group: number | null; readonly triangleCount: number; phase: SceneBuildEvent['phase'] }>();
        const emit = (slot: number, generation: number, event: Pick<SceneBuildEvent, 'phase'> & Partial<SceneBuildEvent>): void => {
            const build = builds.get(slot);
            if (!build || build.generation !== generation || this.disposed) return;
            build.phase = event.phase;
            listener({ mesh: build.mesh, group: build.group, builder, rebuild, triangleCount: build.triangleCount, ms: event.phase === 'requested' ? 0 : performance.now() - requestedAt, ...event });
        };
        for (const { slot, generation } of requests) {
            const state = this.currentState(slot, generation);
            if (!state) continue;
            builds.set(slot, { generation, mesh: state.group >= 0 ? null : slot, group: state.group >= 0 ? state.group : null, triangleCount: state.triangleCount, phase: 'requested' });
            emit(slot, generation, { phase: 'requested' });
        }
        const started = (slot: number, generation: number): void => {
            if (builds.get(slot)?.phase === 'requested') emit(slot, generation, { phase: 'started' });
        };
        return {
            started,
            finished: (slot, generation, outcome, reason, gpuMs) => {
                if (builds.get(slot)?.phase === 'finished') return;
                if (outcome === 'built') started(slot, generation);
                emit(slot, generation, { phase: 'finished', outcome, ...(reason !== undefined ? { reason } : {}), ...(builder === 'gpu' ? { gpuMs: gpuMs ?? null } : {}) });
            },
        };
    }

    /** Starts the drift rebuild of the deforming mesh whose refit has drifted longest, from its latest pose. */
    private startDriftRebuild(): void {
        const deforming = this.deforming;
        const builder = this.firstTreesReady ? this.firstTrees : null;
        if (!deforming || !builder) return;
        const slot = deforming.rebuildDue(this.updates);
        if (slot === null) return;
        const state = this.meshes.get(slot);
        if (!state || state.gpu === 'building' || state.tinybvh === 'building') return;
        const geometry = deforming.rebuildGeometry(slot);
        if (!geometry) return;
        const started = this.startGpuBuilds(builder, [{ slot, generation: state.generation, geometry, ...this.adoptLeading(slot, state.triangleCount) }], { readLayouts: true, rebuild: true });
        deforming.rebuildStarted(slot, started);
    }

    private gpuBatchFinished(result: GpuTreeBatchResult, rebuild: boolean, capped: boolean, report: BuildReporter, nodeFormat: NodeFormat): void {
        if (!this.wideFormat || this.disposed || result.built.length === 0 || !this.wideCollapse) {
            this.finishGpuBatch(result, rebuild, capped, report, nodeFormat, null);
            return;
        }
        // Wide scenes: collapse the batch's trees on the GPU first; they arrive with their wide sizes.
        const collapse = this.wideCollapse;
        const byOutputs = new Map<GpuTreeOutputs, GpuBuiltTree[]>();
        for (const built of result.built) byOutputs.set(built.outputs, [...(byOutputs.get(built.outputs) ?? []), built]);
        const jobs = [...byOutputs].map(([outputs, trees]) => {
            const encoder = this.device.createCommandEncoder({ label: `${this.label} wide collapse` });
            const run = collapse.encode(
                encoder,
                outputs.nodes,
                outputs.triangles,
                // A deforming mesh's tree gets its refit map: the GPU refit and CPU poses repack its wide nodes through it.
                trees.map((built) => ({
                    srcNode: built.tree.nodeOffset,
                    nodeCount: built.tree.nodeCount,
                    srcTriangle: built.tree.triangleOffset,
                    triangleCount: built.tree.triangleCount,
                    maxDepth: built.tree.maxDepth,
                    refitMap: this.deformingSlot(built.slot),
                })),
            );
            this.device.queue.submit([encoder.finish()]);
            return run.counts().then(
                (counts) => ({ outputs, trees, run, counts, error: null as string | null }),
                (error: unknown) => ({ outputs, trees, run, counts: null, error: describe(error) }),
            );
        });
        void Promise.all(jobs).then((done) => {
            if (this.disposed) {
                for (const job of done) job.run.destroy();
                this.finishGpuBatch(result, rebuild, capped, report, nodeFormat, null);
                return;
            }
            const wide = new Map<GpuBuiltTree, { run: WideCollapseRun; count: WideCollapseOutput }>();
            const failed: string[] = [];
            for (const job of done) {
                if (!job.counts) {
                    job.run.destroy();
                    failed.push(job.error ?? 'the collapse failed');
                    continue;
                }
                this.wideRuns.set(job.outputs, job.run);
                job.trees.forEach((built, index) => wide.set(built, { run: job.run, count: job.counts![index] }));
            }
            if (failed.length > 0) this.warn(`@pmndrs/bvh: the GPU wide collapse failed (${failed[0]}), so those meshes wait for tinybvh`);
            this.finishGpuBatch(result, rebuild, capped, report, nodeFormat, wide);
        });
    }

    private finishGpuBatch(result: GpuTreeBatchResult, rebuild: boolean, capped: boolean, report: BuildReporter, nodeFormat: NodeFormat, wide: Map<GpuBuiltTree, { run: WideCollapseRun; count: WideCollapseOutput }> | null): void {
        this.lastGpuBuildMs = result.buildMs;
        if (result.failure === null) {
            this.gpuBatches++;
            this.gpuBuildMs += result.buildMs;
            if (typeof result.gpuMs === 'number') this.gpuBuildTimestampMs = (this.gpuBuildTimestampMs ?? 0) + result.gpuMs;
        }
        const batchOutputs = new Set(result.built.map((built) => built.outputs));
        for (const outputs of batchOutputs) {
            // Counted here from now on (the builder counted them until this claim).
            outputs.claim();
            if (this.disposed) outputs.destroy();
            else this.liveOutputs.add(outputs);
        }
        if (this.disposed) return;
        const gpuMs = result.gpuMs ?? null;
        const refuse = (slot: number, generation: number, reason: string): void => {
            report.finished(slot, generation, 'refused', reason, gpuMs);
            if (rebuild) this.deforming?.rebuildRefused(slot);
            else this.gpuRefused(slot, generation, reason);
        };
        for (const { slot, generation, reason } of result.refused) refuse(slot, generation, reason);
        if (result.failure) this.warn(`@pmndrs/bvh: ${result.failure}, so ${rebuild ? 'the mesh keeps its refit tree' : 'the meshes wait for tinybvh'}`);
        for (const built of result.built) {
            // A copying quantized scene packs f32 trees on the way in, so a builder that doesn't write quantized nodes is still fine.
            const packsOnCopy = built.outputs.nodeFormat === 'f32' && this.nodeFormat === 'quantized' && this.gpuTreeOutputs === 'copy';
            if (built.outputs.nodeFormat !== nodeFormat && !packsOnCopy) {
                // Quantized trees are copied only when the scene asked for them (gpuQuantizeOnEmit); adopted ones must be what it asked for.
                const reason = `the first-tree builder returned ${built.outputs.nodeFormat} nodes; SceneTrees asked for ${nodeFormat} GPU trees`;
                if (this.currentState(built.slot, built.generation)) {
                    this.warn(`@pmndrs/bvh: ${reason}`);
                    refuse(built.slot, built.generation, reason);
                }
                this.releaseOutputs(built.outputs);
                continue;
            }
            const state = this.currentState(built.slot, built.generation);
            if (!state || built.tree.maxDepth > this.gpuMaxDepth) {
                if (state) refuse(built.slot, built.generation, `the GPU tree is ${built.tree.maxDepth} levels deep, more than gpuMaxDepth (${this.gpuMaxDepth})`);
                else report.finished(built.slot, built.generation, 'cancelled', this.goneReason(built.slot), gpuMs);
                // Never copied: let go at once (a capped build's next batch waits for it).
                this.releaseOutputs(built.outputs);
                continue;
            }
            const collapsed = wide?.get(built);
            if (wide && (!collapsed || collapsed.count.stackNeed > WIDE_MESH_STACK_SIZE[this.wideFormat!])) {
                // Wide scenes: no wide tree (the collapse failed) or one the mesh walk's stack can't hold.
                refuse(built.slot, built.generation, collapsed ? `the GPU-collapsed tree needs ${collapsed.count.stackNeed} stack entries, more than the mesh walk has` : 'the GPU wide collapse failed');
                this.releaseOutputs(built.outputs);
                continue;
            }
            if (state.deforming && !built.layout) {
                // A deforming mesh's refit (the GPU's, and setPoseCpu's) takes the tree's shape from its layout. Without it the mesh
                // would stay in the pose it was built in, for good with refine: false (pmndrs/bvh#8): tinybvh's tree has one.
                const reason = "the GPU tree came without its layout (the readback failed, or the first-tree builder ignored readLayouts), which a deforming mesh's refit needs";
                this.warn(`@pmndrs/bvh: mesh ${built.slot}: ${reason}, so ${rebuild ? 'the mesh keeps its refit tree' : 'the mesh waits for tinybvh'}`);
                refuse(built.slot, built.generation, reason);
                this.releaseOutputs(built.outputs);
                continue;
            }
            report.finished(built.slot, built.generation, 'built', undefined, gpuMs);
            // The batch has read the mesh's arrays (GPU-only meshes keep theirs until now, for a fallback).
            this.gpuReadsGeometryLater.delete(built.slot);
            if (!this.refine && !rebuild && state.tinybvh === 'none') state.geometry = null;
            // A rebuild's mesh already had its first tree: its state stays as the first builds left it.
            if (!rebuild) state.gpu = 'built';
            this.gpuTreesBuilt++;
            if (collapsed) {
                // Placed with the wide tree's size; the copy reads the collapse's output (copyGpuTree).
                const widened: GpuBuiltTree = { ...built, tree: { ...built.tree, nodeCount: collapsed.count.nodeCount } };
                this.arrived.push({ source: 'gpu', slot: built.slot, generation: built.generation, built: widened, rebuild, wide: collapsed });
            } else {
                this.arrived.push({ source: 'gpu', slot: built.slot, generation: built.generation, built, rebuild });
            }
        }
        if (capped) this.storeBetweenUpdates(batchOutputs);
        this.reconcileReserve();
        this.samplePeak();
        this.notifyWaiters();
    }

    private gpuRefused(slot: number, generation: number, reason: string): void {
        const state = this.currentState(slot, generation);
        if (!state) return;
        state.gpu = 'refused';
        state.fallbackReason = reason;
        this.gpuTreesRefused++;
        this.reconcileReserve();
        // GPU-only (refine: false): tinybvh builds the meshes the GPU couldn't, the declared fallback.
        if (!this.refine && state.tinybvh === 'none' && state.geometry !== null && !this.disposed) {
            state.tinybvh = 'building';
            this.startTinybvhBuild(state);
            this.notifyWaiters();
        }
    }

    private startTinybvhBuild(state: MeshSlot): void {
        const geometry = state.geometry!;
        const generation = state.generation;
        state.geometry = null;
        state.abort = new AbortController();
        this.pendingTinybvh++;
        const report = this.buildReporter('tinybvh', false, [{ slot: state.slot, generation }]);
        // A capped GPU build that hasn't uploaded this mesh yet still reads its arrays: copy them into the worker instead.
        // Deleted first, whatever the rest says: an entry left behind would outlive the build.
        const readsLater = this.gpuReadsGeometryLater.delete(state.slot);
        // A merged group's geometry moves only when it shares no array with its version's, which a later regroup slices (an
        // indexed group's welded copy, whose flags are its own, moves; a records group's geometry is the version's, copied).
        const own = state.merge?.merge.geometry;
        const groupArrays = own !== undefined && [geometry.positions, geometry.indices, geometry.triangleFlags].some((array) => array && (array === own.positions || array === own.indices || array === own.triangleFlags));
        const transferInput = ((state.group >= 0 && !groupArrays) || this.transferGeometry) && !readsLater && !groupArrays;
        const finished = (bvh: MeshBvh | null): void => {
            this.pendingTinybvh--;
            const current = this.disposed ? undefined : this.currentState(state.slot, generation);
            if (current) {
                current.abort = null;
                let wide: { binary: MeshBvh; tree: WideMeshTree } | undefined;
                if (bvh && this.hasAppTree(state.slot, generation)) {
                    // The app placed the mesh's tree (placeTree) after this build had already answered: it is final.
                    report.finished(state.slot, generation, 'cancelled', "the app placed the mesh's tree");
                    bvh = null;
                } else if (bvh && this.wideFormat) {
                    // Collapsed in the worker (MeshBvhBuildOptions.wideNodes); here only if it came without (a custom pool).
                    const { wide: collapsed, ...binary } = bvh;
                    const tree = collapsed?.nodeFormat === this.wideFormat ? collapsed : convertToWide(binary, this.wideFormat);
                    if (tree.stackNeed > WIDE_MESH_STACK_SIZE[this.wideFormat]) {
                        const reason = `the ${this.wideFormat} tree needs ${tree.stackNeed} stack entries, more than the mesh walk has (${WIDE_MESH_STACK_SIZE[this.wideFormat]})`;
                        current.fallbackReason = current.fallbackReason ? `${current.fallbackReason}; ${reason}` : reason;
                        this.warn(`@pmndrs/bvh: ${reason}, so it is not used`);
                        report.finished(state.slot, generation, 'refused', reason);
                        bvh = null;
                    } else {
                        wide = { binary, tree };
                        bvh = { ...binary, nodes: tree.nodes, nodeCount: tree.nodeCount, triangles: reorderTriangles(binary.triangles, this.triangleBytes, tree.triangleOrder), maxDepth: tree.stackNeed };
                        report.finished(state.slot, generation, 'built');
                    }
                } else if (bvh && bvh.maxDepth > this.gpuMaxDepth) {
                    // Refused like a too-deep GPU tree: the mesh keeps the tree it has (or gets none), and the trace stack stays safe.
                    const reason = `tinybvh's tree is ${bvh.maxDepth} levels deep, more than gpuMaxDepth (${this.gpuMaxDepth})`;
                    current.fallbackReason = current.fallbackReason ? `${current.fallbackReason}; ${reason}` : reason;
                    this.warn(`@pmndrs/bvh: ${reason}, so it is not used`);
                    report.finished(state.slot, generation, 'refused', reason);
                    bvh = null;
                } else if (bvh) report.finished(state.slot, generation, 'built');
                current.tinybvh = bvh ? 'built' : 'failed';
                if (bvh) this.arrived.push({ source: 'tinybvh', slot: state.slot, generation, bvh, ...(wide ? { wide } : {}) });
            } else {
                report.finished(state.slot, generation, 'cancelled', this.goneReason(state.slot));
            }
            this.notifyWaiters();
        };
        const onStart = () => report.started(state.slot, generation);
        this.pool.build(geometry, this.tinybvhOptions(state.slot), { signal: state.abort.signal, transferInput, onStart }).then(finished, (error: unknown) => {
            const cancelled = error instanceof Error && error.name === 'AbortError';
            if (!this.disposed && !cancelled) this.buildFailure = new Error(`@pmndrs/bvh: building a mesh tree with tinybvh failed: ${describe(error)}`);
            report.finished(state.slot, generation, cancelled ? 'cancelled' : 'failed', describe(error));
            finished(null);
        });
    }

    /** The app placed the mesh's tree, or one waits for the next update (placeTree), for this version of the mesh. */
    private hasAppTree(slot: number, generation: number): boolean {
        const placed = this.placed.get(slot);
        return (placed?.app === true && placed.generation === generation) || this.arrived.some((tree) => tree.source === 'tinybvh' && tree.app === true && tree.slot === slot && tree.generation === generation);
    }

    /** Why a build's mesh version is gone: the mesh was removed, or given new geometry. */
    private goneReason(slot: number): string {
        return this.meshes.has(slot) ? 'the mesh was given new geometry (replaceMesh)' : 'the mesh was removed';
    }

    /** The mesh has a tree of its current geometry placed: a reshaped mesh's old tree doesn't count (replaceMesh). */
    private hasCurrentTree(state: MeshSlot): boolean {
        return this.placed.get(state.slot)?.generation === state.generation;
    }

    private currentState(slot: number, generation: number): MeshSlot | undefined {
        const state = this.meshes.get(slot);
        return state && state.generation === generation ? state : undefined;
    }

    private holdsRefinement(slot: number): boolean {
        return this.refinementHold !== null && this.refinementHold(slot);
    }

    /** Meshes (with instances, or merged groups) whose current version has no tree yet and still has one coming. */
    private meshesWaitingForFirstTree(): number {
        let waiting = 0;
        const adoptionPending = this.gpuTreeOutputs === 'adopt' && this.nothingStored();
        const loadBatchBuilding = adoptionPending && this.loadBatchBuilding();
        for (const state of this.meshes.values()) {
            if (state.mergedInto !== null || !this.inUse(state)) continue;
            // A reshaped mesh's old tree doesn't count: it waits for its current geometry's first tree.
            if (this.hasCurrentTree(state)) continue;
            // An arrived tree counts (it is placed at the next update), except a tinybvh tree that waits: the same rule as takeArrived's.
            const waitsForGpu = this.tinybvhTreeWaits(state, state.gpu === 'building', adoptionPending, loadBatchBuilding);
            const gpuWaits = loadBatchBuilding && this.deformingSlot(state.slot);
            const arrived = this.arrived.some((tree) => tree.slot === state.slot && tree.generation === state.generation && (tree.source === 'gpu' ? !gpuWaits : tree.app === true || !waitsForGpu));
            if (arrived) continue;
            if (state.gpu === 'building' || state.tinybvh === 'building') waiting++;
        }
        return waiting;
    }

    /**
     * Whether a mesh's arrived tinybvh tree waits rather than being placed at
     * the next update: held while the GPU's tree comes first
     * (`holdRefinements`), or while the buffers wait for an adoption. One rule
     * for `takeArrived` (what an update places) and `whenBuilt` (what counts
     * as arrived), so they never disagree. Except: while a capped batch waits
     * for an update (`outputsWaitingForUpdate`), a mesh with no tree whose GPU
     * build hasn't arrived takes tinybvh's tree rather than wait behind it.
     */
    private tinybvhTreeWaits(state: MeshSlot, gpuTreeFirst: boolean, waitForAdoption: boolean, loadBatchBuilding: boolean): boolean {
        if (this.outputsWaitingForUpdate.size > 0 && state.gpu === 'building' && !this.hasCurrentTree(state)) return false;
        return (gpuTreeFirst && this.holdsRefinement(state.slot)) || (waitForAdoption && (state.gpu === 'building' || loadBatchBuilding));
    }

    /** The mesh was added as deforming (with or without the GPU refit: its first trees come in a batch of their own, with layouts). */
    private deformingSlot(slot: number): boolean {
        return this.meshes.get(slot)?.deforming ?? false;
    }

    /** No tree is placed, and none stored for the next update: the storages are empty (what adoption needs). */
    private nothingStored(): boolean {
        return this.placed.size === 0 && !this.arrived.some((tree) => tree.source === 'gpu' && tree.stored !== undefined);
    }

    /** A first-tree GPU build of a mesh that doesn't deform (the main load batch, for adoption) is still running. */
    private loadBatchBuilding(): boolean {
        for (const state of this.meshes.values()) if (state.gpu === 'building' && !state.deforming) return true;
        return false;
    }

    /**
     * A group's next version starts at the next update (members leave, and its
     * current version is placed): it counts as waiting, as a mesh added since
     * the last update does. One behind a version still building doesn't: that
     * version counts, and the update that places it asks for the next.
     */
    private regroupsToStart(): boolean {
        for (const id of this.regroupAsked) {
            const state = this.meshes.get(groupKey(id));
            if (state && this.hasCurrentTree(state)) return true;
        }
        return false;
    }

    private notifyWaiters(): void {
        if (this.builtWaiters.length > 0 && this.newMeshes.length === 0 && !this.regroupsToStart() && this.meshesWaitingForFirstTree() === 0) for (const resolve of this.builtWaiters.splice(0)) resolve();
        if (this.pendingTinybvh === 0 && this.newMeshes.length === 0) for (const resolve of this.refinedWaiters.splice(0)) resolve();
    }

    /**
     * The finished builds to place this update, for meshes still in the version
     * they were built from. A GPU tree whose mesh already has tinybvh's is
     * dropped: it would only be worse. Held tinybvh trees (`holdRefinements`)
     * wait while the mesh's GPU build runs or would replace its GPU tree. With
     * `gpuTreeOutputs: 'adopt'`, tinybvh trees also wait while nothing is placed
     * and the mesh's GPU build (or the main load batch) is running, and so do a
     * deforming mesh's GPU trees while the main load batch runs, so the load
     * batch finds the buffers empty.
     */
    private takeArrived(): ArrivedTree[] {
        const taken: ArrivedTree[] = [];
        const waiting: ArrivedTree[] = [];
        const tinybvhNow = new Set<number>();
        /** Slots getting an app's tree now (placeTree): a GPU tree dropped for them was not beaten by tinybvh. */
        const appNow = new Set<number>();
        const gpuQueued = new Set(this.arrived.filter((tree) => tree.source === 'gpu' && !tree.rebuild && this.currentState(tree.slot, tree.generation)).map((tree) => tree.slot));
        const waitForAdoption = this.gpuTreeOutputs === 'adopt' && this.nothingStored();
        const loadBatchBuilding = waitForAdoption && this.loadBatchBuilding();
        for (const tree of this.arrived) {
            const state = this.currentState(tree.slot, tree.generation);
            if (!state || tree.source !== 'tinybvh') continue;
            const placed = this.placed.get(tree.slot);
            const gpuTreeFirst = state.gpu === 'building' || (placed?.source === 'gpu' && placed.generation === tree.generation) || gpuQueued.has(tree.slot);
            // An app's tree (placeTree) is placed at once: holdRefinements and adoption hold tinybvh's only.
            if (!tree.app && this.tinybvhTreeWaits(state, gpuTreeFirst, waitForAdoption, loadBatchBuilding)) {
                waiting.push(tree);
            } else {
                taken.push(tree);
                tinybvhNow.add(tree.slot);
                if (tree.app) appNow.add(tree.slot);
            }
        }
        for (const tree of this.arrived) {
            if (tree.source !== 'gpu') continue;
            if (loadBatchBuilding && !tree.rebuild && this.deformingSlot(tree.slot) && this.currentState(tree.slot, tree.generation)) {
                // A deforming mesh's own batch waits for the main load batch, which is the one to adopt.
                waiting.push(tree);
                continue;
            }
            const placed = this.placed.get(tree.slot);
            const hasTinybvhTree = tinybvhNow.has(tree.slot) || (placed?.source === 'tinybvh' && placed.generation === tree.generation);
            const state = this.currentState(tree.slot, tree.generation);
            // A drift rebuild is newer than any tree its mesh has (built from a later pose), tinybvh's too.
            if (state && (tree.rebuild || !hasTinybvhTree)) {
                taken.push(tree);
            } else {
                if (state && hasTinybvhTree && state.fallbackReason === null && !appNow.has(tree.slot) && !placed?.app) state.fallbackReason = "tinybvh's tree arrived before the GPU's";
                if (tree.rebuild) this.deforming?.rebuildRefused(tree.slot);
                if (tree.stored) {
                    // Stored between updates, never placed: its ranges hold nothing anyone traces.
                    this.nodes.release(tree.stored.nodeOffset - this.nodeLeading, tree.built.tree.nodeCount + this.nodeLeading);
                    this.triangles.release(tree.stored.triangleOffset - tree.stored.triangleLeading, tree.built.tree.triangleCount + tree.stored.triangleLeading);
                } else {
                    this.outputsToRelease.push(tree.built.outputs);
                }
            }
        }
        // A merged group's new version waits for the update where the members it leaves out can be traced on their own.
        const placedNow = new Set(taken.map((tree) => tree.slot));
        const gated = new Set<number>();
        for (const tree of taken) {
            const state = this.meshes.get(tree.slot);
            if (state?.merge && this.groupTreeWaits(state, placedNow)) gated.add(tree.slot);
        }
        if (gated.size > 0) {
            for (const tree of taken) if (gated.has(tree.slot)) waiting.push(tree);
            taken.splice(0, taken.length, ...taken.filter((tree) => !gated.has(tree.slot)));
        }
        // A mesh whose first tree is tinybvh's, with the GPU tree still building: say why.
        for (const tree of taken) {
            if (tree.source !== 'tinybvh' || tree.app) continue;
            const state = this.meshes.get(tree.slot)!;
            if (!this.hasCurrentTree(state) && state.gpu === 'building' && state.fallbackReason === null) state.fallbackReason = "tinybvh's tree arrived before the GPU's";
        }
        this.arrived = waiting;
        return taken;
    }

    private releaseTree(slot: number): void {
        const tree = this.placed.get(slot);
        if (!tree) return;
        this.nodes.release(tree.nodeOffset - this.nodeLeading, tree.nodeCount + this.nodeLeading);
        this.triangles.release(tree.triangleOffset - tree.triangleLeading, tree.triangleCount + tree.triangleLeading);
        this.forgetTree(slot);
    }

    /** Everything of {@link releaseTree} but freeing the ranges. */
    private forgetTree(slot: number): void {
        this.placed.delete(slot);
        this.deepestMeshStale = true;
        this.gpuTopLevel?.setMeshTree(this.tableSlot(slot), null);
        this.deforming?.treeReleased(slot);
    }

    private releaseOutputs(outputs: GpuTreeOutputs): void {
        outputs.release();
        if (outputs.isDestroyed) {
            this.liveOutputs.delete(outputs);
            // Wide scenes: the batch's collapse job goes with its outputs.
            this.wideRuns.get(outputs)?.destroy();
            this.wideRuns.delete(outputs);
        }
    }

    /**
     * Places arrived trees: tinybvh's written from the CPU, GPU ones copied out
     * of their batch's buffers in `encoder` after any growth copies, or (adopt)
     * served in place; trees a capped batch stored between updates only get
     * their placement. Merged groups get their identity written after.
     *
     * All or nothing: the ranges of every tree are planned first, both storages'
     * growths checked against the device's limits, and only then is anything
     * grown, written or recorded. On a failure it throws with the encoder
     * untouched and the scene as it was (the trees stay queued for the next update).
     */
    private placeTrees(encoder: GPUCommandEncoder, arrived: readonly ArrivedTree[]): void {
        const replaced = new Map<number, ReplacedTree>();
        for (const tree of arrived) {
            const old = this.placed.get(tree.slot);
            if (old) replaced.set(tree.slot, { builtBy: builtBy(old), generation: old.generation });
        }

        if (this.gpuTreeOutputs === 'adopt') {
            const batch = this.adoptableBatch(arrived);
            if (batch) {
                this.adoptLoadBatch(encoder, batch, replaced);
                // The others are placed at the next update, into the adopted buffers: nothing can fail after an adoption.
                const adopted = new Set<ArrivedTree>(batch);
                this.arrived.push(...arrived.filter((tree) => !adopted.has(tree)));
                return;
            }
        }

        // The room of meshes getting a tree now is not needed any more: give it back first, so these trees can use it.
        this.reconcileReserve(new Set(arrived.map((tree) => tree.slot)));
        const sizes = arrived.map(treeSize);
        // Trees stored between updates are in the buffers already; the others need ranges.
        const fresh = arrived.flatMap((tree, index) => (tree.source === 'gpu' && tree.stored ? [] : [index]));
        // Quantized: a tree's node range starts with its frame slot.
        const nodeCounts = fresh.map((index) => sizes[index].nodeCount + this.nodeLeading);
        // Indexed: a tree's range starts with its leading units (header, side tables).
        const leadings = fresh.map((index) => this.leadingOf(arrived[index].slot, sizes[index].triangleCount));
        const triangleCounts = fresh.map((index, at) => sizes[index].triangleCount + leadings[at]);
        const fromReserve = fresh.map((index) => arrived[index].source === 'gpu');
        // The replaced trees' ranges are freed in the allocators first, so a new tree can take its old range; undone on a failure.
        const oldSlots = [...replaced.keys()];
        const oldTrees = oldSlots.map((slot) => this.placed.get(slot)!);
        for (const old of oldTrees) {
            this.nodes.release(old.nodeOffset - this.nodeLeading, old.nodeCount + this.nodeLeading);
            this.triangles.release(old.triangleOffset - old.triangleLeading, old.triangleCount + old.triangleLeading);
        }
        let nodeRanges: TakenRanges | null;
        let triangleRanges: TakenRanges | null;
        try {
            nodeRanges = takeRanges(this.nodes, this.reserve.nodes, nodeCounts, fromReserve);
            triangleRanges = takeRanges(this.triangles, this.reserve.triangles, triangleCounts, fromReserve);
            try {
                // Both checks before either growth: they succeed or fail together.
                if (nodeRanges === null) this.nodes.checkGrowth(sum(nodeCounts));
                if (triangleRanges === null) this.triangles.checkGrowth(sum(triangleCounts));
            } catch (error) {
                nodeRanges?.undo();
                triangleRanges?.undo();
                throw error;
            }
        } catch (error) {
            for (const old of oldTrees) {
                this.nodes.reserve(old.nodeOffset - this.nodeLeading, old.nodeCount + this.nodeLeading);
                this.triangles.reserve(old.triangleOffset - old.triangleLeading, old.triangleCount + old.triangleLeading);
            }
            this.arrived.push(...arrived);
            throw error;
        }

        // From here on nothing throws: forget the replaced trees, grow, write and copy.
        for (const slot of oldSlots) this.forgetTree(slot);
        const gpuSizes = fresh.filter((_, at) => fromReserve[at]).map((index) => sizes[index]);
        const growth = this.grow(encoder, nodeRanges === null ? nodeCounts : null, triangleRanges === null ? triangleCounts : null, gpuSizes, arrived);
        const nodeOffsets = nodeRanges?.offsets ?? growth.nodeOffsets!;
        const triangleOffsets = triangleRanges?.offsets ?? growth.triangleOffsets!;
        if (growth.grew) this.encoderWritesStorage = true;

        const freshAt = new Map(fresh.map((index, at) => [index, at]));
        // Capped: a GPU tree that waited for this update is copied in a submit of its own (to the fresh ranges, which
        // nothing in `encoder` touches), so its outputs go now and the queue behind it starts this frame.
        const ownCopies = this.maxBatchBytes !== undefined ? this.device.createCommandEncoder({ label: `${this.label} waiting batch copy` }) : null;
        const copiedNow: GpuTreeOutputs[] = [];
        const quantizeHere = this.pendingQuantize();
        const quantizeOwn = this.pendingQuantize();
        arrived.forEach((tree, index) => {
            const size = sizes[index];
            if (tree.source === 'gpu' && tree.stored) {
                this.recordPlacement(tree, size, tree.stored.nodeOffset, tree.stored.triangleOffset, replaced.get(tree.slot) ?? null, tree.stored.triangleLeading);
                return;
            }
            const at = freshAt.get(index)!;
            const nodeOffset = nodeOffsets[at] + this.nodeLeading;
            const triangleOffset = triangleOffsets[at] + leadings[at];
            const state = this.meshes.get(tree.slot)!;
            if (tree.source === 'tinybvh') {
                this.writeTinybvhNodes(tree.bvh, nodeOffset);
                if (this.indexed) {
                    this.writeIndexedTree(state, tree.bvh, triangleOffset, leadings[at]);
                } else {
                    if (state.merge) writeMergedTriangleIdentity(tree.bvh.triangles, state.merge.merge, 0, tree.bvh.triangleCount);
                    this.triangles.write(triangleOffset, tree.bvh.triangles, size.triangleCount * TRIANGLE_BYTES);
                }
            } else if (ownCopies) {
                this.copyGpuTree(ownCopies, tree, size, nodeOffset, triangleOffset, quantizeOwn);
                copiedNow.push(tree.built.outputs);
            } else {
                this.copyGpuTree(encoder, tree, size, nodeOffset, triangleOffset, quantizeHere);
                // Let go of at the next update, once the caller has submitted these copies.
                this.outputsToRelease.push(tree.built.outputs);
                this.encoderWritesStorage = true;
            }
            // The tree's own sizes, at the scene's offsets (a GPU tree's range also carries its offsets in the batch's buffers).
            this.recordPlacement(tree, size, nodeOffset, triangleOffset, replaced.get(tree.slot) ?? null, leadings[at]);
        });
        if (quantizeHere) this.quantizeJobsToRelease.push(...quantizeHere.flush(this.device, encoder, this.nodes.buffer, `${this.label} quantize`));
        if (ownCopies && copiedNow.length > 0) {
            if (quantizeOwn) this.quantizeJobsToRelease.push(...quantizeOwn.flush(this.device, ownCopies, this.nodes.buffer, `${this.label} quantize`));
            this.device.queue.submit([ownCopies.finish()]);
            for (const outputs of copiedNow) this.releaseOutputs(outputs);
        }
        this.reconcileReserve();
    }

    /** `quantizeJobs: 'batched'`: a gatherer for one encoder's quantize work; null per tree. */
    private pendingQuantize(): PendingQuantize | null {
        return this.batchQuantize && this.nodeFormat === 'quantized' ? new PendingQuantize() : null;
    }

    /**
     * Records a GPU tree's copy out of its batch's buffers into the scene's, and a merged group's identity pass after it.
     * Quantized: its nodes are packed by a pass of their own, or (`quantize`, batched) by the pass the caller flushes into the encoder after.
     */
    private copyGpuTree(encoder: GPUCommandEncoder, tree: GpuArrivedTree, size: TreeSize, nodeOffset: number, triangleOffset: number, quantize: PendingQuantize | null = null): void {
        const { outputs, tree: built } = tree.built;
        if (tree.wide) {
            // Wide: the collapse's nodes, and CWBVH's triangles in its leaves' order (BVH4 keeps the batch's).
            const { run, count } = tree.wide;
            encoder.copyBufferToBuffer(run.output, count.dstNode * this.nodeBytes, this.nodes.buffer, nodeOffset * this.nodeBytes, size.nodeCount * this.nodeBytes);
            const bytes = this.triangleBytes;
            if (count.dstTriangle >= 0) encoder.copyBufferToBuffer(run.output, run.nodeRegionBytes + count.dstTriangle * bytes, this.triangles.buffer, triangleOffset * bytes, size.triangleCount * bytes);
            else encoder.copyBufferToBuffer(outputs.triangles, built.triangleOffset * bytes, this.triangles.buffer, triangleOffset * bytes, size.triangleCount * bytes);
            this.writeGpuTreeIdentity(encoder, tree.slot, triangleOffset, size.triangleCount);
            return;
        }
        if (outputs.nodeFormat === 'quantized') {
            // H-PLOC wrote them quantized (gpuQuantizeOnEmit): the frame slot and the nodes, as they are.
            encoder.copyBufferToBuffer(outputs.nodes, (built.nodeOffset - 1) * QUANTIZED_NODE_BYTES, this.nodes.buffer, (nodeOffset - 1) * QUANTIZED_NODE_BYTES, (size.nodeCount + 1) * QUANTIZED_NODE_BYTES);
        } else if (this.nodeFormat === 'quantized' && quantize) {
            // f32 batch nodes, packed by the one batched pass the caller flushes into the encoder after.
            quantize.add(outputs.nodes, { sourceNodeOffset: built.nodeOffset, targetRootSlot: nodeOffset, nodeCount: size.nodeCount });
        } else if (this.nodeFormat === 'quantized') {
            // The batch's nodes are f32: packed into the frame slot and the nodes on the way in.
            const job = nodeQuantizerFor(this.device).prepare(outputs.nodes, this.nodes.buffer, [{ sourceNodeOffset: built.nodeOffset, targetRootSlot: nodeOffset, nodeCount: size.nodeCount }], `${this.label} quantize`);
            job.encode(encoder);
            this.quantizeJobsToRelease.push(job);
        } else {
            encoder.copyBufferToBuffer(outputs.nodes, built.nodeOffset * BVH_NODE_BYTES, this.nodes.buffer, nodeOffset * BVH_NODE_BYTES, size.nodeCount * BVH_NODE_BYTES);
        }
        const bytes = this.triangleBytes;
        encoder.copyBufferToBuffer(outputs.triangles, built.triangleOffset * bytes, this.triangles.buffer, triangleOffset * bytes, size.triangleCount * bytes);
        this.writeGpuTreeIdentity(encoder, tree.slot, triangleOffset, size.triangleCount);
    }

    /**
     * A GPU tree's identity in the storage, at `triangleOffset`: a merged
     * group's (the identity pass, in `encoder`), or an indexed mesh's leading
     * units (its header and material table, written now). Records of an
     * unmerged mesh need none. `encoder` may be null when the mesh is not merged.
     */
    private writeGpuTreeIdentity(encoder: GPUCommandEncoder | null, slot: number, triangleOffset: number, triangleCount: number): void {
        const state = this.meshes.get(slot)!;
        const vertexBase = state.vertices?.offset ?? 0;
        if (state.merge) this.identity.encode(encoder!, this.triangles.buffer, state.merge.merge, triangleOffset, triangleCount, this.indexed ? { vertexBase } : undefined);
        else if (this.indexed) {
            const leading = this.leadingOf(slot, triangleCount);
            const words = new Uint32Array(leading * INDEXED_TRIANGLE_WORDS);
            writeIndexedMeshHeader(words, leading, vertexBase, state.materialCodes);
            this.triangles.write(triangleOffset - leading, words);
        }
    }

    /**
     * Grows the storages whose counts are given (checked to fit before), with
     * room for every count after the high-water mark, and with a capped load's
     * reserve for the GPU trees still to come; returns the counts' ranges.
     * The growth copies every range that holds a tree: placed, and stored
     * between updates.
     */
    private grow(
        encoder: GPUCommandEncoder,
        nodeCounts: readonly number[] | null,
        triangleCounts: readonly number[] | null,
        gpuSizes: readonly TreeSize[],
        arriving: readonly ArrivedTree[],
    ): { nodeOffsets: number[] | null; triangleOffsets: number[] | null; grew: boolean } {
        if (!nodeCounts && !triangleCounts) return { nodeOffsets: null, triangleOffsets: null, grew: false };
        const gpuNodes = sum(gpuSizes.map((size) => size.nodeCount + this.nodeLeading));
        const gpuTriangles = sum(gpuSizes.map((size) => size.triangleCount));
        if (gpuTriangles > 0) this.reserveNodesPerTriangle = gpuNodes / gpuTriangles;
        // A capped load's later batches are still coming: grow once for them too, not by doubling batch after batch.
        const target = this.reserveTarget(new Set(arriving.map((tree) => tree.slot)));
        const residentNodes = [...this.placed.values()].map((tree) => ({ offset: tree.nodeOffset - this.nodeLeading, count: tree.nodeCount + this.nodeLeading }));
        const residentTriangles = [...this.placed.values()].map((tree) => ({ offset: tree.triangleOffset - tree.triangleLeading, count: tree.triangleCount + tree.triangleLeading }));
        for (const tree of [...arriving, ...this.arrived]) {
            if (tree.source !== 'gpu' || !tree.stored) continue;
            residentNodes.push({ offset: tree.stored.nodeOffset - this.nodeLeading, count: tree.built.tree.nodeCount + this.nodeLeading });
            residentTriangles.push({ offset: tree.stored.triangleOffset - tree.stored.triangleLeading, count: tree.built.tree.triangleCount + tree.stored.triangleLeading });
        }
        let nodeOffsets: number[] | null = null;
        let triangleOffsets: number[] | null = null;
        if (nodeCounts) {
            // Room for tinybvh's swaps, which come only with `refine`: GPU-only scenes (refine: false) keep their GPU trees.
            const headroom = gpuSizes.length > 0 && this.refine ? GPU_TREE_NODE_HEADROOM : 0;
            const extra = sum(nodeCounts);
            const reserve = fitReserve(this.nodes, extra, Math.max(0, target.nodes - this.reserve.nodes.units));
            this.nodes.grow(encoder, extra + reserve, residentNodes, headroom);
            nodeOffsets = allocateGrown(this.nodes, nodeCounts);
            this.reserve.nodes.add(this.nodes, reserve);
        }
        if (triangleCounts) {
            const extra = sum(triangleCounts);
            const reserve = fitReserve(this.triangles, extra, Math.max(0, target.triangles - this.reserve.triangles.units));
            this.triangles.grow(encoder, extra + reserve, residentTriangles);
            triangleOffsets = allocateGrown(this.triangles, triangleCounts);
            this.reserve.triangles.add(this.triangles, reserve);
        }
        return { nodeOffsets, triangleOffsets, grew: true };
    }

    /**
     * With `gpuMaxBatchBytes`, the room the meshes whose GPU build is still to
     * come need (not `arriving`, which get a tree now): their triangles
     * exactly, their nodes at the GPU trees' last nodes per triangle. A mesh
     * removed, refused, or with a tree already (tinybvh's came first) needs
     * none. Without a cap, none: today's growth.
     */
    private reserveTarget(arriving: ReadonlySet<number> = new Set()): { nodes: number; triangles: number } {
        if (this.maxBatchBytes === undefined) return { nodes: 0, triangles: 0 };
        let triangles = 0;
        let meshes = 0;
        for (const state of this.meshes.values()) {
            if (state.gpu === 'building' && !this.hasCurrentTree(state) && !arriving.has(state.slot)) {
                triangles += state.triangleCount + this.leadingOf(state.slot, state.triangleCount);
                meshes++;
            }
        }
        // Quantized: each tree to come takes a frame slot too (nodes per triangle is measured on whole ranges, so this is a little over).
        return { nodes: Math.ceil(triangles * this.reserveNodesPerTriangle) + this.nodeLeading * meshes, triangles };
    }

    /** Gives the reserve's room that no mesh still needs back to the storages (it holds nothing, so at any time). */
    private reconcileReserve(arriving?: ReadonlySet<number>): void {
        if (this.maxBatchBytes === undefined) return;
        const target = this.reserveTarget(arriving);
        this.reserve.nodes.shrink(this.nodes, target.nodes);
        this.reserve.triangles.shrink(this.triangles, target.triangles);
    }

    /**
     * A capped batch's trees, stored between updates (the "no update needed"
     * half of `gpuMaxBatchBytes`, see the file comment): copied into the
     * scene's buffers in a submit of their own, or (adopt, buffers empty) the
     * batch's buffers adopted, so its outputs are let go now and the next
     * batch starts. The next update places them. A tree whose mesh is gone or
     * has its tree already is dropped now; a deforming mesh's tree that waits
     * for the load batch (adopt) stays for the update, and so does every tree
     * when there is no room and growing now isn't safe.
     */
    private storeBetweenUpdates(batchOutputs: ReadonlySet<GpuTreeOutputs>): void {
        if (this.disposed) return;
        const loadBatchBuilding = this.gpuTreeOutputs === 'adopt' && this.nothingStored() && this.loadBatchBuilding();
        const candidates: GpuArrivedTree[] = [];
        const dropped = new Set<ArrivedTree>();
        for (const tree of this.arrived) {
            if (tree.source !== 'gpu' || tree.stored || !batchOutputs.has(tree.built.outputs)) continue;
            const state = this.currentState(tree.slot, tree.generation);
            const placed = this.placed.get(tree.slot);
            if (!state || (!tree.rebuild && placed?.generation === tree.generation)) {
                // What the next update's takeArrived would do: the mesh is gone, or tinybvh's tree came first.
                if (state && state.fallbackReason === null && !placed?.app) state.fallbackReason = "tinybvh's tree arrived before the GPU's";
                if (tree.rebuild) this.deforming?.rebuildRefused(tree.slot);
                dropped.add(tree);
                this.releaseOutputs(tree.built.outputs);
                continue;
            }
            if (loadBatchBuilding && !tree.rebuild && this.deformingSlot(tree.slot)) continue;
            candidates.push(tree);
        }
        let stored = new Map<GpuArrivedTree, StoredAt>();
        if (candidates.length > 0) stored = this.adoptBetweenUpdates(candidates) ?? this.copyBetweenUpdates(candidates) ?? stored;
        if (dropped.size > 0 || stored.size > 0) {
            this.arrived = this.arrived.flatMap((tree): ArrivedTree[] => {
                if (dropped.has(tree)) return [];
                const at = tree.source === 'gpu' ? stored.get(tree) : undefined;
                return at ? [{ ...(tree as GpuArrivedTree), stored: at }] : [tree];
            });
        }
        // Outputs still holding a tree for the update: the queue behind them waits for it.
        for (const outputs of batchOutputs) {
            if (outputs.isDestroyed || outputs.isAdopted) continue;
            if (!this.arrived.some((tree) => tree.source === 'gpu' && !tree.stored && tree.built.outputs === outputs)) continue;
            this.outputsWaitingForUpdate.add(outputs);
            void outputs.letGo.then(() => {
                this.outputsWaitingForUpdate.delete(outputs);
                this.notifyWaiters();
            });
        }
    }

    /** Adopts a capped load's first batch between updates: only while the buffers hold nothing, and only all of the batch's usable trees. */
    private adoptBetweenUpdates(trees: readonly GpuArrivedTree[]): Map<GpuArrivedTree, StoredAt> | null {
        if (this.gpuTreeOutputs !== 'adopt' || !this.storagesEmpty() || trees.some((tree) => tree.rebuild)) return null;
        const outputs = trees[0].built.outputs;
        const usable = outputs.meshes.filter((mesh) => mesh.problem === null).length;
        if (outputs.isDestroyed || trees.length !== usable || trees.some((tree) => tree.built.outputs !== outputs) || !this.canAdopt(outputs, trees)) return null;
        this.adoptOutputs(outputs, trees);
        const merged = trees.some((tree) => this.meshes.get(tree.slot)!.group >= 0);
        const encoder = merged ? this.device.createCommandEncoder({ label: `${this.label} adopted batch identity` }) : null;
        for (const tree of trees) this.writeGpuTreeIdentity(encoder, tree.slot, tree.built.tree.triangleOffset, tree.built.tree.triangleCount);
        if (encoder) this.device.queue.submit([encoder.finish()]);
        return new Map(trees.map((tree) => [tree, { nodeOffset: tree.built.tree.nodeOffset, triangleOffset: tree.built.tree.triangleOffset, triangleLeading: this.leadingOf(tree.slot, tree.built.tree.triangleCount) }]));
    }

    /**
     * Whether a batch's buffers can be the storage: its nodes in the scene's
     * format, and (indexed) each tree's leading units free in front of it,
     * inside the buffer and clear of every other tree of the batch (a builder
     * that ignored `triangleLeading` is copied instead).
     */
    private canAdopt(outputs: GpuTreeOutputs, trees: readonly GpuArrivedTree[]): boolean {
        if (outputs.nodeFormat !== this.nodeFormat) return false;
        if (!this.indexed) return true;
        const ranges = outputs.meshes.filter((mesh) => mesh.problem === null).map((mesh) => ({ start: mesh.triangleOffset, end: mesh.triangleOffset + mesh.triangleCount }));
        return trees.every((tree) => {
            const { triangleOffset, triangleCount } = tree.built.tree;
            const start = triangleOffset - this.leadingOf(tree.slot, triangleCount);
            return start >= 0 && ranges.every((range) => range.end <= start || range.start >= triangleOffset);
        });
    }

    /** The batch's node and triangle buffers become the storages, with its trees' ranges (frame slots and leading units included) in use. */
    private adoptOutputs(outputs: GpuTreeOutputs, trees: readonly GpuArrivedTree[]): void {
        this.nodes.adopt(outputs.nodes, trees.map((tree) => ({ offset: tree.built.tree.nodeOffset - this.nodeLeading, count: tree.built.tree.nodeCount + this.nodeLeading })));
        this.triangles.adopt(
            outputs.triangles,
            trees.map((tree) => {
                const leading = this.leadingOf(tree.slot, tree.built.tree.triangleCount);
                return { offset: tree.built.tree.triangleOffset - leading, count: tree.built.tree.triangleCount + leading };
            }),
        );
        outputs.markAdopted();
        this.liveOutputs.delete(outputs);
        this.versionBase++;
    }

    /**
     * Copies trees into the scene's buffers between updates, in a submit of
     * their own: into the reserve or free room, or after a growth when growing
     * now is safe (see the file comment). Null, with nothing changed, when
     * they must wait for an update.
     */
    private copyBetweenUpdates(trees: readonly GpuArrivedTree[]): Map<GpuArrivedTree, StoredAt> | null {
        const sizes = trees.map(treeSize);
        const nodeCounts = sizes.map((size) => size.nodeCount + this.nodeLeading);
        const leadings = trees.map((tree, index) => this.leadingOf(tree.slot, sizes[index].triangleCount));
        const triangleCounts = sizes.map((size, index) => size.triangleCount + leadings[index]);
        const fromReserve = trees.map(() => true);
        const nodeRanges = takeRanges(this.nodes, this.reserve.nodes, nodeCounts, fromReserve);
        const triangleRanges = takeRanges(this.triangles, this.reserve.triangles, triangleCounts, fromReserve);
        if (nodeRanges === null || triangleRanges === null) {
            // Growing now copies the buffers in a submit that runs before the last update's encoder: only safe when that encoder writes
            // nothing into them, or when they hold nothing (no range to copy, and nothing placed for a refit or a copy to write).
            let canGrow = !this.encoderWritesStorage || this.storagesEmpty();
            try {
                if (canGrow && nodeRanges === null) this.nodes.checkGrowth(sum(nodeCounts));
                if (canGrow && triangleRanges === null) this.triangles.checkGrowth(sum(triangleCounts));
            } catch {
                canGrow = false;
            }
            if (!canGrow) {
                nodeRanges?.undo();
                triangleRanges?.undo();
                return null;
            }
        }
        const encoder = this.device.createCommandEncoder({ label: `${this.label} capped batch copy` });
        const growth = this.grow(encoder, nodeRanges === null ? nodeCounts : null, triangleRanges === null ? triangleCounts : null, sizes, trees);
        const nodeOffsets = nodeRanges?.offsets ?? growth.nodeOffsets!;
        const triangleOffsets = triangleRanges?.offsets ?? growth.triangleOffsets!;
        const quantize = this.pendingQuantize();
        trees.forEach((tree, index) => this.copyGpuTree(encoder, tree, sizes[index], nodeOffsets[index] + this.nodeLeading, triangleOffsets[index] + leadings[index], quantize));
        if (quantize) this.quantizeJobsToRelease.push(...quantize.flush(this.device, encoder, this.nodes.buffer, `${this.label} quantize`));
        this.device.queue.submit([encoder.finish()]);
        // The copies are submitted: the outputs can go (a buffer destroyed after a submit stays alive for it).
        for (const tree of trees) this.releaseOutputs(tree.built.outputs);
        return new Map(trees.map((tree, index) => [tree, { nodeOffset: nodeOffsets[index] + this.nodeLeading, triangleOffset: triangleOffsets[index] + leadings[index], triangleLeading: leadings[index] }]));
    }

    /** Both storages hold nothing: no tree placed or stored, no reserve, no range waiting to be freed. */
    private storagesEmpty(): boolean {
        return this.nothingStored() && this.nodes.usedBytes === 0 && this.triangles.usedBytes === 0;
    }

    /**
     * The batch whose arrived GPU trees (all of its usable trees) can become the
     * storage: every tree placed now is one of them (so the storages are empty
     * once they are released). The main load batch comes before a deforming
     * mesh's own batch (`takeArrived` holds those back while it builds), so
     * the peak-memory saving goes to the big one. Null: everything is copied.
     */
    private adoptableBatch(arrived: readonly ArrivedTree[]): GpuArrivedTree[] | null {
        // A stalled capped batch's update also places tinybvh trees (tinybvhTreeWaits): copy, so they all land in this update (an adoption defers them by one).
        if (this.outputsWaitingForUpdate.size > 0 && arrived.some((tree) => tree.source === 'tinybvh')) return null;
        // Trees stored between updates (or waiting to be freed) hold ranges: the buffers can't be swapped then.
        if (arrived.some((tree) => tree.source === 'gpu' && tree.stored) || this.arrived.some((tree) => tree.source === 'gpu' && tree.stored) || this.reserve.nodes.units > 0 || this.reserve.triangles.units > 0) return null;
        const placedUnits = { nodes: 0, triangles: 0 };
        for (const tree of this.placed.values()) {
            placedUnits.nodes += tree.nodeCount + this.nodeLeading;
            placedUnits.triangles += tree.triangleCount + tree.triangleLeading;
        }
        if (this.nodes.usedBytes !== placedUnits.nodes * this.nodeBytes || this.triangles.usedBytes !== placedUnits.triangles * this.triangleBytes) return null;
        const byOutputs = new Map<GpuTreeOutputs, GpuArrivedTree[]>();
        for (const tree of arrived) {
            if (tree.source !== 'gpu') continue;
            const list = byOutputs.get(tree.built.outputs) ?? [];
            list.push(tree);
            byOutputs.set(tree.built.outputs, list);
        }
        let best: { trees: GpuArrivedTree[]; deforming: boolean; triangles: number } | null = null;
        for (const [outputs, trees] of byOutputs) {
            const usable = outputs.meshes.filter((mesh) => mesh.problem === null).length;
            if (trees.length !== usable || outputs.isDestroyed || !this.canAdopt(outputs, trees)) continue;
            const slots = new Set(trees.map((tree) => tree.slot));
            if ([...this.placed.keys()].some((slot) => !slots.has(slot))) continue;
            const deforming = trees.some((tree) => this.deformingSlot(tree.slot));
            const triangles = trees.reduce((total, tree) => total + tree.built.tree.triangleCount, 0);
            if (!best || (best.deforming && !deforming) || (best.deforming === deforming && triangles > best.triangles)) best = { trees, deforming, triangles };
        }
        return best?.trees ?? null;
    }

    /** The adopt lever: the batch's output buffers become the storage, with its trees in place. */
    private adoptLoadBatch(encoder: GPUCommandEncoder, trees: readonly GpuArrivedTree[], replaced: ReadonlyMap<number, ReplacedTree>): void {
        for (const tree of trees) this.releaseTree(tree.slot);
        this.adoptOutputs(trees[0].built.outputs, trees);
        for (const tree of trees) {
            const built = tree.built.tree;
            this.writeGpuTreeIdentity(encoder, tree.slot, built.triangleOffset, built.triangleCount);
            if (this.meshes.get(tree.slot)!.group >= 0) this.encoderWritesStorage = true;
            this.recordPlacement(tree, treeSize(tree), built.nodeOffset, built.triangleOffset, replaced.get(tree.slot) ?? null, this.leadingOf(tree.slot, built.triangleCount));
        }
        this.reconcileReserve();
    }

    /**
     * What a mesh's tinybvh build asks the workers for: the triangle format,
     * and quantized nodes unless the mesh deforms (its refit keeps an `f32`
     * copy, which an `f32` tree gives exactly; it is packed when placed).
     */
    private tinybvhOptions(slot: number): MeshBvhBuildOptions {
        const deforming = this.meshes.get(slot)?.deforming ?? false;
        const indexed = this.triangleLeaves === 'indexed' ? { triangleLeaves: 'indexed' as const } : {};
        // `parents: 'refit'`: only a deforming mesh's tree is refit, so only it keeps its parents.
        const parents = this.parentsForRefitOnly && !deforming ? { parents: false } : {};
        // Wide: f32 trees, collapsed in the worker too (docs/internals/design/wide-nodes.md).
        if (this.wideFormat) return { ...indexed, ...parents, wideNodes: this.wideFormat };
        // Deforming meshes' trees stay f32 (the refits work on f32 nodes; they are quantized on the way in).
        return this.nodeFormat === 'quantized' && !deforming ? { ...indexed, ...parents, nodeFormat: 'quantized' } : { ...indexed, ...parents };
    }

    /** A tinybvh tree's nodes into the storage at its root `nodeOffset` (quantized: its frame slot first; packed here if the worker sent f32). */
    private writeTinybvhNodes(bvh: MeshBvh, nodeOffset: number): void {
        if (this.nodeFormat !== 'quantized') {
            // f32, or wide nodes collapsed on arrival.
            this.nodes.write(nodeOffset, bvh.nodes, bvh.nodeCount * this.nodeBytes);
            return;
        }
        const quantized = quantizeNodes(bvh);
        this.nodes.write(nodeOffset - 1, quantized.nodes, (bvh.nodeCount + 1) * QUANTIZED_NODE_BYTES);
    }

    /**
     * Indexed: units before a mesh's first triangle (its header, and a merged
     * group's side and source tables); 0 for records.
     */
    private leadingOf(slot: number, triangleCount: number): number {
        if (!this.indexed) return 0;
        const state = this.meshes.get(slot);
        const sources = state?.merge ? state.merge.merge.sources.length : 0;
        return indexedLeadingUnits(triangleCount, sources, Boolean(state?.materialCodes));
    }

    /**
     * Indexed: each starting mesh's positions (as its trees' vertex indices
     * name them: welded, or the mesh's own) at a range of the positions
     * buffer, growing it in `encoder` if need be. A mesh keeps its range
     * across tree swaps: every tree of a mesh is built from the same geometry.
     */
    private placePositions(states: readonly MeshSlot[], encoder: GPUCommandEncoder): void {
        const positions = this.positions!;
        const stride = positionStrideFloats(this.positionLayout);
        const pending = states.filter((state) => state.vertices === null);
        const counts = pending.map((state) => state.geometry!.positions.length / 3);
        const residents = [...this.meshes.values()].flatMap((state) => (state.vertices ? [state.vertices] : [])).concat(this.releasePositionsAtUpdate, ...this.olderPositions.values());
        let offsets = counts.map((count) => positions.allocate(Math.max(1, count)));
        if (offsets.some((offset) => offset === null)) {
            // Give back what fitted, then check before growing: a throw leaves the storage as it was.
            offsets.forEach((offset, index) => offset !== null && positions.release(offset, Math.max(1, counts[index])));
            positions.checkGrowth(sum(counts.map((count) => Math.max(1, count))));
            positions.grow(encoder, sum(counts.map((count) => Math.max(1, count))), residents);
            offsets = allocateGrown(positions, counts.map((count) => Math.max(1, count)));
        }
        pending.forEach((state, index) => {
            const source = state.geometry!.positions;
            const count = counts[index];
            const data = new Uint32Array(Math.max(1, count) * stride);
            const bits = new Uint32Array(source.buffer, source.byteOffset, count * 3);
            for (let vertex = 0; vertex < count; vertex++) {
                data[vertex * stride] = bits[vertex * 3];
                data[vertex * stride + 1] = bits[vertex * 3 + 1];
                data[vertex * stride + 2] = bits[vertex * 3 + 2];
            }
            positions.write(offsets[index]!, data);
            state.vertices = { offset: offsets[index]!, count: Math.max(1, count) };
        });
    }

    /**
     * Indexed: a tinybvh tree's triangles (converted if the worker wrote
     * records), with its header, or a merged group's side tables and identity,
     * written in one piece from its leading units on.
     */
    private writeIndexedTree(state: MeshSlot, bvh: MeshBvh, triangleOffset: number, leading: number): void {
        if (bvh.triangleLeaves !== 'indexed') throw new Error('@pmndrs/bvh: an indexed scene got a records tree from tinybvh');
        const words = new Uint32Array((leading + bvh.triangleCount) * INDEXED_TRIANGLE_WORDS);
        words.set(new Uint32Array(bvh.triangles, 0, bvh.triangleCount * INDEXED_TRIANGLE_WORDS), leading * INDEXED_TRIANGLE_WORDS);
        if (state.merge) {
            writeMergedIndexedIdentity(words, state.merge.merge, leading, bvh.triangleCount);
            words[(leading - 1) * INDEXED_TRIANGLE_WORDS + MESH_HEADER_WORD.vertexBase] = state.vertices?.offset ?? 0;
        } else {
            writeIndexedMeshHeader(words, leading, state.vertices?.offset ?? 0, state.materialCodes);
        }
        this.triangles.write(triangleOffset - leading, words);
    }

    /**
     * Writes every due CPU pose ({@link setPoseCpu}) into its mesh's placed
     * tree: refit on the CPU, then copied in from staging buffers through
     * `encoder`, after whatever the update recorded before (a tree's copy or
     * a growth would otherwise overwrite a queue write). The mesh's top-level
     * box becomes the posed root box.
     */
    private writeCpuPoses(encoder: GPUCommandEncoder): void {
        for (const slot of this.pendingCpuPoses) {
            const state = this.meshes.get(slot)!;
            const pose = state.cpuPose!;
            if (!pose.positions) continue;
            const placed = this.placed.get(state.slot);
            // No tree, or (replaceMesh) still the old geometry's: the pose waits for this geometry's tree.
            if (!placed || placed.generation !== state.generation) continue;
            if (!pose.layout) {
                // The placed tree came without its layout (a GPU tree that does is refused in finishGpuBatch, so this is a guard):
                // the pose waits for the next tree that has one.
                if (!this.cpuPoseLayoutWarned) {
                    this.cpuPoseLayoutWarned = true;
                    this.warn(
                        `@pmndrs/bvh: SceneTrees.setPoseCpu: mesh ${state.slot}'s placed tree (${placed.source}) has no layout on the CPU (the readback failed, or the first-tree builder ignored readLayouts), ` +
                            'so its CPU pose waits for the next tree that has one',
                    );
                }
                continue;
            }
            if (this.wideFormat && !pose.wide && !pose.wideMap) {
                // A GPU-collapsed tree without its refit map (a custom first-tree builder, say): the pose waits for one that has it.
                continue;
            }
            const posed = refitLayoutToPose(pose.layout, pose.positions, pose.indices);
            if (pose.wide) {
                // Wide: the binary tree refit, then the same wide nodes repacked in place (refitWide).
                this.stagedCopy(encoder, this.nodes, placed.nodeOffset, refitWide(pose.wide, { ...pose.layout, nodes: posed.nodes }));
            } else if (pose.wideMap) {
                // A GPU-collapsed tree: its wide nodes are only on the GPU, so the refit's pack writes them from the CPU-refit binary nodes.
                if (!this.deforming?.encodePackFrom(encoder, this.nodes.buffer, state.slot, posed.nodes)) continue;
            } else if (this.nodeFormat === 'quantized') {
                const quantized = quantizeNodes({ ...pose.layout, nodes: posed.nodes, nodeFormat: 'f32' });
                this.stagedCopy(encoder, this.nodes, placed.nodeOffset - 1, quantized.nodes);
            } else {
                this.stagedCopy(encoder, this.nodes, placed.nodeOffset, posed.nodes);
            }
            if (posed.triangles) {
                // Records: the posed corners, in the placed tree's order (CWBVH reorders them).
                this.stagedCopy(encoder, this.triangles, placed.triangleOffset, reorderTriangles(posed.triangles, TRIANGLE_BYTES, pose.wide?.triangleOrder ?? pose.wideMap?.triangleOrder ?? null));
                // Whole records, flags as built: the app's own flags go back on (onTrianglesWritten).
                if (!this.trianglesWritten.has(state.slot)) this.trianglesWritten.set(state.slot, 'pose');
            } else if (this.positions && state.vertices) {
                // Indexed: deforming meshes are never welded, so pose vertex v is scene vertex base + v.
                const stride = positionStrideFloats(this.positionLayout);
                const count = pose.vertexCount;
                const data = new Float32Array(Math.max(1, count) * stride);
                for (let vertex = 0; vertex < count; vertex++) {
                    data[vertex * stride] = pose.positions[vertex * 3];
                    data[vertex * stride + 1] = pose.positions[vertex * 3 + 1];
                    data[vertex * stride + 2] = pose.positions[vertex * 3 + 2];
                }
                this.stagedCopy(encoder, this.positions, state.vertices.offset, data.buffer);
            }
            this.moveTopLevelBox(state.slot, posed.bounds);
            this.encoderWritesStorage = true;
            this.pendingCpuPoses.delete(state.slot);
            pose.moved = true;
            this.cpuPoses++;
        }
    }

    /** Where a deforming mesh's placed tree sits, as its refit takes it. */
    private refitPlacement(slot: number, placed: PlacedTree): ReturnType<typeof meshRefitPlacement> {
        const state = this.meshes.get(slot)!;
        // meshRefitPlacement refuses merged meshes: merged ranges are never refit.
        // Indexed: the refit copies the pose to the mesh's vertex base (deforming meshes are unwelded, so pose vertex v is scene vertex base + v).
        return meshRefitPlacement(
            {
                meshes: [
                    {
                        nodeOffset: placed.nodeOffset,
                        nodeCount: placed.nodeCount,
                        triangleOffset: placed.triangleOffset,
                        triangleCount: placed.triangleCount,
                        ...(state.mergedInto !== null ? { mergedInto: state.mergedInto } : {}),
                        ...(state.vertices ? { vertexBase: state.vertices.offset, vertexCount: state.vertices.count, welded: false } : {}),
                    },
                ],
                triangleLeaves: this.triangleLeaves,
                positionLayout: this.positionLayout,
                nodeFormat: this.nodeFormat,
            },
            0,
        );
    }

    /** A placed mesh's box in the top level, for every instance of it at the next update. */
    private moveTopLevelBox(mesh: number, box: ArrayLike<number>): void {
        const placed = this.placed.get(mesh);
        // A reshaped mesh's old tree keeps its box: the new deform box is the new geometry's.
        if (!placed || placed.generation !== this.meshes.get(mesh)?.generation) return;
        if (placed.bounds.every((value, k) => value === box[k])) return;
        const moved: PlacedTree = { ...placed, bounds: Array.from({ length: 6 }, (_, k) => box[k]) };
        this.placed.set(mesh, moved);
        this.gpuTopLevel?.setMeshTree(mesh, moved);
        this.cpuTopLevelStale = true;
    }

    /** Calls `onTrianglesWritten` with the meshes whose records this update wrote, where they are now. */
    private reportTrianglesWritten(encoder: GPUCommandEncoder): void {
        if (this.trianglesWritten.size === 0) return;
        const written: SceneWrittenTriangles[] = [];
        for (const [slot, reason] of this.trianglesWritten) {
            const state = this.meshes.get(slot);
            const placed = this.placed.get(slot);
            // Removed since: nothing to name.
            if (!state || !placed) continue;
            written.push({
                mesh: state.group >= 0 ? null : slot,
                group: state.group >= 0 ? state.group : null,
                reason,
                triangleOffset: placed.triangleOffset,
                triangleCount: placed.triangleCount,
            });
        }
        this.trianglesWritten.clear();
        if (written.length === 0 || !this.onTrianglesWritten) return;
        this.onTrianglesWritten({ encoder, triangles: this.triangles.buffer, triangleLeaves: this.triangleLeaves, written });
    }

    /** Copies `data` into `storage` at unit `offset` through a staging buffer, in `encoder`. */
    private stagedCopy(encoder: GPUCommandEncoder, storage: GrowableStorage, offset: number, data: ArrayBuffer): void {
        const size = Math.ceil(data.byteLength / 4) * 4;
        const staging = this.device.createBuffer({ label: `${this.label} cpu pose`, size, usage: 0x4 /* COPY_SRC */, mappedAtCreation: true });
        new Uint8Array(staging.getMappedRange()).set(new Uint8Array(data));
        staging.unmap();
        encoder.copyBufferToBuffer(staging, 0, storage.buffer, offset * storage.unitBytes, size);
        this.retiredStaging.push(staging);
    }

    private recordPlacement(tree: ArrivedTree, size: TreeSize, nodeOffset: number, triangleOffset: number, old: ReplacedTree | null, triangleLeading = 0): void {
        const state = this.meshes.get(tree.slot)!;
        const replaced = old?.builtBy ?? null;
        // The first tree of new geometry (replaceMesh), in place of the old geometry's tree: not a swap.
        const reshaped = old !== null && old.generation !== tree.generation;
        // A deforming mesh's box in the top level is the box every pose stays in, so a pose never changes the top level.
        const box = this.deforming?.deformBox(tree.slot);
        const placed: PlacedTree = {
            nodeOffset,
            nodeCount: size.nodeCount,
            triangleOffset,
            triangleCount: size.triangleCount,
            triangleLeading,
            maxDepth: size.maxDepth,
            bounds: box ? Array.from(box) : size.bounds,
            source: tree.source,
            app: tree.source === 'tinybvh' && tree.app === true,
            generation: tree.generation,
        };
        this.placed.set(tree.slot, placed);
        if (state.merge) this.groupPlaced(state);
        this.trianglesWritten.set(tree.slot, 'placed');
        // The older versions' positions are read by nothing now (frames recorded before may still: freed at the next update).
        for (const range of this.olderPositions.get(tree.slot) ?? []) this.releasePositionsAtUpdate.push(range);
        this.olderPositions.delete(tree.slot);
        this.deepestMeshStale = true;
        this.gpuTopLevel?.setMeshTree(this.tableSlot(tree.slot), placed);
        // Wide scenes: the refit runs on the binary tree (tinybvh's before the collapse; a GPU tree's read back), through the wide tree's map.
        const binaryLayout: GpuLayoutMeshBvh | null = tree.source === 'tinybvh' ? (tree.wide?.binary ?? tree.bvh) : (tree.built.layout ?? null);
        const gpuMap = tree.source === 'gpu' ? (tree.wide?.count.refitMap ?? null) : null;
        if (this.deforming?.has(tree.slot)) {
            const layout = binaryLayout;
            const wideMap = !this.wideFormat || !layout ? null : tree.source === 'tinybvh' ? (tree.wide ? wideRefitMap(tree.wide.tree, layout) : null) : gpuMap;
            this.deforming.treePlaced(tree.slot, this.refitPlacement(tree.slot, placed), layout, wideMap);
        }
        if (state.cpuPose) {
            // A CPU pose given before is written into the new tree too, at this update.
            state.cpuPose.layout = binaryLayout && this.compactPoseLayouts ? compactPoseLayout(binaryLayout) : binaryLayout;
            state.cpuPose.wide = tree.source === 'tinybvh' ? (tree.wide?.tree ?? null) : null;
            state.cpuPose.wideMap = gpuMap;
            state.cpuPose.moved = false;
            if (state.cpuPose.positions !== null) this.pendingCpuPoses.add(tree.slot);
        }
        if (replaced === 'gpu' && tree.source === 'tinybvh' && !placed.app && !reshaped) this.swaps++;
        // GPU-only: the mesh's geometry kept for a fallback is let go once a tree from either builder is in.
        if (!this.refine && state.geometry !== null && state.tinybvh === 'none' && state.gpu !== 'building') state.geometry = null;
        this.onTree?.({
            mesh: state.group >= 0 ? null : state.slot,
            group: state.group >= 0 ? state.group : null,
            builtBy: builtBy(placed),
            replaced,
            reshaped,
            fallbackReason: tree.source === 'tinybvh' && !placed.app && (replaced === null || reshaped) ? state.fallbackReason : null,
            triangleCount: placed.triangleCount,
            ms: performance.now() - state.startedAt,
        });
    }

    // -----------------------------------------------------------------------
    // Top level
    // -----------------------------------------------------------------------

    /**
     * A merged group's tree was placed: rays see its members through that
     * version from this update on. A new version's switch: the members it
     * leaves out are traced on their own from this update too (their records
     * go in, or their slots' bits clear, before this update's refit), and
     * leaves asked for while it built go into the next version.
     */
    private groupPlaced(state: MeshSlot): void {
        const group = this.groups.get(state.group)!;
        this.combineDirty = true;
        if (state.generation !== group.failedGeneration) this.versionsBuilding.delete(group.id);
        const version = state.merge!;
        // A refinement of the version in place (the swap to tinybvh's tree) changes nothing here.
        if (group.placed === version) return;
        const keys = new Set(version.keys);
        for (const member of this.membersOf(group.id)) if (!keys.has(member.key)) this.finishLeave(member);
        if (group.placed) this.regroups++;
        group.attempts = 0;
        if (group.replaces.length > 0) {
            // A combination's switch: its members are its own from now, and the groups it took in go after the placements.
            for (const key of version.keys) {
                const member = this.members.get(key);
                if (!member) continue;
                member.group = group.id;
                const mesh = this.meshes.get(member.mesh);
                if (mesh && mesh.mergedInto !== null) mesh.mergedInto = group.id;
            }
            for (const id of group.replaces) {
                const replaced = this.groups.get(id);
                if (replaced) this.replacedGroups.push(replaced);
            }
            group.replaces = [];
            this.combined++;
        }
        group.placed = version;
        if (version.keys.some((key) => this.members.get(key)?.leaving)) this.regroupAsked.add(group.id);
    }

    /** The top-level instance of an instance slot (or a merged group's record), or null when it isn't in the top level. */
    private topLevelInstance(slot: number): GpuTopLevelInstance | null {
        const group = this.groupRecords.get(slot);
        if (group !== undefined) return this.groupRecord(this.groups.get(group)!);
        const instance = this.instances.get(slot);
        if (!instance) return null;
        const member = this.members.get(slot);
        // A merged instance is its group's; one that leaves has its record in the top level, emptied, until its group's switch.
        if (member && member.leaving !== 'changed') return null;
        return {
            meshSlot: instance.mesh,
            instanceIndex: instance.instanceIndex,
            objectToWorld: instance.objectToWorld,
            visible: member ? false : instance.visible,
            contributesToGi: instance.contributesToGi,
            mask: instance.mask,
            material: instance.material ?? undefined,
        };
    }

    private syncInstances(): void {
        // A slot is free again once nothing holds it: an instance, a group's record, or a merged instance still in its group.
        const free = (slot: number) => !this.instances.has(slot) && !this.groupRecords.has(slot) && (this.instanceSource !== null || !this.members.has(slot));
        if (!this.gpuTopLevel) {
            for (const slot of this.dirtyInstances) if (free(slot)) this.instanceSlots.give(slot);
            this.dirtyInstances.clear();
            return;
        }
        for (const slot of this.dirtyInstances) {
            const instance = this.topLevelInstance(slot);
            if (!instance) {
                this.gpuTopLevel.setInstance(slot, null);
                if (free(slot)) this.instanceSlots.give(slot);
                continue;
            }
            // A group's record is written again too (its mesh's table slot may have moved); it stays the identity.
            this.gpuTopLevel.setInstance(slot, instance);
        }
        this.dirtyInstances.clear();
    }

    /** The deepest placed tree that rays can reach: a mesh with instances, or a merged group. */
    private deepestPlacedMesh(): number {
        if (!this.deepestMeshStale) return this.deepestMesh;
        let deepest = 0;
        for (const [slot, tree] of this.placed) {
            const state = this.meshes.get(slot);
            if (state && this.inUse(state)) deepest = Math.max(deepest, tree.maxDepth);
        }
        this.deepestMeshStale = false;
        return (this.deepestMesh = deepest);
    }

    /** Returns whether it recorded the GPU top level's refit pass. */
    private updateTopLevel(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): boolean {
        if (this.gpuTopLevel) {
            const changes = this.sourceChanges;
            this.sourceChanges = { moved: false, setChanged: false };
            return this.gpuTopLevel.update(encoder, {
                deepestMesh: this.deepestPlacedMesh(),
                instancesChanged: changes.moved,
                instanceSetChanged: changes.setChanged,
                ...(timestampWrites ? { timestampWrites } : {}),
            });
        }
        if (!this.cpuTopLevelStale) return false;
        this.cpuTopLevelStale = false;
        const traced: TraceInstance[] = [];
        let deepestMesh = 0;
        const add = (instance: GpuTopLevelInstance | null, mesh: number) => {
            if (!instance) return;
            const tree = this.placed.get(mesh);
            if (!tree) return;
            deepestMesh = Math.max(deepestMesh, tree.maxDepth);
            traced.push({
                instanceIndex: instance.instanceIndex,
                nodeOffset: tree.nodeOffset,
                triangleOffset: tree.triangleOffset,
                meshBounds: tree.bounds,
                objectToWorld: instance.objectToWorld,
                contributesToGi: instance.contributesToGi,
                visible: instance.visible,
                mask: instance.mask,
                merged: instance.merged,
                material: instance.material,
            });
        };
        if (this.instanceSource) {
            // No gather without subgroups: the app's instances as its snapshot has them, rebuilt here as setTransform's are.
            let snapshot: ReturnType<GpuTopLevelInstanceSource['snapshot']>;
            let count: number;
            try {
                snapshot = this.sourceSnapshot();
                count = checkInstanceSnapshot(snapshot, 'SceneTrees (CPU top level)');
            } catch (error) {
                // Stale still: the next update tries again, and the top level in use stays as it was.
                this.cpuTopLevelStale = true;
                throw error;
            }
            for (let index = 0; index < count; index++) {
                // A merged slot's triangles are its group's.
                if (this.sourceEmptied.has(snapshot.slots[index])) continue;
                const tree = this.placed.get(snapshot.meshSlots[index]);
                if (!tree) continue;
                deepestMesh = Math.max(deepestMesh, tree.maxDepth);
                const flags = snapshot.flags[index];
                const material = materialFromFlags(flags);
                traced.push({
                    instanceIndex: snapshot.instanceIndices[index],
                    nodeOffset: tree.nodeOffset,
                    triangleOffset: tree.triangleOffset,
                    meshBounds: tree.bounds,
                    objectToWorld: snapshot.objectToWorld.subarray(index * 16, index * 16 + 16),
                    contributesToGi: (flags & INSTANCE_FLAG.contributesToGi) !== 0,
                    visible: (flags & INSTANCE_FLAG.visible) !== 0,
                    mask: (flags >>> INSTANCE_MASK_SHIFT) & 0xff,
                    material: material === NO_MATERIAL ? undefined : material,
                });
            }
        }
        for (const slot of this.instances.keys()) {
            const instance = this.topLevelInstance(slot);
            add(instance, instance?.meshSlot ?? -1);
        }
        for (const group of this.groups.values()) add(this.groupRecord(group), groupKey(group.id));
        const topLevel = buildTopLevel(traced);
        const requiredStack = topLevel.maxDepth + 1 + deepestMesh;
        if (topLevel.instanceCount > 0 && requiredStack > TRACE_STACK_SIZE) {
            this.cpuTopLevelStale = true;
            throw new RangeError(`@pmndrs/bvh: the trace stack holds ${TRACE_STACK_SIZE} entries, but this scene can need ${requiredStack} (top level ${topLevel.maxDepth} + 1 + deepest mesh tree ${deepestMesh}).`);
        }
        const bytes = topLevel.buffer.byteLength;
        if (bytes > this.cpuTopLevel.size) {
            const limits = this.device.limits;
            const limitBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
            if (bytes > limitBytes) {
                this.cpuTopLevelStale = true;
                throw new RangeError(`@pmndrs/bvh: the top level needs ${bytes} bytes in one binding, the device allows ${limitBytes}`);
            }
            this.retiredTopLevel.push(this.cpuTopLevel);
            const cap = Math.floor(limitBytes / 16) * 16;
            this.cpuTopLevel = this.createTopLevelBuffer(Math.min(cap, Math.max(bytes, this.cpuTopLevel.size * 2)));
            this.versionBase++;
        }
        this.device.queue.writeBuffer(this.cpuTopLevel, 0, topLevel.buffer);
        this.cpuTopLevelInstanceCount = topLevel.instanceCount;
        // The source's reported changes are taken (the merge looks at a set change only in the update that reports it).
        this.sourceChanges = { moved: false, setChanged: false };
        return false;
    }

    /**
     * The GPU top level's counters (shapes built, quality checks and the
     * rebuilds they asked for, the last shape build's worker time and the last
     * snapshot's main-thread time, refit passes, and with `diagnostics` the
     * refits that gave up and were repaired) and the refit tree's latest
     * relative SAH cost: a copy, read when asked. Null on the CPU top level
     * (no subgroups, or `topLevel: 'cpu'`).
     */
    get topLevelCounters(): SceneTopLevelCounters | null {
        const top = this.gpuTopLevel;
        return top ? { ...top.counters, latestRelativeCost: top.latestRelativeCost } : null;
    }

    /** Instances in the current top level (traced, or with the GPU top level also hidden ones in its shape). */
    get topLevelInstanceCount(): number {
        return this.gpuTopLevel ? this.gpuTopLevel.instanceCount : this.cpuTopLevelInstanceCount;
    }

    private createTopLevelBuffer(size: number): GPUBuffer {
        return this.device.createBuffer({ label: `${this.label} trace top level`, size: Math.ceil(size / 16) * 16, usage: USAGE.STORAGE | USAGE.COPY_DST | USAGE.COPY_SRC });
    }

    private noteTimeline(): void {
        if (this.loadStartedAt === null) return;
        const now = performance.now();
        if (this.firstTreesAt === null && this.meshesWaitingForFirstTree() === 0 && this.placed.size > 0) this.firstTreesAt = now;
        if (this.tinybvhTreesAt === null && this.pendingTinybvh === 0 && !this.arrived.some((tree) => tree.source === 'tinybvh')) {
            const allTinybvh = [...this.meshes.values()].every((state) => state.mergedInto !== null || state.tinybvh !== 'built' || this.placed.get(state.slot)?.source === 'tinybvh');
            if (allTinybvh && this.placed.size > 0) this.tinybvhTreesAt = now;
        }
    }

    private checkLive(): void {
        if (this.disposed) throw new Error('@pmndrs/bvh: the SceneTrees was disposed');
    }

    /** With an instance source the instances are the app's: this class's instance calls refuse. */
    private checkOwnInstances(where: string): void {
        if (!this.instanceSource) return;
        throw new Error(
            `@pmndrs/bvh: SceneTrees.${where}: this scene's instances come from its instanceSource (your own table); ` +
                'change them there, and pass instancesChanged (moves, hides) or instanceSetChanged (adds, removals) to update',
        );
    }

    /** A tree rays can reach: a merged group, a mesh with instances, or (an instance source: the scene can't tell) any mesh. */
    private inUse(state: MeshSlot): boolean {
        return state.group >= 0 || state.users > 0 || this.instanceSource !== null;
    }

    /** A mesh's entry in the top level's mesh table: a mesh's handle, or a merged group's table slot. */
    private tableSlot(slot: number): number {
        return slot >= 0 ? slot : this.groups.get(-1 - slot)!.tableSlot;
    }

    /**
     * The instance source as the GPU top level sees it in a scene that merges:
     * its snapshots go through {@link sourceSnapshot}, so the top level's shape
     * build and the merge share the one snapshot an update takes.
     */
    private sharedSnapshotSource(source: GpuTopLevelInstanceSource): GpuTopLevelInstanceSource {
        return { wgsl: source.wgsl, bindGroupLayouts: source.bindGroupLayouts, bindGroups: () => source.bindGroups(), snapshot: () => this.sourceSnapshot() };
    }

    /** The source's snapshot: the one this update already took, else a new one (kept for the rest of the update). */
    private sourceSnapshot(): GpuTopLevelInstanceSnapshot {
        if (this.updateSnapshot) return this.updateSnapshot;
        const snapshot = this.instanceSource!.snapshot();
        if (this.inUpdate) this.updateSnapshot = snapshot;
        return snapshot;
    }

    /** The snapshot the merge reads, checked; null (reported once through `warn`) when it throws or its arrays don't agree. */
    private mergeSnapshot(): GpuTopLevelInstanceSnapshot | null {
        try {
            const snapshot = this.sourceSnapshot();
            const count = checkInstanceSnapshot(snapshot, 'SceneTrees (merging static instances)');
            if (snapshot.static && snapshot.static.length !== count) throw new RangeError(`the snapshot has ${count} slots and ${snapshot.static.length} static marks`);
            this.snapshotFailureWarned = false;
            return snapshot;
        } catch (error) {
            if (!this.snapshotFailureWarned) {
                this.snapshotFailureWarned = true;
                this.warn(`@pmndrs/bvh: SceneTrees: the instance source's snapshot failed, so nothing was merged this update: ${describe(error)}`);
            }
            return null;
        }
    }

    /** Instance source: whether the top level empties a source slot's record (it is merged). */
    private setSourceEmptied(slot: number, emptied: boolean): void {
        if (emptied === this.sourceEmptied.has(slot)) return;
        if (emptied) this.sourceEmptied.add(slot);
        else this.sourceEmptied.delete(slot);
        this.gpuTopLevel?.setSourceSlotMerged(slot, emptied);
        this.cpuTopLevelStale = true;
    }

    /** A merged group's top-level record: its mesh's table slot, the identity, its sources' mask. */
    private groupRecord(group: MergedGroup): GpuTopLevelInstance {
        return { meshSlot: group.tableSlot, instanceIndex: MERGED_INSTANCE_INDEX, objectToWorld: IDENTITY_TRANSFORM, mask: group.mask, merged: true };
    }
}

/** Who made a placed tree, as the API names it. */
function builtBy(tree: PlacedTree): TreeBuilder {
    return tree.app ? 'app' : tree.source;
}

function checkMaterial(material: number | undefined): void {
    materialCode(material, -1);
}

/** A placed tree a placement replaces: who built it, and for which version of its mesh. */
interface ReplacedTree {
    readonly builtBy: TreeBuilder;
    readonly generation: number;
}

/** Reports one call's builds to `onBuild` ({@link SceneTrees.buildReporter}). */
interface BuildReporter {
    started(slot: number, generation: number): void;
    finished(slot: number, generation: number, outcome: NonNullable<SceneBuildEvent['outcome']>, reason?: string, gpuMs?: number | null): void;
}

interface TreeSize {
    readonly nodeCount: number;
    readonly triangleCount: number;
    readonly maxDepth: number;
    readonly bounds: readonly number[];
}

/** A tree's counts, depth and box, copied out field by field (never a spread: a `MeshBvh` carries its node and triangle arrays). */
function sum(values: readonly number[]): number {
    return values.reduce((total, value) => total + value, 0);
}

/** Ranges a placement took (from a reserve or free room), and how to give them back. */
interface TakenRanges {
    readonly offsets: number[];
    undo(): void;
}

/**
 * Ranges for every count: those marked `fromReserve` (GPU trees of a capped
 * load) out of the reserve when it has room, the rest (and the reserve's
 * misses) from the storage's free room. Null, with nothing taken, when one
 * doesn't fit.
 */
function takeRanges(storage: GrowableStorage, reserve: StorageReserve, counts: readonly number[], fromReserve: readonly boolean[]): TakenRanges | null {
    const offsets: number[] = [];
    const reserved: boolean[] = [];
    const undo = () =>
        offsets.forEach((offset, index) => {
            if (reserved[index]) reserve.giveBack(offset, counts[index]);
            else storage.release(offset, counts[index]);
        });
    for (const [index, count] of counts.entries()) {
        const fromReserved = fromReserve[index] ? reserve.take(count) : null;
        const offset = fromReserved ?? storage.allocate(count);
        if (offset === null) {
            undo();
            return null;
        }
        offsets.push(offset);
        reserved.push(fromReserved !== null);
    }
    return { offsets, undo };
}

/** Ranges after a growth, which made room for all of them after the high-water mark. */
function allocateGrown(storage: GrowableStorage, counts: readonly number[]): number[] {
    return counts.map((count) => {
        const offset = storage.allocate(count);
        if (offset === null) throw new Error('@pmndrs/bvh: trace buffer allocation failed after growing');
        return offset;
    });
}

/** `reserve` if the storage can grow by `extra + reserve` within the device's limits, else 0 (the reservation is only a hint). */
function fitReserve(storage: GrowableStorage, extra: number, reserve: number): number {
    if (reserve <= 0) return 0;
    try {
        storage.checkGrowth(extra + reserve);
        return reserve;
    } catch {
        return 0;
    }
}


function treeSize(tree: ArrivedTree): TreeSize {
    const source = tree.source === 'tinybvh' ? tree.bvh : tree.built.tree;
    return { nodeCount: source.nodeCount, triangleCount: source.triangleCount, maxDepth: source.maxDepth, bounds: Array.from(source.bounds) };
}

