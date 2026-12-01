/**
 * The top-level tree on the GPU: refit every frame something moved from the
 * instances' transforms, with a new shape built in a worker now and then.
 * Ported from ddgi-core's `platform/trace/top-level-gpu.ts` (stage B1a there,
 * DECISIONS 2026-11-04), made engine-free: the instances live in this class's
 * own table on the GPU instead of ddgi's scene copy.
 *
 * **Every frame something moved**, one compute pass, no CPU work per instance
 * beyond writing the moved instances' table entries:
 *
 * 1. *Gather* ({@link topLevelGatherWgsl}), one thread per instance record:
 *    reads the instance's table entry (object-to-world rows, world-to-object
 *    rows inverted on the CPU in doubles, mesh slot, instance index, flags)
 *    and its mesh tree's offsets and object box from the mesh table; writes
 *    the record the walk reads and the instance's world box
 *    (`bvhInstanceWorldBox`). An instance that is hidden, removed, doesn't
 *    contribute, has a singular transform, or whose mesh has no tree gets an
 *    empty box and a zero record: rays never enter it. The record's flags are
 *    the entry's, packed on the CPU from the instance input as `buildTopLevel`
 *    packs them: bits 0-3 (`INSTANCE_FLAG`), the mask in bits 8-15 (0xff
 *    unless the instance gives one) and the material in bits 16-31
 *    (`materialCode`: material + 1, 0 for none).
 * 2. *Refit* (`GpuBvhRefit`): recomputes every node box bottom-up from those
 *    world boxes, keeping the tree's shape, with its repair pass.
 *
 * **Now and then, a new shape**, built on the CPU in a worker
 * (top-level-async.ts) and swapped in at the start of a later `update`;
 * refits go on with the old shape meanwhile. A new shape is built when an
 * instance is added or removed, and when the refit tree's quality decayed:
 * while things move, every {@link QUALITY_CHECK_INTERVAL_MS} the worker refits
 * the current shape on the CPU from the current transforms and builds a new
 * one if its relative SAH cost passed {@link TOP_LEVEL_REBUILD_COST_RATIO}
 * times its cost as built. Nothing is read back from the GPU for this.
 *
 * Shapes include hidden instances too (their boxes are empty while hidden), so
 * hiding and showing take effect in the same frame. A new instance becomes
 * visible to rays when its shape arrives, usually a frame or two later. Mesh
 * trees placed or swapped only change the mesh table, so they need no shape.
 *
 * **Merged static instances** (`mergeStaticInstances`): a merged group's
 * record has `INSTANCE_FLAG.merged`, `instanceIndex` 0xffffffff and the
 * identity transform. Its transform can never change: {@link GpuTopLevel.setTransform}
 * and {@link GpuTopLevel.setInstance} throw for one, and shape builds refuse
 * a merged record that isn't the identity. With an instance source, the
 * groups' records live in this class's table beside the source's
 * (`mergedRecords`): each record names a source slot (`2 * slot`) or one of
 * its own (`2 * slot + 1`), and a bit per source slot empties the records of
 * slots whose instances are merged ({@link GpuTopLevel.setSourceSlotMerged}).
 *
 * Needs `subgroups` (the refit). Without them the declared fallback is the
 * CPU top level (`buildTopLevel`), rebuilt when something changed; `SceneTrees`
 * chooses.
 *
 * **Diagnostics** (`diagnostics: true`): the refit's stats are read back a
 * frame or two late, and a climb that gave up (and was repaired) is counted
 * and reported once through `warn`. Without diagnostics there are no readbacks.
 *
 * **The caller's own instance table** (`instanceSource`, pmndrs/bvh#10): an
 * app that already keeps every instance's transform on the GPU (an engine's
 * scene copy, which its shading reads anyway) can be the gather's source
 * instead of this class's table, as ddgi's gather read ddgi's scene copy. The
 * gather then calls the caller's WGSL for each record's instance
 * ({@link GpuTopLevelInstanceSource}), bound in groups 1 and up, and nothing
 * is packed or written per instance on the CPU: a frame where instances moved
 * is `update(encoder, { instancesChanged: true })`, one where they came or
 * went `instanceSetChanged: true`. The CPU sees transforms only through the
 * source's `snapshot()`, when a shape is built or its quality checked. The
 * table this class keeps stays the default, and is untouched by the option.
 */

import { BVH_INSTANCE_BOX_WGSL } from '../gpu-instance-box.ts';
import { GpuBvhRefit, type BvhRefitStats } from '../gpu-refit.ts';
import { BVH_FLOAT_MAX, PRIMITIVE_BOX_FLOATS } from '../refit-cpu.ts';
import {
    BVH_NODE_BYTES,
    checkInstanceMask,
    INSTANCE_FLAG,
    INSTANCE_MASK_SHIFT,
    INSTANCE_RECORD_BYTES,
    MATERIAL_SHIFT,
    materialCode,
    materialFromFlags,
    NO_MATERIAL,
    TOP_HEADER_WORD,
    TOP_LEVEL_HEADER_BYTES,
    TOP_LEVEL_HEADER_WORDS,
    TRACE_STACK_SIZE,
} from '../gpu-layout.ts';
import { MERGED_INSTANCE_INDEX } from './static-merge.ts';
import { createTopLevelBuilder, type TopLevelBuilder, type TopLevelResult } from './top-level-async.ts';
import { invertAffineInto, isIdentityTransform, throwMergedTransformChange, type Mat4 } from './top-level.ts';
import type { TopLevelBuildInput, TopLevelShape } from './top-level-shape.ts';

/**
 * Rebuild when the refit tree's relative SAH cost exceeds the as-built cost by
 * this factor (ddgi DECISIONS 2026-11-05, B1a). The cost is the expected
 * number of top-level nodes a ray visits, a small part of a ray's work, so 25%
 * more costs a few percent of trace time at most; a lower ratio would rebuild
 * continuously in a scene that never stops moving.
 */
export const TOP_LEVEL_REBUILD_COST_RATIO = 1.25;

/**
 * While instances move, the worker checks the shape's quality at most this
 * often. Each check packs every instance's transform on the main thread
 * (about 1.3 ms for 10,000), so it isn't done every frame.
 */
export const QUALITY_CHECK_INTERVAL_MS = 250;

/** Gather kernel workgroup size. */
const GATHER_WORKGROUP_SIZE = 64;

/** Mesh table entry: two vec4u per mesh slot, `(boundsMin.xyz, rootNodeOffset)` and `(boundsMax.xyz, triangleOffset)`. */
export const TOP_LEVEL_MESH_ENTRY_WORDS = 8;
/** `rootNodeOffset` of a mesh slot with no tree: its instances get empty boxes. */
export const TOP_LEVEL_MESH_ABSENT = 0xffffffff;

/**
 * Instance table entry: seven vec4 per instance slot. Rows 0-2 are
 * object-to-world (`xyz` linear part, `w` translation), rows 3-5
 * world-to-object as the walk's record holds them, and row 6 is
 * `(meshSlot, instanceIndex, flags, live)`.
 */
export const TOP_LEVEL_INSTANCE_ENTRY_WORDS = 28;
export const TOP_LEVEL_INSTANCE_ENTRY_WORD = {
    objectToWorldRow0: 0,
    worldToObjectRow0: 12,
    meshSlot: 24,
    instanceIndex: 25,
    flags: 26,
    /** 1 for a slot that holds an instance whose transform can be inverted; 0 otherwise. */
    live: 27,
} as const;

/** A mesh tree placed in the shared buffers, as the mesh table needs it. */
export interface PlacedMeshTree {
    readonly nodeOffset: number;
    readonly triangleOffset: number;
    /** Object-space box `[min, max]` of the tree's root (or a box every pose stays in, for a deforming mesh). */
    readonly bounds: ArrayLike<number>;
}

/** One instance in the GPU top level. */
export interface GpuTopLevelInstance {
    /** The mesh slot its tree is placed under ({@link GpuTopLevel.setMeshTree}). */
    readonly meshSlot: number;
    /** Returned in `BvhHit.instance`. Ignored (0xffffffff) for a merged record. */
    readonly instanceIndex: number;
    /** Object-to-world, column-major 4x4. */
    readonly objectToWorld: Mat4;
    /** Default true. */
    readonly visible?: boolean;
    /** Default true. */
    readonly contributesToGi?: boolean;
    /** Instance mask, 0-255; default 0xff (every ray). */
    readonly mask?: number;
    /** Material index, 0-65534 (`MAX_MATERIAL`), stored as `materialCode` (material + 1) in flags bits 16-31. Default none. A merged record can't have one. */
    readonly material?: number;
    /** A merged static group's record: identity transform, never moves. */
    readonly merged?: boolean;
}

/**
 * The caller's instances as the CPU sees them now and then
 * ({@link GpuTopLevelInstanceSource.snapshot}): one entry per instance the
 * top level holds, in flat arrays. The gather is asked about exactly these
 * slots until the next snapshot that a set change asks for.
 */
export interface GpuTopLevelInstanceSnapshot {
    /** Each instance's slot: the `slot` the source's WGSL is called with. Each slot once. */
    readonly slots: Uint32Array;
    /** Each instance's mesh slot (a `SceneTrees` mesh handle; {@link GpuTopLevel.setMeshTree}'s slot). */
    readonly meshSlots: Uint32Array;
    /** Object-to-world, 16 numbers per instance (column-major 4x4): the transform the WGSL's rows hold. */
    readonly objectToWorld: Float64Array;
    /**
     * Each instance's record flags, as the WGSL's `BvhGatherInstance.flags`: `INSTANCE_FLAG.visible` and
     * `contributesToGi` (both set for rays to see it), the mask in bits 8-15 and `materialCode` in bits 16-31.
     * The CPU works out `mirrored` from the transform.
     */
    readonly flags: Uint32Array;
    /** Each instance's `BvhHit.instance`. Only the CPU top level reads it (`SceneTrees` without subgroups). */
    readonly instanceIndices: Uint32Array;
    /**
     * Optional, one entry per instance: non-zero marks the instance static (it
     * never moves), which `SceneTrees` with `mergeStaticInstances: true` may
     * merge into a world-space group mesh, as `addInstance`'s `static: true`.
     * `GpuTopLevel` itself ignores it. Left out, no instance is static.
     */
    readonly static?: Uint8Array;
}

/**
 * The caller's own GPU instance table as the gather's instance source
 * (`GpuTopLevelOptions.instanceSource`, `SceneTreesOptions.instanceSource`).
 *
 * `wgsl` is compiled into the gather after the gather's own declarations
 * ({@link topLevelGatherWgsl}), and must declare the caller's bindings in
 * groups 1 and up (group 0 is the gather's) and two functions:
 *
 *     fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance
 *     fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform
 *
 * `bvhGatherSourceInstance` is called for every record, and gives the
 * instance's `meshSlot`, its `instanceIndex` (`BvhHit.instance`), its record
 * `flags` (bits 0-3 `INSTANCE_FLAG`, `mirrored` set when the transform's
 * determinant is negative; the mask in bits 8-15, `BVH_GATHER_MASK_ALL` for
 * every ray; `materialCode` in bits 16-31) and `live` (false for a slot with
 * no instance, or a singular transform). Rays see the instance when it is
 * live, both of `BVH_GATHER_FLAG_TRACED`'s bits are set and its mesh has a
 * tree. Only for those is `bvhGatherSourceTransform` called: the
 * object-to-world rows (`vec4f`: `xyz` the linear part's row, `w` the
 * translation), from which the gather works out the world box, and the
 * world-to-object rows as the bits of the walk's record (`vec4u`: the f32
 * rows' bits, `bitcast<vec4u>(row)`), which the gather copies into the record
 * as given, bit for bit, never through a float register. The table this class
 * keeps inverts on the CPU in doubles; a source that inverts in f32 on the GPU
 * gets records a few ulps off those, which is fine for rays.
 *
 * `snapshot()` may be called between frames, not only inside `update`: a
 * shape build asked for while another one runs is sent when that one
 * finishes, on a later turn. If it throws (or gives arrays that don't
 * agree), the build is not made: the failure is reported through `warn`
 * (once until a snapshot succeeds) and thrown from the next `update`,
 * `whenIdle` resolves, and the build is asked for again at the next update
 * that reports a change.
 */
export interface GpuTopLevelInstanceSource {
    /** The caller's bindings (groups 1 and up) and the two functions above. */
    readonly wgsl: string;
    /** The layouts of groups 1, 2, ... as `wgsl` declares them (group 0 is the gather's own). At most `maxBindGroups - 1`. */
    readonly bindGroupLayouts: readonly GPUBindGroupLayout[];
    /** The bind groups for those layouts, asked for at each refit pass: return the same objects while nothing changed. */
    bindGroups(): readonly GPUBindGroup[];
    /**
     * The instances now, for a shape build or a quality check (at most every
     * `qualityCheckIntervalMs` while instances move), and for `SceneTrees`'
     * CPU top level. Never called per frame for moves. The arrays are copied.
     */
    snapshot(): GpuTopLevelInstanceSnapshot;
}

export interface GpuTopLevelOptions {
    readonly label?: string;
    /**
     * Read the instances from the caller's own GPU table instead of this
     * class's ({@link GpuTopLevelInstanceSource}). {@link GpuTopLevel.setInstance}
     * and {@link GpuTopLevel.setTransform} then throw; `update` takes
     * `instancesChanged` and `instanceSetChanged` instead. Default none: the
     * table this class keeps, filled with `setInstance`.
     */
    readonly instanceSource?: GpuTopLevelInstanceSource;
    /**
     * With an `instanceSource`: the top level also keeps records of its own
     * beside the source's (`SceneTrees`' merged static groups, through
     * {@link GpuTopLevel.setInstance}), and empties the records of source
     * slots whose instances are merged ({@link GpuTopLevel.setSourceSlotMerged}).
     * The gather then reads each record from the source or from its own
     * table, by record key (`2 * slot` for a source slot, `2 * slot + 1` for
     * its own), and a bit per source slot. Source slots must be below 2^31.
     * Default false: the source alone, as before.
     */
    readonly mergedRecords?: boolean;
    /** `worker` (default) builds shapes in a module worker; `main` on this thread (on a later turn). */
    readonly buildIn?: 'worker' | 'main';
    /** Read the refit's stats back for counters and warnings. Off by default: then nothing is ever read back. */
    readonly diagnostics?: boolean;
    /** Where a refit that had to be repaired is reported (once). Defaults to `console.warn`. */
    readonly warn?: (message: string) => void;
    /** Default {@link TOP_LEVEL_REBUILD_COST_RATIO}. */
    readonly rebuildCostRatio?: number;
    /** Default {@link QUALITY_CHECK_INTERVAL_MS}. */
    readonly qualityCheckIntervalMs?: number;
}

/** What changed in this frame besides the instances, for {@link GpuTopLevel.update}. */
export interface GpuTopLevelFrame {
    /** Deepest placed mesh tree, in levels, for the traversal-stack check. */
    readonly deepestMesh: number;
    /**
     * With an `instanceSource`: an instance moved, was hidden or shown, or
     * changed since the last update, so the gather and refit run. The table
     * this class keeps works it out from `setInstance` and `setTransform`.
     */
    readonly instancesChanged?: boolean;
    /** With an `instanceSource`: instances came or went since the last update, so a new shape is built (from a snapshot). */
    readonly instanceSetChanged?: boolean;
    /**
     * Timestamps around the gather-and-refit pass alone, written only when
     * the update records that pass (`update` returns whether it did). The
     * caller resolves the query set.
     */
    readonly timestampWrites?: GPUComputePassTimestampWrites;
}

/** Counters for tests, stats and benchmarks. */
export interface GpuTopLevelCounters {
    shapesBuilt: number;
    qualityChecks: number;
    qualityRebuilds: number;
    lastBuildMs: number;
    lastSnapshotMs: number;
    refits: number;
    refitGaveUp: number;
    refitRepairs: number;
}

interface ArrivedShape {
    readonly shape: TopLevelShape;
    readonly generation: number;
}

interface CurrentShape {
    readonly recordCount: number;
    readonly nodeCount: number;
    readonly maxDepth: number;
    readonly generation: number;
}

const USAGE = { COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 } as const;
const SHADER_STAGE_COMPUTE = 0x4;
const hex = (value: number): string => `0x${(value >>> 0).toString(16)}u`;

/** The instance flags bits the gather passes from the table into the record: everything but the traced bits, which it sets. */
const RECORD_FLAGS_KEPT = ~(INSTANCE_FLAG.contributesToGi | INSTANCE_FLAG.visible) >>> 0;

/**
 * The instance reads of the table this class keeps (binding 5): the default
 * source of {@link topLevelGatherWgsl}, the same reads in the same order as
 * an instance source's are made.
 */
const OWN_TABLE_SOURCE_WGSL = /* wgsl */ `
// Seven vec4 per instance slot (top-level-gpu.ts, TOP_LEVEL_INSTANCE_ENTRY_WORD).
@group(0) @binding(5) var<storage, read> bvhGatherInstances: array<vec4u>;

const BVH_GATHER_ENTRY_VEC4S: u32 = ${TOP_LEVEL_INSTANCE_ENTRY_WORDS / 4}u;

fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance {
    if (slot >= bvhGatherParams.instanceCapacity) {
        return BvhGatherInstance(0u, 0u, 0u, false);
    }
    let ids = bvhGatherInstances[slot * BVH_GATHER_ENTRY_VEC4S + 6u];
    return BvhGatherInstance(ids.x, ids.y, ids.z, ids.w != 0u);
}

fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform {
    let entryBase = slot * BVH_GATHER_ENTRY_VEC4S;
    // World-to-object, inverted on the CPU in doubles: the same bits the CPU top level writes, kept as integers.
    return BvhGatherTransform(
        bitcast<vec4f>(bvhGatherInstances[entryBase]),
        bitcast<vec4f>(bvhGatherInstances[entryBase + 1u]),
        bitcast<vec4f>(bvhGatherInstances[entryBase + 2u]),
        bvhGatherInstances[entryBase + 3u],
        bvhGatherInstances[entryBase + 4u],
        bvhGatherInstances[entryBase + 5u],
    );
}
`;

/**
 * With an instance source and records of its own (`GpuTopLevelOptions.mergedRecords`):
 * each record names a source slot (`2 * slot`) or a slot of the table this
 * class keeps (`2 * slot + 1`), and the source slots set in the merged bitset
 * are emptied (their instances are in a merged static group's mesh).
 */
const MERGED_RECORDS_WGSL = /* wgsl */ `
// The table this class keeps, for its own records (merged static groups): seven vec4 per slot.
@group(0) @binding(5) var<storage, read> bvhGatherInstances: array<vec4u>;
// One bit per source slot: set while the slot's instance is in a merged static group's mesh, so its record stays empty.
@group(0) @binding(6) var<storage, read> bvhGatherMergedSources: array<u32>;

const BVH_GATHER_ENTRY_VEC4S: u32 = ${TOP_LEVEL_INSTANCE_ENTRY_WORDS / 4}u;

fn bvhGatherOwnInstance(slot: u32) -> BvhGatherInstance {
    if (slot >= bvhGatherParams.instanceCapacity) {
        return BvhGatherInstance(0u, 0u, 0u, false);
    }
    let ids = bvhGatherInstances[slot * BVH_GATHER_ENTRY_VEC4S + 6u];
    return BvhGatherInstance(ids.x, ids.y, ids.z, ids.w != 0u);
}

fn bvhGatherOwnTransform(slot: u32) -> BvhGatherTransform {
    let entryBase = slot * BVH_GATHER_ENTRY_VEC4S;
    return BvhGatherTransform(
        bitcast<vec4f>(bvhGatherInstances[entryBase]),
        bitcast<vec4f>(bvhGatherInstances[entryBase + 1u]),
        bitcast<vec4f>(bvhGatherInstances[entryBase + 2u]),
        bvhGatherInstances[entryBase + 3u],
        bvhGatherInstances[entryBase + 4u],
        bvhGatherInstances[entryBase + 5u],
    );
}

fn bvhGatherSourceMerged(slot: u32) -> bool {
    let word = slot >> 5u;
    return word < arrayLength(&bvhGatherMergedSources) && (bvhGatherMergedSources[word] & (1u << (slot & 31u))) != 0u;
}

// A record's instance: its own table's (odd keys) or the source's (even keys), not live while merged.
fn bvhGatherRecordInstance(key: u32) -> BvhGatherInstance {
    let slot = key >> 1u;
    if ((key & 1u) != 0u) {
        return bvhGatherOwnInstance(slot);
    }
    var instance = bvhGatherSourceInstance(slot);
    if (bvhGatherSourceMerged(slot)) {
        instance.live = false;
    }
    return instance;
}

fn bvhGatherRecordTransform(key: u32) -> BvhGatherTransform {
    let slot = key >> 1u;
    if ((key & 1u) != 0u) {
        return bvhGatherOwnTransform(slot);
    }
    return bvhGatherSourceTransform(slot);
}
`;

/** Options of {@link topLevelGatherWgsl}. */
export interface TopLevelGatherWgslOptions {
    /** With a source: records of the class's own table beside the source's, and source slots emptied while merged (`GpuTopLevelOptions.mergedRecords`). */
    readonly mergedRecords?: boolean;
}

/**
 * The gather kernel: its own bindings in group 0, and the instance reads of
 * `sourceWgsl` (a {@link GpuTopLevelInstanceSource}'s, its bindings in groups
 * 1 and up) or, without one, of the table this class keeps. Everything it
 * declares starts with `bvhGather`, besides the instance box. With
 * `mergedRecords` (and a source), the kernel reads its records through
 * `bvhGatherRecordInstance` and `bvhGatherRecordTransform`, which pick the
 * source or the class's own table by record key; without it the text is
 * what it always was.
 */
export function topLevelGatherWgsl(sourceWgsl?: string, options: TopLevelGatherWgslOptions = {}): string {
    const mixed = sourceWgsl !== undefined && options.mergedRecords === true;
    const readInstance = mixed ? 'bvhGatherRecordInstance' : 'bvhGatherSourceInstance';
    const readTransform = mixed ? 'bvhGatherRecordTransform' : 'bvhGatherSourceTransform';
    return /* wgsl */ `${BVH_INSTANCE_BOX_WGSL}
struct BvhGatherParams {
    recordCount: u32,
    meshCapacity: u32,
    instanceCapacity: u32,
    unused: u32,
}

// One instance as the gather reads it first: bvhGatherSourceInstance(slot).
struct BvhGatherInstance {
    meshSlot: u32,
    // BvhHit.instance.
    instanceIndex: u32,
    // INSTANCE_FLAG bits 0-3 (mirrored when the determinant is negative), the mask in bits 8-15, materialCode in bits 16-31.
    flags: u32,
    // False for a slot with no instance, or a singular transform: rays never see it.
    live: bool,
}

// A traced instance's rows: bvhGatherSourceTransform(slot). xyz the linear part's row, w the translation.
struct BvhGatherTransform {
    objectToWorld0: vec4f,
    objectToWorld1: vec4f,
    objectToWorld2: vec4f,
    // The bits of the walk's record (the f32 rows, bitcast<vec4u>): copied into it as they are, never through a float register.
    worldToObject0: vec4u,
    worldToObject1: vec4u,
    worldToObject2: vec4u,
}

// The tracer's top level: [header][instance records][nodes], as vec4u so no
// integer passes through a float register.
@group(0) @binding(0) var<storage, read_write> bvhGatherTopLevel: array<vec4u>;
// Two vec4u per mesh slot: (boundsMin bits, rootNodeOffset), (boundsMax bits, triangleOffset).
@group(0) @binding(1) var<storage, read> bvhGatherMeshes: array<vec4u>;
// The instance slot each record holds.
@group(0) @binding(2) var<storage, read> bvhGatherRecordSlots: array<u32>;
// The refit's input: two vec4f per record, (min.xyz, 0), (max.xyz, 0).
@group(0) @binding(3) var<storage, read_write> bvhGatherBoxes: array<vec4f>;
@group(0) @binding(4) var<uniform> bvhGatherParams: BvhGatherParams;

const BVH_GATHER_WORKGROUP_SIZE: u32 = ${GATHER_WORKGROUP_SIZE}u;
const BVH_GATHER_HEADER_VEC4S: u32 = ${TOP_LEVEL_HEADER_BYTES / 16}u;
const BVH_GATHER_RECORD_VEC4S: u32 = ${INSTANCE_RECORD_BYTES / 16}u;
const BVH_GATHER_BOX_VEC4S: u32 = ${PRIMITIVE_BOX_FLOATS / 4}u;
const BVH_GATHER_MESH_ABSENT: u32 = ${hex(TOP_LEVEL_MESH_ABSENT)};
const BVH_GATHER_FLOAT_MAX: f32 = 0x1.fffffep+127f;   // ${BVH_FLOAT_MAX}
// Visible and contributing: both bits set, or rays never see the instance.
const BVH_GATHER_FLAG_TRACED: u32 = ${INSTANCE_FLAG.contributesToGi | INSTANCE_FLAG.visible}u;
const BVH_GATHER_FLAG_MIRRORED: u32 = ${INSTANCE_FLAG.mirrored}u;
// The mask bits of an instance every ray sees.
const BVH_GATHER_MASK_ALL: u32 = ${hex(0xff << INSTANCE_MASK_SHIFT)};
const BVH_GATHER_FLAGS_KEPT: u32 = ${hex(RECORD_FLAGS_KEPT)};
${sourceWgsl ?? OWN_TABLE_SOURCE_WGSL}${mixed ? MERGED_RECORDS_WGSL : ''}
@compute @workgroup_size(${GATHER_WORKGROUP_SIZE})
fn bvhTopLevelGather(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    // 2D dispatch, so very many instances stay under the per-dimension workgroup limit.
    let record = id.y * groups.x * BVH_GATHER_WORKGROUP_SIZE + id.x;
    if (record >= bvhGatherParams.recordCount) {
        return;
    }
    let slot = bvhGatherRecordSlots[record];
    let recordBase = BVH_GATHER_HEADER_VEC4S + record * BVH_GATHER_RECORD_VEC4S;
    let boxBase = record * BVH_GATHER_BOX_VEC4S;

    // Rays see the instance only if it is live, traced (visible and contributing) and its mesh tree is placed.
    let instance = ${readInstance}(slot);
    var traced = instance.live && (instance.flags & BVH_GATHER_FLAG_TRACED) == BVH_GATHER_FLAG_TRACED && instance.meshSlot < bvhGatherParams.meshCapacity;
    var meshLower = vec4u(0u);
    var meshUpper = vec4u(0u);
    if (traced) {
        meshLower = bvhGatherMeshes[instance.meshSlot * 2u];
        meshUpper = bvhGatherMeshes[instance.meshSlot * 2u + 1u];
        traced = meshLower.w != BVH_GATHER_MESH_ABSENT;
    }
    if (!traced) {
        // An empty box: the refit stores it where no ray reaches, so the record is never entered.
        bvhGatherTopLevel[recordBase] = vec4u(0u);
        bvhGatherTopLevel[recordBase + 1u] = vec4u(0u);
        bvhGatherTopLevel[recordBase + 2u] = vec4u(0u);
        bvhGatherTopLevel[recordBase + 3u] = vec4u(0u, 0u, instance.instanceIndex, 0u);
        bvhGatherBoxes[boxBase] = vec4f(vec3f(BVH_GATHER_FLOAT_MAX), 0.0);
        bvhGatherBoxes[boxBase + 1u] = vec4f(vec3f(-BVH_GATHER_FLOAT_MAX), 0.0);
        return;
    }

    let transform = ${readTransform}(slot);
    bvhGatherTopLevel[recordBase] = transform.worldToObject0;
    bvhGatherTopLevel[recordBase + 1u] = transform.worldToObject1;
    bvhGatherTopLevel[recordBase + 2u] = transform.worldToObject2;
    // The flags as packed on the CPU (mirrored, merged, mask bits 8-15, material bits 16-31), plus the traced bits.
    let flags = (instance.flags & BVH_GATHER_FLAGS_KEPT) | BVH_GATHER_FLAG_TRACED;
    bvhGatherTopLevel[recordBase + 3u] = vec4u(meshLower.w, meshUpper.w, instance.instanceIndex, flags);

    let box = bvhInstanceWorldBox(transform.objectToWorld0, transform.objectToWorld1, transform.objectToWorld2, bitcast<vec3f>(meshLower.xyz), bitcast<vec3f>(meshUpper.xyz));
    bvhGatherBoxes[boxBase] = vec4f(box.lower, 0.0);
    bvhGatherBoxes[boxBase + 1u] = vec4f(box.upper, 0.0);
}
`;
}

/** Group 0 of the gather with an instance source: the gather's own bindings, without the table (the pipeline's layout is explicit, so the caller's groups can be shared with its other pipelines). */
const GATHER_SOURCE_GROUP_ENTRIES: readonly GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
    { binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
    { binding: 4, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'uniform' } },
];

/** With `mergedRecords`: group 0 also binds the table the class keeps (5) and the merged source slots' bits (6). */
const GATHER_MERGED_RECORDS_ENTRIES: readonly GPUBindGroupLayoutEntry[] = [
    { binding: 5, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 6, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
];

/** The largest source slot a top level with `mergedRecords` takes (record keys are `2 * slot`). */
export const MAX_MERGED_RECORDS_SOURCE_SLOT = 0x7fffffff;

/**
 * A snapshot's arrays checked and copied into a shape build's input (the
 * input's buffers move into the worker). `live` per instance: a singular
 * transform's instance is in the shape, with an empty box, as with the table.
 */
export function topLevelInputFromSnapshot(snapshot: GpuTopLevelInstanceSnapshot, meshBoundsOf: (meshSlot: number, out: Float32Array, offset: number) => void, where = 'GpuTopLevel'): TopLevelBuildInput {
    const count = checkInstanceSnapshot(snapshot, where);
    const slots = snapshot.slots.slice();
    const objectToWorld = Float64Array.from(snapshot.objectToWorld.subarray(0, count * 16));
    const visible = new Uint8Array(count);
    const meshBounds = new Float32Array(count * 6);
    const traced = INSTANCE_FLAG.contributesToGi | INSTANCE_FLAG.visible;
    const scratch = new Float64Array(12);
    for (let index = 0; index < count; index++) {
        const live = invertAffineInto(objectToWorld, scratch, index * 16) !== 0;
        visible[index] = live && (snapshot.flags[index] & traced) === traced ? 1 : 0;
        meshBoundsOf(snapshot.meshSlots[index], meshBounds, index * 6);
    }
    return { slots, visible, objectToWorld, meshBounds };
}

/** Throws a RangeError for a snapshot whose arrays don't agree (or that names a slot twice); returns its instance count. */
export function checkInstanceSnapshot(snapshot: GpuTopLevelInstanceSnapshot, where: string): number {
    const count = snapshot.slots.length;
    // `static` is not checked here: the top level ignores it (SceneTrees checks it when it merges).
    const sizes = { meshSlots: snapshot.meshSlots.length, flags: snapshot.flags.length, instanceIndices: snapshot.instanceIndices.length };
    for (const [name, length] of Object.entries(sizes)) {
        if (length !== count) throw new RangeError(`${where}: the instance snapshot has ${count} slots and ${length} ${name}`);
    }
    if (snapshot.objectToWorld.length !== count * 16) throw new RangeError(`${where}: the instance snapshot has ${count} slots and ${snapshot.objectToWorld.length} objectToWorld numbers (16 each)`);
    if (new Set(snapshot.slots).size !== count) throw new RangeError(`${where}: the instance snapshot names a slot more than once`);
    return count;
}

/**
 * Packs one instance into its table entry (`TOP_LEVEL_INSTANCE_ENTRY_WORDS`
 * words at `base`), and returns whether its transform can be inverted (a
 * singular one is written with `live` 0: rays never see it, as the CPU top
 * level skips it). The record's flags are written as {@link buildTopLevel}
 * writes them.
 */
export function packTopLevelInstance(instance: GpuTopLevelInstance, floats: Float32Array, words: Uint32Array, base: number, scratch = new Float64Array(12)): boolean {
    const entry = TOP_LEVEL_INSTANCE_ENTRY_WORD;
    const e = instance.objectToWorld;
    const merged = instance.merged === true;
    if (merged && !isIdentityTransform(e)) throwMergedTransformChange(instance.instanceIndex, 'GpuTopLevel');
    const mask = checkInstanceMask(instance.mask, instance.instanceIndex);
    const material = materialCode(instance.material, instance.instanceIndex);
    if (merged && material !== 0) throw new RangeError(`instance ${instance.instanceIndex}: a merged record has no material of its own (its triangles carry their sources')`);
    for (let row = 0; row < 3; row++) {
        const at = base + entry.objectToWorldRow0 + row * 4;
        floats[at] = e[row];
        floats[at + 1] = e[4 + row];
        floats[at + 2] = e[8 + row];
        floats[at + 3] = e[12 + row];
    }
    const determinant = invertAffineInto(e, scratch);
    const live = determinant !== 0;
    for (let k = 0; k < 12; k++) floats[base + entry.worldToObjectRow0 + k] = live ? scratch[k] : 0;
    words[base + entry.meshSlot] = instance.meshSlot;
    words[base + entry.instanceIndex] = merged ? MERGED_INSTANCE_INDEX : instance.instanceIndex >>> 0;
    words[base + entry.flags] =
        ((instance.contributesToGi === false ? 0 : INSTANCE_FLAG.contributesToGi) |
            (instance.visible === false ? 0 : INSTANCE_FLAG.visible) |
            (determinant < 0 ? INSTANCE_FLAG.mirrored : 0) |
            (merged ? INSTANCE_FLAG.merged : 0) |
            (mask << INSTANCE_MASK_SHIFT) |
            (material << MATERIAL_SHIFT)) >>>
        0;
    words[base + entry.live] = live ? 1 : 0;
    return live;
}

export class GpuTopLevel {
    static isSupported(device: GPUDevice): boolean {
        return GpuBvhRefit.isSupported(device);
    }

    readonly counters: GpuTopLevelCounters = {
        shapesBuilt: 0,
        qualityChecks: 0,
        qualityRebuilds: 0,
        lastBuildMs: 0,
        lastSnapshotMs: 0,
        refits: 0,
        refitGaveUp: 0,
        refitRepairs: 0,
    };

    private readonly device: GPUDevice;
    private readonly label: string;
    private readonly buildIn: 'worker' | 'main';
    private readonly warn: (message: string) => void;
    private readonly rebuildCostRatio: number;
    private readonly qualityCheckIntervalMs: number;
    private builder: TopLevelBuilder | null = null;
    private readonly refit: GpuBvhRefit;
    private gatherPipeline: GPUComputePipeline | null = null;
    private compiling: Promise<void> | null = null;

    private topLevelBuffer: GPUBuffer;
    private retired: GPUBuffer[] = [];
    private recordSlots: GPUBuffer;
    private primitiveBoxes: GPUBuffer;
    private meshTable: GPUBuffer;
    private meshMirror: Uint32Array<ArrayBuffer>;
    /** Inclusive range of mesh slots changed since the last table upload. */
    private meshDirtyLow = Infinity;
    private meshDirtyHigh = -1;
    /** True until the current mirror has been fully copied to its GPU buffer. */
    private meshTableGrown = true;
    /** Gather params are uploaded only when one of their values changes. */
    private gatherParamsDirty = true;
    /** The table this class keeps, or null with an instance source. */
    private instanceTable: GPUBuffer | null;
    /** The caller's instance table (`instanceSource`), or null. */
    private readonly instanceSource: GpuTopLevelInstanceSource | null;
    /** `mergedRecords`: records of the own table beside the source's, and merged source slots emptied. */
    private readonly mergedRecords: boolean;
    /** `mergedRecords`: one bit per source slot, set while it is merged (and its GPU copy). */
    private mergedSourceWords: Uint32Array<ArrayBuffer> = new Uint32Array(4);
    private mergedSources: GPUBuffer | null = null;
    private mergedSourcesDirty = false;
    /** Record keys of the shape in use ({@link inShape}). */
    private shapeKeys = new Set<number>();
    /** A shape was swapped in by {@link swapArrivedShape} since the last update: that update records the refit. */
    private swappedSinceUpdate = false;
    /** Group 0's layout with an instance source (the pipeline's layout is explicit then). */
    private readonly gatherSourceLayout: GPUBindGroupLayout | null;
    private instanceWords: Uint32Array<ArrayBuffer>;
    private instanceFloats: Float32Array<ArrayBuffer>;
    /** Object-to-world in doubles per slot, for shape builds (the table holds f32). */
    private transforms: Float64Array<ArrayBuffer>;
    /** Slots holding an instance (live or singular). */
    private readonly occupied = new Set<number>();
    private dirtyLow = Infinity;
    private dirtyHigh = -1;
    private instanceTableGrown = false;
    private readonly gatherParams: GPUBuffer;
    private gatherGroup: { group: GPUBindGroup; buffers: GPUBuffer[] } | null = null;
    /** Object-space mesh boxes by mesh slot, six floats each: the input of shape builds and checks. */
    private meshBounds = new Float32Array(16 * 6);
    private readonly scratch = new Float64Array(12);

    private current: CurrentShape = { recordCount: 0, nodeCount: 0, maxDepth: 0, generation: 0 };
    private arrived: ArrivedShape | null = null;
    private inFlight: 'build' | 'check' | null = null;
    private buildQueued = false;
    private lastRequestTime = -Infinity;
    private nextGeneration = 1;
    private buildFailure: Error | null = null;
    /** A shape build's snapshot failed: the build is asked for again at the next update that reports a change. */
    private buildAfterFailedSnapshot = false;
    /** A failed snapshot was reported through `warn`; again only after one succeeds. */
    private snapshotFailureWarned = false;
    private idleWaiters: (() => void)[] = [];
    private seenStats: BvhRefitStats | null = null;
    private warnedGaveUp = false;
    private qualityRebuildsPaused = false;
    /** Instances were added or removed since the last update. */
    private instanceSetChanged = false;
    /** An instance moved, was hidden, shown or changed since the last update. */
    private instancesChanged = false;
    private bufferVersion = 0;
    private disposed = false;

    /** Relative SAH cost of the refit tree: from the last quality check, or the diagnostics readback when on. */
    latestRelativeCost = 0;

    constructor(device: GPUDevice, options: GpuTopLevelOptions = {}) {
        if (!GpuTopLevel.isSupported(device)) throw new Error('@pmndrs/bvh: the GPU top level needs the "subgroups" feature; use the CPU top level (buildTopLevel) without it');
        this.device = device;
        this.label = options.label ?? 'bvh';
        this.buildIn = options.buildIn ?? 'worker';
        this.warn = options.warn ?? ((message) => console.warn(message));
        this.rebuildCostRatio = options.rebuildCostRatio ?? TOP_LEVEL_REBUILD_COST_RATIO;
        this.qualityCheckIntervalMs = options.qualityCheckIntervalMs ?? QUALITY_CHECK_INTERVAL_MS;
        this.instanceSource = options.instanceSource ?? null;
        this.mergedRecords = this.instanceSource !== null && options.mergedRecords === true;
        this.gatherSourceLayout = this.instanceSource
            ? device.createBindGroupLayout({ label: `${this.label} top level gather`, entries: [...GATHER_SOURCE_GROUP_ENTRIES, ...(this.mergedRecords ? GATHER_MERGED_RECORDS_ENTRIES : [])] })
            : null;
        this.refit = new GpuBvhRefit(device, { label: `${this.label} top level refit`, diagnostics: options.diagnostics ?? false });
        // An empty top level: the header says 0 nodes, so every ray misses.
        this.topLevelBuffer = this.createTopLevelBuffer(TOP_LEVEL_HEADER_BYTES);
        device.queue.writeBuffer(this.topLevelBuffer, 0, new Uint32Array(TOP_LEVEL_HEADER_WORDS));
        this.recordSlots = this.createStorage('top level record slots', 64);
        this.primitiveBoxes = this.createStorage('top level instance boxes', 64);
        this.meshMirror = new Uint32Array(16 * TOP_LEVEL_MESH_ENTRY_WORDS).fill(TOP_LEVEL_MESH_ABSENT);
        this.meshTable = this.createStorage('top level mesh table', this.meshMirror.byteLength);
        const initialInstances = 16;
        this.instanceWords = new Uint32Array(initialInstances * TOP_LEVEL_INSTANCE_ENTRY_WORDS);
        this.instanceFloats = new Float32Array(this.instanceWords.buffer);
        this.transforms = new Float64Array(initialInstances * 16);
        this.instanceTable = this.instanceSource && !this.mergedRecords ? null : this.createStorage('top level instances', this.instanceWords.byteLength);
        if (this.mergedRecords) this.mergedSources = this.createStorage('top level merged source slots', this.mergedSourceWords.byteLength);
        this.gatherParams = device.createBuffer({ label: `${this.label} top level gather params`, size: 16, usage: USAGE.UNIFORM | USAGE.COPY_DST });
    }

    /** The tracer's top-level buffer: header, instance records, nodes. Bind it as `bvhTraceTopLevel`. */
    get buffer(): GPUBuffer {
        return this.topLevelBuffer;
    }

    /** Increments when {@link buffer} is replaced (rebuild bind groups then). */
    get version(): number {
        return this.bufferVersion;
    }

    /** Records in the current shape (instances rays can see once traced, hidden ones included). */
    get instanceCount(): number {
        return this.current.recordCount;
    }

    /** Levels of the current shape. */
    get maxDepth(): number {
        return this.current.maxDepth;
    }

    /** True while a shape that adds or removes instances is being built or waits to be swapped in. Quality checks don't count. */
    get building(): boolean {
        return this.buildPending || this.arrived !== null;
    }

    /** GPU bytes this top level holds. */
    get memoryBytes(): number {
        return (
            this.topLevelBuffer.size +
            this.recordSlots.size +
            this.primitiveBoxes.size +
            this.meshTable.size +
            (this.instanceTable?.size ?? 0) +
            (this.mergedSources?.size ?? 0) +
            this.gatherParams.size +
            this.refit.memoryBytes
        );
    }

    /** Resolves once no shape build is pending (the last may still wait for the next `update` to be swapped in). */
    whenIdle(): Promise<void> {
        if (!this.buildPending) return Promise.resolve();
        return new Promise((resolve) => this.idleWaiters.push(resolve));
    }

    /** Compiles the gather and the refit, and starts the shape worker (so its module loads while they compile). */
    prepare(): Promise<void> {
        this.builder ??= createTopLevelBuilder({ worker: this.buildIn === 'main' ? 'never' : 'auto', warn: this.warn });
        this.compiling ??= (async () => {
            const source = this.instanceSource;
            const module = this.device.createShaderModule({ label: `${this.label} top level gather`, code: topLevelGatherWgsl(source?.wgsl, { mergedRecords: this.mergedRecords }) });
            // With an instance source the layout is explicit, so the caller's bind groups (made for its own layouts) fit it.
            const layout = source ? this.device.createPipelineLayout({ label: `${this.label} top level gather`, bindGroupLayouts: [this.gatherSourceLayout!, ...source.bindGroupLayouts] }) : 'auto';
            const [gather] = await Promise.all([
                this.device.createComputePipelineAsync({ label: `${this.label} top level gather`, layout, compute: { module, entryPoint: 'bvhTopLevelGather' } }),
                this.refit.prepare(),
            ]);
            this.gatherPipeline = gather;
        })();
        return this.compiling;
    }

    get ready(): boolean {
        return this.gatherPipeline !== null && this.refit.ready;
    }

    /** A mesh's object box, which shape builds use until its tree is placed (and after, unless the tree gives another). */
    setMeshBounds(meshSlot: number, bounds: ArrayLike<number>): void {
        if ((meshSlot + 1) * 6 > this.meshBounds.length) {
            const grown = new Float32Array(Math.max((meshSlot + 1) * 6, this.meshBounds.length * 2));
            grown.set(this.meshBounds);
            this.meshBounds = grown;
        }
        for (let index = 0; index < 6; index++) this.meshBounds[meshSlot * 6 + index] = bounds[index];
    }

    /** A mesh's tree was placed (or replaced), or released (`null`). The mesh table reaches the GPU at the next `update`. */
    setMeshTree(meshSlot: number, tree: PlacedMeshTree | null): void {
        if (tree) this.setMeshBounds(meshSlot, tree.bounds);
        if ((meshSlot + 1) * TOP_LEVEL_MESH_ENTRY_WORDS > this.meshMirror.length) {
            let capacity = this.meshMirror.length / TOP_LEVEL_MESH_ENTRY_WORDS;
            while (capacity <= meshSlot) capacity *= 2;
            const grown = new Uint32Array(capacity * TOP_LEVEL_MESH_ENTRY_WORDS).fill(TOP_LEVEL_MESH_ABSENT);
            grown.set(this.meshMirror);
            this.meshMirror = grown;
            // Destroyed at the next update, after the frames that used it were submitted.
            this.retired.push(this.meshTable);
            this.meshTable = this.createStorage('top level mesh table', grown.byteLength);
            this.meshTableGrown = true;
            this.gatherParamsDirty = true;
        }
        const base = meshSlot * TOP_LEVEL_MESH_ENTRY_WORDS;
        if (tree === null) {
            this.meshMirror.fill(TOP_LEVEL_MESH_ABSENT, base, base + TOP_LEVEL_MESH_ENTRY_WORDS);
        } else {
            const floats = new Float32Array(this.meshMirror.buffer, base * 4, TOP_LEVEL_MESH_ENTRY_WORDS);
            floats.set([tree.bounds[0], tree.bounds[1], tree.bounds[2]], 0);
            floats.set([tree.bounds[3], tree.bounds[4], tree.bounds[5]], 4);
            this.meshMirror[base + 3] = tree.nodeOffset;
            this.meshMirror[base + 7] = tree.triangleOffset;
        }
        this.meshDirtyLow = Math.min(this.meshDirtyLow, meshSlot);
        this.meshDirtyHigh = Math.max(this.meshDirtyHigh, meshSlot);
    }

    /**
     * Puts an instance in `slot` (adding it, or replacing what the slot held), or
     * removes it (`null`). Adding or removing needs a new shape (built off the
     * frame, so the instance appears a frame or two later); replacing one with
     * the same slot only rewrites its entry. Throws for a merged instance whose
     * transform isn't the identity, or that would replace a merged one with
     * another transform.
     */
    setInstance(slot: number, instance: GpuTopLevelInstance | null): void {
        this.checkLive();
        this.checkOwnTable('setInstance');
        if (!Number.isInteger(slot) || slot < 0) throw new RangeError(`instance slot must be a non-negative integer, got ${slot}`);
        if (instance === null) {
            if (!this.occupied.delete(slot)) return;
            const base = slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
            this.instanceWords.fill(0, base, base + TOP_LEVEL_INSTANCE_ENTRY_WORDS);
            this.markDirty(slot);
            this.instanceSetChanged = true;
            return;
        }
        if (this.occupied.has(slot) && this.isMerged(slot) && !isIdentityTransform(instance.objectToWorld)) {
            throwMergedTransformChange(this.instanceWords[slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS + TOP_LEVEL_INSTANCE_ENTRY_WORD.instanceIndex], 'GpuTopLevel.setInstance');
        }
        this.ensureInstanceCapacity(slot);
        packTopLevelInstance(instance, this.instanceFloats, this.instanceWords, slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS, this.scratch);
        for (let k = 0; k < 16; k++) this.transforms[slot * 16 + k] = instance.objectToWorld[k];
        if (!this.occupied.has(slot)) {
            this.occupied.add(slot);
            this.instanceSetChanged = true;
        }
        this.markDirty(slot);
    }

    /** Moves an instance. Throws for a merged static group's record: its transform is baked into its mesh. */
    setTransform(slot: number, objectToWorld: Mat4): void {
        this.checkLive();
        this.checkOwnTable('setTransform');
        if (!this.occupied.has(slot)) throw new RangeError(`GpuTopLevel.setTransform: slot ${slot} holds no instance`);
        const base = slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
        const words = this.instanceWords;
        const entry = TOP_LEVEL_INSTANCE_ENTRY_WORD;
        if (this.isMerged(slot)) throwMergedTransformChange(words[base + entry.instanceIndex], 'GpuTopLevel.setTransform');
        const flags = words[base + entry.flags];
        const material = materialFromFlags(flags);
        packTopLevelInstance(
            {
                meshSlot: words[base + entry.meshSlot],
                instanceIndex: words[base + entry.instanceIndex],
                objectToWorld,
                visible: (flags & INSTANCE_FLAG.visible) !== 0,
                contributesToGi: (flags & INSTANCE_FLAG.contributesToGi) !== 0,
                mask: (flags >>> INSTANCE_MASK_SHIFT) & 0xff,
                material: material === NO_MATERIAL ? undefined : material,
            },
            this.instanceFloats,
            words,
            base,
            this.scratch,
        );
        for (let k = 0; k < 16; k++) this.transforms[slot * 16 + k] = objectToWorld[k];
        this.markDirty(slot);
    }

    /**
     * `mergedRecords`: whether source slot `slot`'s instance is merged into a
     * static group's mesh, so its record stays empty (from the next `update`;
     * the bit reaches the GPU before that update's refit pass, which it asks
     * for). Shape builds count the slot as hidden while it is set.
     */
    setSourceSlotMerged(slot: number, merged: boolean): void {
        this.checkLive();
        if (!this.mergedRecords) throw new Error('@pmndrs/bvh: GpuTopLevel.setSourceSlotMerged needs an instanceSource and mergedRecords: true');
        if (!Number.isInteger(slot) || slot < 0 || slot > MAX_MERGED_RECORDS_SOURCE_SLOT) throw new RangeError(`source slot must be an integer from 0 to ${MAX_MERGED_RECORDS_SOURCE_SLOT}, got ${slot}`);
        const word = slot >>> 5;
        if (word >= this.mergedSourceWords.length) {
            if (!merged) return;
            let length = this.mergedSourceWords.length;
            while (length <= word) length *= 2;
            const grown = new Uint32Array(length);
            grown.set(this.mergedSourceWords);
            this.mergedSourceWords = grown;
            if (this.mergedSources) this.retired.push(this.mergedSources);
            this.mergedSources = this.createStorage('top level merged source slots', grown.byteLength);
        }
        const bit = 1 << (slot & 31);
        const before = this.mergedSourceWords[word];
        this.mergedSourceWords[word] = merged ? before | bit : before & ~bit;
        if (this.mergedSourceWords[word] === before) return;
        this.mergedSourcesDirty = true;
        this.instancesChanged = true;
    }

    /** `mergedRecords`: whether source slot `slot` is set merged ({@link setSourceSlotMerged}). */
    isSourceSlotMerged(slot: number): boolean {
        const word = slot >>> 5;
        return word < this.mergedSourceWords.length && (this.mergedSourceWords[word] & (1 << (slot & 31))) !== 0;
    }

    /**
     * Whether the shape in use holds a record for `slot`. A shape that has
     * arrived counts only once it is swapped in (by `update`, or before it by
     * {@link swapArrivedShape}): its swap can still fail. `table` says which
     * slots: `'own'` (this class's table, the default) or `'source'` (an
     * instance source's). A record in the shape is traced as soon as its
     * instance and mesh are, with no new shape.
     */
    inShape(slot: number, table: 'own' | 'source' = 'own'): boolean {
        const key = this.mergedRecords ? slot * 2 + (table === 'own' ? 1 : 0) : slot;
        if (!this.mergedRecords && (table === 'source') !== (this.instanceSource !== null)) return false;
        return this.shapeKeys.has(key);
    }

    /**
     * Swaps in a shape that has arrived now rather than at the next `update`,
     * which then records the refit it needs (`SceneTrees` calls it at the start
     * of its update, so what it decides from {@link inShape} holds for the
     * update). Returns the failure, with the shape dropped and the old one in
     * use, or null. `deepestMesh` as in `update`. A buffer the shape outgrows
     * is freed by the update that follows, as every retired buffer is: the
     * frames that read it were submitted before it (the update contract), and
     * that update records only into the new one.
     */
    swapArrivedShape(deepestMesh: number): unknown {
        this.checkLive();
        if (!this.arrived) return null;
        const arrived = this.arrived;
        this.arrived = null;
        try {
            this.swap(arrived, deepestMesh);
            this.swappedSinceUpdate = true;
            return null;
        } catch (error) {
            // Tried once. A shape that can't be used (a limit, or too deep for the trace stack) is dropped: swap checks before
            // writing anything, so the old shape stays whole and in use.
            this.qualityRebuildsPaused = true;
            return error;
        }
    }

    /** Whether `slot` holds a merged static group's record. */
    isMerged(slot: number): boolean {
        if (!this.occupied.has(slot)) return false;
        return (this.instanceWords[slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS + TOP_LEVEL_INSTANCE_ENTRY_WORD.flags] & INSTANCE_FLAG.merged) !== 0;
    }

    /**
     * Brings the top level up to this frame: writes the changed instance and
     * mesh entries, swaps in an arrived shape, starts a build or quality check
     * if one is due, and records the refit pass (gather, then refit) when
     * anything it depends on changed. Call before anything traces in `encoder`.
     * Returns whether it recorded the refit pass (and with it any
     * `frame.timestampWrites`); a throw after recording it is still thrown.
     */
    update(encoder: GPUCommandEncoder, frame: GpuTopLevelFrame): boolean {
        this.checkLive();
        for (const buffer of this.retired) buffer.destroy();
        this.retired = [];

        this.refit.pollStats();
        this.collectDiagnostics();
        // An instance source says what changed; the table this class keeps knows it from setInstance and setTransform.
        const reported = this.instancesChanged || this.instanceSetChanged || frame.instancesChanged === true || frame.instanceSetChanged === true;
        // A build whose snapshot failed is asked for again with the next change reported.
        const setChanged = this.instanceSetChanged || frame.instanceSetChanged === true || (this.buildAfterFailedSnapshot && reported);
        const meshChanged = this.meshDirtyHigh >= 0 || this.meshTableGrown;
        const moved = this.instancesChanged || frame.instancesChanged === true || meshChanged || setChanged;
        this.instanceSetChanged = false;
        this.instancesChanged = false;
        if (setChanged || meshChanged) this.qualityRebuildsPaused = false;
        const checkDue = performance.now() - this.lastRequestTime >= this.qualityCheckIntervalMs;
        if (setChanged) this.request('build');
        else if (moved && checkDue && this.current.recordCount > 0 && !this.qualityRebuildsPaused) this.request('check');

        // The tables go first, so even a frame that throws below leaves no record pointing at a released tree.
        let changed = moved;
        if (meshChanged) {
            if (this.meshTableGrown) {
                this.device.queue.writeBuffer(this.meshTable, 0, this.meshMirror);
                this.meshTableGrown = false;
            } else {
                const first = this.meshDirtyLow * TOP_LEVEL_MESH_ENTRY_WORDS;
                const count = (this.meshDirtyHigh + 1 - this.meshDirtyLow) * TOP_LEVEL_MESH_ENTRY_WORDS;
                this.device.queue.writeBuffer(this.meshTable, first * 4, this.meshMirror, first, count);
            }
            this.meshDirtyLow = Infinity;
            this.meshDirtyHigh = -1;
            changed = true;
        }
        this.writeInstanceTable();
        if (this.mergedSourcesDirty && this.mergedSources) {
            this.device.queue.writeBuffer(this.mergedSources, 0, this.mergedSourceWords);
            this.mergedSourcesDirty = false;
            changed = true;
        }
        let failure: unknown = this.buildFailure;
        this.buildFailure = null;
        failure ??= this.swapArrivedShape(frame.deepestMesh);
        if (this.swappedSinceUpdate) {
            this.swappedSinceUpdate = false;
            changed = true;
        }
        this.writeGatherParams();
        try {
            this.checkStack(this.current.maxDepth, frame.deepestMesh);
        } catch (error) {
            failure ??= error;
        }
        const recorded = changed && this.current.recordCount > 0;
        if (recorded) this.encodeRefit(encoder, frame.timestampWrites);
        if (failure) throw failure;
        return recorded;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.builder?.dispose();
        this.refit.dispose();
        for (const buffer of [...this.retired, this.topLevelBuffer, this.recordSlots, this.primitiveBoxes, this.meshTable, this.instanceTable, this.mergedSources, this.gatherParams]) buffer?.destroy();
        this.retired = [];
        for (const resolve of this.idleWaiters.splice(0)) resolve();
    }

    // -----------------------------------------------------------------------
    // Instances
    // -----------------------------------------------------------------------

    private markDirty(slot: number): void {
        this.dirtyLow = Math.min(this.dirtyLow, slot);
        this.dirtyHigh = Math.max(this.dirtyHigh, slot);
        this.instancesChanged = true;
    }

    private ensureInstanceCapacity(slot: number): void {
        const capacity = this.instanceWords.length / TOP_LEVEL_INSTANCE_ENTRY_WORDS;
        if (slot < capacity) return;
        let grownCapacity = capacity;
        while (grownCapacity <= slot) grownCapacity *= 2;
        const words = new Uint32Array(grownCapacity * TOP_LEVEL_INSTANCE_ENTRY_WORDS);
        words.set(this.instanceWords);
        this.instanceWords = words;
        this.instanceFloats = new Float32Array(words.buffer);
        const transforms = new Float64Array(grownCapacity * 16);
        transforms.set(this.transforms);
        this.transforms = transforms;
        if (this.instanceTable) this.retired.push(this.instanceTable);
        this.instanceTable = this.createStorage('top level instances', words.byteLength);
        this.instanceTableGrown = true;
        this.gatherParamsDirty = true;
    }

    /** Writes the dirty slots' entries (or the whole table after it grew) before this frame's commands run. */
    private writeInstanceTable(): void {
        if (!this.instanceTable) return;
        if (this.instanceTableGrown) {
            this.device.queue.writeBuffer(this.instanceTable, 0, this.instanceWords);
            this.instanceTableGrown = false;
        } else if (this.dirtyHigh >= 0) {
            const first = this.dirtyLow * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
            const count = (this.dirtyHigh + 1 - this.dirtyLow) * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
            this.device.queue.writeBuffer(this.instanceTable, first * 4, this.instanceWords, first, count);
        }
        this.dirtyLow = Infinity;
        this.dirtyHigh = -1;
    }

    // -----------------------------------------------------------------------
    // Shapes
    // -----------------------------------------------------------------------

    private get buildPending(): boolean {
        return this.inFlight === 'build' || this.buildQueued;
    }

    private request(mode: 'build' | 'check'): void {
        if (this.inFlight !== null) {
            if (mode === 'build') this.buildQueued = true;
            return;
        }
        this.send(mode);
    }

    /** The build input: every occupied slot (hidden ones too, with `visible` 0 while not traced), or the instance source's snapshot. */
    snapshot(): TopLevelBuildInput {
        if (this.instanceSource) {
            const sourced = topLevelInputFromSnapshot(this.instanceSource.snapshot(), (meshSlot, out, offset) => {
                if ((meshSlot + 1) * 6 <= this.meshBounds.length) out.set(this.meshBounds.subarray(meshSlot * 6, meshSlot * 6 + 6), offset);
            });
            return this.mergedRecords ? this.withOwnRecords(sourced) : sourced;
        }
        return this.ownTableInput();
    }

    /** `mergedRecords`: the source's instances (keys `2 * slot`, merged ones hidden) and the own table's (keys `2 * slot + 1`) in one build input. */
    private withOwnRecords(sourced: TopLevelBuildInput): TopLevelBuildInput {
        const own = this.ownTableInput();
        const sourceCount = sourced.slots.length;
        const count = sourceCount + own.slots.length;
        const slots = new Uint32Array(count);
        const visible = new Uint8Array(count);
        const merged = new Uint8Array(count);
        sourced.slots.forEach((slot, index) => {
            if (slot > MAX_MERGED_RECORDS_SOURCE_SLOT) throw new RangeError(`GpuTopLevel: with mergedRecords, source slots must be at most ${MAX_MERGED_RECORDS_SOURCE_SLOT}, got ${slot}`);
            slots[index] = slot * 2;
            visible[index] = this.isSourceSlotMerged(slot) ? 0 : sourced.visible[index];
        });
        own.slots.forEach((slot, index) => (slots[sourceCount + index] = slot * 2 + 1));
        visible.set(own.visible, sourceCount);
        if (own.merged) merged.set(own.merged, sourceCount);
        const objectToWorld = new Float64Array(count * 16);
        objectToWorld.set(sourced.objectToWorld);
        objectToWorld.set(own.objectToWorld, sourceCount * 16);
        const meshBounds = new Float32Array(count * 6);
        meshBounds.set(sourced.meshBounds);
        meshBounds.set(own.meshBounds, sourceCount * 6);
        return { slots, visible, objectToWorld, meshBounds, ...(own.merged ? { merged } : {}) };
    }

    /** The build input of the table this class keeps: every occupied slot, hidden ones with `visible` 0. */
    private ownTableInput(): TopLevelBuildInput {
        const slots = Uint32Array.from([...this.occupied].sort((a, b) => a - b));
        const count = slots.length;
        const visible = new Uint8Array(count);
        const merged = new Uint8Array(count);
        const objectToWorld = new Float64Array(count * 16);
        const meshBounds = new Float32Array(count * 6);
        const entry = TOP_LEVEL_INSTANCE_ENTRY_WORD;
        const traced = INSTANCE_FLAG.contributesToGi | INSTANCE_FLAG.visible;
        let anyMerged = false;
        slots.forEach((slot, index) => {
            const base = slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
            const flags = this.instanceWords[base + entry.flags];
            visible[index] = this.instanceWords[base + entry.live] !== 0 && (flags & traced) === traced ? 1 : 0;
            if (flags & INSTANCE_FLAG.merged) {
                merged[index] = 1;
                anyMerged = true;
            }
            objectToWorld.set(this.transforms.subarray(slot * 16, slot * 16 + 16), index * 16);
            const meshSlot = this.instanceWords[base + entry.meshSlot];
            if ((meshSlot + 1) * 6 <= this.meshBounds.length) meshBounds.set(this.meshBounds.subarray(meshSlot * 6, meshSlot * 6 + 6), index * 6);
        });
        return { slots, visible, objectToWorld, meshBounds, ...(anyMerged ? { merged } : {}) };
    }

    /**
     * Takes the snapshot and sends the request; false, with nothing sent, when
     * the snapshot failed (an instance source's can throw, and this can run
     * between frames, from {@link finish}): reported, and thrown from the next
     * update, and a build is asked for again with the next reported change.
     */
    private send(mode: 'build' | 'check'): boolean {
        const start = performance.now();
        this.lastRequestTime = start;
        if (mode === 'build') this.buildAfterFailedSnapshot = false;
        let input: TopLevelBuildInput;
        try {
            input = this.snapshot();
        } catch (error) {
            const failure = new Error(`@pmndrs/bvh: the top level's instance snapshot failed, so no shape was built: ${error instanceof Error ? error.message : String(error)}`);
            this.buildFailure ??= failure;
            if (mode === 'build') this.buildAfterFailedSnapshot = true;
            if (!this.snapshotFailureWarned) {
                this.snapshotFailureWarned = true;
                this.warn(`${failure.message} (asked for again at the next update that reports a change)`);
            }
            return false;
        }
        this.snapshotFailureWarned = false;
        this.counters.lastSnapshotMs = performance.now() - start;
        this.lastRequestTime = performance.now();
        if (mode === 'check') this.counters.qualityChecks++;

        const generation = this.nextGeneration++;
        this.inFlight = mode;
        this.builder ??= createTopLevelBuilder({ worker: this.buildIn === 'main' ? 'never' : 'auto', warn: this.warn });
        this.builder.request(mode, input, this.rebuildCostRatio, { current: this.current.generation, next: generation }).then(
            (result) => this.finish(mode, generation, result),
            (error: unknown) => {
                if (this.disposed) return;
                this.buildFailure = new Error(`@pmndrs/bvh: building the top level failed: ${error instanceof Error ? error.message : String(error)}`);
                this.finish(mode, generation, null);
            },
        );
        return true;
    }

    private finish(mode: 'build' | 'check', generation: number, result: TopLevelResult | null): void {
        if (this.disposed) return;
        this.inFlight = null;
        if (result) {
            if (mode === 'check') this.latestRelativeCost = result.relativeCost;
            if (result.shape) {
                this.arrived = { shape: result.shape, generation };
                this.counters.lastBuildMs = result.workerMs;
                if (mode === 'check') this.counters.qualityRebuilds++;
            }
        }
        if (this.buildQueued) {
            // Instances came or went while the worker was busy: build again, so `whenIdle` only resolves
            // once the shape covers the instances as they are now.
            this.buildQueued = false;
            if (this.send('build')) return;
        }
        for (const resolve of this.idleWaiters.splice(0)) resolve();
    }

    private checkStack(topLevelDepth: number, deepestMesh: number): void {
        const requiredStack = topLevelDepth + 1 + deepestMesh;
        if (topLevelDepth > 0 && requiredStack > TRACE_STACK_SIZE) {
            throw new RangeError(
                `@pmndrs/bvh: the trace stack holds ${TRACE_STACK_SIZE} entries, but this scene can need ${requiredStack} ` +
                    `(top level ${topLevelDepth} + 1 + deepest mesh tree ${deepestMesh}).`,
            );
        }
    }

    /** Puts an arrived shape in place. The checks come first, so a shape that can't be used leaves every buffer as it was. */
    private swap(arrived: ArrivedShape, deepestMesh: number): void {
        const { shape, generation } = arrived;
        this.checkStack(shape.maxDepth, deepestMesh);
        const recordCount = shape.recordSlots.length;
        const nodeCount = shape.nodeCount;
        const nodeByteOffset = TOP_LEVEL_HEADER_BYTES + recordCount * INSTANCE_RECORD_BYTES;
        this.ensureTopLevelBytes(nodeByteOffset + nodeCount * BVH_NODE_BYTES);

        const header = new Uint32Array(TOP_LEVEL_HEADER_WORDS);
        header[TOP_HEADER_WORD.instanceCount] = recordCount;
        header[TOP_HEADER_WORD.nodeCount] = nodeCount;
        header[TOP_HEADER_WORD.maxDepth] = shape.maxDepth;
        this.device.queue.writeBuffer(this.topLevelBuffer, 0, header);
        if (nodeCount > 0) this.device.queue.writeBuffer(this.topLevelBuffer, nodeByteOffset, shape.nodes, 0, nodeCount * BVH_NODE_BYTES);

        // Records are in tree order; record r holds the instance in slot recordSlots[r].
        const recordSlots = new Uint32Array(Math.max(1, recordCount));
        recordSlots.set(shape.recordSlots);
        if (this.recordSlots.size < recordSlots.byteLength) {
            this.retired.push(this.recordSlots);
            this.recordSlots = this.createStorage('top level record slots', recordSlots.byteLength * 2);
        }
        this.device.queue.writeBuffer(this.recordSlots, 0, recordSlots);
        const boxBytes = Math.max(1, recordCount) * PRIMITIVE_BOX_FLOATS * 4;
        if (this.primitiveBoxes.size < boxBytes) {
            this.retired.push(this.primitiveBoxes);
            this.primitiveBoxes = this.createStorage('top level instance boxes', boxBytes * 2);
        }

        this.refit.setShape({ nodeWordOffset: nodeByteOffset / 4, nodeCount, parentSlots: shape.parentSlots, leafSlots: shape.leafSlots, generation });
        const recordCountChanged = recordCount !== this.current.recordCount;
        this.current = { recordCount, nodeCount, maxDepth: shape.maxDepth, generation };
        this.shapeKeys = new Set(shape.recordSlots);
        if (recordCountChanged) this.gatherParamsDirty = true;
        this.counters.shapesBuilt++;
    }

    private collectDiagnostics(): void {
        const stats = this.refit.latestStats;
        if (!stats || stats === this.seenStats) return;
        this.seenStats = stats;
        if (stats.generation === this.current.generation) this.latestRelativeCost = stats.relativeCost;
        if (stats.incomplete === 0) return;
        this.counters.refitGaveUp += stats.incomplete;
        this.counters.refitRepairs += stats.repairs;
        if (this.warnedGaveUp) return;
        this.warnedGaveUp = true;
        this.warn('@pmndrs/bvh: the top-level refit gave up waiting for a box on this GPU and refit the tree again in a slower pass (the result is correct). Counted in GpuTopLevel.counters.');
    }

    // -----------------------------------------------------------------------
    // The refit pass
    // -----------------------------------------------------------------------

    private encodeRefit(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void {
        const gather = this.gatherPipeline;
        if (!gather || !this.refit.ready) throw new Error('@pmndrs/bvh: call GpuTopLevel.prepare() before update()');
        const pass = encoder.beginComputePass({ label: `${this.label} top level refit`, ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(gather);
        pass.setBindGroup(0, this.gatherBindGroup(gather));
        if (this.instanceSource) {
            const groups = this.instanceSource.bindGroups();
            if (groups.length !== this.instanceSource.bindGroupLayouts.length) {
                pass.end();
                throw new RangeError(`@pmndrs/bvh: the instance source gave ${groups.length} bind groups for its ${this.instanceSource.bindGroupLayouts.length} layouts`);
            }
            groups.forEach((group, index) => pass.setBindGroup(index + 1, group));
        }
        const workgroups = Math.ceil(this.current.recordCount / GATHER_WORKGROUP_SIZE);
        const x = Math.min(workgroups, this.device.limits.maxComputeWorkgroupsPerDimension);
        pass.dispatchWorkgroups(x, Math.ceil(workgroups / x));
        this.refit.encode(pass, this.topLevelBuffer, this.primitiveBoxes);
        pass.end();
        this.refit.copyStats(encoder);
        this.counters.refits++;
    }

    private gatherBindGroup(gather: GPUComputePipeline): GPUBindGroup {
        const buffers = [this.topLevelBuffer, this.meshTable, this.recordSlots, this.primitiveBoxes, this.gatherParams];
        if (this.instanceTable) buffers.push(this.instanceTable);
        if (this.mergedSources) buffers.push(this.mergedSources);
        const cached = this.gatherGroup;
        if (cached && cached.buffers.every((buffer, index) => buffer === buffers[index])) return cached.group;
        const group = this.device.createBindGroup({
            label: `${this.label} top level gather`,
            layout: this.gatherSourceLayout ?? gather.getBindGroupLayout(0),
            entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        this.gatherGroup = { group, buffers };
        return group;
    }

    private writeGatherParams(): void {
        if (!this.gatherParamsDirty) return;
        this.device.queue.writeBuffer(
            this.gatherParams,
            0,
            new Uint32Array([this.current.recordCount, this.meshMirror.length / TOP_LEVEL_MESH_ENTRY_WORDS, this.instanceWords.length / TOP_LEVEL_INSTANCE_ENTRY_WORDS, 0]),
        );
        this.gatherParamsDirty = false;
    }

    // -----------------------------------------------------------------------
    // Buffers
    // -----------------------------------------------------------------------

    private ensureTopLevelBytes(bytes: number): void {
        if (bytes <= this.topLevelBuffer.size) return;
        const limits = this.device.limits;
        const limitBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
        if (bytes > limitBytes) {
            const limit = limits.maxStorageBufferBindingSize <= limits.maxBufferSize ? 'maxStorageBufferBindingSize' : 'maxBufferSize';
            throw new RangeError(`@pmndrs/bvh: the top level needs ${limit} >= ${bytes}, the device allows ${limitBytes}`);
        }
        this.retired.push(this.topLevelBuffer);
        const cap = Math.floor(limitBytes / 16) * 16;
        this.topLevelBuffer = this.createTopLevelBuffer(Math.min(cap, Math.max(bytes, this.topLevelBuffer.size * 2)));
        this.bufferVersion++;
    }

    private createTopLevelBuffer(size: number): GPUBuffer {
        return this.device.createBuffer({
            label: `${this.label} trace top level`,
            size: Math.ceil(size / 16) * 16,
            // COPY_SRC lets tests and debug tools read the tree back.
            usage: USAGE.STORAGE | USAGE.COPY_DST | USAGE.COPY_SRC,
        });
    }

    private createStorage(name: string, size: number): GPUBuffer {
        return this.device.createBuffer({ label: `${this.label} ${name}`, size: Math.ceil(size / 16) * 16, usage: USAGE.STORAGE | USAGE.COPY_DST });
    }

    private checkLive(): void {
        if (this.disposed) throw new Error('@pmndrs/bvh: the GPU top level was disposed');
    }

    private checkOwnTable(where: string): void {
        if (!this.instanceSource || this.mergedRecords) return;
        throw new Error(
            `@pmndrs/bvh: GpuTopLevel.${where}: this top level reads its instances from its instanceSource (your own table); ` +
                'change them there, and pass instancesChanged (moves, hides) or instanceSetChanged (adds, removals) to update',
        );
    }
}
