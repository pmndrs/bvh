/**
 * The top level of the two-level BVH: one record per instance, and a small
 * tree over the instances' world-space boxes.
 *
 * This file builds it whole on the CPU. On a device with subgroups that is
 * only the tests' and benchmarks' path: the tracer keeps the top level on the
 * GPU instead (top-level-gpu.ts, B1a). Without subgroups it is the declared
 * fallback, rebuilt whenever a transform changes. Moving an object never
 * touches its mesh tree either way: the GPU moves the ray into the object's
 * space instead (see the WGSL).
 *
 * Buffer layout: `[64-byte header][instance records][top-level nodes]`, all
 * in tree order (records are sorted so a leaf's `index` is a record index).
 */

import {
    BVH_NODE_BYTES,
    BVH_NODE_WORDS,
    EMPTY_CHILD_INDEX,
    NODE_WORD,
    INSTANCE_FLAG,
    INSTANCE_MASK_SHIFT,
    MATERIAL_SHIFT,
    checkInstanceMask,
    materialCode,
    INSTANCE_RECORD_BYTES,
    INSTANCE_RECORD_WORDS,
    INSTANCE_WORD,
    TOP_HEADER_WORD,
    TOP_LEVEL_HEADER_BYTES,
} from '../gpu-layout.ts';

/** A column-major 4x4 matrix, as any engine stores one (16 numbers). */
export type Mat4 = ArrayLike<number>;
import { buildSahTree, DEFAULT_SAH_OPTIONS, type SahBuildOptions } from './sah-builder.ts';

/** One placed copy of a mesh, as the top-level builder sees it. */
export interface TraceInstance {
    /** The platform instance index. Comes back as `BvhHit.instance`. */
    readonly instanceIndex: number;
    /** Where this mesh's nodes start in the shared node buffer, counted in nodes. */
    readonly nodeOffset: number;
    /** Where this mesh's triangles start in the shared triangle buffer, counted in triangles. */
    readonly triangleOffset: number;
    /** The mesh's object-space box: `[minX, minY, minZ, maxX, maxY, maxZ]`. */
    readonly meshBounds: ArrayLike<number>;
    /** Object-to-world, column-major 4x4 (affine; mirrors and non-uniform scales allowed). */
    readonly objectToWorld: Mat4;
    /** Defaults to true. An instance can be drawn but hidden from GI, or the reverse. */
    readonly contributesToGi?: boolean;
    /** Defaults to true. */
    readonly visible?: boolean;
    /**
     * The instance mask, 8 bits (0-255), stored in bits 8-15 of the record's
     * flags. A masked trace skips the instance when `(mask & rayMask) == 0`.
     * Defaults to 0xff, visible to every ray.
     */
    readonly mask?: number;
    /**
     * The instance's material index (0 to `MAX_MATERIAL`, 65534), reported as
     * `BvhHit.material` for triangles without one of their own
     * (`MeshInput.triangleMaterials`); stored as material + 1 in bits 16-31 of the record's
     * flags. Omitted (or `NO_MATERIAL`): none, and hits report `NO_MATERIAL`.
     * Anything else is a `RangeError`. A merged record may not have one: its
     * triangles carry their sources' materials.
     */
    readonly material?: number;
    /**
     * A merged mesh of static instances (static-merge.ts): the record gets
     * `INSTANCE_FLAG.merged`, and hits take their instance from the triangle.
     * Its transform must be the identity; anything else throws, because the
     * sources' transforms are baked into the mesh. `assembleTraceScene` sets it.
     * This only catches the group's own record moving; a merged source that
     * moved is only caught when the scene is assembled again.
     */
    readonly merged?: boolean;
}

export interface TopLevelBvh {
    /** Header, records and nodes in one buffer, ready for `writeBuffer`. */
    readonly buffer: ArrayBuffer;
    /** Instances that made it into the tree (hidden and non-invertible ones do not). */
    readonly instanceCount: number;
    readonly nodeCount: number;
    /** Levels of nodes on the longest top-level path. */
    readonly maxDepth: number;
    /** Instances left out because their transform cannot be inverted. */
    readonly skippedSingular: number;
    /** `traceableIndex` order: `recordOrder[recordIndex]` is the position in the input array. */
    readonly recordOrder: Uint32Array;
}

/** True for an exact identity matrix (16 numbers, column-major): the only transform a merged instance may have. */
export function isIdentityTransform(objectToWorld: Mat4): boolean {
    for (let k = 0; k < 16; k++) if (objectToWorld[k] !== (k % 5 === 0 ? 1 : 0)) return false;
    return true;
}

/** The identity transform of a merged group's record. */
export const IDENTITY_TRANSFORM: readonly number[] = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** The error every path that would move a merged static instance throws (static-merge.ts). */
export function throwMergedTransformChange(instanceIndex: number, where: string): never {
    throw new Error(
        `instance ${instanceIndex} is a merged static instance (mergeStaticInstances): its transform is baked into a world-space mesh and cannot change (${where}). ` +
            'Leave it out of the merge (static: false) to move it.',
    );
}

/**
 * Relative amount each world box is grown by, so rounding cannot make a ray
 * miss the box of an instance it touches: the store into f32 (half an f32 step)
 * and the ray's move into object space on the GPU. It is a fraction of each
 * axis's summed term magnitude (see {@link transformBounds}), counted the same
 * way as the GPU gather's `BVH_INSTANCE_BOX_PADDING` (`gpu-instance-box.ts`)
 * and equal to it: 2^-20, 8 to 16 f32 steps of the largest term.
 */
export const WORLD_BOX_PADDING = 2 ** -20;

/** Smallest determinant magnitude we still treat as an invertible transform. */
const MIN_DETERMINANT = 1e-30;

/**
 * Inverts an affine column-major 4x4 and returns the top three rows of the
 * result (12 numbers, row-major) plus the sign of the determinant.
 * Returns null if the matrix is singular or has non-finite entries.
 */
export function invertAffine(objectToWorld: Mat4): { rows: Float64Array; determinant: number } | null {
    const rows = new Float64Array(12);
    const determinant = invertAffineInto(objectToWorld, rows);
    return determinant === 0 ? null : { rows, determinant };
}

/**
 * {@link invertAffine} into `out` (12 numbers), reading the matrix from `offset` in `objectToWorld`, without allocating: for the
 * scene copy's per-instance writes, which `setTransforms` makes thousands
 * of a frame. Returns the determinant, or 0 when the matrix is singular or
 * the result isn't finite (then `out` holds garbage).
 */
export function invertAffineInto(objectToWorld: Mat4, out: Float64Array, offset = 0): number {
    const e = objectToWorld;
    const o = offset;
    if (e.length < o + 16) throw new RangeError('objectToWorld must have 16 entries');
    // The linear part L, with L[row][column] = e[column * 4 + row].
    const m00 = e[o], m01 = e[o + 4], m02 = e[o + 8];
    const m10 = e[o + 1], m11 = e[o + 5], m12 = e[o + 9];
    const m20 = e[o + 2], m21 = e[o + 6], m22 = e[o + 10];
    const tx = e[o + 12], ty = e[o + 13], tz = e[o + 14];

    // Cofactors of the first column and the determinant.
    const c00 = m11 * m22 - m12 * m21;
    const c10 = m12 * m20 - m10 * m22;
    const c20 = m10 * m21 - m11 * m20;
    const determinant = m00 * c00 + m01 * c10 + m02 * c20;
    if (!Number.isFinite(determinant) || !(Math.abs(determinant) > MIN_DETERMINANT)) return 0;
    const inverseDeterminant = 1 / determinant;

    // inverse(L) = adjugate(L) / det, written out by rows.
    const i00 = c00 * inverseDeterminant;
    const i01 = (m02 * m21 - m01 * m22) * inverseDeterminant;
    const i02 = (m01 * m12 - m02 * m11) * inverseDeterminant;
    const i10 = c10 * inverseDeterminant;
    const i11 = (m00 * m22 - m02 * m20) * inverseDeterminant;
    const i12 = (m02 * m10 - m00 * m12) * inverseDeterminant;
    const i20 = c20 * inverseDeterminant;
    const i21 = (m01 * m20 - m00 * m21) * inverseDeterminant;
    const i22 = (m00 * m11 - m01 * m10) * inverseDeterminant;

    // p_object = inverse(L) * (p_world - t) = inverse(L) * p_world - inverse(L) * t
    out[0] = i00;
    out[1] = i01;
    out[2] = i02;
    out[3] = -(i00 * tx + i01 * ty + i02 * tz);
    out[4] = i10;
    out[5] = i11;
    out[6] = i12;
    out[7] = -(i10 * tx + i11 * ty + i12 * tz);
    out[8] = i20;
    out[9] = i21;
    out[10] = i22;
    out[11] = -(i20 * tx + i21 * ty + i22 * tz);
    for (let index = 0; index < 12; index++) if (!Number.isFinite(out[index])) return 0;
    return determinant;
}

/**
 * Axis-aligned box around an object-space box after `objectToWorld`, grown by {@link WORLD_BOX_PADDING}.
 * Each axis takes the smallest and largest of the eight corners' coordinates, each worked out as
 * `e[axis] x + e[4 + axis] y + e[8 + axis] z + e[12 + axis]` in that order, so the result is the same
 * to the bit however the loop is written. Written with plain numbers and no arrays: `setTransforms`
 * calls it for every moved instance, 10,000 a frame (T2.M1).
 *
 * The padding of an axis is {@link WORLD_BOX_PADDING} times the summed magnitude of its terms,
 * `|mx| max(|x0|, |x1|) + |my| max(|y0|, |y1|) + |mz| max(|z0|, |z1|) + |t|`, as the GPU gather pads
 * its Arvo box (`bvhInstanceWorldBox`, DIVERGENCES S4). The corners here are exact to double
 * rounding, so the store into f32 (at most 2^-24 of that sum) leaves at least 15/16 of the padding
 * around the exact box.
 */
export function transformBounds(meshBounds: ArrayLike<number>, objectToWorld: Mat4, out: Float32Array, offset: number): void {
    const e = objectToWorld;
    const x0 = meshBounds[0];
    const y0 = meshBounds[1];
    const z0 = meshBounds[2];
    const x1 = meshBounds[3];
    const y1 = meshBounds[4];
    const z1 = meshBounds[5];
    const reachX = Math.max(Math.abs(x0), Math.abs(x1));
    const reachY = Math.max(Math.abs(y0), Math.abs(y1));
    const reachZ = Math.max(Math.abs(z0), Math.abs(z1));
    for (let axis = 0; axis < 3; axis++) {
        const mx = e[axis];
        const my = e[4 + axis];
        const mz = e[8 + axis];
        const t = e[12 + axis];
        let low = Infinity;
        let high = -Infinity;
        for (let corner = 0; corner < 8; corner++) {
            const value = mx * (corner & 1 ? x1 : x0) + my * (corner & 2 ? y1 : y0) + mz * (corner & 4 ? z1 : z0) + t;
            if (value < low) low = value;
            if (value > high) high = value;
        }
        const pad = (Math.abs(mx) * reachX + Math.abs(my) * reachY + Math.abs(mz) * reachZ + Math.abs(t)) * WORLD_BOX_PADDING;
        out[offset + axis] = low - pad;
        out[offset + 3 + axis] = high + pad;
    }
}

export function buildTopLevel(instances: readonly TraceInstance[], options: Partial<SahBuildOptions> = {}): TopLevelBvh {
    // Keep only instances that can be hit.
    const kept: { input: number; inverse: Float64Array; mirrored: boolean }[] = [];
    let skippedSingular = 0;
    instances.forEach((instance, input) => {
        if (instance.visible === false || instance.contributesToGi === false) return;
        checkInstanceMask(instance.mask, instance.instanceIndex);
        const material = materialCode(instance.material, instance.instanceIndex);
        if (instance.merged === true && material !== 0) {
            throw new RangeError(`instance ${instance.instanceIndex}: a merged record has no material of its own (its triangles carry their sources')`);
        }
        if (instance.merged === true && !isIdentityTransform(instance.objectToWorld)) throwMergedTransformChange(instance.instanceIndex, 'buildTopLevel');
        const inverse = invertAffine(instance.objectToWorld);
        if (inverse === null) {
            skippedSingular++;
            return;
        }
        kept.push({ input, inverse: inverse.rows, mirrored: inverse.determinant < 0 });
    });

    const boxes = new Float32Array(kept.length * 6);
    kept.forEach((entry, slot) => {
        const instance = instances[entry.input];
        transformBounds(instance.meshBounds, instance.objectToWorld, boxes, slot * 6);
    });

    // One instance per leaf: the instance's own tree is where the real work is.
    const tree = buildSahTree(boxes, { ...DEFAULT_SAH_OPTIONS, ...options, maxLeafPrimitives: 1 });

    const recordBytes = kept.length * INSTANCE_RECORD_BYTES;
    const nodeBytes = tree.nodeCount * BVH_NODE_BYTES;
    const buffer = new ArrayBuffer(TOP_LEVEL_HEADER_BYTES + recordBytes + nodeBytes);
    const words = new Uint32Array(buffer);
    const floats = new Float32Array(buffer);

    words[TOP_HEADER_WORD.instanceCount] = kept.length;
    words[TOP_HEADER_WORD.nodeCount] = tree.nodeCount;
    words[TOP_HEADER_WORD.maxDepth] = tree.maxDepth;

    const recordOrder = new Uint32Array(kept.length);
    for (let recordIndex = 0; recordIndex < kept.length; recordIndex++) {
        const entry = kept[tree.order[recordIndex]];
        const instance = instances[entry.input];
        recordOrder[recordIndex] = entry.input;

        const base = TOP_LEVEL_HEADER_BYTES / 4 + recordIndex * INSTANCE_RECORD_WORDS;
        floats.set(entry.inverse.subarray(0, 4), base + INSTANCE_WORD.worldToObjectRow0);
        floats.set(entry.inverse.subarray(4, 8), base + INSTANCE_WORD.worldToObjectRow1);
        floats.set(entry.inverse.subarray(8, 12), base + INSTANCE_WORD.worldToObjectRow2);
        words[base + INSTANCE_WORD.rootNodeOffset] = instance.nodeOffset;
        words[base + INSTANCE_WORD.triangleOffset] = instance.triangleOffset;
        words[base + INSTANCE_WORD.instanceIndex] = instance.instanceIndex;
        words[base + INSTANCE_WORD.flags] =
            (INSTANCE_FLAG.contributesToGi |
                INSTANCE_FLAG.visible |
                (entry.mirrored ? INSTANCE_FLAG.mirrored : 0) |
                (instance.merged === true ? INSTANCE_FLAG.merged : 0) |
                (checkInstanceMask(instance.mask, instance.instanceIndex) << INSTANCE_MASK_SHIFT) |
                (materialCode(instance.material, instance.instanceIndex) << MATERIAL_SHIFT)) >>>
            0;
    }

    new Uint8Array(buffer, TOP_LEVEL_HEADER_BYTES + recordBytes, nodeBytes).set(new Uint8Array(tree.nodes));

    return {
        buffer,
        instanceCount: kept.length,
        nodeCount: tree.nodeCount,
        maxDepth: tree.maxDepth,
        skippedSingular,
        recordOrder,
    };
}

/**
 * What a walk over the top level costs, by surface area: each child box's area
 * over the root's, times the instances behind it for a leaf, summed. A number
 * to compare with the same top level's earlier value: {@link refitTopLevel}
 * keeps the shape, so the cost grows as instances move apart from the ones
 * they were grouped with, and a rebuild brings it back down. 0 for an empty
 * top level or one with no extent.
 */
export function topLevelCost(topLevel: TopLevelBvh): number {
    const { instanceCount, nodeCount } = topLevel;
    if (instanceCount === 0 || nodeCount === 0) return 0;
    const words = new Uint32Array(topLevel.buffer);
    const floats = new Float32Array(topLevel.buffer);
    const firstNode = TOP_LEVEL_HEADER_BYTES / 4 + instanceCount * INSTANCE_RECORD_WORDS;
    let sum = 0;
    for (let node = 0; node < nodeCount; node++) {
        const base = firstNode + node * BVH_NODE_WORDS;
        for (let side = 0; side < 2; side++) {
            if (words[base + (side === 0 ? NODE_WORD.leftIndex : NODE_WORD.rightIndex)] === EMPTY_CHILD_INDEX) continue;
            const count = words[base + (side === 0 ? NODE_WORD.leftCount : NODE_WORD.rightCount)];
            const min = base + (side === 0 ? NODE_WORD.leftMin : NODE_WORD.rightMin);
            const max = base + (side === 0 ? NODE_WORD.leftMax : NODE_WORD.rightMax);
            const x = floats[max] - floats[min];
            const y = floats[max + 1] - floats[min + 1];
            const z = floats[max + 2] - floats[min + 2];
            sum += (x * y + y * z + z * x) * (count > 0 ? count : 1);
        }
    }
    // The root's box: the union of node 0's children.
    let x = floats[firstNode + NODE_WORD.leftMax] - floats[firstNode + NODE_WORD.leftMin];
    let y = floats[firstNode + NODE_WORD.leftMax + 1] - floats[firstNode + NODE_WORD.leftMin + 1];
    let z = floats[firstNode + NODE_WORD.leftMax + 2] - floats[firstNode + NODE_WORD.leftMin + 2];
    if (words[firstNode + NODE_WORD.rightIndex] !== EMPTY_CHILD_INDEX) {
        const extent = (axis: number): number =>
            Math.max(floats[firstNode + NODE_WORD.leftMax + axis], floats[firstNode + NODE_WORD.rightMax + axis]) - Math.min(floats[firstNode + NODE_WORD.leftMin + axis], floats[firstNode + NODE_WORD.rightMin + axis]);
        x = extent(0);
        y = extent(1);
        z = extent(2);
    }
    const root = x * y + y * z + z * x;
    return root > 0 && Number.isFinite(sum) ? sum / root : 0;
}

/**
 * Refits a top level in place to `instances` (the array it was built from,
 * with new transforms, masks or materials): every record is written again and
 * every box recomputed bottom up, and the tree keeps its shape. Possible only
 * while the same instances can be hit (the visible ones with an invertible
 * transform); returns false, having written nothing, when that set changed,
 * and the caller builds again. Throws as {@link buildTopLevel} does, also
 * before writing.
 *
 * A refitted tree answers exactly as a rebuilt one. After large moves its
 * boxes overlap more and walks slow down: rebuild then.
 */
export function refitTopLevel(topLevel: TopLevelBvh, instances: readonly TraceInstance[]): boolean {
    const { recordOrder, instanceCount, nodeCount } = topLevel;
    if (instanceCount === 0 || nodeCount === 0) return false;
    // Everything that can refuse or throw, before the first write.
    const inverses = new Float64Array(instanceCount * 12);
    const inverse = new Float64Array(12);
    const flags = new Uint32Array(instanceCount);
    const boxes = new Float32Array(instanceCount * 6);
    for (let record = 0; record < instanceCount; record++) {
        const instance = instances[recordOrder[record]];
        if (!instance || instance.visible === false || instance.contributesToGi === false) return false;
        const mask = checkInstanceMask(instance.mask, instance.instanceIndex);
        const material = materialCode(instance.material, instance.instanceIndex);
        if (instance.merged === true && material !== 0) throw new RangeError(`instance ${instance.instanceIndex}: a merged record has no material of its own (its triangles carry their sources')`);
        if (instance.merged === true && !isIdentityTransform(instance.objectToWorld)) throwMergedTransformChange(instance.instanceIndex, 'refitTopLevel');
        const determinant = invertAffineInto(instance.objectToWorld, inverse);
        if (determinant === 0) return false;
        inverses.set(inverse, record * 12);
        flags[record] =
            (INSTANCE_FLAG.contributesToGi | INSTANCE_FLAG.visible | (determinant < 0 ? INSTANCE_FLAG.mirrored : 0) | (instance.merged === true ? INSTANCE_FLAG.merged : 0) | (mask << INSTANCE_MASK_SHIFT) | (material << MATERIAL_SHIFT)) >>> 0;
        transformBounds(instance.meshBounds, instance.objectToWorld, boxes, record * 6);
    }
    // No instance outside the records may have become hittable (the ones left out were hidden or not invertible).
    if (instances.length !== instanceCount) {
        const recorded = new Uint8Array(instances.length);
        for (let record = 0; record < instanceCount; record++) recorded[recordOrder[record]] = 1;
        for (let input = 0; input < instances.length; input++) {
            const instance = instances[input];
            if (recorded[input] || instance.visible === false || instance.contributesToGi === false) continue;
            if (invertAffineInto(instance.objectToWorld, inverse) !== 0) return false;
        }
    }
    const words = new Uint32Array(topLevel.buffer);
    const floats = new Float32Array(topLevel.buffer);
    for (let record = 0; record < instanceCount; record++) {
        const instance = instances[recordOrder[record]];
        const base = TOP_LEVEL_HEADER_BYTES / 4 + record * INSTANCE_RECORD_WORDS;
        for (let i = 0; i < 12; i++) floats[base + i] = inverses[record * 12 + i];
        words[base + INSTANCE_WORD.rootNodeOffset] = instance.nodeOffset;
        words[base + INSTANCE_WORD.triangleOffset] = instance.triangleOffset;
        words[base + INSTANCE_WORD.instanceIndex] = instance.instanceIndex;
        words[base + INSTANCE_WORD.flags] = flags[record];
    }
    // Nodes parents first (from the root down), then boxes in the reverse of that order: children before parents.
    const firstNode = TOP_LEVEL_HEADER_BYTES / 4 + instanceCount * INSTANCE_RECORD_WORDS;
    const order = new Uint32Array(nodeCount);
    let found = 1;
    for (let at = 0; at < found; at++) {
        const base = firstNode + order[at] * BVH_NODE_WORDS;
        for (let side = 0; side < 2; side++) {
            const index = words[base + (side === 0 ? NODE_WORD.leftIndex : NODE_WORD.rightIndex)];
            const count = words[base + (side === 0 ? NODE_WORD.leftCount : NODE_WORD.rightCount)];
            if (index === EMPTY_CHILD_INDEX || count > 0) continue;
            if (found >= nodeCount) throw new RangeError('refitTopLevel: the top level is not a tree');
            order[found++] = index;
        }
    }
    for (let at = found - 1; at >= 0; at--) {
        const base = firstNode + order[at] * BVH_NODE_WORDS;
        for (let side = 0; side < 2; side++) {
            const index = words[base + (side === 0 ? NODE_WORD.leftIndex : NODE_WORD.rightIndex)];
            if (index === EMPTY_CHILD_INDEX) continue;
            const count = words[base + (side === 0 ? NODE_WORD.leftCount : NODE_WORD.rightCount)];
            const minWord = base + (side === 0 ? NODE_WORD.leftMin : NODE_WORD.rightMin);
            const maxWord = base + (side === 0 ? NODE_WORD.leftMax : NODE_WORD.rightMax);
            for (let axis = 0; axis < 3; axis++) {
                let low = Infinity;
                let high = -Infinity;
                if (count > 0) {
                    for (let record = index; record < index + count; record++) {
                        low = Math.min(low, boxes[record * 6 + axis]);
                        high = Math.max(high, boxes[record * 6 + 3 + axis]);
                    }
                } else {
                    const child = firstNode + index * BVH_NODE_WORDS;
                    low = floats[child + NODE_WORD.leftMin + axis];
                    high = floats[child + NODE_WORD.leftMax + axis];
                    if (words[child + NODE_WORD.rightIndex] !== EMPTY_CHILD_INDEX) {
                        low = Math.min(low, floats[child + NODE_WORD.rightMin + axis]);
                        high = Math.max(high, floats[child + NODE_WORD.rightMax + axis]);
                    }
                }
                floats[minWord + axis] = low;
                floats[maxWord + axis] = high;
            }
        }
    }
    return true;
}
