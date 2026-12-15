/**
 * `CpuMeshBvh`'s ray walk: `createCpuTracer`'s walk (`../trace/cpu-traversal.ts`)
 * for the one case a mesh tree needs, with nothing allocated per ray.
 *
 * `createCpuTracer` stays the reference: this file runs the same operations
 * in the same order on the same doubles, so the hits are its hits bit for bit
 * (`mesh-ray-walk.test.ts`), tie rules and signed zeros included. What it
 * leaves out is what a mesh tree's closest-hit query never reads: the second
 * level's bookkeeping (there is one instance), wide and merged trees, masks,
 * counters, and the hit's normal and material. Quantized nodes are decoded as
 * `decodeQuantizedNode` decodes them, plane by plane, so the reference's
 * quantized walk is matched bit for bit too. The top level's
 * one box test and the ray's trip through the instance's rows are kept as
 * written there, since they decide the same misses and round the same way.
 *
 * {@link createMeshRayWalk} returns null for a top level that is not one plain
 * instance of the tree; the caller then uses `createCpuTracer`.
 */

import {
    BVH_NODE_WORDS,
    EMPTY_CHILD_INDEX,
    INDEXED_FLAG_SHIFT,
    INDEXED_ID_MASK,
    INDEXED_TRIANGLE_WORD,
    INDEXED_TRIANGLE_WORDS,
    INSTANCE_FLAG,
    INSTANCE_WORD,
    NODE_WORD,
    RAY_MASK_ALL,
    REF_COUNT_SHIFT,
    REF_INDEX_MASK,
    TOP_HEADER_WORD,
    TOP_LEVEL_HEADER_WORDS,
    INSTANCE_RECORD_WORDS,
    GPU_LAYOUT_NODE_FRAME_WORD as NODE_FRAME_WORD,
    GPU_LAYOUT_QUANTIZED_NODE_WORD as QUANTIZED_NODE_WORD,
    QUANTIZED_NODE_WORDS,
    TRACE_STACK_SIZE,
    TRIANGLE_FLAG_FLIP_FRONT_FACE,
    TRIANGLE_WORD,
    TRIANGLE_WORDS,
    instanceMaskFromFlags,
} from '../gpu-layout.ts';

// As cpu-traversal.ts.
const MIN_DIRECTION = 1e-30;
const BOX_EXIT_PADDING = 1.0000004;
const RAY_TMAX_PADDING = 1.000244140625;
const RAY_TMIN_PADDING = 0.000244140625;

const LEFT_MIN = NODE_WORD.leftMin;
const LEFT_MAX = NODE_WORD.leftMax;
const RIGHT_MIN = NODE_WORD.rightMin;
const RIGHT_MAX = NODE_WORD.rightMax;
const LEFT_INDEX = NODE_WORD.leftIndex;
const LEFT_COUNT = NODE_WORD.leftCount;
const RIGHT_INDEX = NODE_WORD.rightIndex;
const RIGHT_COUNT = NODE_WORD.rightCount;
const VERTEX0 = TRIANGLE_WORD.vertex0;
const VERTEX1 = TRIANGLE_WORD.vertex1;
const VERTEX2 = TRIANGLE_WORD.vertex2;
const ORIGINAL_INDEX = TRIANGLE_WORD.originalIndex;
const FLAGS = TRIANGLE_WORD.flags;
const ID_FLAGS = INDEXED_TRIANGLE_WORD.idFlags;
const ROW0 = INSTANCE_WORD.worldToObjectRow0;
const ROW1 = INSTANCE_WORD.worldToObjectRow1;
const ROW2 = INSTANCE_WORD.worldToObjectRow2;

/** `CpuTraceOptions.side`'s values (three's `FrontSide`, `BackSide`, `DoubleSide`). */
const FRONT_SIDE = 0;
const DOUBLE_SIDE = 2;

/** One hit, as the walk reports it to a hit list. */
export interface MeshRayWalkHit {
    t: number;
    triangle: number;
    u: number;
    v: number;
    frontFace: boolean;
}

export interface MeshRayWalkSource {
    /** `f32` nodes, 64 bytes each, the root at node 0; or with `quantized` the frame slot and then 32-byte nodes. */
    readonly nodes: ArrayBuffer;
    /** The nodes are quantized (quantized-nodes.ts): the root is the slot after the frame. */
    readonly quantized?: boolean;
    /** 48-byte records, or with `indexed` 16-byte indexed triangles with no mesh header (vertex base 0). */
    readonly triangles: ArrayBuffer;
    readonly indexed: boolean;
    /** Where corners are read: the records' floats, or with `indexed` packed positions (three floats per vertex). */
    readonly cornerFloats: Float32Array;
    /** The one-instance top level over the tree. */
    readonly topLevel: ArrayBuffer;
}

function safeInverse(component: number): number {
    const magnitude = Math.max(Math.abs(component), MIN_DIRECTION);
    return 1 / (component < 0 ? -magnitude : magnitude);
}

/**
 * The walk for one tree. {@link trace} answers through the `hit*` fields, so
 * a walk serves one ray at a time: a caller whose `accept` may cast again on
 * the same tree must not reuse it for the inner ray.
 */
export class MeshRayWalk {
    /** The closest hit of the last {@link trace} that returned true. */
    hitT = 0;
    hitU = 0;
    hitV = 0;
    hitTriangle = 0;
    hitFrontFace = false;

    private readonly nodeFloats: Float32Array;
    private readonly nodeWords: Uint32Array;
    private readonly triangleWords: Uint32Array;
    private readonly cornerFloats: Float32Array;
    private readonly indexed: boolean;
    private readonly quantized: boolean;
    private readonly topFloats: Float32Array;
    /** Word of the top level's one node, and of its one instance record. */
    private readonly topNode: number;
    private readonly record: number;
    private readonly stack = new Uint32Array(TRACE_STACK_SIZE);

    /** Use {@link createMeshRayWalk}, which checks the top level. */
    constructor(source: MeshRayWalkSource) {
        this.nodeFloats = new Float32Array(source.nodes);
        this.nodeWords = new Uint32Array(source.nodes);
        this.triangleWords = new Uint32Array(source.triangles);
        this.cornerFloats = source.cornerFloats;
        this.indexed = source.indexed;
        this.quantized = source.quantized === true;
        this.topFloats = new Float32Array(source.topLevel);
        this.record = TOP_LEVEL_HEADER_WORDS;
        this.topNode = TOP_LEVEL_HEADER_WORDS + INSTANCE_RECORD_WORDS;
    }

    /**
     * The closest hit with `t` in `[tMin, tMax]` on the faces `side` selects
     * (`CpuTraceOptions.side`): true when there is one, in the `hit*` fields.
     * `accept` (by original triangle and side) says which triangles count; the
     * others are passed through. With `collect`, every triangle that counts is
     * appended to it in walk order instead, nothing narrows the ray, and the
     * result is false.
     */
    trace(
        originX: number,
        originY: number,
        originZ: number,
        directionX: number,
        directionY: number,
        directionZ: number,
        tMin: number,
        tMax: number,
        side: number,
        accept: ((triangle: number, frontFace: boolean) => boolean) | null,
        collect: MeshRayWalkHit[] | null,
    ): boolean {
        const nodeFloats = this.nodeFloats;
        const nodeWords = this.nodeWords;
        const triangleWords = this.triangleWords;
        const cornerFloats = this.cornerFloats;
        const indexed = this.indexed;
        const quantized = this.quantized;
        const topFloats = this.topFloats;
        const stack = this.stack;
        const cull = side !== DOUBLE_SIDE;
        const keepFront = side === FRONT_SIDE;

        let closestT = tMax;
        let boxFar = tMax * RAY_TMAX_PADDING;
        const boxNear = tMin - Math.abs(tMin) * RAY_TMIN_PADDING;

        // The top level's node: its one box, against the world-space ray.
        {
            const inverseX = safeInverse(directionX);
            const inverseY = safeInverse(directionY);
            const inverseZ = safeInverse(directionZ);
            const min = this.topNode + LEFT_MIN;
            const max = this.topNode + LEFT_MAX;
            let enter = boxNear;
            let exit = Infinity;
            let toMin = (topFloats[min] - originX) * inverseX;
            let toMax = (topFloats[max] - originX) * inverseX;
            enter = Math.max(enter, Math.min(toMin, toMax));
            exit = Math.min(exit, Math.max(toMin, toMax));
            toMin = (topFloats[min + 1] - originY) * inverseY;
            toMax = (topFloats[max + 1] - originY) * inverseY;
            enter = Math.max(enter, Math.min(toMin, toMax));
            exit = Math.min(exit, Math.max(toMin, toMax));
            toMin = (topFloats[min + 2] - originZ) * inverseZ;
            toMax = (topFloats[max + 2] - originZ) * inverseZ;
            enter = Math.max(enter, Math.min(toMin, toMax));
            exit = Math.min(exit, Math.max(toMin, toMax));
            exit = Math.min(exit * BOX_EXIT_PADDING, boxFar);
            // An entry at Infinity is a miss there (`entry < BOX_MISS`).
            if (!(enter <= exit && enter < Infinity)) return false;
        }

        // Into the instance: the ray through its world-to-object rows (the identity, applied as written).
        const record = this.record;
        const ox = topFloats[record + ROW0] * originX + topFloats[record + ROW0 + 1] * originY + topFloats[record + ROW0 + 2] * originZ + topFloats[record + ROW0 + 3];
        const oy = topFloats[record + ROW1] * originX + topFloats[record + ROW1 + 1] * originY + topFloats[record + ROW1 + 2] * originZ + topFloats[record + ROW1 + 3];
        const oz = topFloats[record + ROW2] * originX + topFloats[record + ROW2 + 1] * originY + topFloats[record + ROW2 + 2] * originZ + topFloats[record + ROW2 + 3];
        const dx = topFloats[record + ROW0] * directionX + topFloats[record + ROW0 + 1] * directionY + topFloats[record + ROW0 + 2] * directionZ;
        const dy = topFloats[record + ROW1] * directionX + topFloats[record + ROW1 + 1] * directionY + topFloats[record + ROW1 + 2] * directionZ;
        const dz = topFloats[record + ROW2] * directionX + topFloats[record + ROW2 + 1] * directionY + topFloats[record + ROW2 + 2] * directionZ;
        const inverseX = safeInverse(dx);
        const inverseY = safeInverse(dy);
        const inverseZ = safeInverse(dz);

        // The watertight test's axes and shear (makeRaySetup).
        const magnitudeX = Math.abs(dx);
        const magnitudeY = Math.abs(dy);
        const magnitudeZ = Math.abs(dz);
        let kz = 2;
        if (magnitudeX > magnitudeY && magnitudeX > magnitudeZ) kz = 0;
        else if (magnitudeY > magnitudeZ) kz = 1;
        let kx = (kz + 1) % 3;
        let ky = (kx + 1) % 3;
        const directionKz = kz === 0 ? dx : kz === 1 ? dy : dz;
        if (directionKz < 0) {
            const swap = kx;
            kx = ky;
            ky = swap;
        }
        const shearX = (kx === 0 ? dx : kx === 1 ? dy : dz) / directionKz;
        const shearY = (ky === 0 ? dx : ky === 1 ? dy : dz) / directionKz;
        const shearZ = 1 / directionKz;
        const originKx = kx === 0 ? ox : kx === 1 ? oy : oz;
        const originKy = ky === 0 ? ox : ky === 1 ? oy : oz;
        const originKz = kz === 0 ? ox : kz === 1 ? oy : oz;

        // A quantized tree's grid (the frame slot before the root): a plane is `origin + q * step`, an exact `f32`,
        // so decoding in doubles gives the reference's decoded node.
        let gridX = 0, gridY = 0, gridZ = 0, stepX = 0, stepY = 0, stepZ = 0;
        if (quantized) {
            gridX = nodeFloats[NODE_FRAME_WORD.origin];
            gridY = nodeFloats[NODE_FRAME_WORD.origin + 1];
            gridZ = nodeFloats[NODE_FRAME_WORD.origin + 2];
            stepX = nodeFloats[NODE_FRAME_WORD.step];
            stepY = nodeFloats[NODE_FRAME_WORD.step + 1];
            stepZ = nodeFloats[NODE_FRAME_WORD.step + 2];
        }

        let found = false;
        let depth = 0;
        let index = 0;
        let count = 0;

        for (;;) {
            if (count === 0) {
                let hitLeft: boolean;
                let leftEntry: number;
                let leftReference: number;
                let hitRight = false;
                let rightEntry = Infinity;
                let rightReference = 0;
                if (quantized) {
                    // decodeQuantizedNode's planes, then the f32 node's test.
                    const node = (index + 1) * QUANTIZED_NODE_WORDS;

                    let enter = boxNear;
                    let exit = Infinity;
                    let planes = nodeWords[node + QUANTIZED_NODE_WORD.leftX];
                    let toMin = (gridX + (planes & 0xffff) * stepX - ox) * inverseX;
                    let toMax = (gridX + (planes >>> 16) * stepX - ox) * inverseX;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    planes = nodeWords[node + QUANTIZED_NODE_WORD.leftY];
                    toMin = (gridY + (planes & 0xffff) * stepY - oy) * inverseY;
                    toMax = (gridY + (planes >>> 16) * stepY - oy) * inverseY;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    planes = nodeWords[node + QUANTIZED_NODE_WORD.leftZ];
                    toMin = (gridZ + (planes & 0xffff) * stepZ - oz) * inverseZ;
                    toMax = (gridZ + (planes >>> 16) * stepZ - oz) * inverseZ;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    exit = Math.min(exit * BOX_EXIT_PADDING, boxFar);
                    hitLeft = enter <= exit;
                    leftEntry = enter;
                    leftReference = nodeWords[node + QUANTIZED_NODE_WORD.leftReference];

                    rightReference = nodeWords[node + QUANTIZED_NODE_WORD.rightReference];
                    if (rightReference !== EMPTY_CHILD_INDEX) {
                        enter = boxNear;
                        exit = Infinity;
                        planes = nodeWords[node + QUANTIZED_NODE_WORD.rightX];
                        toMin = (gridX + (planes & 0xffff) * stepX - ox) * inverseX;
                        toMax = (gridX + (planes >>> 16) * stepX - ox) * inverseX;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        planes = nodeWords[node + QUANTIZED_NODE_WORD.rightY];
                        toMin = (gridY + (planes & 0xffff) * stepY - oy) * inverseY;
                        toMax = (gridY + (planes >>> 16) * stepY - oy) * inverseY;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        planes = nodeWords[node + QUANTIZED_NODE_WORD.rightZ];
                        toMin = (gridZ + (planes & 0xffff) * stepZ - oz) * inverseZ;
                        toMax = (gridZ + (planes >>> 16) * stepZ - oz) * inverseZ;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        exit = Math.min(exit * BOX_EXIT_PADDING, boxFar);
                        hitRight = enter <= exit && enter < Infinity;
                        rightEntry = enter;
                    }
                } else {
                    const node = index * BVH_NODE_WORDS;

                    let enter = boxNear;
                    let exit = Infinity;
                    let toMin = (nodeFloats[node + LEFT_MIN] - ox) * inverseX;
                    let toMax = (nodeFloats[node + LEFT_MAX] - ox) * inverseX;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    toMin = (nodeFloats[node + LEFT_MIN + 1] - oy) * inverseY;
                    toMax = (nodeFloats[node + LEFT_MAX + 1] - oy) * inverseY;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    toMin = (nodeFloats[node + LEFT_MIN + 2] - oz) * inverseZ;
                    toMax = (nodeFloats[node + LEFT_MAX + 2] - oz) * inverseZ;
                    enter = Math.max(enter, Math.min(toMin, toMax));
                    exit = Math.min(exit, Math.max(toMin, toMax));
                    exit = Math.min(exit * BOX_EXIT_PADDING, boxFar);
                    hitLeft = enter <= exit;
                    leftEntry = enter;
                    leftReference = ((nodeWords[node + LEFT_COUNT] << REF_COUNT_SHIFT) | nodeWords[node + LEFT_INDEX]) >>> 0;

                    const rightIndex = nodeWords[node + RIGHT_INDEX];
                    if (rightIndex !== EMPTY_CHILD_INDEX) {
                        enter = boxNear;
                        exit = Infinity;
                        toMin = (nodeFloats[node + RIGHT_MIN] - ox) * inverseX;
                        toMax = (nodeFloats[node + RIGHT_MAX] - ox) * inverseX;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        toMin = (nodeFloats[node + RIGHT_MIN + 1] - oy) * inverseY;
                        toMax = (nodeFloats[node + RIGHT_MAX + 1] - oy) * inverseY;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        toMin = (nodeFloats[node + RIGHT_MIN + 2] - oz) * inverseZ;
                        toMax = (nodeFloats[node + RIGHT_MAX + 2] - oz) * inverseZ;
                        enter = Math.max(enter, Math.min(toMin, toMax));
                        exit = Math.min(exit, Math.max(toMin, toMax));
                        exit = Math.min(exit * BOX_EXIT_PADDING, boxFar);
                        hitRight = enter <= exit && enter < Infinity;
                        rightEntry = enter;
                        rightReference = ((nodeWords[node + RIGHT_COUNT] << REF_COUNT_SHIFT) | rightIndex) >>> 0;
                    }
                }

                if (hitLeft && leftEntry < Infinity) {
                    let next = leftReference;
                    if (hitRight && !(leftEntry < rightEntry || leftEntry === boxNear)) {
                        // Right first; left waits.
                        stack[depth++] = leftReference;
                        next = rightReference;
                    } else if (hitRight) {
                        stack[depth++] = rightReference;
                    }
                    index = next & REF_INDEX_MASK;
                    count = next >>> REF_COUNT_SHIFT;
                    // The reference walk's stack also holds the instance's marker.
                    if (depth + 1 > TRACE_STACK_SIZE) throw new RangeError(`the trace stack overflowed: ${depth + 1} entries, room for ${TRACE_STACK_SIZE}`);
                    continue;
                }
                if (hitRight) {
                    index = rightReference & REF_INDEX_MASK;
                    count = rightReference >>> REF_COUNT_SHIFT;
                    continue;
                }
            } else {
                for (let i = 0; i < count; i++) {
                    const slot = index + i;
                    let aWord: number;
                    let bWord: number;
                    let cWord: number;
                    let original: number;
                    let flags: number;
                    if (indexed) {
                        const base = slot * INDEXED_TRIANGLE_WORDS;
                        aWord = triangleWords[base] * 3;
                        bWord = triangleWords[base + 1] * 3;
                        cWord = triangleWords[base + 2] * 3;
                        const idFlags = triangleWords[base + ID_FLAGS];
                        original = idFlags & INDEXED_ID_MASK;
                        flags = idFlags >>> INDEXED_FLAG_SHIFT;
                    } else {
                        const base = slot * TRIANGLE_WORDS;
                        aWord = base + VERTEX0;
                        bWord = base + VERTEX1;
                        cWord = base + VERTEX2;
                        original = triangleWords[base + ORIGINAL_INDEX];
                        flags = triangleWords[base + FLAGS];
                    }

                    // intersectWatertight.
                    const aKz = cornerFloats[aWord + kz] - originKz;
                    const bKz = cornerFloats[bWord + kz] - originKz;
                    const cKz = cornerFloats[cWord + kz] - originKz;
                    const ax = cornerFloats[aWord + kx] - originKx - shearX * aKz;
                    const ay = cornerFloats[aWord + ky] - originKy - shearY * aKz;
                    const bx = cornerFloats[bWord + kx] - originKx - shearX * bKz;
                    const by = cornerFloats[bWord + ky] - originKy - shearY * bKz;
                    const cx = cornerFloats[cWord + kx] - originKx - shearX * cKz;
                    const cy = cornerFloats[cWord + ky] - originKy - shearY * cKz;
                    const u = cx * by - cy * bx;
                    const v = ax * cy - ay * cx;
                    const w = bx * ay - by * ax;
                    if ((u < 0 || v < 0 || w < 0) && (u > 0 || v > 0 || w > 0)) continue;
                    const determinant = u + v + w;
                    if (determinant === 0) continue;
                    const scaledT = u * (shearZ * aKz) + v * (shearZ * bKz) + w * (shearZ * cKz);
                    const inverseDeterminant = 1 / determinant;
                    const t = scaledT * inverseDeterminant;
                    if (t < tMin || t > closestT) continue;

                    const frontFace = determinant > 0 !== ((flags & TRIANGLE_FLAG_FLIP_FRONT_FACE) !== 0);
                    if (cull && frontFace !== keepFront) continue;
                    if (accept !== null && !accept(original, frontFace)) continue;
                    if (collect !== null) {
                        collect.push({ t, triangle: original, u: v * inverseDeterminant, v: w * inverseDeterminant, frontFace });
                        continue;
                    }
                    found = true;
                    this.hitT = t;
                    this.hitU = v * inverseDeterminant;
                    this.hitV = w * inverseDeterminant;
                    this.hitTriangle = original;
                    this.hitFrontFace = frontFace;
                    closestT = t;
                    boxFar = t * BOX_EXIT_PADDING;
                }
            }

            if (depth === 0) return found;
            const entry = stack[--depth];
            index = entry & REF_INDEX_MASK;
            count = entry >>> REF_COUNT_SHIFT;
        }
    }
}

/**
 * The walk for `source`, or null when its top level is not one plain instance
 * of the tree (one node holding one record: nodes and triangles at offset 0,
 * not merged, seen by every ray mask).
 */
export function createMeshRayWalk(source: MeshRayWalkSource): MeshRayWalk | null {
    const topWords = new Uint32Array(source.topLevel);
    if (topWords[TOP_HEADER_WORD.instanceCount] !== 1 || topWords[TOP_HEADER_WORD.nodeCount] !== 1) return null;
    const record = TOP_LEVEL_HEADER_WORDS;
    const node = TOP_LEVEL_HEADER_WORDS + INSTANCE_RECORD_WORDS;
    if (topWords[node + LEFT_INDEX] !== 0 || topWords[node + LEFT_COUNT] !== 1 || topWords[node + RIGHT_INDEX] !== EMPTY_CHILD_INDEX) return null;
    const flags = topWords[record + INSTANCE_WORD.flags];
    if ((flags & INSTANCE_FLAG.merged) !== 0 || (instanceMaskFromFlags(flags) & RAY_MASK_ALL) === 0) return null;
    if (topWords[record + INSTANCE_WORD.rootNodeOffset] !== (source.quantized ? 1 : 0) || topWords[record + INSTANCE_WORD.triangleOffset] !== 0) return null;
    return new MeshRayWalk(source);
}
