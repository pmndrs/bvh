/**
 * The GPU top level's gather (`bvhTopLevelGather`) as a CPU stand-in for the
 * fake GPU: a line-by-line port of its WGSL. Test-only.
 */

import type { FakeBinding, FakeKernel } from './fake-gpu.ts';
import { INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_LEVEL_HEADER_WORDS } from '../../src/gpu-layout.ts';
import { BVH_INSTANCE_BOX_PADDING } from '../../src/gpu-instance-box.ts';
import { TOP_LEVEL_INSTANCE_ENTRY_WORD, TOP_LEVEL_INSTANCE_ENTRY_WORDS, TOP_LEVEL_MESH_ABSENT, TOP_LEVEL_MESH_ENTRY_WORDS } from '../../src/trace/top-level-gpu.ts';

type Groups = ReadonlyMap<number, ReadonlyMap<number, FakeBinding>>;

/** `bvhGatherSourceInstance` and `bvhGatherSourceTransform` on the CPU: a test's instance source, or the table the class keeps. */
export interface GatherSourceStandIn {
    /** `(meshSlot, instanceIndex, flags, live)`. */
    instance(groups: Groups, slot: number): readonly [number, number, number, boolean];
    /** Object-to-world rows (12 floats, `xyz` linear and `w` translation per row), then world-to-object rows (12 floats). */
    transform(groups: Groups, slot: number): { readonly objectToWorld: Float32Array; readonly worldToObject: Float32Array };
}

const words = (bindings: ReadonlyMap<number, FakeBinding>, binding: number) => new Uint32Array(bindings.get(binding)!.buffer.bytes.buffer);

/** The table the class keeps (group 0, binding 5): the gather's default source. */
const ownTable: GatherSourceStandIn = {
    instance(groups, slot) {
        const group = groups.get(0)!;
        const instanceCapacity = words(group, 4)[2];
        if (slot >= instanceCapacity) return [0, 0, 0, false];
        const at = slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS + TOP_LEVEL_INSTANCE_ENTRY_WORD.meshSlot;
        const ids = words(group, 5).subarray(at, at + 4);
        return [ids[0], ids[1], ids[2], ids[3] !== 0];
    },
    transform(groups, slot) {
        const floats = new Float32Array(groups.get(0)!.get(5)!.buffer.bytes.buffer);
        const at = slot * TOP_LEVEL_INSTANCE_ENTRY_WORDS;
        return {
            objectToWorld: floats.slice(at + TOP_LEVEL_INSTANCE_ENTRY_WORD.objectToWorldRow0, at + TOP_LEVEL_INSTANCE_ENTRY_WORD.objectToWorldRow0 + 12),
            worldToObject: floats.slice(at + TOP_LEVEL_INSTANCE_ENTRY_WORD.worldToObjectRow0, at + TOP_LEVEL_INSTANCE_ENTRY_WORD.worldToObjectRow0 + 12),
        };
    },
};

/**
 * `bvhInstanceWorldBox` in f32 steps (each product and sum rounded; a GPU
 * may fuse some, so these are not any GPU's bits, only the same function for
 * every source a test compares).
 */
function instanceWorldBox(rows: Float32Array, lower: Float32Array, upper: Float32Array, out: Float32Array, at: number): void {
    const f = Math.fround;
    for (let axis = 0; axis < 3; axis++) {
        const r = rows.subarray(axis * 4, axis * 4 + 4);
        let center = 0;
        let half = 0;
        let magnitude = 0;
        for (let k = 0; k < 3; k++) {
            center = f(center + f(r[k] * f(f(lower[k] + upper[k]) * 0.5)));
            half = f(half + f(Math.abs(r[k]) * f(f(upper[k] - lower[k]) * 0.5)));
            magnitude = f(magnitude + f(Math.abs(r[k]) * Math.max(Math.abs(lower[k]), Math.abs(upper[k]))));
        }
        center = f(center + r[3]);
        magnitude = f(magnitude + Math.abs(r[3]));
        const padding = f(magnitude * BVH_INSTANCE_BOX_PADDING);
        out[at + axis] = f(f(center - half) - padding);
        out[at + 4 + axis] = f(f(center + half) + padding);
    }
    out[at + 3] = 0;
    out[at + 7] = 0;
}

function gather(groups: Groups, source: GatherSourceStandIn): void {
    const bindings = groups.get(0)!;
    const topLevel = words(bindings, 0);
    const meshes = words(bindings, 1);
    const meshFloats = new Float32Array(meshes.buffer);
    const recordSlots = words(bindings, 2);
    const boxes = new Float32Array(bindings.get(3)!.buffer.bytes.buffer);
    const [recordCount, meshCapacity] = words(bindings, 4);
    for (let record = 0; record < recordCount; record++) {
        const slot = recordSlots[record];
        const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
        const [meshSlot, instanceIndex, flags, live] = source.instance(groups, slot);
        let traced = live && (flags & 3) === 3 && meshSlot < meshCapacity;
        const mesh = meshSlot * TOP_LEVEL_MESH_ENTRY_WORDS;
        if (traced) traced = meshes[mesh + 3] !== TOP_LEVEL_MESH_ABSENT;
        if (!traced) {
            topLevel.fill(0, base, base + INSTANCE_RECORD_WORDS);
            topLevel[base + INSTANCE_WORD.instanceIndex] = instanceIndex;
            boxes.fill(0, record * 8, record * 8 + 8);
            continue;
        }
        const transform = source.transform(groups, slot);
        topLevel.set(new Uint32Array(transform.worldToObject.buffer, transform.worldToObject.byteOffset, 12), base);
        topLevel[base + INSTANCE_WORD.rootNodeOffset] = meshes[mesh + 3];
        topLevel[base + INSTANCE_WORD.triangleOffset] = meshes[mesh + 7];
        topLevel[base + INSTANCE_WORD.instanceIndex] = instanceIndex;
        topLevel[base + INSTANCE_WORD.flags] = ((flags & ~3) | 3) >>> 0;
        instanceWorldBox(transform.objectToWorld, meshFloats.subarray(mesh, mesh + 3), meshFloats.subarray(mesh + 4, mesh + 7), boxes, record * 8);
    }
}

/** The gather's WGSL, line by line on the CPU: what the fake device runs for `bvhTopLevelGather` over the table the class keeps. */
export function gatherStandIn(bindings: ReadonlyMap<number, FakeBinding>, _x = 0, _y = 0, groups?: Groups): void {
    gather(groups ?? new Map([[0, bindings]]), ownTable);
}

/** The gather with an instance source: `source` stands in for the source's WGSL (its bindings are in groups 1 and up). */
export function gatherSourceStandIn(source: GatherSourceStandIn): FakeKernel {
    return (_bindings, _x, _y, groups) => gather(groups, source);
}

/**
 * The gather with an instance source and records of its own (`mergedRecords`):
 * `bvhGatherRecordInstance` and `bvhGatherRecordTransform` on the CPU. Odd keys
 * read the table the class keeps (binding 5), even keys the source, and a source
 * slot whose bit is set in binding 6 is not live.
 */
export function gatherMergedRecordsStandIn(source: GatherSourceStandIn): FakeKernel {
    const merged = (groups: Groups, slot: number): boolean => {
        const bits = words(groups.get(0)!, 6);
        const word = slot >>> 5;
        return word < bits.length && (bits[word] & (1 << (slot & 31))) !== 0;
    };
    const byKey: GatherSourceStandIn = {
        instance(groups, key) {
            const slot = key >>> 1;
            if (key & 1) return ownTable.instance(groups, slot);
            const [meshSlot, instanceIndex, flags, live] = source.instance(groups, slot);
            return [meshSlot, instanceIndex, flags, live && !merged(groups, slot)];
        },
        transform(groups, key) {
            return key & 1 ? ownTable.transform(groups, key >>> 1) : source.transform(groups, key >>> 1);
        },
    };
    return (_bindings, _x, _y, groups) => gather(groups, byKey);
}
