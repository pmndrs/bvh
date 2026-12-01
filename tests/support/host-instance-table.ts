/**
 * An app's own GPU instance table, as an instance source
 * (`GpuTopLevelInstanceSource`, pmndrs/bvh#10) sees it: what a host such as
 * an engine's scene copy keeps anyway, laid out its own way, not as the
 * top level's table is. Test-only (the unit tests and the GPU pages).
 *
 * Two buffers, so the source reads more than one binding:
 *
 * - `transforms`: four vec4 per slot, the object-to-world rows (`xyz` the
 *   linear part's row, `w` the translation) and `(meshSlot, instanceIndex,
 *   flags, live)`;
 * - `inverses`: three vec4 per slot, the world-to-object rows (read as their bits).
 *
 * Each `write` is the host's own one write of a moved instance: its entry
 * (packed as `packTopLevelInstance` packs it, so the bits are the top
 * level's) goes to the GPU with `queue.writeBuffer`. Nothing here talks to
 * the top level: the caller passes `instancesChanged` or
 * `instanceSetChanged` to the update.
 */

import { packTopLevelInstance, TOP_LEVEL_INSTANCE_ENTRY_WORD, TOP_LEVEL_INSTANCE_ENTRY_WORDS, type GpuTopLevelInstance, type GpuTopLevelInstanceSnapshot, type GpuTopLevelInstanceSource } from '../../src/trace/top-level-gpu.ts';
import type { GatherSourceStandIn } from './top-level-gather.ts';

const TRANSFORM_WORDS = 16;
const INVERSE_WORDS = 12;
const STORAGE = 0x80;
const COPY_DST = 0x8;
const COPY_SRC = 0x4;
const SHADER_STAGE_COMPUTE = 0x4;

/** The source's WGSL: the host's two bindings in group 1, and the two functions the gather calls. */
export const HOST_INSTANCE_SOURCE_WGSL = /* wgsl */ `
@group(1) @binding(0) var<storage, read> hostTransforms: array<vec4u>;
@group(1) @binding(1) var<storage, read> hostInverses: array<vec4u>;

fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance {
    if (slot * 4u + 3u >= arrayLength(&hostTransforms)) {
        return BvhGatherInstance(0u, 0u, 0u, false);
    }
    let ids = hostTransforms[slot * 4u + 3u];
    return BvhGatherInstance(ids.x, ids.y, ids.z, ids.w != 0u);
}

fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform {
    return BvhGatherTransform(
        bitcast<vec4f>(hostTransforms[slot * 4u]),
        bitcast<vec4f>(hostTransforms[slot * 4u + 1u]),
        bitcast<vec4f>(hostTransforms[slot * 4u + 2u]),
        hostInverses[slot * 3u],
        hostInverses[slot * 3u + 1u],
        hostInverses[slot * 3u + 2u],
    );
}
`;

export class HostInstanceTable {
    readonly transforms: GPUBuffer;
    readonly inverses: GPUBuffer;
    readonly layout: GPUBindGroupLayout;
    readonly group: GPUBindGroup;
    /** `snapshot()` calls, for tests that count them. */
    snapshots = 0;
    private readonly transformWords: Uint32Array<ArrayBuffer>;
    private readonly inverseWords: Uint32Array<ArrayBuffer>;
    private readonly entryWords = new Uint32Array(TOP_LEVEL_INSTANCE_ENTRY_WORDS);
    private readonly entryFloats = new Float32Array(this.entryWords.buffer);
    private readonly instances = new Map<number, GpuTopLevelInstance>();
    /** Slots the host marks static (the snapshot's `static`); none until one is marked. */
    private statics: Set<number> | null = null;

    constructor(
        private readonly device: GPUDevice,
        readonly capacity: number,
    ) {
        this.transformWords = new Uint32Array(capacity * TRANSFORM_WORDS);
        this.inverseWords = new Uint32Array(capacity * INVERSE_WORDS);
        this.transforms = device.createBuffer({ label: 'host instance transforms', size: this.transformWords.byteLength, usage: STORAGE | COPY_DST | COPY_SRC });
        this.inverses = device.createBuffer({ label: 'host instance inverses', size: this.inverseWords.byteLength, usage: STORAGE | COPY_DST | COPY_SRC });
        this.layout = device.createBindGroupLayout({
            label: 'host instances',
            entries: [
                { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            ],
        });
        this.group = device.createBindGroup({
            label: 'host instances',
            layout: this.layout,
            entries: [
                { binding: 0, resource: { buffer: this.transforms } },
                { binding: 1, resource: { buffer: this.inverses } },
            ],
        });
    }

    /** The host's own write of one instance (added, moved, hidden...), or its removal (`null`). `isStatic` marks it static in the snapshot. */
    write(slot: number, instance: GpuTopLevelInstance | null, isStatic = false): void {
        if (slot >= this.capacity) throw new RangeError(`the host table holds ${this.capacity} instances`);
        if (isStatic && instance) (this.statics ??= new Set()).add(slot);
        else this.statics?.delete(slot);
        const entry = TOP_LEVEL_INSTANCE_ENTRY_WORD;
        const transform = this.transformWords.subarray(slot * TRANSFORM_WORDS, (slot + 1) * TRANSFORM_WORDS);
        const inverse = this.inverseWords.subarray(slot * INVERSE_WORDS, (slot + 1) * INVERSE_WORDS);
        if (instance === null) {
            this.instances.delete(slot);
            transform.fill(0);
            inverse.fill(0);
        } else {
            this.instances.set(slot, { ...instance, objectToWorld: Array.from(instance.objectToWorld) });
            packTopLevelInstance(instance, this.entryFloats, this.entryWords, 0);
            transform.set(this.entryWords.subarray(entry.objectToWorldRow0, entry.objectToWorldRow0 + 12));
            transform.set(this.entryWords.subarray(entry.meshSlot, entry.meshSlot + 4), 12);
            inverse.set(this.entryWords.subarray(entry.worldToObjectRow0, entry.worldToObjectRow0 + 12));
        }
        this.device.queue.writeBuffer(this.transforms, slot * TRANSFORM_WORDS * 4, transform);
        this.device.queue.writeBuffer(this.inverses, slot * INVERSE_WORDS * 4, inverse);
    }

    /** Every instance the host holds, as the top level's snapshot wants them. */
    snapshot(): GpuTopLevelInstanceSnapshot {
        this.snapshots++;
        const slots = [...this.instances.keys()].sort((a, b) => a - b);
        const objectToWorld = new Float64Array(slots.length * 16);
        const flags = new Uint32Array(slots.length);
        slots.forEach((slot, index) => {
            objectToWorld.set(this.instances.get(slot)!.objectToWorld as ArrayLike<number>, index * 16);
            flags[index] = this.transformWords[slot * TRANSFORM_WORDS + 14];
        });
        return {
            slots: Uint32Array.from(slots),
            meshSlots: Uint32Array.from(slots, (slot) => this.transformWords[slot * TRANSFORM_WORDS + 12]),
            objectToWorld,
            flags,
            instanceIndices: Uint32Array.from(slots, (slot) => this.transformWords[slot * TRANSFORM_WORDS + 13]),
            ...(this.statics ? { static: Uint8Array.from(slots, (slot) => (this.statics!.has(slot) ? 1 : 0)) } : {}),
        };
    }

    /** The instance source over this table. */
    source(): GpuTopLevelInstanceSource {
        return { wgsl: HOST_INSTANCE_SOURCE_WGSL, bindGroupLayouts: [this.layout], bindGroups: () => [this.group], snapshot: () => this.snapshot() };
    }
}

/** {@link HOST_INSTANCE_SOURCE_WGSL} on the CPU, for the fake GPU's gather stand-in. */
export const HOST_INSTANCE_SOURCE_STAND_IN: GatherSourceStandIn = {
    instance(groups, slot) {
        const transforms = new Uint32Array(groups.get(1)!.get(0)!.buffer.bytes.buffer);
        if (slot * 4 + 3 >= transforms.length / 4) return [0, 0, 0, false];
        const ids = transforms.subarray(slot * TRANSFORM_WORDS + 12, slot * TRANSFORM_WORDS + 16);
        return [ids[0], ids[1], ids[2], ids[3] !== 0];
    },
    transform(groups, slot) {
        const transforms = new Float32Array(groups.get(1)!.get(0)!.buffer.bytes.buffer);
        const inverses = new Float32Array(groups.get(1)!.get(1)!.buffer.bytes.buffer);
        return {
            objectToWorld: transforms.slice(slot * TRANSFORM_WORDS, slot * TRANSFORM_WORDS + 12),
            worldToObject: inverses.slice(slot * INVERSE_WORDS, slot * INVERSE_WORDS + 12),
        };
    },
};
