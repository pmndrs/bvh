/**
 * The GPU top level's CPU side: what goes into the instance table, that the
 * gather turns it into the records the CPU top level writes, and when a new
 * shape is asked for. The fake device runs a CPU stand-in for the gather (a
 * line-by-line port of its WGSL) and nothing for the refit, so the refit and
 * the real gather are checked on GPUs (tests/gpu/pages/scene-trees).
 */

import { createHash } from 'node:crypto';
import { describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer } from '../../tests/support/fake-gpu.ts';
import { HOST_INSTANCE_SOURCE_STAND_IN, HOST_INSTANCE_SOURCE_WGSL, HostInstanceTable } from '../../tests/support/host-instance-table.ts';
import { gatherMergedRecordsStandIn, gatherSourceStandIn, gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_FLAG, INSTANCE_MASK_SHIFT, MATERIAL_SHIFT, INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../gpu-layout.ts';
import { createRandom, randomAffine } from './oracle-fixtures.ts';
import { MERGED_INSTANCE_INDEX } from './static-merge.ts';
import { buildTopLevel, IDENTITY_TRANSFORM } from './top-level.ts';
import {
    GpuTopLevel,
    packTopLevelInstance,
    TOP_LEVEL_INSTANCE_ENTRY_WORD,
    TOP_LEVEL_INSTANCE_ENTRY_WORDS,
    topLevelGatherWgsl,
    topLevelInputFromSnapshot,
    type GpuTopLevelInstance,
} from './top-level-gpu.ts';

const BOUNDS = [-1, -0.5, -0.25, 1, 0.5, 0.25];

function setUp(options: { kernels?: boolean } = {}) {
    const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: options.kernels === false ? {} : { bvhTopLevelGather: gatherStandIn } });
    const top = new GpuTopLevel(gpu.device, { buildIn: 'main' });
    const frame = (deepestMesh = 1) => {
        const encoder = gpu.createEncoder();
        top.update(encoder, { deepestMesh });
        gpu.submit(encoder);
        return encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] };
    };
    const gathers = (encoder: { commands: { dispatch?: { entryPoint: string } }[] }) => encoder.commands.filter((command) => command.dispatch?.entryPoint === 'bvhTopLevelGather').length;
    return { gpu, top, frame, gathers };
}

const translation = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];

describe('the GPU top level', () => {
    it('uploads the initialized mirror once, then sparse mesh records, and keeps gather params idle', async () => {
        const { gpu, top, frame } = setUp();
        const writes: { table: 'mesh' | 'gather'; offset: number; bytes: number }[] = [];
        vi.spyOn(gpu.device.queue, 'writeBuffer').mockImplementation((buffer, offset, data, dataOffset = 0, size) => {
            const label = (buffer as unknown as FakeBuffer).label;
            if (label.includes('top level mesh table') || label.includes('top level gather params')) {
                writes.push({
                    table: label.includes('top level mesh table') ? 'mesh' : 'gather',
                    offset,
                    bytes: size === undefined ? data.byteLength - dataOffset * 4 : size * 4,
                });
            }
        });
        const expectWrites = (expected: { table: 'mesh' | 'gather'; offset: number; bytes: number }[]) => {
            expect(writes).toEqual(expected);
            writes.length = 0;
        };
        await top.prepare();
        top.setMeshTree(3, { nodeOffset: 10, triangleOffset: 20, bounds: BOUNDS });
        frame();
        expectWrites([{ table: 'mesh', offset: 0, bytes: 16 * 8 * 4 }, { table: 'gather', offset: 0, bytes: 16 }]);

        top.setMeshTree(100, { nodeOffset: 10, triangleOffset: 20, bounds: BOUNDS });
        frame();
        expectWrites([{ table: 'mesh', offset: 0, bytes: 128 * 8 * 4 }, { table: 'gather', offset: 0, bytes: 16 }]);

        top.setMeshTree(4095, { nodeOffset: 10, triangleOffset: 20, bounds: BOUNDS });
        frame();
        expectWrites([{ table: 'mesh', offset: 0, bytes: 4096 * 8 * 4 }, { table: 'gather', offset: 0, bytes: 16 }]);

        top.setMeshTree(2048, { nodeOffset: 11, triangleOffset: 21, bounds: BOUNDS });
        frame();
        expectWrites([{ table: 'mesh', offset: 2048 * 8 * 4, bytes: 8 * 4 }]);

        top.setMeshTree(2048, null);
        frame();
        expectWrites([{ table: 'mesh', offset: 2048 * 8 * 4, bytes: 8 * 4 }]);

        frame();
        expectWrites([]);
        top.dispose();
    });

    it('packs world-to-object rows and flags with the bits the CPU top level writes', () => {
        const random = createRandom(7);
        const floats = new Float32Array(TOP_LEVEL_INSTANCE_ENTRY_WORDS);
        const words = new Uint32Array(floats.buffer);
        for (let index = 0; index < 40; index++) {
            const objectToWorld = randomAffine(random, { extent: 30, mirror: index % 2 === 0 });
            const mask = index % 3 === 0 ? undefined : index;
            const material = index % 4 === 0 ? undefined : index * 3;
            expect(packTopLevelInstance({ meshSlot: 2, instanceIndex: 100 + index, objectToWorld, mask, material }, floats, words, 0)).toBe(true);
            const cpu = buildTopLevel([{ instanceIndex: 100 + index, nodeOffset: 0, triangleOffset: 0, meshBounds: BOUNDS, objectToWorld, mask, material }]);
            const record = new Uint32Array(cpu.buffer, TOP_LEVEL_HEADER_WORDS * 4, INSTANCE_RECORD_WORDS);
            expect(words.subarray(TOP_LEVEL_INSTANCE_ENTRY_WORD.worldToObjectRow0, TOP_LEVEL_INSTANCE_ENTRY_WORD.worldToObjectRow0 + 12)).toEqual(record.subarray(0, 12));
            const flags = words[TOP_LEVEL_INSTANCE_ENTRY_WORD.flags];
            // Every bit as the CPU top level writes it, material + 1 in bits 16-31 included.
            expect(flags).toBe(record[INSTANCE_WORD.flags]);
            expect(flags >>> MATERIAL_SHIFT).toBe(material === undefined ? 0 : material + 1);
            expect((flags >>> INSTANCE_MASK_SHIFT) & 0xff).toBe(mask ?? 0xff);
        }
        // Merged: identity only, instance index 0xffffffff and bit 3.
        packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: IDENTITY_TRANSFORM, merged: true }, floats, words, 0);
        expect(words[TOP_LEVEL_INSTANCE_ENTRY_WORD.instanceIndex]).toBe(MERGED_INSTANCE_INDEX);
        expect(words[TOP_LEVEL_INSTANCE_ENTRY_WORD.flags] & INSTANCE_FLAG.merged).toBe(INSTANCE_FLAG.merged);
        expect(() => packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: translation(1), merged: true }, floats, words, 0)).toThrow(/merged static instance/);
        expect(() => packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: IDENTITY_TRANSFORM, material: 0x10000 }, floats, words, 0)).toThrow(RangeError);
        expect(() => packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: IDENTITY_TRANSFORM, merged: true, material: 1 }, floats, words, 0)).toThrow(/merged record/);
        expect(() => packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: IDENTITY_TRANSFORM, mask: 256 }, floats, words, 0)).toThrow(RangeError);
        // A singular transform is not live: rays never see it.
        expect(packTopLevelInstance({ meshSlot: 0, instanceIndex: 5, objectToWorld: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] }, floats, words, 0)).toBe(false);
    });

    it('declares only bvhGather* names besides the instance box', () => {
        const wgsl = topLevelGatherWgsl();
        expect(wgsl).toContain('fn bvhInstanceWorldBox(');
        expect(wgsl).toContain('fn bvhTopLevelGather(');
        const declared = [...wgsl.matchAll(/(?:var<[^>]+>|const|fn|struct)\s+([A-Za-z_]\w*)/g)].map((match) => match[1]);
        expect(declared.every((name) => /^(bvh|Bvh|BVH_)/.test(name))).toBe(true);
    });

    it('gathers records as the CPU top level writes them, and builds a new shape only when instances come or go', async () => {
        const { gpu, top, frame, gathers } = setUp();
        await top.prepare();
        top.setMeshTree(3, { nodeOffset: 10, triangleOffset: 20, bounds: BOUNDS });
        top.setInstance(0, { meshSlot: 3, instanceIndex: 7, objectToWorld: translation(0), material: 4 });
        top.setInstance(1, { meshSlot: 3, instanceIndex: 8, objectToWorld: translation(3), mask: 0x0f });
        top.setInstance(2, { meshSlot: 3, instanceIndex: 0, objectToWorld: IDENTITY_TRANSFORM, merged: true });
        frame();
        expect(top.building).toBe(true);
        await top.whenIdle();
        frame();
        expect(top.building).toBe(false);
        expect(top.counters.shapesBuilt).toBe(1);
        expect(top.instanceCount).toBe(3);
        const bytes = (top.buffer as unknown as FakeBuffer).bytes;
        const header = new Uint32Array(bytes.buffer, 0, TOP_LEVEL_HEADER_WORDS);
        expect(header[TOP_HEADER_WORD.instanceCount]).toBe(3);

        const recordOf = (instanceIndex: number) => {
            for (let record = 0; record < 3; record++) {
                const words = new Uint32Array(bytes.buffer, (TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS) * 4, INSTANCE_RECORD_WORDS);
                if (words[INSTANCE_WORD.instanceIndex] === instanceIndex) return words;
            }
            throw new Error(`no record for ${instanceIndex}`);
        };
        const cpu = buildTopLevel([
            { instanceIndex: 7, nodeOffset: 10, triangleOffset: 20, meshBounds: BOUNDS, objectToWorld: translation(0), material: 4 },
            { instanceIndex: 8, nodeOffset: 10, triangleOffset: 20, meshBounds: BOUNDS, objectToWorld: translation(3), mask: 0x0f },
            { instanceIndex: MERGED_INSTANCE_INDEX, nodeOffset: 10, triangleOffset: 20, meshBounds: BOUNDS, objectToWorld: IDENTITY_TRANSFORM, merged: true },
        ]);
        for (const instanceIndex of [7, 8, MERGED_INSTANCE_INDEX]) {
            const record = recordOf(instanceIndex);
            const expected = (() => {
                for (let record = 0; record < 3; record++) {
                    const words = new Uint32Array(cpu.buffer, (TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS) * 4, INSTANCE_RECORD_WORDS);
                    if (words[INSTANCE_WORD.instanceIndex] === instanceIndex) return words;
                }
                throw new Error('missing');
            })();
            expect(record.subarray(0, 15)).toEqual(expected.subarray(0, 15));
            expect(record[INSTANCE_WORD.flags]).toBe(expected[INSTANCE_WORD.flags]);
        }
        expect(recordOf(7)[INSTANCE_WORD.flags] >>> 16).toBe(5);

        // Moving and hiding: one refit pass each, no new shape.
        top.setTransform(0, translation(-2));
        expect(gathers(frame())).toBe(1);
        top.setInstance(1, { meshSlot: 3, instanceIndex: 8, objectToWorld: translation(3), visible: false });
        expect(gathers(frame())).toBe(1);
        expect(recordOf(8)[INSTANCE_WORD.flags]).toBe(0);
        expect(top.counters.shapesBuilt).toBe(1);
        expect(top.building).toBe(false);
        // Nothing changed: no pass.
        expect(gathers(frame())).toBe(0);

        // A merged record never moves.
        expect(() => top.setTransform(2, translation(1))).toThrow(/merged static instance/);
        expect(() => top.setInstance(2, { meshSlot: 3, instanceIndex: 0, objectToWorld: translation(1) })).toThrow(/merged static instance/);

        // A mesh tree released: its instances get empty records at once, with no new shape.
        top.setMeshTree(3, null);
        expect(gathers(frame())).toBe(1);
        expect(recordOf(7)[INSTANCE_WORD.flags]).toBe(0);

        // Removing an instance asks for a new shape.
        top.setInstance(0, null);
        frame();
        await top.whenIdle();
        frame();
        expect(top.counters.shapesBuilt).toBe(2);
        expect(top.instanceCount).toBe(2);
        top.dispose();
        expect(gpu.buffers.filter((buffer) => buffer.label.includes('top level')).every((buffer) => buffer.destroyed)).toBe(true);
    });

    it('compiles the table it keeps by default, and an instance source in its place', () => {
        const own = topLevelGatherWgsl();
        expect(own).toContain('@group(0) @binding(5) var<storage, read> bvhGatherInstances');
        expect(own).not.toContain('@group(1)');
        const sourced = topLevelGatherWgsl(HOST_INSTANCE_SOURCE_WGSL);
        expect(sourced).not.toContain('bvhGatherInstances');
        expect(sourced).toContain(HOST_INSTANCE_SOURCE_WGSL);
        // One kernel either way: only the instance reads differ.
        const kernel = (wgsl: string) => wgsl.slice(wgsl.indexOf('@compute'));
        expect(kernel(sourced)).toBe(kernel(own));
        // The record's world-to-object rows go from the table to the record as integers, as before the source existed:
        // never through a float register (a bitcast to f32 and back may flush subnormals).
        expect(own).not.toMatch(/bitcast<vec4u>\(transform|bitcast<vec4f>\(bvhGatherInstances\[entryBase \+ [345]u\]\)/);
        expect(own).toContain('worldToObject0: vec4u');
        for (let row = 0; row < 3; row++) {
            expect(own).toContain(`bvhGatherInstances[entryBase + ${row + 3}u],`);
            expect(own).toContain(`bvhGatherTopLevel[recordBase${row === 0 ? '' : ` + ${row}u`}] = transform.worldToObject${row};`);
        }
    });

    it('refuses a device without subgroups and a scene too deep for the trace stack', async () => {
        expect(() => new GpuTopLevel(createFakeGpu().device)).toThrow(/subgroups/);
        const { top, frame } = setUp();
        await top.prepare();
        top.setMeshTree(0, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
        for (let slot = 0; slot < 4; slot++) top.setInstance(slot, { meshSlot: 0, instanceIndex: slot, objectToWorld: translation(slot * 3) });
        frame(62);
        await top.whenIdle();
        expect(() => frame(62)).toThrow(/trace stack/);
        expect(top.instanceCount).toBe(0);
        // The dropped shape isn't asked for again until the instances change.
        top.setInstance(4, { meshSlot: 0, instanceIndex: 4, objectToWorld: translation(12) });
        frame(10);
        await top.whenIdle();
        frame(10);
        expect(top.instanceCount).toBe(5);
        top.dispose();
    });
});

/**
 * pmndrs/bvh#10: the caller's own GPU table as the instance source. The same
 * instances go into a top level that keeps its own table and into a host
 * table read through the source's WGSL (its CPU stand-in here); the two must
 * give the same shape, records and boxes, word for word, and the sourced one
 * must never write an instance entry or take a snapshot for a move.
 */
describe('the GPU top level with an instance source', () => {
    const MESHES = 3;
    const SLOTS = 48;

    function instanceAt(random: () => number, slot: number): GpuTopLevelInstance {
        return {
            meshSlot: slot % MESHES,
            instanceIndex: 500 + slot,
            // Slot 7 is singular: in the shape, never traced.
            objectToWorld: slot === 7 ? [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 1] : randomAffine(random, { extent: 30, mirror: slot % 4 === 1 }),
            visible: slot % 9 !== 2,
            contributesToGi: slot % 10 !== 3,
            mask: slot % 3 === 0 ? undefined : 1 + (slot % 7),
            material: slot % 5 === 0 ? undefined : slot * 11,
        };
    }

    async function pair() {
        // No quality checks in these frames, for either: the checks are timed (and would take snapshots too, by design).
        const ownGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherStandIn } });
        const ownTop = new GpuTopLevel(ownGpu.device, { buildIn: 'main', qualityCheckIntervalMs: Infinity });
        const own = {
            top: ownTop,
            frame: () => {
                const encoder = ownGpu.createEncoder();
                ownTop.update(encoder, { deepestMesh: 1 });
                ownGpu.submit(encoder);
            },
        };
        const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherSourceStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
        const host = new HostInstanceTable(gpu.device, 64);
        const source = host.source();
        const snapshot = vi.spyOn(source, 'snapshot');
        const bindGroups = vi.spyOn(source, 'bindGroups');
        const top = new GpuTopLevel(gpu.device, { buildIn: 'main', instanceSource: source, qualityCheckIntervalMs: Infinity });
        const sourced = { gpu, top, host, snapshot, bindGroups };
        await Promise.all([own.top.prepare(), top.prepare()]);
        const bounds = [BOUNDS, [-0.3, -2, -0.1, 0.4, 1, 0.5], [0, 0, 0, 2, 2, 2]];
        for (let mesh = 0; mesh < MESHES; mesh++) {
            const tree = { nodeOffset: 100 * mesh, triangleOffset: 200 * mesh, bounds: bounds[mesh] };
            own.top.setMeshTree(mesh, tree);
            top.setMeshTree(mesh, tree);
        }
        return { own, sourced };
    }

    /** Both top levels' buffer (header, records, nodes) and refit input boxes, word for word. */
    function expectSame(own: GpuTopLevel, sourced: GpuTopLevel) {
        const bytes = (top: GpuTopLevel, field: 'topLevelBuffer' | 'primitiveBoxes') => Array.from(new Uint32Array(((top as unknown as Record<string, FakeBuffer>)[field]).bytes.buffer));
        expect(sourced.instanceCount).toBe(own.instanceCount);
        // Header, records and the shape's nodes (the fake GPU runs no refit, so they are as built).
        expect(bytes(sourced, 'topLevelBuffer')).toEqual(bytes(own, 'topLevelBuffer'));
        expect(bytes(sourced, 'primitiveBoxes').slice(0, own.instanceCount * 8)).toEqual(bytes(own, 'primitiveBoxes').slice(0, own.instanceCount * 8));
        // Some records are traced, and their boxes written.
        expect(bytes(own, 'primitiveBoxes').slice(0, own.instanceCount * 8).some((word) => word !== 0)).toBe(true);
    }

    it('gives the shape, records and boxes of the table it keeps, for the same instances, through moves, hides and removals', async () => {
        const { own, sourced } = await pair();
        const random = createRandom(31);
        const frameSourced = (changes: { instancesChanged?: boolean; instanceSetChanged?: boolean } = {}) => {
            const encoder = sourced.gpu.createEncoder();
            sourced.top.update(encoder, { deepestMesh: 1, ...changes });
            sourced.gpu.submit(encoder);
            return encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] };
        };
        const instances = new Map<number, GpuTopLevelInstance>();
        for (let slot = 0; slot < SLOTS; slot++) {
            const instance = instanceAt(random, slot);
            instances.set(slot, instance);
            own.top.setInstance(slot, instance);
            sourced.host.write(slot, instance);
        }
        own.frame();
        frameSourced({ instanceSetChanged: true });
        expect(sourced.top.building).toBe(true);
        await Promise.all([own.top.whenIdle(), sourced.top.whenIdle()]);
        own.frame();
        frameSourced();
        // The shape was built from one snapshot; the refit pass bound the host's group.
        expect(sourced.snapshot).toHaveBeenCalledTimes(1);
        expect(sourced.bindGroups).toHaveBeenCalled();
        expect(sourced.top.instanceCount).toBe(SLOTS);
        expectSame(own.top, sourced.top);
        // The sourced one holds no table of its own.
        expect(sourced.gpu.buffers.some((buffer) => buffer.label.includes('top level instances'))).toBe(false);

        // Moves and hides: the host writes its own table once per instance; no entry is written here, no snapshot taken.
        const writes = vi.spyOn(sourced.gpu.device.queue, 'writeBuffer');
        for (let round = 0; round < 3; round++) {
            for (let slot = round; slot < SLOTS; slot += 3) {
                const moved = { ...instances.get(slot)!, objectToWorld: slot === 7 ? instances.get(slot)!.objectToWorld : randomAffine(random, { extent: 30, mirror: slot % 2 === 0 }), visible: slot % 6 !== round };
                instances.set(slot, moved);
                own.top.setInstance(slot, moved);
                sourced.host.write(slot, moved);
            }
            writes.mockClear();
            own.frame();
            expect(gathers(frameSourced({ instancesChanged: true }))).toBe(1);
            expect(writes.mock.calls.filter(([buffer]) => (buffer as unknown as FakeBuffer).label.includes('top level'))).toEqual([]);
            expectSame(own.top, sourced.top);
        }
        writes.mockRestore();
        expect(sourced.snapshot).toHaveBeenCalledTimes(1);
        expect(sourced.top.counters.shapesBuilt).toBe(1);
        // Nothing reported: no pass.
        expect(gathers(frameSourced())).toBe(0);

        // A released mesh tree: empty records at once, from the mesh table alone.
        own.top.setMeshTree(1, null);
        sourced.top.setMeshTree(1, null);
        own.frame();
        expect(gathers(frameSourced())).toBe(1);
        expectSame(own.top, sourced.top);

        // Removals: a new shape from a second snapshot.
        for (let slot = 4; slot < SLOTS; slot += 5) {
            instances.delete(slot);
            own.top.setInstance(slot, null);
            sourced.host.write(slot, null);
        }
        own.frame();
        frameSourced({ instanceSetChanged: true });
        await Promise.all([own.top.whenIdle(), sourced.top.whenIdle()]);
        own.frame();
        frameSourced();
        expect(sourced.snapshot).toHaveBeenCalledTimes(2);
        expect(sourced.top.instanceCount).toBe(instances.size);
        expectSame(own.top, sourced.top);

        // Its instances are the caller's: the table's calls refuse.
        expect(() => sourced.top.setInstance(0, instances.get(0)!)).toThrow(/instanceSource/);
        expect(() => sourced.top.setTransform(0, translation(1))).toThrow(/instanceSource/);
        own.top.dispose();
        sourced.top.dispose();
    });

    it('a snapshot that throws: reported once, thrown from the next update, waiters resolve, and the build is asked for again with the next change', async () => {
        const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherSourceStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
        const host = new HostInstanceTable(gpu.device, 8);
        const source = host.source();
        let broken = false;
        const snapshot = vi.spyOn(source, 'snapshot').mockImplementation(() => {
            if (broken) throw new Error('the host is mid-upload');
            return host.snapshot();
        });
        const warnings: string[] = [];
        const top = new GpuTopLevel(gpu.device, { buildIn: 'main', instanceSource: source, qualityCheckIntervalMs: Infinity, warn: (message) => warnings.push(message) });
        await top.prepare();
        top.setMeshTree(0, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
        const frame = (changes: { instancesChanged?: boolean; instanceSetChanged?: boolean } = {}) => {
            const encoder = gpu.createEncoder();
            try {
                top.update(encoder, { deepestMesh: 1, ...changes });
            } finally {
                gpu.submit(encoder);
            }
        };
        const idle = () => Promise.race([top.whenIdle().then(() => 'idle'), new Promise((resolve) => setTimeout(() => resolve('hung'), 2000))]);
        for (let slot = 0; slot < 3; slot++) host.write(slot, { meshSlot: 0, instanceIndex: slot, objectToWorld: translation(slot * 3) });
        frame({ instanceSetChanged: true });
        await top.whenIdle();
        frame();
        expect(top.instanceCount).toBe(3);

        // A build asked for while one is in flight is sent when that one finishes, between frames: its snapshot throws there.
        host.write(3, { meshSlot: 0, instanceIndex: 3, objectToWorld: translation(9) });
        frame({ instanceSetChanged: true });
        host.write(4, { meshSlot: 0, instanceIndex: 4, objectToWorld: translation(12) });
        broken = true;
        frame({ instanceSetChanged: true });
        expect(await idle()).toBe('idle');
        expect(warnings).toHaveLength(1);
        expect(warnings[0]).toMatch(/snapshot failed.*mid-upload/);
        // The next update throws it (after recording the frame), once.
        expect(() => frame()).toThrow(/snapshot failed.*mid-upload/);
        expect(() => frame()).not.toThrow();
        expect(top.instanceCount).toBe(4);
        // In an update too: thrown at its end, reported once (the warning stays until a snapshot succeeds), and waiters resolve.
        expect(() => frame({ instancesChanged: true })).toThrow(/snapshot failed/);
        expect(warnings).toHaveLength(1);
        expect(await idle()).toBe('idle');

        // Nothing reported: nothing asked. The next reported change, a move, asks for the build again.
        broken = false;
        const calls = snapshot.mock.calls.length;
        frame();
        expect(snapshot).toHaveBeenCalledTimes(calls);
        frame({ instancesChanged: true });
        expect(snapshot).toHaveBeenCalledTimes(calls + 1);
        await top.whenIdle();
        frame();
        expect(top.instanceCount).toBe(5);
        top.dispose();
    });

    it('checks the snapshot it is given, and the bind groups against the layouts', async () => {
        const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherSourceStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
        const host = new HostInstanceTable(gpu.device, 4);
        host.write(0, { meshSlot: 0, instanceIndex: 0, objectToWorld: translation(0) });
        host.write(1, { meshSlot: 0, instanceIndex: 1, objectToWorld: translation(2) });
        const good = host.snapshot();
        expect(() => topLevelInputFromSnapshot({ ...good, flags: good.flags.subarray(1) }, () => {})).toThrow(/1 flags/);
        expect(() => topLevelInputFromSnapshot({ ...good, objectToWorld: good.objectToWorld.subarray(16) }, () => {})).toThrow(/objectToWorld/);
        expect(() => topLevelInputFromSnapshot({ ...good, slots: Uint32Array.of(3, 3) }, () => {})).toThrow(/more than once/);
        // `static` is SceneTrees' business (merging): the top level ignores it, a wrong length included.
        expect(() => topLevelInputFromSnapshot({ ...good, static: Uint8Array.of(1) }, () => {})).not.toThrow();
        // The input is a copy: its buffers move into the worker, the caller's arrays stay.
        const input = topLevelInputFromSnapshot(good, () => {});
        expect(input.slots.buffer).not.toBe(good.slots.buffer);
        expect(input.objectToWorld.buffer).not.toBe(good.objectToWorld.buffer);

        const top = new GpuTopLevel(gpu.device, { buildIn: 'main', instanceSource: { ...host.source(), bindGroups: () => [] } });
        await top.prepare();
        top.setMeshTree(0, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
        const frame = () => {
            const encoder = gpu.createEncoder();
            top.update(encoder, { deepestMesh: 1, instanceSetChanged: true });
            gpu.submit(encoder);
        };
        frame();
        await top.whenIdle();
        expect(frame).toThrow(/0 bind groups for its 1 layouts/);
        top.dispose();
    });
});

describe('the GPU top level with an instance source and records of its own (mergedRecords)', () => {
    it("compiles one kernel: only its two record reads differ, and the gather without them is the same text as before", () => {
        const own = topLevelGatherWgsl();
        const sourced = topLevelGatherWgsl(HOST_INSTANCE_SOURCE_WGSL);
        const mixed = topLevelGatherWgsl(HOST_INSTANCE_SOURCE_WGSL, { mergedRecords: true });
        // The gather without the option is the text origin/main (b4d8961, 0.1.2) compiled, byte for byte: its sha256,
        // taken from that checkout's topLevelGatherWgsl() and topLevelGatherWgsl(HOST_INSTANCE_SOURCE_WGSL).
        const sha256 = (text: string) => createHash('sha256').update(text).digest('hex');
        expect(sha256(own)).toBe('afa619ac5b485e65f60c3719bcf5a3708ebceabd94e965f0ff263ad3ba578012');
        expect(sha256(sourced)).toBe('bcee2d91ca04dc14a6c4adc009702e6055e03e4251730d8287fe2f17b94ad242');
        // The option needs a source: without one it changes nothing.
        expect(topLevelGatherWgsl(undefined, { mergedRecords: true })).toBe(own);
        // A merged source slot's instance is not live, whatever the source says (the GPU pages catch a gather that forgets).
        expect(mixed).toContain(['var instance = bvhGatherSourceInstance(slot);', '    if (bvhGatherSourceMerged(slot)) {', '        instance.live = false;', '    }', '    return instance;'].join('\n'));
        expect(mixed).toContain('return word < arrayLength(&bvhGatherMergedSources) && (bvhGatherMergedSources[word] & (1u << (slot & 31u))) != 0u;');
        expect(topLevelGatherWgsl(HOST_INSTANCE_SOURCE_WGSL, { mergedRecords: false })).toBe(sourced);
        const kernel = (wgsl: string) => wgsl.slice(wgsl.indexOf('@compute'));
        expect(kernel(mixed)).toBe(kernel(own).replace('bvhGatherSourceInstance(slot)', 'bvhGatherRecordInstance(slot)').replace('bvhGatherSourceTransform(slot)', 'bvhGatherRecordTransform(slot)'));
        expect(kernel(mixed)).not.toBe(kernel(own));
        expect(mixed).toContain(HOST_INSTANCE_SOURCE_WGSL);
        expect(mixed).toContain('@group(0) @binding(5) var<storage, read> bvhGatherInstances');
        expect(mixed).toContain('@group(0) @binding(6) var<storage, read> bvhGatherMergedSources');
        // Its own rows go into the record as integers too.
        expect(mixed).not.toMatch(/bitcast<vec4f>\(bvhGatherInstances\[entryBase \+ [345]u\]\)/);
        const declared = [...mixed.matchAll(/(?:var<[^>]+>|const|fn|struct)\s+([A-Za-z_]\w*)/g)].map((match) => match[1]).filter((name) => !name.startsWith('host'));
        expect(declared.every((name) => /^(bvh|Bvh|BVH_)/.test(name))).toBe(true);
    });

    it('traces the source and its own records, empties a merged source slot with no new shape, and says which slots a shape holds', async () => {
        const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherMergedRecordsStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
        const host = new HostInstanceTable(gpu.device, 16);
        const source = host.source();
        const top = new GpuTopLevel(gpu.device, { buildIn: 'main', instanceSource: source, mergedRecords: true, qualityCheckIntervalMs: Infinity });
        await top.prepare();
        const frame = (changes: { instancesChanged?: boolean; instanceSetChanged?: boolean } = {}) => {
            const encoder = gpu.createEncoder();
            top.update(encoder, { deepestMesh: 1, ...changes });
            gpu.submit(encoder);
            return encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] };
        };
        const otherBounds = [-2, -2, -2, 2, 2, 2];
        top.setMeshTree(0, { nodeOffset: 10, triangleOffset: 20, bounds: BOUNDS });
        top.setMeshTree(1, { nodeOffset: 30, triangleOffset: 40, bounds: otherBounds });
        host.write(0, { meshSlot: 0, instanceIndex: 7, objectToWorld: translation(0), material: 2 });
        host.write(1, { meshSlot: 0, instanceIndex: 8, objectToWorld: translation(3), mask: 0x0f });
        // Its own table: a merged group's record (slot 0), and the source's slot 1 is merged into it.
        top.setInstance(0, { meshSlot: 1, instanceIndex: 0, objectToWorld: IDENTITY_TRANSFORM, merged: true, mask: 0x0f });
        top.setSourceSlotMerged(1, true);
        expect(top.inShape(0, 'own')).toBe(false);
        frame({ instanceSetChanged: true });
        await top.whenIdle();
        // Only the shape in use counts: an arrived shape once it is swapped in (here by swapArrivedShape, as SceneTrees
        // does at the start of its update), never before, since its swap can still fail.
        expect(top.inShape(0, 'own')).toBe(false);
        expect(top.swapArrivedShape(1)).toBeNull();
        expect([top.inShape(0, 'source'), top.inShape(1, 'source'), top.inShape(0, 'own'), top.inShape(1, 'own'), top.inShape(2, 'source')]).toEqual([true, true, true, false, false]);
        frame();
        expect(top.instanceCount).toBe(3);
        expect(top.inShape(0, 'own')).toBe(true);
        const bytes = (top.buffer as unknown as FakeBuffer).bytes;
        const recordOf = (instanceIndex: number) => {
            for (let record = 0; record < top.instanceCount; record++) {
                const words = new Uint32Array(bytes.buffer, (TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS) * 4, INSTANCE_RECORD_WORDS);
                if (words[INSTANCE_WORD.instanceIndex] === instanceIndex) return Array.from(words);
            }
            throw new Error(`no record for ${instanceIndex}`);
        };
        const cpu = buildTopLevel([
            { instanceIndex: 7, nodeOffset: 10, triangleOffset: 20, meshBounds: BOUNDS, objectToWorld: translation(0), material: 2 },
            { instanceIndex: 8, nodeOffset: 10, triangleOffset: 20, meshBounds: BOUNDS, objectToWorld: translation(3), mask: 0x0f },
            { instanceIndex: MERGED_INSTANCE_INDEX, nodeOffset: 30, triangleOffset: 40, meshBounds: otherBounds, objectToWorld: IDENTITY_TRANSFORM, merged: true, mask: 0x0f },
        ]);
        const cpuRecordOf = (instanceIndex: number) => {
            for (let record = 0; record < 3; record++) {
                const words = new Uint32Array(cpu.buffer, (TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS) * 4, INSTANCE_RECORD_WORDS);
                if (words[INSTANCE_WORD.instanceIndex] === instanceIndex) return Array.from(words);
            }
            throw new Error('missing');
        };
        expect(recordOf(7)).toEqual(cpuRecordOf(7));
        expect(recordOf(MERGED_INSTANCE_INDEX)).toEqual(cpuRecordOf(MERGED_INSTANCE_INDEX));
        // The merged source slot: an empty record (only its instance index), never entered.
        expect(recordOf(8)).toEqual([...new Array(INSTANCE_WORD.instanceIndex).fill(0), 8, 0]);

        // The slot leaves its group: traced from the next update, as the CPU top level writes it, with the same shape.
        const shapes = top.counters.shapesBuilt;
        top.setSourceSlotMerged(1, false);
        expect(gathers(frame())).toBe(1);
        expect(recordOf(8)).toEqual(cpuRecordOf(8));
        expect(top.counters.shapesBuilt).toBe(shapes);
        // Setting a bit twice changes nothing; slots past 2^31 - 1 have no record key.
        top.setSourceSlotMerged(1, false);
        expect(gathers(frame())).toBe(0);
        expect(() => top.setSourceSlotMerged(2 ** 31, true)).toThrow(RangeError);
        // Bits for slots past the first words grow the bitset (a buffer of its own, rebound).
        top.setSourceSlotMerged(1000, true);
        expect(top.isSourceSlotMerged(1000)).toBe(true);
        expect(gathers(frame())).toBe(1);
        // An arrived shape whose swap fails (too deep for the trace stack with these meshes) is dropped: its records never count.
        top.setInstance(1, { meshSlot: 1, instanceIndex: 0, objectToWorld: IDENTITY_TRANSFORM, merged: true });
        frame();
        await top.whenIdle();
        expect(top.inShape(1, 'own')).toBe(false);
        expect(top.swapArrivedShape(1000)).toBeInstanceOf(RangeError);
        expect(top.inShape(1, 'own')).toBe(false);
        top.dispose();
        expect(gpu.buffers.filter((buffer) => buffer.label.includes('top level')).every((buffer) => buffer.destroyed)).toBe(true);

        // Without mergedRecords, a source's top level keeps no table and refuses the bits.
        const plain = new GpuTopLevel(gpu.device, { buildIn: 'main', instanceSource: host.source() });
        expect(() => plain.setSourceSlotMerged(0, true)).toThrow(/mergedRecords/);
        expect(() => plain.setInstance(0, { meshSlot: 0, instanceIndex: 0, objectToWorld: IDENTITY_TRANSFORM })).toThrow(/instanceSource/);
        plain.dispose();
    });
});

describe('the GPU top level: when retired buffers are freed', () => {
    // The contract (SceneTrees.update): the caller submits each update's encoder before the next update, which frees
    // what that frame's commands read. A shape swapped in early (swapArrivedShape, at the start of SceneTrees' update)
    // retires the buffer it outgrows there, so that update frees it, as a mesh table grown while SceneTrees places
    // trees in its update always was. Nothing recorded after the swap reads it: the update records into the new one.
    it('an early swap that grows the top level frees the old buffer at that update: the frame before ran on it, the update records only the new one', async () => {
        const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherStandIn } });
        const top = new GpuTopLevel(gpu.device, { buildIn: 'main', qualityCheckIntervalMs: Infinity });
        await top.prepare();
        const update = () => {
            const encoder = gpu.createEncoder();
            top.update(encoder, { deepestMesh: 1 });
            return encoder;
        };
        /** A host's trace reading the top level, as a frame's commands do (a copy, so the fake device checks the buffer). */
        const hostFrame = () => {
            const encoder = gpu.createEncoder();
            encoder.copyBufferToBuffer(top.buffer, 0, scratch, 0, 16);
            return encoder;
        };
        const scratch = gpu.device.createBuffer({ label: 'host scratch', size: 16, usage: 0 });
        top.setMeshTree(0, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
        top.setInstance(0, { meshSlot: 0, instanceIndex: 0, objectToWorld: translation(0) });
        gpu.submit(update());
        await top.whenIdle();

        // Frame N: the host's commands read the header-only buffer; it submits them before the next update.
        const old = top.buffer as unknown as FakeBuffer;
        const version = top.version;
        gpu.submit(hostFrame());
        // SceneTrees' update N+1 starts: the shape is swapped in early and needs a bigger buffer. The swap frees nothing.
        expect(top.swapArrivedShape(1)).toBeNull();
        expect(top.buffer).not.toBe(old);
        expect(top.version).toBe(version + 1);
        expect(old.destroyed).toBe(false);
        // The update frees it, and what it records (the gather and refit) uses only the new buffer: its submit runs.
        const encoder = update();
        expect(old.destroyed).toBe(true);
        expect(() => gpu.submit(encoder)).not.toThrow();
        // A host that rebinds when the version changes traces on the new buffer.
        expect(() => gpu.submit(hostFrame())).not.toThrow();
        top.dispose();
    });

    it('a frame not submitted before the next update is outside the contract: the update frees what it reads, early swap or not', async () => {
        for (const early of [true, false]) {
            const gpu = createFakeGpu({}, { features: ['subgroups'], kernels: { bvhTopLevelGather: gatherStandIn } });
            const top = new GpuTopLevel(gpu.device, { buildIn: 'main', qualityCheckIntervalMs: Infinity });
            await top.prepare();
            const scratch = gpu.device.createBuffer({ label: 'host scratch', size: 16, usage: 0 });
            top.setMeshTree(0, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
            top.setInstance(0, { meshSlot: 0, instanceIndex: 0, objectToWorld: translation(0) });
            let encoder = gpu.createEncoder();
            top.update(encoder, { deepestMesh: 1 });
            gpu.submit(encoder);
            await top.whenIdle();
            // A host frame that reads the mesh table, held back past the next update.
            const held = gpu.createEncoder();
            const table = gpu.buffers.find((buffer) => buffer.label.includes('top level mesh table'))!;
            held.copyBufferToBuffer(table as unknown as GPUBuffer, 0, scratch, 0, 16);
            // The mesh table grows (a mesh slot past it, as SceneTrees places a new mesh's tree in its update).
            top.setMeshTree(100, { nodeOffset: 0, triangleOffset: 0, bounds: BOUNDS });
            if (early) expect(top.swapArrivedShape(1)).toBeNull();
            encoder = gpu.createEncoder();
            top.update(encoder, { deepestMesh: 1 });
            gpu.submit(encoder);
            expect(table.destroyed).toBe(true);
            expect(() => gpu.submit(held)).toThrow(/destroyed/);
            top.dispose();
        }
    });
});

const gathers = (encoder: { commands: { dispatch?: { entryPoint: string } }[] }) => encoder.commands.filter((command) => command.dispatch?.entryPoint === 'bvhTopLevelGather').length;
