/**
 * Merging after the first update: static instances that arrive later (with a
 * mesh whose builds start in the same update) merge into new groups of their
 * own, never into a group that is already built, and small groups of one
 * mask and size tier are combined, four at a time, one combination in flight
 * (`MERGED_GROUP_FAN_IN`). Rays must see each instance once at every frame:
 * a late static from its group's first tree on, and a combination's members
 * through the groups it replaces until the update that places it.
 *
 * Node and the fake GPU: tinybvh trees only, from a pool whose builds the
 * tests can hold. The CPU top level's walk checks the frames; the GPU top
 * level's gate is checked on its state.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { HeldPool } from '../../tests/support/held-pool.ts';
import { tracedOnce } from '../../tests/support/record-check.ts';
import { HOST_INSTANCE_SOURCE_STAND_IN, HostInstanceTable } from '../../tests/support/host-instance-table.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherMergedRecordsStandIn, gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { TOP_HEADER_WORD, type TriangleLeaves } from '../gpu-layout.ts';
import { createCpuTracer, type CpuHit } from '../trace/cpu-traversal.ts';
import { buildMeshBvhAsync } from '../trace/mesh-bvh-build.ts';
import type { MeshBvh, MeshGeometry } from '../trace/mesh-bvh.ts';
import { createRandom, randomAffine, randomRays, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import { assembleTraceScene, type TraceSceneData } from '../trace/scene-assembly.ts';
import type { Mat4, TopLevelBvh } from '../trace/top-level.ts';
import type { GpuTopLevel } from '../trace/top-level-gpu.ts';
import { MERGED_GROUP_FAN_IN, SceneTrees, type SceneBuildEvent, type SceneTreesOptions, type SceneTreesUpdateOptions } from './scene-trees.ts';

afterEach(() => {
    vi.restoreAllMocks();
});

interface Placed {
    readonly geometry: MeshGeometry;
    readonly objectToWorld: Mat4;
    readonly instanceIndex: number;
}

const random = createRandom(91);
/** A big first-update scene (4 statics) and 16 small statics that stream in later, one per update, each its own mesh. */
const FIRST: Placed[] = Array.from({ length: 4 }, (_, index) => ({ geometry: tessellatedQuad(8, 1), objectToWorld: randomAffine(random, { extent: 4 }), instanceIndex: 100 + index }));
const STREAMED: Placed[] = Array.from({ length: 16 }, (_, index) => ({ geometry: tessellatedQuad(2, 0.4), objectToWorld: randomAffine(random, { extent: 4, mirror: index % 3 === 0 }), instanceIndex: 200 + index }));
const TREES = new Map<MeshGeometry, Promise<MeshBvh>>();
const treeOf = (geometry: MeshGeometry) => {
    if (!TREES.has(geometry)) TREES.set(geometry, buildMeshBvhAsync(geometry));
    return TREES.get(geometry)!;
};

function readScene(scene: SceneTrees): TraceSceneData {
    const { nodes, triangles, topLevel, positions } = scene.buffers;
    const bytes = (buffer: GPUBuffer) => (buffer as unknown as FakeBuffer).bytes.slice().buffer;
    const top = bytes(topLevel);
    const header = new Uint32Array(top, 0, 4);
    return {
        nodes: bytes(nodes),
        nodeFormat: scene.nodeFormat,
        triangles: bytes(triangles),
        triangleLeaves: scene.triangleLeaves,
        positions: positions ? bytes(positions) : new ArrayBuffer(0),
        positionLayout: scene.positionLayout,
        topLevel: { buffer: top, instanceCount: header[TOP_HEADER_WORD.instanceCount], nodeCount: header[TOP_HEADER_WORD.nodeCount] } as TopLevelBvh,
    } as TraceSceneData;
}

const key = (hit: CpuHit | null) => (hit ? `${hit.instanceIndex}/${hit.triangleIndex}/${hit.frontFace}` : '-');
const RAYS = randomRays(createRandom(5), 1200, [-6, -6, -6, 6, 6, 6], 1);

/** Rays whose closest hit or any-hit differ from these instances assembled on the CPU, every one instanced (near-ties excepted). */
async function disagreements(scene: SceneTrees, placed: readonly Placed[]): Promise<string[]> {
    const meshes = await Promise.all(placed.map((instance) => treeOf(instance.geometry)));
    const reference = assembleTraceScene(meshes, placed.map((instance, index) => ({ meshIndex: index, instanceIndex: instance.instanceIndex, objectToWorld: instance.objectToWorld })), {}, { nodeFormat: 'f32' });
    const a = createCpuTracer(readScene(scene));
    const b = createCpuTracer(reference);
    const problems: string[] = [];
    RAYS.forEach((ray, index) => {
        const x = a.closest(ray);
        const y = b.closest(ray);
        const same = key(x) === key(y) && (x === null || Math.abs(x.t - y!.t) <= 1e-4 * Math.max(1, y!.t));
        const tie = x !== null && y !== null && Math.abs(x.t - y.t) <= 1e-6 * Math.max(1, y.t);
        if (!same && !tie) problems.push(`ray ${index}: ${key(x)} vs ${key(y)}`);
        if (a.any(ray) !== b.any(ray)) problems.push(`ray ${index}: any differs`);
    });
    // And from the records: every one traced exactly once (rays can't see a double at the same place).
    problems.push(...tracedOnce(scene, placed.map((instance) => instance.instanceIndex)));
    return problems;
}

/** The geometry with the filter flag on every other triangle (fresh arrays; the hits, with no filter, are the same). */
function withFlags(geometry: MeshGeometry): MeshGeometry {
    const triangles = (geometry.indices?.length ?? geometry.positions.length / 3) / 3;
    return { positions: geometry.positions.slice(), indices: geometry.indices?.slice() ?? null, triangleFlags: Uint32Array.from({ length: triangles }, (_, triangle) => triangle % 2) };
}

async function ownScene(options: Partial<SceneTreesOptions> = {}, flagged = false) {
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
    const pool = new HeldPool();
    const builds: SceneBuildEvent[] = [];
    const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: pool, topLevel: 'cpu', weld: false, onBuild: (event) => builds.push(event), ...options });
    const handles = new Map<Placed, number>();
    const add = (instance: Placed, isStatic = true) => handles.set(instance, scene.addInstance({ mesh: scene.addMesh(flagged ? withFlags(instance.geometry) : instance.geometry), objectToWorld: instance.objectToWorld, instanceIndex: instance.instanceIndex, static: isStatic }));
    const frame = () => {
        const encoder = gpu.createEncoder();
        scene.update(encoder);
        gpu.submit(encoder);
    };
    return { gpu, pool, builds, scene, handles, add, frame };
}

/** Builds asked for, per merged group number (`onBuild` 'requested'). */
const groupBuilds = (builds: readonly SceneBuildEvent[]) => {
    const counts = new Map<number, number>();
    for (const event of builds) if (event.group !== null && event.phase === 'requested') counts.set(event.group, (counts.get(event.group) ?? 0) + 1);
    return counts;
};

describe('merging after the first update', () => {
    // The pool moves its inputs as real workers do; the welded, flagged indexed scene moves each group's welded copy.
    const variants: { name: string; triangleLeaves: TriangleLeaves; weld?: boolean; flagged?: boolean }[] = [
        { name: 'records', triangleLeaves: 'records' },
        { name: 'indexed', triangleLeaves: 'indexed' },
        { name: 'indexed, welded, triangle flags', triangleLeaves: 'indexed', weld: true, flagged: true },
    ];
    for (const variant of variants) {
        it(`late statics join new groups, never a built one; four of a tier are combined, the first update's big group is never rebuilt, and rays see each once at every frame (${variant.name})`, async () => {
            const { builds, scene, add, frame, handles } = await ownScene({ triangleLeaves: variant.triangleLeaves, ...(variant.weld ? { weld: true } : {}) }, variant.flagged);
            FIRST.forEach((instance) => add(instance));
            frame();
            await scene.whenBuilt();
            frame();
            expect(scene.mergedGroups).toEqual([0]);
            const live = [...FIRST];
            expect(await disagreements(scene, live)).toEqual([]);

            for (const [index, instance] of STREAMED.entries()) {
                add(instance);
                frame();
                // The new static merged at the update that started its mesh's builds, into a group of its own.
                const group = scene.instanceStatus(handles.get(instance)!).mergedInto;
                expect(group).not.toBeNull();
                expect(group).not.toBe(0);
                // Not there until its group's tree is placed; everything else as before.
                expect(await disagreements(scene, live)).toEqual([]);
                await scene.whenBuilt();
                frame();
                live.push(instance);
                expect(await disagreements(scene, live)).toEqual([]);
                // A combination in flight: rays see its members through the groups it replaces until it is placed.
                if (scene.counts.mergedGroups > 1 + 3 + 1) {
                    await scene.whenBuilt();
                    frame();
                    expect(await disagreements(scene, live)).toEqual([]);
                }
                // At most 3 settled groups per tier (and one combination building, and the big group).
                expect(scene.counts.mergedGroups).toBeLessThanOrEqual(1 + 3 + 1 + 3 + 1);
                expect(scene.counts.mergedInstances).toBe(FIRST.length + index + 1);
            }
            // Let the last combinations land.
            for (let round = 0; round < 4; round++) {
                frame();
                await scene.whenBuilt();
                frame();
            }
            expect(await disagreements(scene, live)).toEqual([]);
            // 16 small statics: 4 groups of tier 2 combined four times into tier-3 groups, then those four into one.
            expect(scene.counts.groupsCombined).toBe(5);
            expect(scene.counts.mergedGroups).toBe(2);
            // The first update's group was built once: no late static, no combination ever rebuilt it.
            expect(groupBuilds(builds).get(0)).toBe(1);
            // Group numbers have gaps now (combined groups are gone): tests/examples-stats.test.ts checks the examples' stats on that.
            expect(scene.mergedGroups).toHaveLength(2);
            expect(scene.mergedGroups.some((group, index) => group !== index)).toBe(true);
            scene.dispose();
        });
    }

    it('a static instance traced on its own never merges later: a new instance of a built mesh, nor one of a reshaped mesh', async () => {
        const { scene, frame } = await ownScene();
        const shared = scene.addMesh(FIRST[0].geometry);
        const kept = { ...FIRST[0], instanceIndex: 300 };
        // Static, but its mesh has a second instance: not merged at the first update.
        const handle = scene.addInstance({ mesh: shared, objectToWorld: kept.objectToWorld, instanceIndex: 300, static: true });
        const other = scene.addInstance({ mesh: shared, objectToWorld: FIRST[1].objectToWorld, instanceIndex: 301 });
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.counts.mergedGroups).toBe(0);
        // A new static of the built mesh: ordinary.
        const late = scene.addInstance({ mesh: shared, objectToWorld: STREAMED[0].objectToWorld, instanceIndex: 302, static: true });
        frame();
        expect(scene.instanceStatus(late).mergedInto).toBeNull();
        // The mesh is reshaped once its static instance is its only one: it starts building again, but the instance was
        // traced on its own all along, so it stays ordinary (merging it now would hide it until a group's tree came).
        scene.removeInstance(other);
        scene.removeInstance(late);
        scene.replaceMesh(shared, STREAMED[1].geometry);
        frame();
        expect(scene.instanceStatus(handle).mergedInto).toBeNull();
        expect(scene.counts.mergedGroups).toBe(0);
        expect(await disagreements(scene, [kept])).toEqual([]);
        await scene.whenBuilt();
        frame();
        expect(await disagreements(scene, [{ ...kept, geometry: STREAMED[1].geometry }])).toEqual([]);
        scene.dispose();
    });

    it('an idle update does no per-group or per-member merge work, however many instances are merged', async () => {
        const { scene, frame } = await ownScene();
        const quad = tessellatedQuad(1, 0.1);
        for (let index = 0; index < 400; index++) scene.addInstance({ mesh: scene.addMesh({ positions: quad.positions.slice(), indices: quad.indices?.slice() ?? null }), objectToWorld: randomAffine(createRandom(index), { extent: 4 }), static: true });
        frame();
        await scene.whenBuilt();
        frame();
        frame();
        expect(scene.counts.mergedInstances).toBe(400);
        const internals = scene as unknown as { settled: () => boolean; membersOf: () => unknown[] };
        const settled = vi.spyOn(internals, 'settled');
        const membersOf = vi.spyOn(internals, 'membersOf');
        for (let round = 0; round < 10; round++) frame();
        expect(settled).not.toHaveBeenCalled();
        expect(membersOf).not.toHaveBeenCalled();
        scene.dispose();
    });

    it('two masks: groups combine only with groups of their own mask', async () => {
        const { scene, frame } = await ownScene();
        const live: Placed[] = [];
        // Eight late statics of one size, alternating two masks, one per update: two tiers' worth, four of each mask.
        for (const [index, instance] of STREAMED.slice(0, 8).entries()) {
            scene.addInstance({ mesh: scene.addMesh(instance.geometry), objectToWorld: instance.objectToWorld, instanceIndex: instance.instanceIndex, mask: index % 2 === 0 ? 0x0f : 0xf0, static: true });
            expect(() => frame()).not.toThrow();
            await scene.whenBuilt();
            expect(() => frame()).not.toThrow();
            live.push(instance);
        }
        for (let round = 0; round < 3; round++) {
            expect(() => frame()).not.toThrow();
            await scene.whenBuilt();
            expect(() => frame()).not.toThrow();
        }
        expect(scene.counts).toMatchObject({ groupsCombined: 2, mergedGroups: 2 });
        // Rays of each mask see exactly that mask's four.
        for (const mask of [0x0f, 0xf0]) {
            const seen = new Set<number>();
            const tracer = createCpuTracer(readScene(scene));
            for (const ray of RAYS) {
                const hit = tracer.closest(ray, { mask });
                if (hit) seen.add(hit.instanceIndex);
            }
            expect([...seen].every((instanceIndex) => (instanceIndex - 200) % 2 === (mask === 0x0f ? 0 : 1))).toBe(true);
        }
        expect(await disagreements(scene, live)).toEqual([]);
        scene.dispose();
    });

    it('a member of a group a combination takes in leaves: the combination is dropped, the group regroups, and rays stay right', async () => {
        const { pool, scene, add, frame, handles } = await ownScene();
        const live: Placed[] = [];
        // Four small groups, one per update.
        for (const instance of STREAMED.slice(0, MERGED_GROUP_FAN_IN)) {
            add(instance);
            frame();
            await scene.whenBuilt();
            frame();
            live.push(instance);
        }
        // The next update starts their combination (held), with every group settled.
        pool.holds = () => true;
        frame();
        expect(scene.counts.mergedGroups).toBe(MERGED_GROUP_FAN_IN + 1);
        // A member of one of them moves: the combination goes, its group regroups (here: dissolves, its only member leaving).
        const moved = { ...live[1], objectToWorld: randomAffine(createRandom(5), { extent: 4 }) };
        scene.setTransform(handles.get(live[1])!, moved.objectToWorld);
        expect(scene.counts.mergedGroups).toBe(MERGED_GROUP_FAN_IN);
        expect(await disagreements(scene, live)).toEqual([]);
        pool.release();
        frame();
        await scene.whenBuilt();
        frame();
        live[1] = moved;
        expect(scene.counts.groupsCombined).toBe(0);
        expect(scene.counts.mergedGroups).toBe(MERGED_GROUP_FAN_IN - 1);
        expect(await disagreements(scene, live)).toEqual([]);
        scene.dispose();
    });

    it("GPU top level: a combination's first tree waits until the shape rays use holds its record", async () => {
        const { scene, add, frame } = await ownScene({ topLevel: 'auto' });
        for (const instance of STREAMED.slice(0, MERGED_GROUP_FAN_IN)) {
            add(instance);
            frame();
            await scene.whenBuilt();
            frame();
        }
        const top = (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        const inShape = vi.spyOn(top, 'inShape').mockReturnValue(false);
        frame();
        await scene.whenBuilt();
        frame();
        frame();
        // Its tree is in; its record is (as far as the gate knows) not: the four groups stay.
        expect(scene.counts.groupsCombined).toBe(0);
        expect(scene.counts.mergedGroups).toBe(MERGED_GROUP_FAN_IN + 1);
        inShape.mockRestore();
        frame();
        expect(scene.counts.groupsCombined).toBe(1);
        expect(scene.counts.mergedGroups).toBe(1);
        scene.dispose();
    });

    it('through an instance source: a static slot reported with its new mesh merges into a new group, from the snapshot the set change takes anyway', async () => {
        const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherMergedRecordsStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
        const host = new HostInstanceTable(gpu.device, 32);
        const source = host.source();
        const snapshot = vi.spyOn(source, 'snapshot');
        const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: new HeldPool(), topLevel: 'cpu', mergeStaticInstances: true, instanceSource: source });
        const frame = (changes?: SceneTreesUpdateOptions) => {
            const encoder = gpu.createEncoder();
            scene.update(encoder, changes);
            gpu.submit(encoder);
        };
        const live: Placed[] = [];
        const stream = (instance: Placed, slot: number) => {
            scene.addMesh(instance.geometry, { handle: slot });
            host.write(slot, { meshSlot: slot, instanceIndex: instance.instanceIndex, objectToWorld: instance.objectToWorld }, true);
        };
        FIRST.forEach((instance, slot) => stream(instance, slot));
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        live.push(...FIRST);
        expect(await disagreements(scene, live)).toEqual([]);
        const before = snapshot.mock.calls.length;
        // A frame with nothing reported takes no snapshot and merges nothing.
        frame();
        expect(snapshot.mock.calls.length).toBe(before);
        stream(STREAMED[0], 10);
        frame({ instanceSetChanged: true });
        // One snapshot for that update (the CPU top level's rebuild shares it).
        expect(snapshot.mock.calls.length).toBe(before + 1);
        expect(scene.instanceStatus(10).mergedInto).toBe(1);
        expect(await disagreements(scene, live)).toEqual([]);
        await scene.whenBuilt();
        frame();
        live.push(STREAMED[0]);
        expect(await disagreements(scene, live)).toEqual([]);
        expect(scene.mergedGroups).toEqual([0, 1]);
        scene.dispose();
    });
});
