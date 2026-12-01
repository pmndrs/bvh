/**
 * Merged static instances through an instance source: the host marks its
 * static slots in the snapshot (`GpuTopLevelInstanceSnapshot.static`), the
 * scene merges them into world-space group meshes as it merges
 * `addInstance`'s, the GPU top level keeps the groups' records in its own
 * table beside the host's (`mergedRecords`) and empties the merged slots'
 * records, so no merged instance is traced twice. The CPU walk over the
 * scene's buffers must give the hits of the same scene assembled on the CPU
 * with every instance instanced.
 *
 * Node and the fake GPU, as the other scene-trees tests: tinybvh trees only,
 * built on this thread; the gather runs as its CPU stand-in, and no refit runs
 * (so the walk is checked right after a shape is built).
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { HeldPool } from '../../tests/support/held-pool.ts';
import { tracedOnce } from '../../tests/support/record-check.ts';
import { HOST_INSTANCE_SOURCE_STAND_IN, HostInstanceTable } from '../../tests/support/host-instance-table.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherMergedRecordsStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_FLAG, INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS, type NodeFormat, type TriangleLeaves } from '../gpu-layout.ts';
import { createCpuTracer, type CpuHit } from '../trace/cpu-traversal.ts';
import { buildMeshBvhAsync } from '../trace/mesh-bvh-build.ts';
import { createRandom, randomAffine, randomRays, randomTriangleSoup, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import type { TraceRay } from '../trace/rays.ts';
import { assembleTraceScene, type TraceSceneData } from '../trace/scene-assembly.ts';
import { MERGED_INSTANCE_INDEX } from '../trace/static-merge.ts';
import type { TopLevelBvh } from '../trace/top-level.ts';
import type { GpuTopLevel, GpuTopLevelInstance } from '../trace/top-level-gpu.ts';
import { SceneTrees, type SceneTreesOptions, type SceneTreesUpdateOptions } from './scene-trees.ts';

afterEach(() => {
    vi.restoreAllMocks();
});

const GEOMETRIES = (() => {
    const random = createRandom(41);
    return [tessellatedQuad(4, 1), randomTriangleSoup(random, 50, 1, 0.3), tessellatedQuad(3, 0.7), randomTriangleSoup(random, 40, 0.8, 0.25), tessellatedQuad(2, 0.6), tessellatedQuad(5, 0.9)];
})();

/** tinybvh's tree of each mesh, for the reference. */
const TREES = Promise.all(GEOMETRIES.map((geometry) => buildMeshBvhAsync(geometry)));

interface HostInstance extends GpuTopLevelInstance {
    readonly static?: boolean;
}

/**
 * The host's instances: slots 0-2 static on meshes of their own (they merge,
 * one group: every ray's mask), slot 3 static with a mask of its own (a second
 * group), slots 4-5 static on one shared mesh (they don't merge: copies would
 * cost memory), slot 6 static but hidden (it doesn't merge), slot 7 dynamic.
 */
function hostScene(): Map<number, HostInstance> {
    const random = createRandom(7);
    const at = (mirror = false) => randomAffine(random, { extent: 4, mirror });
    return new Map<number, HostInstance>([
        [0, { meshSlot: 0, instanceIndex: 500, objectToWorld: at(), static: true, material: 3 }],
        [1, { meshSlot: 1, instanceIndex: 501, objectToWorld: at(true), static: true }],
        [2, { meshSlot: 2, instanceIndex: 502, objectToWorld: at(), static: true, material: 9 }],
        [3, { meshSlot: 3, instanceIndex: 503, objectToWorld: at(), static: true, mask: 0x0f }],
        [4, { meshSlot: 4, instanceIndex: 504, objectToWorld: at(), static: true }],
        [5, { meshSlot: 4, instanceIndex: 505, objectToWorld: at(true), static: true }],
        [6, { meshSlot: 5, instanceIndex: 506, objectToWorld: at(), static: true, visible: false }],
        [7, { meshSlot: 5, instanceIndex: 507, objectToWorld: at() }],
    ]);
}

async function sourcedScene(options: Partial<SceneTreesOptions> = {}) {
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherMergedRecordsStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
    const host = new HostInstanceTable(gpu.device, 64);
    const source = host.source();
    const snapshot = vi.spyOn(source, 'snapshot');
    // A pool that moves its inputs as real workers do (tests/support/held-pool.ts).
    const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: new HeldPool(), mergeStaticInstances: true, instanceSource: source, ...options });
    const meshes = GEOMETRIES.map((geometry, mesh) => scene.addMesh(geometry, { handle: mesh }));
    const frame = (changes?: SceneTreesUpdateOptions) => {
        const encoder = gpu.createEncoder();
        scene.update(encoder, changes);
        gpu.submit(encoder);
        return encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] };
    };
    return { gpu, host, source, snapshot, scene, meshes, frame };
}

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

const key = (hit: CpuHit | null) => (hit ? `${hit.instanceIndex}/${hit.triangleIndex}/${hit.frontFace}/${hit.material}` : '-');

/**
 * Rays whose closest hit differs from the scene assembled on the CPU with every
 * instance instanced (same instance, triangle, side and material; a merged
 * triangle's t agrees to rounding, so a near-tie may pick the other triangle),
 * or whose any-hit differs. Each merged instance must be found once: through
 * its group, never through its own record as well.
 */
async function disagreements(scene: SceneTrees, instances: ReadonlyMap<number, GpuTopLevelInstance>, rays: readonly TraceRay[]): Promise<string[]> {
    const trees = await TREES;
    const reference = assembleTraceScene(
        trees,
        [...instances.values()].map((instance) => ({ ...instance, meshIndex: instance.meshSlot })),
        {},
        { nodeFormat: 'f32' },
    );
    const a = createCpuTracer(readScene(scene));
    const b = createCpuTracer(reference);
    const problems: string[] = [];
    rays.forEach((ray, index) => {
        const x = a.closest(ray);
        const y = b.closest(ray);
        const same = key(x) === key(y) && (x === null || Math.abs(x.t - y!.t) <= 1e-4 * Math.max(1, y!.t));
        const tie = x !== null && y !== null && Math.abs(x.t - y.t) <= 1e-6 * Math.max(1, y.t);
        if (!same && !tie) problems.push(`ray ${index}: ${key(x)} vs ${key(y)}`);
        if (a.any(ray) !== b.any(ray)) problems.push(`ray ${index}: any differs`);
    });
    // And from the records: every visible one traced exactly once (rays can't see a double at the same place).
    problems.push(...tracedOnce(scene, [...instances.values()].filter((instance) => instance.visible !== false).map((instance) => instance.instanceIndex)));
    return problems;
}

const RAYS = randomRays(createRandom(3), 1500, [-6, -6, -6, 6, 6, 6], 1);

/** The top level's records by instance index: (flags, root node offset), for checks on what the gather wrote. */
function records(scene: SceneTrees): Map<number, { flags: number; root: number }[]> {
    const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
    const out = new Map<number, { flags: number; root: number }[]>();
    for (let record = 0; record < words[TOP_HEADER_WORD.instanceCount]; record++) {
        const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
        const list = out.get(words[base + INSTANCE_WORD.instanceIndex]) ?? [];
        list.push({ flags: words[base + INSTANCE_WORD.flags], root: words[base + INSTANCE_WORD.rootNodeOffset] });
        out.set(words[base + INSTANCE_WORD.instanceIndex], list);
    }
    return out;
}

const traced = (flags: number) => (flags & (INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi)) === (INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi);

describe('merged static instances through an instance source', () => {
    const variants: { name: string; nodeFormat: NodeFormat; triangleLeaves: TriangleLeaves }[] = [
        { name: 'f32 nodes, records', nodeFormat: 'f32', triangleLeaves: 'records' },
        { name: 'quantized nodes, records', nodeFormat: 'quantized', triangleLeaves: 'records' },
        { name: 'quantized nodes, indexed', nodeFormat: 'quantized', triangleLeaves: 'indexed' },
    ];
    for (const variant of variants) {
        it(`GPU top level (${variant.name}): the marked slots merge by mask, their records stay empty, and rays see each once`, async () => {
            const { host, snapshot, scene, frame, meshes } = await sourcedScene({ nodeFormat: variant.nodeFormat, triangleLeaves: variant.triangleLeaves, weld: false });
            expect(scene.topLevelPath).toBe('gpu');
            const instances = hostScene();
            for (const [slot, instance] of instances) host.write(slot, instance, instance.static === true);
            frame({ instanceSetChanged: true });
            // One snapshot for the update: the merge and the top level's shape build share it.
            expect(snapshot).toHaveBeenCalledTimes(1);
            expect(scene.counts.mergedGroups).toBe(2);
            expect(scene.counts.mergedInstances).toBe(4);
            for (const slot of [0, 1, 2, 3]) expect(scene.instanceStatus(slot).mergedInto).not.toBeNull();
            for (const slot of [4, 5, 6, 7]) expect(scene.instanceStatus(slot).mergedInto).toBeNull();
            expect(scene.instanceStatus(0).mergedInto).toBe(scene.instanceStatus(2).mergedInto);
            expect(scene.instanceStatus(3).mergedInto).not.toBe(scene.instanceStatus(0).mergedInto);
            // Meshes only merged slots use have no tree of their own; the others build as usual.
            for (const mesh of [0, 1, 2, 3]) expect(scene.meshStatus(meshes[mesh]).mergedInto).not.toBeNull();
            for (const mesh of [4, 5]) expect(scene.meshStatus(meshes[mesh]).mergedInto).toBeNull();
            await scene.whenBuilt();
            frame();
            for (const group of scene.mergedGroups) expect(scene.groupStatus(group).builtBy).toBe('tinybvh');
            expect(scene.groupStatus(scene.mergedGroups[0]).sourceInstances).toEqual([500, 501, 502]);

            // The host's merged slots are in the shape with empty records; the groups' records are traced.
            const byIndex = records(scene);
            for (const index of [500, 501, 502, 503]) expect(byIndex.get(index)!.map((record) => traced(record.flags))).toEqual([false]);
            expect(byIndex.get(MERGED_INSTANCE_INDEX)!.map((record) => traced(record.flags) && (record.flags & INSTANCE_FLAG.merged) !== 0)).toEqual([true, true]);
            for (const index of [504, 505, 507]) expect(byIndex.get(index)!.map((record) => traced(record.flags))).toEqual([true]);
            expect(await disagreements(scene, instances, RAYS)).toEqual([]);
            scene.dispose();
        });
    }

    it('CPU top level: the merged slots are left out of the rebuilt top level, and the groups are in it', async () => {
        const { host, scene, frame } = await sourcedScene({ topLevel: 'cpu' });
        expect(scene.topLevelPath).toBe('cpu');
        const instances = hostScene();
        for (const [slot, instance] of instances) host.write(slot, instance, instance.static === true);
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        expect(scene.counts.mergedGroups).toBe(2);
        // 2 groups and the 3 traced unmerged instances (slot 6 is hidden).
        expect(scene.topLevelInstanceCount).toBe(5);
        expect(await disagreements(scene, instances, RAYS)).toEqual([]);
        scene.dispose();
    });

    it('without static marks (or with mergeStaticInstances left out) nothing merges, and the gather stays the source alone', async () => {
        const unmarked = await sourcedScene();
        const instances = hostScene();
        for (const [slot, instance] of instances) unmarked.host.write(slot, instance);
        unmarked.frame({ instanceSetChanged: true });
        expect(unmarked.scene.counts.mergedGroups).toBe(0);
        unmarked.scene.dispose();

        const off = await sourcedScene({ mergeStaticInstances: undefined });
        expect((off.scene as unknown as { gpuTopLevel: { mergedRecords: boolean } }).gpuTopLevel.mergedRecords).toBe(false);
        for (const [slot, instance] of instances) off.host.write(slot, instance, instance.static === true);
        off.frame({ instanceSetChanged: true });
        expect(off.scene.counts.mergedGroups).toBe(0);
        off.scene.dispose();
    });

    it('addInstance scenes: a mesh with no instance at the first update that merges keeps building, and takes instances later', async () => {
        const gpu = createFakeGpu({}, { kernels: SCENE_KERNELS });
        const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: { worker: 'never' } });
        const frame = () => {
            const encoder = gpu.createEncoder();
            scene.update(encoder);
            gpu.submit(encoder);
        };
        const [merged, spare] = [scene.addMesh(GEOMETRIES[0]), scene.addMesh(GEOMETRIES[1])];
        scene.addInstance({ mesh: merged, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], static: true });
        frame();
        expect(scene.counts.mergedGroups).toBe(1);
        expect(scene.meshStatus(merged).mergedInto).toBe(0);
        // The spare mesh is not merged away: it builds, and takes an instance.
        expect(scene.meshStatus(spare).mergedInto).toBeNull();
        await scene.whenBuilt();
        frame();
        expect(scene.meshStatus(spare).builtBy).toBe('tinybvh');
        expect(() => scene.addInstance({ mesh: spare, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1] })).not.toThrow();
        scene.dispose();
    });

    it('a snapshot whose static array has the wrong length: nothing merges (reported once), and the top level is built as usual', async () => {
        const { host, source, scene, frame } = await sourcedScene({ warn: (message) => warnings.push(message) });
        const warnings: string[] = [];
        const instances = hostScene();
        for (const [slot, instance] of instances) host.write(slot, instance, instance.static === true);
        vi.spyOn(source, 'snapshot').mockImplementation(() => ({ ...host.snapshot(), static: Uint8Array.of(1) }));
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        expect(scene.counts.mergedGroups).toBe(0);
        expect(scene.topLevelInstanceCount).toBe(instances.size);
        expect(warnings.filter((warning) => /static/.test(warning))).toHaveLength(1);
        scene.dispose();
    });

    it("a mesh handle the host asks for that a group's mesh-table entry holds: the entry moves, and rays keep seeing the group", async () => {
        const { host, scene, frame } = await sourcedScene();
        const instances = hostScene();
        for (const [slot, instance] of instances) host.write(slot, instance, instance.static === true);
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        const top = (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        const group = (scene as unknown as { groups: Map<number, { tableSlot: number }> }).groups.get(scene.mergedGroups[0])!;
        const taken = group.tableSlot;
        // The host streams in a mesh under that handle (gi's meshes are its own slots).
        const handle = scene.addMesh(GEOMETRIES[2], { handle: taken });
        expect(handle).toBe(taken);
        expect(group.tableSlot).not.toBe(taken);
        frame();
        // The group's record names its new entry, which holds its tree; the handle's entry has no tree until the new mesh's.
        const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
        const meshTable = new Uint32Array(((top as unknown as { meshTable: FakeBuffer }).meshTable).bytes.buffer);
        expect(meshTable[group.tableSlot * 8 + 3]).toBe(scene.groupStatus(scene.mergedGroups[0]).placement!.nodeOffset);
        expect(meshTable[taken * 8 + 3]).toBe(0xffffffff);
        expect(records(scene).get(MERGED_INSTANCE_INDEX)!.some((record) => record.root === meshTable[group.tableSlot * 8 + 3])).toBe(true);
        expect(words.length).toBeGreaterThan(0);
        expect(await disagreements(scene, instances, RAYS)).toEqual([]);
        // A handle a mesh holds is still refused.
        expect(() => scene.addMesh(GEOMETRIES[0], { handle: 5 })).toThrow(/in use/);
        scene.dispose();
    });
});
