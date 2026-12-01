/**
 * `SceneTreesOptions.instanceSource` (pmndrs/bvh#10): the app's own GPU
 * instance table as the top level's instances. The same meshes and
 * instances go into a scene fed through `addInstance` and into one whose
 * instances live in a host table (tests/support/host-instance-table.ts) read
 * through the source; both must give the same top level, word for word, on
 * the GPU top level (the fake GPU's gather stand-in, no refit) and on the CPU
 * top level. Moves are written by the host alone; the scene takes a snapshot
 * only for a shape build or a quality check (the GPU top level), or for each
 * update that reports a change (the CPU one).
 *
 * Node and the fake GPU, as the other scene-trees tests; tinybvh trees only
 * (no first-tree builder), built on this thread.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { HOST_INSTANCE_SOURCE_STAND_IN, HostInstanceTable } from '../../tests/support/host-instance-table.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherSourceStandIn, gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../gpu-layout.ts';
import { createCpuTracer } from '../trace/cpu-traversal.ts';
import { buildMeshBvhAsync } from '../trace/mesh-bvh-build.ts';
import { createRandom, randomAffine, randomRays, randomTriangleSoup, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import { assembleTraceScene, type TraceSceneData } from '../trace/scene-assembly.ts';
import type { TopLevelBvh } from '../trace/top-level.ts';
import type { GpuTopLevel, GpuTopLevelInstance } from '../trace/top-level-gpu.ts';
import { SceneTrees, type SceneTreesOptions, type SceneTreesUpdateOptions } from './scene-trees.ts';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A clock the tests move by hand: the GPU top level's quality checks are timed, and these frames decide when one is due. */
let clock = 0;
afterEach(() => {
    vi.restoreAllMocks();
});
function pinClock(): void {
    clock = 1000;
    vi.spyOn(performance, 'now').mockImplementation(() => clock);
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

const GEOMETRIES = (() => {
    const random = createRandom(5);
    return [tessellatedQuad(4, 1), randomTriangleSoup(random, 60, 1, 0.3), tessellatedQuad(2, 0.6)];
})();

function instanceAt(random: () => number, slot: number): GpuTopLevelInstance {
    return {
        meshSlot: slot % GEOMETRIES.length,
        instanceIndex: 300 + slot,
        objectToWorld: randomAffine(random, { extent: 5, mirror: slot % 3 === 1 }),
        visible: slot % 7 !== 3,
        mask: slot % 4 === 0 ? undefined : 1 + (slot % 5),
        material: slot % 3 === 0 ? undefined : slot * 2,
    };
}

/** tinybvh's trees of the meshes, built once: placed in the scenes (`placeTree`) and in the CPU reference. */
const TREES = Promise.all(GEOMETRIES.map((geometry) => buildMeshBvhAsync(geometry)));

/**
 * Two scenes on two fake GPUs: one fed through addInstance, one reading a
 * host table. Same meshes, same handles. With `placed`, every mesh has its
 * tree before the first update (`placeTree`), so the first top-level shape
 * is built with the meshes' boxes: the fake GPU runs no refit, so the walk
 * over its buffers is only right for a shape built after the trees were in.
 */
async function pair(topLevel: 'auto' | 'cpu', placed = true, capacity = 32) {
    const options: SceneTreesOptions = { gpuFirstTrees: false, workers: { worker: 'never' }, topLevel, nodeFormat: 'f32' };
    const ownGpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
    const own = await SceneTrees.create(ownGpu.device, { ...options, mergeStaticInstances: false });
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherSourceStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
    const host = new HostInstanceTable(gpu.device, capacity);
    const source = host.source();
    const snapshot = vi.spyOn(source, 'snapshot');
    const sourced = await SceneTrees.create(gpu.device, { ...options, instanceSource: source });
    const ownMeshes = GEOMETRIES.map((geometry) => own.addMesh(geometry));
    const meshes = GEOMETRIES.map((geometry) => sourced.addMesh(geometry));
    expect(meshes).toEqual(ownMeshes);
    if (placed) {
        const trees = await TREES;
        meshes.forEach((mesh, index) => {
            own.placeTree(mesh, trees[index]);
            sourced.placeTree(mesh, trees[index]);
        });
    }
    const frame = (scene: SceneTrees, device: FakeGpu, options?: SceneTreesUpdateOptions) => {
        const encoder = device.createEncoder();
        scene.update(encoder, options);
        device.submit(encoder);
        return encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] };
    };
    return {
        own,
        sourced,
        host,
        snapshot,
        meshes,
        frameOwn: () => frame(own, ownGpu),
        frameSourced: (options?: SceneTreesUpdateOptions) => frame(sourced, gpu, options),
    };
}

/** The scene's top-level buffer, and (GPU top level) its refit's input boxes. */
function topLevelWords(scene: SceneTrees): { topLevel: number[]; boxes: number[] } {
    const top = (scene as unknown as { gpuTopLevel: GpuTopLevel | null }).gpuTopLevel;
    const words = (buffer: GPUBuffer) => Array.from(new Uint32Array((buffer as unknown as FakeBuffer).bytes.buffer));
    const boxes = top ? words((top as unknown as { primitiveBoxes: GPUBuffer }).primitiveBoxes).slice(0, top.instanceCount * 8) : [];
    return { topLevel: words(scene.buffers.topLevel), boxes };
}

/** Closest hits of the CPU walk over the scene's buffers, against the scene assembled on the CPU from the same trees. */
async function expectTracesLike(scene: SceneTrees, instances: ReadonlyMap<number, GpuTopLevelInstance>) {
    const reference = assembleTraceScene(
        await TREES,
        [...instances.values()].map((instance) => ({ ...instance, meshIndex: instance.meshSlot })),
        {},
        { nodeFormat: 'f32' },
    );
    const actual = createCpuTracer(readScene(scene));
    const expected = createCpuTracer(reference);
    const rays = randomRays(createRandom(9), 2000, [-7, -7, -7, 7, 7, 7], 1);
    let hits = 0;
    for (const ray of rays) {
        const a = actual.closest(ray);
        const b = expected.closest(ray);
        expect(a ? `${a.instanceIndex}/${a.triangleIndex}/${a.material}` : '-').toBe(b ? `${b.instanceIndex}/${b.triangleIndex}/${b.material}` : '-');
        if (a) hits++;
    }
    expect(hits).toBeGreaterThan(20);
}

describe('SceneTrees with an instance source', () => {
    it('GPU top level: the same shape, records and boxes as addInstance; moves cost the host one write and the scene no snapshot', async () => {
        pinClock();
        const { own, sourced, host, snapshot, frameOwn, frameSourced } = await pair('auto');
        expect(sourced.topLevelPath).toBe('gpu');
        const random = createRandom(17);
        const instances = new Map<number, GpuTopLevelInstance>();
        for (let slot = 0; slot < 20; slot++) {
            const instance = instanceAt(random, slot);
            instances.set(slot, instance);
            expect(own.addInstance({ ...instance, mesh: instance.meshSlot })).toBe(slot);
            host.write(slot, instance);
        }
        frameOwn();
        frameSourced({ instanceSetChanged: true });
        await Promise.all([own.whenBuilt(), sourced.whenBuilt()]);
        frameOwn();
        frameSourced();
        expect(snapshot).toHaveBeenCalledTimes(1);
        expect(sourced.topLevelInstanceCount).toBe(20);
        expect(topLevelWords(sourced)).toEqual(topLevelWords(own));
        // Right after the shape is built its boxes are the instances' (no refit runs on the fake GPU): the walk finds the right hits.
        await expectTracesLike(sourced, instances);

        // Moves and hides: written once, by the host; the scene writes no instance and takes no snapshot.
        const gpuTopLevel = (sourced as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        const setInstance = vi.spyOn(gpuTopLevel, 'setInstance');
        for (let round = 0; round < 3; round++) {
            for (let slot = round; slot < 20; slot += 3) {
                const moved = { ...instances.get(slot)!, objectToWorld: randomAffine(random, { extent: 5 }), visible: slot % 5 !== round };
                instances.set(slot, moved);
                own.setTransform(slot, moved.objectToWorld);
                own.setInstance(slot, { visible: moved.visible });
                host.write(slot, moved);
            }
            frameOwn();
            const encoder = frameSourced({ instancesChanged: true });
            expect(encoder.commands.filter((command) => command.dispatch?.entryPoint === 'bvhTopLevelGather')).toHaveLength(1);
            expect(topLevelWords(sourced)).toEqual(topLevelWords(own));
        }
        expect(setInstance).not.toHaveBeenCalled();
        expect(snapshot).toHaveBeenCalledTimes(1);
        // Nothing reported, nothing to do.
        expect(frameSourced().commands.some((command) => command.dispatch?.entryPoint === 'bvhTopLevelGather')).toBe(false);

        // While instances move, the shape's quality is checked now and then: that check is the snapshot's other use.
        clock += 1000;
        frameSourced({ instancesChanged: true });
        expect(snapshot).toHaveBeenCalledTimes(2);
        await sourced.whenBuilt();

        // Instances come and go: one snapshot for the new shape.
        for (const slot of [2, 9, 15]) {
            instances.delete(slot);
            own.removeInstance(slot);
            host.write(slot, null);
        }
        const late = { ...instanceAt(random, 25), instanceIndex: 999 };
        instances.set(25, late);
        host.write(25, late);
        frameSourced({ instanceSetChanged: true });
        await sourced.whenBuilt();
        frameSourced();
        expect(snapshot).toHaveBeenCalledTimes(3);
        expect(sourced.topLevelInstanceCount).toBe(instances.size);
        await expectTracesLike(sourced, instances);
        own.dispose();
        sourced.dispose();
    });

    it('CPU top level: rebuilt from a snapshot at each update that reports a change, the same top level as addInstance', async () => {
        const { own, sourced, host, snapshot, frameOwn, frameSourced } = await pair('cpu');
        expect(sourced.topLevelPath).toBe('cpu');
        const random = createRandom(23);
        const instances = new Map<number, GpuTopLevelInstance>();
        for (let slot = 0; slot < 12; slot++) {
            const instance = instanceAt(random, slot);
            instances.set(slot, instance);
            own.addInstance({ ...instance, mesh: instance.meshSlot });
            host.write(slot, instance);
        }
        frameOwn();
        frameSourced({ instanceSetChanged: true });
        await Promise.all([own.whenBuilt(), sourced.whenBuilt()]);
        frameOwn();
        frameSourced();
        expect(topLevelWords(sourced).topLevel).toEqual(topLevelWords(own).topLevel);
        await expectTracesLike(sourced, instances);
        const settled = snapshot.mock.calls.length;
        // Nothing reported: no snapshot, no rebuild.
        frameSourced();
        expect(snapshot).toHaveBeenCalledTimes(settled);

        for (let slot = 0; slot < 12; slot += 2) {
            const moved = { ...instances.get(slot)!, objectToWorld: randomAffine(random, { extent: 5, mirror: slot % 4 === 0 }) };
            instances.set(slot, moved);
            own.setTransform(slot, moved.objectToWorld);
            host.write(slot, moved);
        }
        frameOwn();
        frameSourced({ instancesChanged: true });
        expect(snapshot).toHaveBeenCalledTimes(settled + 1);
        expect(topLevelWords(sourced).topLevel).toEqual(topLevelWords(own).topLevel);
        await expectTracesLike(sourced, instances);
        own.dispose();
        sourced.dispose();
    });

    it('keeps a reported change across an update that throws before the top level', async () => {
        pinClock();
        const { sourced, host, frameSourced } = await pair('auto');
        host.write(0, { meshSlot: 0, instanceIndex: 0, objectToWorld: IDENTITY });
        frameSourced({ instanceSetChanged: true });
        await sourced.whenBuilt();
        frameSourced();
        expect(sourced.topLevelInstanceCount).toBe(1);
        host.write(1, { meshSlot: 1, instanceIndex: 1, objectToWorld: IDENTITY });
        // A failed tinybvh build makes the next update throw (at its end, after the rest of it has run).
        (sourced as unknown as { buildFailure: Error | null }).buildFailure = new Error('a build failed');
        expect(() => frameSourced({ instanceSetChanged: true })).toThrow(/a build failed/);
        frameSourced();
        await sourced.whenBuilt();
        frameSourced();
        expect(sourced.topLevelInstanceCount).toBe(2);
        sourced.dispose();
    });

    it("refuses this class's instance calls, counts every mesh as used, and merges nothing", async () => {
        const { own, sourced, frameSourced, meshes } = await pair('auto', false);
        expect(() => sourced.addInstance({ mesh: meshes[0], objectToWorld: IDENTITY })).toThrow(/instanceSource/);
        expect(() => sourced.setTransform(0, IDENTITY)).toThrow(/instanceSource/);
        expect(() => sourced.setInstance(0, { visible: false })).toThrow(/instanceSource/);
        expect(() => sourced.removeInstance(0)).toThrow(/instanceSource/);
        // Without a source, the change flags are a mistake.
        const gpu = createFakeGpu({}, { features: ['subgroups'] });
        const plain = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: { worker: 'never' } });
        expect(() => plain.update(gpu.createEncoder(), { instancesChanged: true })).toThrow(/instanceSource/);
        expect(() => plain.update(gpu.createEncoder(), { instanceSetChanged: true })).toThrow(/instanceSource/);
        plain.update(gpu.createEncoder(), { instancesChanged: false });
        plain.dispose();
        // Merging is off unless asked for with a source (asking is scene-trees-merged-source.test.ts's): this scene merges nothing.
        expect((sourced as unknown as { mergeStatic: boolean }).mergeStatic).toBe(false);

        // No instance names any mesh here, yet every mesh is waited for: the scene can't see the host's instances.
        frameSourced();
        expect(sourced.building).toBe(true);
        await sourced.whenBuilt();
        frameSourced();
        for (const mesh of meshes) expect(sourced.meshStatus(mesh).builtBy).toBe('tinybvh');
        own.dispose();
        sourced.dispose();
    });

    it("removeMesh doesn't refuse a mesh the host still names: its instance gets an empty record and box at once", async () => {
        pinClock();
        const { own, sourced, host, frameSourced, meshes } = await pair('auto');
        host.write(0, { meshSlot: meshes[0], instanceIndex: 40, objectToWorld: IDENTITY });
        host.write(1, { meshSlot: meshes[1], instanceIndex: 41, objectToWorld: IDENTITY });
        frameSourced({ instanceSetChanged: true });
        await sourced.whenBuilt();
        frameSourced();
        const top = (sourced as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        const recordOf = (instanceIndex: number) => {
            const words = new Uint32Array((sourced.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
            const boxes = new Uint32Array(((top as unknown as { primitiveBoxes: FakeBuffer }).primitiveBoxes).bytes.buffer);
            for (let record = 0; record < top.instanceCount; record++) {
                const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
                if (words[base + INSTANCE_WORD.instanceIndex] === instanceIndex) return { record: Array.from(words.subarray(base, base + INSTANCE_RECORD_WORDS)), box: Array.from(boxes.subarray(record * 8, record * 8 + 8)) };
            }
            throw new Error(`no record for ${instanceIndex}`);
        };
        const traced = recordOf(41);
        expect(traced.record[INSTANCE_WORD.flags] & 3).toBe(3);
        expect(traced.box.some((word) => word !== 0)).toBe(true);
        expect(() => sourced.removeMesh(meshes[1])).not.toThrow();
        // The mesh table's entry goes at the next update: a refit with no change reported, and no new shape.
        const shapes = top.counters.shapesBuilt;
        frameSourced();
        expect(top.counters.shapesBuilt).toBe(shapes);
        const empty = recordOf(41);
        expect(empty.record).toEqual([...new Array(INSTANCE_WORD.instanceIndex).fill(0), 41, 0]);
        // The gather's empty box (the stand-in writes zeros where the GPU writes an inverted box: neither is ever entered).
        expect(empty.box).toEqual(new Array(8).fill(0));
        expect(recordOf(40).record[INSTANCE_WORD.flags] & 3).toBe(3);
        own.dispose();
        sourced.dispose();
    });

    it('lets the caller choose mesh handles (its own mesh slots), and reuse one after removeMesh', async () => {
        const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS } });
        const host = new HostInstanceTable(gpu.device, 8);
        const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: { worker: 'never' }, topLevel: 'cpu', nodeFormat: 'f32', instanceSource: host.source() });
        const frame = (options?: SceneTreesUpdateOptions) => {
            const encoder = gpu.createEncoder();
            scene.update(encoder, options);
            gpu.submit(encoder);
        };
        expect(scene.addMesh(GEOMETRIES[0], { handle: 7 })).toBe(7);
        expect(scene.addMesh(GEOMETRIES[2], { handle: 3 })).toBe(3);
        expect(() => scene.addMesh(GEOMETRIES[1], { handle: 7 })).toThrow(/handle 7 is in use/);
        for (const bad of [-1, 1.5, 2 ** 40]) expect(() => scene.addMesh(GEOMETRIES[1], { handle: bad })).toThrow(/handle must be an integer/);
        // Without a handle: the lowest free one (those skipped below a chosen handle are free).
        const auto = scene.addMesh(GEOMETRIES[1]);
        expect(auto).toBe(0);
        scene.removeMesh(auto);
        const trees = await TREES;
        const geometryOf = new Map([[7, 0], [3, 2]]);
        host.write(0, { meshSlot: 7, instanceIndex: 10, objectToWorld: IDENTITY });
        host.write(1, { meshSlot: 3, instanceIndex: 11, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 1] });
        const expectHits = () => {
            const instances = [0, 1].map((slot) => {
                const snapshot = host.snapshot();
                const index = snapshot.slots.indexOf(slot);
                return { meshIndex: geometryOf.get(snapshot.meshSlots[index])!, instanceIndex: snapshot.instanceIndices[index], objectToWorld: snapshot.objectToWorld.subarray(index * 16, index * 16 + 16) };
            });
            const reference = createCpuTracer(assembleTraceScene(trees, instances, {}, { nodeFormat: 'f32' }));
            const actual = createCpuTracer(readScene(scene));
            let hits = 0;
            for (const ray of randomRays(createRandom(4), 4000, [-3, -3, -3, 5, 3, 3], 1)) {
                const a = actual.closest(ray);
                const b = reference.closest(ray);
                expect(a ? `${a.instanceIndex}/${a.triangleIndex}` : '-').toBe(b ? `${b.instanceIndex}/${b.triangleIndex}` : '-');
                if (a) hits++;
            }
            expect(hits).toBeGreaterThan(20);
        };
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        expectHits();

        // Handle 7 freed and chosen again for other geometry: the host's instance shows the new mesh once its tree is in.
        scene.removeMesh(7);
        expect(scene.addMesh(GEOMETRIES[1], { handle: 7 })).toBe(7);
        geometryOf.set(7, 1);
        frame({ instancesChanged: true });
        await scene.whenBuilt();
        frame();
        expect(scene.meshStatus(7).placement!.triangleCount).toBe(trees[1].triangleCount);
        expectHits();
        scene.dispose();
    });

    it("shapes built before the meshes' trees are placed take each mesh's box from addMesh, on either instance path", async () => {
        pinClock();
        const { own, sourced, host, frameOwn, frameSourced } = await pair('auto', false);
        const random = createRandom(41);
        const instances = new Map<number, GpuTopLevelInstance>();
        for (let slot = 0; slot < 12; slot++) {
            const instance = instanceAt(random, slot);
            instances.set(slot, instance);
            own.addInstance({ ...instance, mesh: instance.meshSlot });
            host.write(slot, instance);
        }
        // The shapes are asked for in the update that starts the trees' builds, so they are built before any tree is placed.
        frameOwn();
        frameSourced({ instanceSetChanged: true });
        await Promise.all([own.whenBuilt(), sourced.whenBuilt()]);
        frameOwn();
        frameSourced();
        for (const scene of [own, sourced]) {
            expect((scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel.counters.shapesBuilt).toBe(1);
            // The fake GPU runs no refit: the walk is right only if the shape was built with the meshes' boxes.
            await expectTracesLike(scene, instances);
        }
        // A removed mesh's box goes, so a later mesh on its handle doesn't lend it to shapes.
        own.removeInstance(2);
        own.removeInstance(5);
        own.removeInstance(8);
        own.removeInstance(11);
        own.removeMesh(2);
        const bounds = (own as unknown as { gpuTopLevel: { meshBounds: Float32Array } }).gpuTopLevel.meshBounds;
        expect(Array.from(bounds.subarray(2 * 6, 3 * 6))).toEqual([0, 0, 0, 0, 0, 0]);
        own.dispose();
        sourced.dispose();
    });
});

describe('SceneTrees per-pass timestamps', () => {
    it('times the top-level refit pass and the deforming refit pass alone, and says when each was recorded', async () => {
        const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
        const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: { worker: 'never' }, mergeStaticInstances: false });
        const cloth = scene.addMesh(GEOMETRIES[0], { deforming: true });
        const instance = scene.addInstance({ mesh: cloth, objectToWorld: IDENTITY });
        const querySet = {} as GPUQuerySet;
        const topLevelTimestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
        const meshRefitTimestampWrites = { querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 };
        const frame = () => {
            const encoder = gpu.createEncoder();
            const passes: GPUComputePassDescriptor[] = [];
            const begin = encoder.beginComputePass.bind(encoder);
            encoder.beginComputePass = (descriptor?: GPUComputePassDescriptor) => {
                passes.push(descriptor ?? {});
                return begin(descriptor);
            };
            const result = scene.update(encoder, { topLevelTimestampWrites, meshRefitTimestampWrites });
            gpu.submit(encoder);
            return { result, timed: passes.filter((pass) => pass.timestampWrites).map((pass) => [pass.label, pass.timestampWrites]) };
        };
        frame();
        await scene.whenBuilt();
        frame();
        // Settled: nothing recorded, nothing timed.
        expect(frame()).toEqual({ result: { topLevelPass: false, meshRefitPass: false }, timed: [] });
        scene.setTransform(instance, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1]);
        scene.setPose(cloth, { positionBuffer: gpu.device.createBuffer({ size: 25 * 12, usage: 0x80 | 0x4 }), vertexCount: 25 });
        const posed = frame();
        expect(posed.result).toEqual({ topLevelPass: true, meshRefitPass: true });
        expect(posed.timed).toEqual([
            [expect.stringMatching(/mesh refit$/), meshRefitTimestampWrites],
            [expect.stringMatching(/top level refit$/), topLevelTimestampWrites],
        ]);
        scene.dispose();
    });
});
