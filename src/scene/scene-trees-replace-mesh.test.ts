/**
 * `SceneTrees.replaceMesh` (pmndrs/bvh#9): new geometry for an existing mesh
 * handle. Its instances stay as they are, rays keep seeing its current tree
 * until the new geometry's first tree is placed, a late tree of an older
 * version is dropped, the events report the placement as any other, a
 * deforming mesh's refit takes the new shape, and a mesh reshaped again while
 * its builds run keeps only its newest geometry.
 *
 * Node, the fake GPU and the stand-in H-PLOC (`FakeHploc`, its batches held
 * until the test lets them finish), tinybvh on this thread, as the other
 * scene-trees tests. The meshes are quads in z = 0 (the old shape, over
 * [-1, 1]^2) and z = 0.5 (the new ones, wider), so a ray straight down says
 * which tree it met.
 */

import { describe, expect, it } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { FakeHploc, settle, standInOutputs } from '../../tests/support/fake-hploc.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../gpu-layout.ts';
import { createCpuTracer } from '../trace/cpu-traversal.ts';
import { buildMeshBvhAsync } from '../trace/mesh-bvh-build.ts';
import type { MeshGeometry } from '../trace/mesh-bvh.ts';
import { tessellatedQuad } from '../trace/oracle-fixtures.ts';
import type { TraceRay } from '../trace/rays.ts';
import type { TraceSceneData } from '../trace/scene-assembly.ts';
import type { GpuTopLevel } from '../trace/top-level-gpu.ts';
import type { TopLevelBvh } from '../trace/top-level.ts';
import { GpuFirstTrees, GpuTreeOutputs, type FirstTreeBuilder, type GpuTreeBatchResult, type GpuTreeRequest } from './gpu-first-trees.ts';
import { SceneTrees, type SceneBuildEvent, type SceneTreeEvent, type SceneTreesOptions, type SceneTrianglesWrittenEvent } from './scene-trees.ts';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const RIGHT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1];

/** The quad lifted by `dz` (and, for a new shape, another size and triangle count). */
function quad(cells: number, half: number, dz = 0): MeshGeometry {
    const geometry = tessellatedQuad(cells, half);
    for (let at = 2; at < geometry.positions.length; at += 3) geometry.positions[at] += dz;
    return geometry;
}
/** The old shape: z = 0 over [-1, 1]^2, 32 triangles. */
const OLD = () => quad(4, 1);
/** New shapes: z = 0.5 over [-2, 2]^2 (18 triangles), and z = 0.25 over [-3, 3]^2 (8). */
const NEW = () => quad(3, 2, 0.5);
const NEWER = () => quad(2, 3, 0.25);

async function setUp(options: Partial<SceneTreesOptions> = {}) {
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
    const hploc = new FakeHploc(gpu.device);
    const trees: SceneTreeEvent[] = [];
    const builds: SceneBuildEvent[] = [];
    const written: SceneTrianglesWrittenEvent[] = [];
    const scene = await SceneTrees.create(gpu.device, {
        workers: { worker: 'never' },
        gpuMaxBatchBytes: Infinity,
        topLevel: 'cpu',
        mergeStaticInstances: false,
        refine: true,
        ...options,
        firstTreeBuilder: new GpuFirstTrees(gpu.device, { hploc, triangleLeaves: options.triangleLeaves }),
        onTree: (event) => trees.push(event),
        onBuild: (event) => builds.push(event),
        onTrianglesWritten: (event) => written.push({ ...event, written: [...event.written] }),
    });
    const passes: string[] = [];
    const frame = () => {
        const encoder = gpu.createEncoder();
        scene.update(encoder);
        passes.push(...(encoder as unknown as { commands: { dispatch?: { entryPoint: string } }[] }).commands.flatMap((command) => (command.dispatch ? [command.dispatch.entryPoint] : [])));
        gpu.submit(encoder);
    };
    /** Loads `geometry` as a mesh with two instances, every tree placed (tinybvh's, after the GPU's). */
    const load = async (geometry: MeshGeometry, meshOptions = {}) => {
        const mesh = scene.addMesh(geometry, meshOptions);
        const instances = [scene.addInstance({ mesh, objectToWorld: IDENTITY, instanceIndex: 70 }), scene.addInstance({ mesh, objectToWorld: RIGHT, instanceIndex: 71 })];
        frame();
        await scene.whenRefined();
        frame();
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
        return { mesh, instances };
    };
    return { gpu, hploc, scene, frame, load, trees, builds, written, passes };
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

/** Straight down from z = 5 at (x, y). */
function down(x: number, y: number): TraceRay {
    return { origin: [x, y, 5], direction: [0, 0, -1], tMin: 0, tMax: 100 };
}

/**
 * Which shape each instance shows, by the distance its rays meet: 5 for the
 * old quad (z = 0), 4.5 and 4.75 for the new ones, '-' for none. Rays at
 * x = 0 and x = 1.5 under each instance (only the new shapes reach 1.5).
 */
function shapes(scene: SceneTrees): string[] {
    const tracer = createCpuTracer(readScene(scene));
    return [0, 10].flatMap((x) =>
        [0, 1.5].map((dx) => {
            const hit = tracer.closest(down(x + dx, 0.1));
            return hit ? `${hit.instanceIndex}@${hit.t.toFixed(2)}` : '-';
        }),
    );
}
const SHOWS_OLD = ['70@5.00', '-', '71@5.00', '-'];
const SHOWS_NEW = ['70@4.50', '70@4.50', '71@4.50', '71@4.50'];
const SHOWS_NEWER = ['70@4.75', '70@4.75', '71@4.75', '71@4.75'];

/** Smaller than any one-mesh batch: every mesh is a GPU batch of its own. */
const SMALL_CAP = 4 * 1024;

/** Rejects instead of hanging when `promise` takes longer than a test should. */
function withinTime<T>(promise: Promise<T>, what: string, ms = 5000): Promise<T> {
    return Promise.race([promise, new Promise<T>((_, reject) => setTimeout(() => reject(new Error(`${what} did not resolve (deadlock?)`)), ms))]);
}

describe('SceneTrees.replaceMesh', () => {
    for (const triangleLeaves of ['records', 'indexed'] as const) {
        it(`${triangleLeaves}: keeps the instances, traces the old tree until the new one is placed, then shows the new one, reported as any placement`, async () => {
            const { hploc, scene, frame, load, trees, builds, written } = await setUp({ triangleLeaves });
            const { mesh, instances } = await load(OLD());
            expect(shapes(scene)).toEqual(SHOWS_OLD);
            const before = { trees: trees.length, builds: builds.length, written: written.length, swaps: scene.counts.swaps };

            hploc.manual = true;
            scene.setHoldRefinements(true);
            scene.replaceMesh(mesh, NEW());
            // Nothing changes before the update that starts the builds, nor in it: the old tree, both instances.
            expect(shapes(scene)).toEqual(SHOWS_OLD);
            frame();
            await settle();
            frame();
            expect(shapes(scene)).toEqual(SHOWS_OLD);
            expect(scene.counts.instances).toBe(2);
            expect(scene.topLevelInstanceCount).toBe(2);
            expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
            // The new geometry's first tree is awaited, as a new mesh's is.
            expect(scene.building).toBe(true);
            let built = false;
            const whenBuilt = scene.whenBuilt().then(() => (built = true));
            await settle();
            expect(built).toBe(false);
            const requested = builds.slice(before.builds).filter((event) => event.phase === 'requested');
            expect(requested.map((event) => [event.mesh, event.builder, event.triangleCount])).toEqual([
                [mesh, 'gpu', 18],
                [mesh, 'tinybvh', 18],
            ]);
            expect(trees.length).toBe(before.trees);

            // The GPU tree (tinybvh's is held behind it): placed in place of the old tree, the instances showing it at once.
            await hploc.finishNext();
            await whenBuilt;
            frame();
            expect(shapes(scene)).toEqual(SHOWS_NEW);
            expect(scene.meshStatus(mesh)).toMatchObject({ builtBy: 'gpu', placement: { triangleCount: 18 } });
            expect(trees.slice(before.trees)).toEqual([expect.objectContaining({ mesh, builtBy: 'gpu', replaced: 'tinybvh', reshaped: true, triangleCount: 18 })]);
            const placed = written.slice(before.written).flatMap((event) => event.written);
            expect(placed).toEqual([expect.objectContaining({ mesh, reason: 'placed', triangleCount: 18, triangleOffset: scene.meshStatus(mesh).placement!.triangleOffset })]);
            // A reshape is not a swap; tinybvh's tree of the new geometry, swapped in after, is.
            expect(scene.counts.swaps).toBe(before.swaps);
            scene.setHoldRefinements(false);
            frame();
            expect(trees.at(-1)).toMatchObject({ mesh, builtBy: 'tinybvh', replaced: 'gpu', reshaped: false });
            expect(scene.counts.swaps).toBe(before.swaps + 1);
            expect(shapes(scene)).toEqual(SHOWS_NEW);
            expect(scene.instanceStatus(instances[0]).mergedInto).toBeNull();
            // Only the new tree's records stay (the old range was freed when the new geometry's first tree replaced it).
            if (triangleLeaves === 'records') expect(scene.memory.trianglesInUse).toBe(18 * 48);
            scene.dispose();
        });
    }

    it('drops a late tree of an older version, and keeps only the newest geometry when reshaped again while its builds run', async () => {
        const { hploc, scene, frame, load, trees, builds } = await setUp();
        const { mesh } = await load(OLD());
        hploc.manual = true;
        scene.setHoldRefinements(true);

        // Reshaped twice before an update: only the second geometry's builds start.
        scene.replaceMesh(mesh, NEWER());
        scene.replaceMesh(mesh, NEW());
        const fromVersion2 = builds.length;
        frame();
        expect(builds.slice(fromVersion2).filter((event) => event.phase === 'requested').map((event) => event.triangleCount)).toEqual([18, 18]);
        expect(hploc.waitingBatches).toBe(1);

        // Reshaped again while that version builds: its tinybvh build is cancelled; its GPU batch still runs.
        scene.replaceMesh(mesh, NEWER());
        const fromVersion3 = builds.length;
        frame();
        expect(hploc.waitingBatches).toBe(2);
        await settle();
        const cancelled = builds.slice(fromVersion2).filter((event) => event.phase === 'finished' && event.triangleCount === 18 && event.builder === 'tinybvh');
        expect(cancelled.map((event) => event.outcome)).toEqual(['cancelled']);

        // The older version's GPU tree comes first, late: dropped, the old tree still traced.
        const treesBefore = trees.length;
        await hploc.finishNext();
        frame();
        expect(trees.length).toBe(treesBefore);
        expect(shapes(scene)).toEqual(SHOWS_OLD);
        expect(builds.find((event) => event.phase === 'finished' && event.builder === 'gpu' && event.triangleCount === 18)).toMatchObject({ outcome: 'cancelled', reason: expect.stringMatching(/replaceMesh/) });
        expect(scene.building).toBe(true);

        // The newest geometry's tree: placed.
        await hploc.finishNext();
        frame();
        expect(shapes(scene)).toEqual(SHOWS_NEWER);
        expect(trees.slice(treesBefore)).toEqual([expect.objectContaining({ mesh, builtBy: 'gpu', reshaped: true, triangleCount: 8 })]);
        expect(builds.slice(fromVersion3).filter((event) => event.phase === 'finished' && event.outcome === 'built').map((event) => event.triangleCount)).toEqual([8, 8]);
        scene.setHoldRefinements(false);
        frame();
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
        expect(scene.memory.trianglesInUse).toBe(8 * 48);
        expect(scene.building).toBe(false);
        scene.dispose();
    });

    it("drops an app's tree of the old geometry, and takes one of the new", async () => {
        const { hploc, scene, frame, trees } = await setUp();
        const mesh = scene.addMesh(OLD());
        scene.addInstance({ mesh, objectToWorld: IDENTITY, instanceIndex: 70 });
        scene.addInstance({ mesh, objectToWorld: RIGHT, instanceIndex: 71 });
        // Given before the first update, then reshaped: the tree is the old geometry's, so it never shows.
        scene.placeTree(mesh, await buildMeshBvhAsync(OLD()));
        scene.replaceMesh(mesh, NEW());
        hploc.manual = true;
        frame();
        expect(trees.filter((event) => event.builtBy === 'app')).toEqual([]);
        expect(hploc.waitingBatches).toBe(1);
        // The app's tree of the new geometry is final: the builds' trees are dropped.
        scene.placeTree(mesh, await buildMeshBvhAsync(NEW()));
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('app');
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        await hploc.finishNext();
        await scene.whenRefined();
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('app');
        scene.dispose();
    });

    it('indexed: the old tree keeps its positions until the new tree is placed, even when a new mesh could take their room', async () => {
        const { hploc, scene, frame, load } = await setUp({ triangleLeaves: 'indexed' });
        const { mesh } = await load(OLD());
        const positions = (scene as unknown as { positions: { usedBytes: number } }).positions;
        expect(positions.usedBytes).toBe(25 * 16);
        hploc.manual = true;
        scene.setHoldRefinements(true);
        // The new shape has fewer vertices (16 against 25), and a mesh added with it has as many: either would fit the old room.
        scene.replaceMesh(mesh, NEW());
        const other = scene.addMesh(quad(3, 2, 0.5));
        scene.addInstance({ mesh: other, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 30, 0, 0, 1] });
        frame();
        expect(positions.usedBytes).toBe((25 + 16 + 16) * 16);
        expect(shapes(scene)).toEqual(SHOWS_OLD);
        await hploc.finishNext();
        frame();
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        // Freed at the update after the placement (a frame recorded before it may still read them).
        frame();
        expect(positions.usedBytes).toBe((16 + 16) * 16);
        scene.dispose();
    });

    it('a deforming mesh: the old tree keeps its last pose until the new tree is placed; then the refit and the poses waiting take the new geometry', async () => {
        const { hploc, scene, frame, load, gpu, passes, trees } = await setUp();
        const { mesh } = await load(OLD(), { deforming: true });
        const refits = () => (scene as unknown as { deforming: { meshes: Map<number, { triangleCount: number; placement: object | null }> } }).deforming.meshes.get(mesh)!;
        const pose = (vertexCount: number) => ({ positionBuffer: gpu.device.createBuffer({ size: vertexCount * 12, usage: 0x80 | 0x4 }), vertexCount });
        expect(refits()).toMatchObject({ triangleCount: 32 });
        // The old geometry's last pose: refit on the GPU.
        scene.setPose(mesh, pose(25));
        passes.length = 0;
        frame();
        expect(passes).toContain('meshRefitTriangles');

        // The GPU batch waits, so tinybvh's tree (with the layout a refit needs) is the new geometry's first.
        hploc.manual = true;
        scene.replaceMesh(mesh, NEW(), { deforming: { bounds: [-5, -5, -5, 5, 5, 5] } });
        // Poses from now on are the new geometry's: 16 vertices, not 25.
        expect(() => scene.setPoseCpu(mesh, OLD().positions)).toThrow(/16 vertices/);
        scene.setPose(mesh, pose(16));
        passes.length = 0;
        frame();
        // No refit: the old tree keeps the pose it was last refit to, and the new geometry's pose waits for its tree.
        expect(passes).not.toContain('meshRefitTriangles');
        expect(refits()).toMatchObject({ triangleCount: 18, placement: null });
        expect(scene.deformingCounts.refitting).toBe(0);
        expect(shapes(scene)).toEqual(SHOWS_OLD);
        passes.length = 0;
        frame();
        expect(passes).not.toContain('meshRefitTriangles');

        // Placed (tinybvh's, ahead of the GPU's, and onTree says why): the waiting pose refits it in the same update.
        await settle();
        passes.length = 0;
        frame();
        expect(trees.at(-1)).toMatchObject({ mesh, builtBy: 'tinybvh', reshaped: true, triangleCount: 18, fallbackReason: "tinybvh's tree arrived before the GPU's" });
        expect(passes).toContain('meshRefitTriangles');
        expect(refits().placement).not.toBeNull();
        expect(scene.deformingCounts.refitting).toBe(1);

        // A CPU pose of the new geometry, written into the new tree (z = 1.5: t = 3.5).
        scene.setPoseCpu(mesh, NEW().positions.map((value, at) => (at % 3 === 2 ? value + 1 : value)));
        frame();
        expect(scene.deformingCounts.cpuPoses).toBe(1);
        expect(shapes(scene)).toEqual(['70@3.50', '70@3.50', '71@3.50', '71@3.50']);
        await hploc.finishNext();
        scene.dispose();
    });

    it('switches a mesh to deforming and back: the new geometry gets a refit or loses it; rays stay on the old tree until the new one is placed', async () => {
        const { hploc, scene, frame, load, gpu, passes } = await setUp();
        const { mesh } = await load(OLD());
        const deformingTrees = (scene as unknown as { deforming: { has(slot: number): boolean; meshes: Map<number, { placement: object | null }> } }).deforming;
        const pose = { positionBuffer: gpu.device.createBuffer({ size: 16 * 12, usage: 0x80 | 0x4 }), vertexCount: 16 };
        expect(() => scene.setPose(mesh, pose)).toThrow(/not added as deforming/);

        hploc.manual = true;
        scene.replaceMesh(mesh, NEW(), { deforming: true });
        expect(scene.meshStatus(mesh).deforming).toBe(true);
        expect(deformingTrees.has(mesh)).toBe(true);
        scene.setPose(mesh, pose);
        passes.length = 0;
        frame();
        // The old, static tree is not refit, and stays.
        expect(passes).not.toContain('meshRefitTriangles');
        expect(shapes(scene)).toEqual(SHOWS_OLD);
        await settle();
        passes.length = 0;
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        // The new tree took the refit, and the pose waiting since the switch.
        expect(deformingTrees.meshes.get(mesh)!.placement).not.toBeNull();
        expect(passes).toContain('meshRefitTriangles');
        // Its GPU batch was the deforming kind (layouts read back).
        expect(hploc.waitingBatches).toBe(1);
        await hploc.finishNext();
        frame();

        // And back: no refit any more, at once; poses are refused; the old tree stays until the new one is placed.
        scene.replaceMesh(mesh, NEWER(), { deforming: false });
        expect(scene.meshStatus(mesh).deforming).toBe(false);
        expect(deformingTrees.has(mesh)).toBe(false);
        expect(() => scene.setPose(mesh, { ...pose, vertexCount: 9 })).toThrow(/not added as deforming/);
        passes.length = 0;
        frame();
        expect(passes).not.toContain('meshRefitTriangles');
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        await settle();
        frame();
        expect(shapes(scene)).toEqual(SHOWS_NEWER);
        await hploc.finishNext();
        scene.dispose();
    });

    it("drops a deforming mesh's drift rebuild still running when it is reshaped, and the new geometry's refit can rebuild", async () => {
        const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS } });
        // First builds are refused (tinybvh's trees come); rebuilds from a pose wait for the test.
        const held: { requests: GpuTreeRequest[]; resolve: (result: GpuTreeBatchResult) => void }[] = [];
        const builder: FirstTreeBuilder = {
            prepare: () => Promise.resolve(),
            build: (requests) => {
                if (!requests.some((request) => 'positionBuffer' in request.geometry)) {
                    return { notBuilt: requests.map(({ slot, generation }) => ({ slot, generation, reason: 'refused (test)' })), batches: [], buildingBytes: 0 };
                }
                return { notBuilt: [], batches: [new Promise<GpuTreeBatchResult>((resolve) => held.push({ requests: [...requests], resolve }))], buildingBytes: 0 };
            },
        };
        const placedTrees: SceneTreeEvent[] = [];
        const builds: SceneBuildEvent[] = [];
        const scene = await SceneTrees.create(gpu.device, { refine: true, firstTreeBuilder: builder, topLevel: 'cpu', workers: { worker: 'never' }, nodeFormat: 'f32', onTree: (event) => placedTrees.push(event), onBuild: (event) => builds.push(event) });
        const frame = () => {
            const encoder = gpu.createEncoder();
            scene.update(encoder);
            gpu.submit(encoder);
        };
        const pose = (vertexCount: number) => ({ positionBuffer: gpu.device.createBuffer({ size: vertexCount * 12, usage: 0x80 | 0x4 }), vertexCount });
        const mesh = scene.addMesh(OLD(), { deforming: true });
        scene.addInstance({ mesh, objectToWorld: IDENTITY, instanceIndex: 70 });
        scene.addInstance({ mesh, objectToWorld: RIGHT, instanceIndex: 71 });
        frame();
        await scene.whenRefined();
        frame();
        scene.setPose(mesh, pose(25));
        expect(scene.rebuild(mesh)).toBe(true);
        frame();
        expect(held).toHaveLength(1);
        expect(scene.deformingCounts.driftRebuilds).toBe(1);

        // Reshaped while the rebuild runs.
        scene.replaceMesh(mesh, NEW());
        frame();
        await scene.whenBuilt();
        frame();
        expect(placedTrees.at(-1)).toMatchObject({ mesh, builtBy: 'tinybvh', reshaped: true, triangleCount: 18 });
        expect(shapes(scene)).toEqual(SHOWS_NEW);

        // The old geometry's rebuild comes back: dropped, its outputs freed, the new tree kept.
        const { requests, resolve } = held.shift()!;
        const tree = await buildMeshBvhAsync(OLD(), { maxLeafPrimitives: 1 });
        const members = requests.map(() => ({ triangleLeading: 0 }));
        const { nodes, triangles, parents, meshes } = standInOutputs(gpu.device, [tree], members, 'records', false, 'held rebuild');
        const outputs = new GpuTreeOutputs({ nodes, triangles, parents, meshes, triangleLeaves: 'records', destroy: () => [nodes, triangles, parents].forEach((buffer) => buffer.destroy()) }, 1);
        resolve({ built: [{ slot: requests[0].slot, generation: requests[0].generation, outputs, tree: meshes[0], layout: tree }], refused: [], buildMs: 1, failure: null });
        await settle();
        const placedBefore = placedTrees.length;
        frame();
        frame();
        expect(placedTrees.length).toBe(placedBefore);
        expect(scene.meshStatus(mesh).placement!.triangleCount).toBe(18);
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        expect(scene.memory.gpuBuildOutputs).toBe(0);
        expect(builds.find((event) => event.rebuild && event.phase === 'finished')).toMatchObject({ outcome: 'cancelled', reason: expect.stringMatching(/replaceMesh/) });

        // The new geometry's refit is not stuck behind the dropped rebuild: it rebuilds from its own pose.
        scene.setPose(mesh, pose(16));
        expect(scene.rebuild(mesh)).toBe(true);
        frame();
        expect(held).toHaveLength(1);
        expect(scene.deformingCounts.driftRebuilds).toBe(2);
        scene.dispose();
    });

    it("adopt: the new geometry's GPU tree replaces the old one (adopting its batch when the old tree is all the buffers hold)", async () => {
        const { hploc, scene, frame, load } = await setUp({ gpuTreeOutputs: 'adopt', nodeFormat: 'f32' });
        const { mesh } = await load(OLD());
        hploc.manual = true;
        scene.setHoldRefinements(true);
        scene.replaceMesh(mesh, NEW());
        frame();
        expect(shapes(scene)).toEqual(SHOWS_OLD);
        await hploc.finishNext();
        await scene.whenBuilt();
        frame();
        frame();
        expect(scene.meshStatus(mesh)).toMatchObject({ builtBy: 'gpu', placement: { triangleCount: 18 } });
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        scene.setHoldRefinements(false);
        frame();
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
        expect(shapes(scene)).toEqual(SHOWS_NEW);
        expect(scene.memory.trianglesInUse).toBe(18 * 48);
        scene.dispose();
    });

    for (const mode of ['copy', 'adopt'] as const) {
        it(`${mode}, capped batches: reshaped meshes behind a batch that can't be stored between updates take tinybvh's trees, so whenBuilt needs no update`, async () => {
            const { hploc, scene, frame } = await setUp({ gpuMaxBatchBytes: SMALL_CAP, holdRefinements: true, gpuTreeOutputs: mode, ...(mode === 'adopt' ? { nodeFormat: 'f32' as const } : {}) });
            // Four small meshes, each with an instance 10 apart, every one on its GPU tree.
            const meshes = [0, 1, 2, 3].map((index) => {
                const mesh = scene.addMesh(quad(2, 1));
                scene.addInstance({ mesh, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10 * index, 0, 0, 1], instanceIndex: 80 + index });
                return mesh;
            });
            frame();
            await withinTime(scene.whenBuilt(), 'whenBuilt (load)');
            frame();
            expect(meshes.map((mesh) => scene.meshStatus(mesh).builtBy)).toEqual(['gpu', 'gpu', 'gpu', 'gpu']);
            // Reshaped into meshes too big for the room left (z = 0.5), each a batch of its own.
            meshes.forEach((mesh, index) => scene.replaceMesh(mesh, quad(40 + 4 * index, 1, 0.5)));
            frame();
            // As if that update had recorded storage writes its frame has still to run: growing between updates isn't safe.
            (scene as unknown as { encoderWritesStorage: boolean }).encoderWritesStorage = true;
            await withinTime(scene.whenBuilt(), 'whenBuilt');
            expect((scene as unknown as { outputsWaitingForUpdate: Set<unknown> }).outputsWaitingForUpdate.size).toBe(1);
            expect(scene.counts.waitingForFirstTree).toBe(0);
            // One update places what whenBuilt counted: mesh 0 on its stalled GPU tree, the meshes behind on tinybvh's.
            frame();
            expect(meshes.map((mesh) => scene.meshStatus(mesh).builtBy)).toEqual(['gpu', 'tinybvh', 'tinybvh', 'tinybvh']);
            expect(meshes.map((mesh) => scene.meshStatus(mesh).placement!.triangleCount)).toEqual([0, 1, 2, 3].map((index) => 2 * (40 + 4 * index) ** 2));
            const tracer = createCpuTracer(readScene(scene));
            expect(meshes.map((_, index) => tracer.closest(down(10 * index + 0.3, 0.2))?.t.toFixed(2))).toEqual(['4.50', '4.50', '4.50', '4.50']);
            for (let update = 0; update < 20 && hploc.waitingBatches + scene.counts.tinybvhBuilding > 0; update++) {
                frame();
                await settle(2);
            }
            expect(hploc.violations).toEqual([]);
            scene.dispose();
        });
    }

    it('capped batches: room is set aside for reshaped meshes whose GPU builds are still to come', async () => {
        const { hploc, scene, frame } = await setUp({ gpuMaxBatchBytes: SMALL_CAP, holdRefinements: true });
        const meshes = [0, 1, 2, 3, 4].map((index) => {
            const mesh = scene.addMesh(quad(2, 1));
            scene.addInstance({ mesh, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10 * index, 0, 0, 1], instanceIndex: 80 + index });
            return mesh;
        });
        frame();
        await withinTime(scene.whenBuilt(), 'whenBuilt (load)');
        frame();
        hploc.manual = true;
        const geometries = meshes.map((_, index) => quad(40 + 4 * index, 1, 0.5));
        meshes.forEach((mesh, index) => scene.replaceMesh(mesh, geometries[index]));
        frame();
        await hploc.finishNext();
        // Batch 0 stored between updates (it grew the buffers): room for meshes 1-4's new trees was set aside with it.
        const pendingTriangles = geometries.slice(1).reduce((sum, geometry) => sum + geometry.positions.length / 9, 0);
        expect(scene.memory.reserved).toBeGreaterThanOrEqual(pendingTriangles * 48);
        while (hploc.waitingBatches > 0) await hploc.finishNext();
        await settle();
        frame();
        expect(scene.memory.reserved).toBe(0);
        expect(meshes.map((mesh) => scene.meshStatus(mesh).placement!.triangleCount)).toEqual(geometries.map((_, index) => 2 * (40 + 4 * index) ** 2));
        expect(hploc.violations).toEqual([]);
        scene.dispose();
    });

    it("the GPU top level: no new shape, the instances' records follow the mesh table", async () => {
        const { hploc, scene, frame, load } = await setUp({ topLevel: 'auto' });
        expect(scene.topLevelPath).toBe('gpu');
        const { mesh } = await load(OLD());
        const top = (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        await top.whenIdle();
        frame();
        // Shapes built for a set change (a timed quality check may build one too: not the reshape's doing).
        const setShapes = () => top.counters.shapesBuilt - top.counters.qualityRebuilds;
        const shapes = setShapes();
        const records = () => {
            const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
            return Array.from({ length: top.instanceCount }, (_, record) => {
                const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
                return [words[base + INSTANCE_WORD.instanceIndex], words[base + INSTANCE_WORD.rootNodeOffset], words[base + INSTANCE_WORD.triangleOffset]];
            }).sort((a, b) => a[0] - b[0]);
        };
        const placement = () => [scene.meshStatus(mesh).placement!.nodeOffset, scene.meshStatus(mesh).placement!.triangleOffset];
        expect(records()).toEqual([[70, ...placement()], [71, ...placement()]]);
        hploc.manual = true;
        scene.replaceMesh(mesh, NEW());
        frame();
        await hploc.finishNext();
        await scene.whenRefined();
        frame();
        frame();
        expect(scene.meshStatus(mesh).placement!.triangleCount).toBe(18);
        expect(records()).toEqual([[70, ...placement()], [71, ...placement()]]);
        expect(setShapes()).toBe(shapes);
        scene.dispose();
    });

    it('a mesh merged away into a static group: its instance leaves the group; refuses unknown meshes and empty geometry; reshaped before the first update, a mesh merges with its new geometry', async () => {
        const { scene, frame } = await setUp({ mergeStaticInstances: true });
        const mergedAway = scene.addMesh(OLD());
        const seventy = scene.addInstance({ mesh: mergedAway, objectToWorld: IDENTITY, instanceIndex: 70, static: true });
        // Static, but its mesh has another instance: not merged, so it can be reshaped.
        const shared = scene.addMesh(OLD());
        scene.addInstance({ mesh: shared, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 20, 0, 1], static: true });
        scene.addInstance({ mesh: shared, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 30, 0, 1] });
        const merging = scene.addMesh(OLD());
        scene.addInstance({ mesh: merging, objectToWorld: RIGHT, instanceIndex: 71, static: true });
        scene.replaceMesh(merging, NEW());
        frame();
        await scene.whenRefined();
        frame();
        expect(scene.counts.mergedGroups).toBe(1);
        expect(scene.meshStatus(mergedAway).mergedInto).toBe(0);
        expect(scene.meshStatus(merging).mergedInto).toBe(0);
        // The group holds the old shape under instance 70 and the new one under 71.
        expect(shapes(scene)).toEqual(['70@5.00', '-', '71@4.50', '71@4.50']);
        // Reshaping the merged-away mesh (before 2026-12, a throw): instance 70 leaves the group. Rays see its old shape,
        // merged, until the update that places both the group's tree without it and the mesh's first tree of the new shape.
        scene.replaceMesh(mergedAway, NEW());
        expect(scene.instanceStatus(seventy)).toEqual({ mergedInto: 0, leaving: 'changed' });
        expect(scene.meshStatus(mergedAway).mergedInto).toBeNull();
        frame();
        expect(shapes(scene)).toEqual(['70@5.00', '-', '71@4.50', '71@4.50']);
        await scene.whenRefined();
        frame();
        expect(shapes(scene)).toEqual(['70@4.50', '70@4.50', '71@4.50', '71@4.50']);
        expect(scene.instanceStatus(seventy)).toEqual({ mergedInto: null, leaving: null });
        expect(scene.counts).toMatchObject({ mergedGroups: 1, mergedInstances: 1, unmerged: 1, regroups: 1 });
        expect(() => scene.replaceMesh(99, NEW())).toThrow(/no mesh 99/);
        expect(() => scene.replaceMesh(shared, { positions: new Float32Array(0) })).toThrow(/no triangles/);
        scene.replaceMesh(shared, NEW());
        scene.dispose();
    });
});
