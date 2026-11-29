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
import { FakeHploc, settle } from '../../tests/support/fake-hploc.ts';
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
import { GpuFirstTrees } from './gpu-first-trees.ts';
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

    it("a deforming mesh: the refit and CPU poses take the new geometry once its tree is placed; the old tree keeps its last pose until then", async () => {
        const { hploc, scene, frame, load, gpu, passes } = await setUp();
        const { mesh } = await load(OLD(), { deforming: true });
        const refits = () => (scene as unknown as { deforming: { meshes: Map<number, { triangleCount: number; placement: object | null }> } }).deforming.meshes.get(mesh)!;
        expect(refits()).toMatchObject({ triangleCount: 32 });
        expect(() => scene.replaceMesh(mesh, NEW(), { deforming: false })).toThrow(/deforming/);
        const rock = scene.addMesh(OLD());
        expect(() => scene.replaceMesh(rock, NEW(), { deforming: true })).toThrow(/not deforming/);

        // The GPU batch waits, so tinybvh's tree (with the layout a CPU pose needs) is the new geometry's first.
        hploc.manual = true;
        scene.replaceMesh(mesh, NEW(), { deforming: { bounds: [-5, -5, -5, 5, 5, 5] } });
        // Poses from now on are the new geometry's: 16 vertices, not 25.
        expect(() => scene.setPoseCpu(mesh, OLD().positions)).toThrow(/16 vertices/);
        const posed = NEW().positions.map((value, at) => (at % 3 === 2 ? value + 1 : value));
        scene.setPoseCpu(mesh, posed);
        const gpuPose = { positionBuffer: gpu.device.createBuffer({ size: 16 * 12, usage: 0x80 | 0x4 }), vertexCount: 16 };
        frame();
        // The refit is the new geometry's, with no tree yet: the old tree is left as it was, and the pose waits.
        expect(refits()).toMatchObject({ triangleCount: 18, placement: null });
        expect(scene.deformingCounts.cpuPoses).toBe(0);
        expect(shapes(scene)).toEqual(SHOWS_OLD);

        // Placed: the new tree, with the waiting CPU pose written in the same update (z = 1.5: t = 3.5).
        await settle();
        frame();
        expect(scene.meshStatus(mesh).builtBy).toBe('tinybvh');
        expect(scene.deformingCounts.cpuPoses).toBe(1);
        expect(refits().placement).not.toBeNull();
        expect(shapes(scene)).toEqual(['70@3.50', '70@3.50', '71@3.50', '71@3.50']);
        // A GPU pose refits the new tree.
        scene.setPose(mesh, gpuPose);
        passes.length = 0;
        frame();
        expect(passes).toContain('meshRefitTriangles');
        await hploc.finishNext();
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

    it('refuses a mesh merged away into a static group, unknown meshes and empty geometry; reshaped before the first update, a mesh merges with its new geometry', async () => {
        const { scene, frame } = await setUp({ mergeStaticInstances: true });
        const mergedAway = scene.addMesh(OLD());
        scene.addInstance({ mesh: mergedAway, objectToWorld: IDENTITY, instanceIndex: 70, static: true });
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
        expect(() => scene.replaceMesh(mergedAway, NEW())).toThrow(/merged away/);
        expect(() => scene.replaceMesh(99, NEW())).toThrow(/no mesh 99/);
        expect(() => scene.replaceMesh(shared, { positions: new Float32Array(0) })).toThrow(/no triangles/);
        scene.replaceMesh(shared, NEW());
        scene.dispose();
    });
});
