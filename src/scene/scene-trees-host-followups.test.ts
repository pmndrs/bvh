/**
 * Follow-ups from pmndrs/gi's move onto `SceneTrees` (a host with
 * `refine: false`, `f32` nodes, an uncapped build and its own instance table):
 *
 * 1. no node-buffer headroom for tinybvh's swaps when none can come
 *    (`refine: false`);
 * 2. the GPU top level's counters, read through `SceneTrees.topLevelCounters`;
 * 3. an update whose placement fails (or that reports a failed tinybvh build)
 *    still runs the rest on the trees that are placed (moves, removals, poses,
 *    the top level) before it throws;
 * 4. a reshaped mesh's new box reaches top-level shape builds at once, as the
 *    union with the box of the tree rays still see.
 *
 * Node, the fake GPU and the stand-ins, as the other scene-trees tests.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { FakeHploc, settle } from '../../tests/support/fake-hploc.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../gpu-layout.ts';
import { createCpuTracer } from '../trace/cpu-traversal.ts';
import type { MeshGeometry } from '../trace/mesh-bvh.ts';
import { tessellatedQuad } from '../trace/oracle-fixtures.ts';
import type { TraceRay } from '../trace/rays.ts';
import type { TraceSceneData } from '../trace/scene-assembly.ts';
import { TOP_LEVEL_MESH_ABSENT, type GpuTopLevel } from '../trace/top-level-gpu.ts';
import type { TopLevelBvh } from '../trace/top-level.ts';
import { GpuFirstTrees } from './gpu-first-trees.ts';
import { SceneTrees, type SceneTreesOptions, type SceneTrianglesWrittenEvent } from './scene-trees.ts';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const at = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];

afterEach(() => {
    vi.restoreAllMocks();
});

/** The quad lifted by `dz`. */
function quad(cells: number, half: number, dz = 0): MeshGeometry {
    const geometry = tessellatedQuad(cells, half);
    for (let index = 2; index < geometry.positions.length; index += 3) geometry.positions[index] += dz;
    return geometry;
}

/** A scene with the stand-in H-PLOC as its GPU builder (its batches held while `hploc.manual`). */
async function setUp(options: Partial<SceneTreesOptions> = {}, limits: Partial<GPUSupportedLimits> = {}) {
    const gpu: FakeGpu = createFakeGpu(limits, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
    const hploc = new FakeHploc(gpu.device);
    const scene = await SceneTrees.create(gpu.device, {
        workers: { worker: 'never' },
        gpuMaxBatchBytes: Infinity,
        mergeStaticInstances: false,
        nodeFormat: 'f32',
        ...options,
        firstTreeBuilder: options.gpuFirstTrees === false ? undefined : new GpuFirstTrees(gpu.device, { hploc }),
    });
    const frame = () => {
        const encoder = gpu.createEncoder();
        try {
            return scene.update(encoder);
        } finally {
            gpu.submit(encoder);
        }
    };
    return { gpu, hploc, scene, frame };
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

function down(x: number, y: number): TraceRay {
    return { origin: [x, y, 5], direction: [0, 0, -1], tMin: 0, tMax: 100 };
}

function gpuTopLevelOf(scene: SceneTrees): GpuTopLevel {
    return (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
}

/** The GPU top level's record of `instanceIndex`, as the fake GPU's gather stand-in wrote it. */
function recordOf(scene: SceneTrees, instanceIndex: number): Uint32Array {
    const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
    for (let record = 0; record < gpuTopLevelOf(scene).instanceCount; record++) {
        const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
        if (words[base + INSTANCE_WORD.instanceIndex] === instanceIndex) return words.slice(base, base + INSTANCE_RECORD_WORDS);
    }
    throw new Error(`no record for instance ${instanceIndex}`);
}

describe('SceneTrees: node headroom only where tinybvh swaps in', () => {
    for (const refine of [false, true]) {
        it(`refine: ${refine}: a GPU load's node buffer ${refine ? 'keeps an eighth more for the swaps' : 'is exactly its trees'}`, async () => {
            const { scene, frame } = await setUp({ refine, holdRefinements: refine });
            // 7,200 triangles: the stand-in's trees have 14,399 nodes, past the doubling of the buffer's first 1,024.
            const mesh = scene.addMesh(quad(60, 1));
            scene.addInstance({ mesh, objectToWorld: IDENTITY });
            frame();
            await scene.whenBuilt();
            frame();
            expect(scene.meshStatus(mesh).builtBy).toBe('gpu');
            const { nodes, nodesInUse } = scene.memory;
            if (refine) {
                expect(nodes / nodesInUse).toBeCloseTo(1.125, 2);
            } else {
                expect(nodes).toBe(nodesInUse);
            }
            scene.dispose();
        });
    }
});

describe('SceneTrees.topLevelCounters', () => {
    it("reads the GPU top level's counters and latest relative cost (a copy); null on the CPU top level", async () => {
        vi.spyOn(performance, 'now').mockReturnValue(1000);
        const { scene, frame } = await setUp({ diagnostics: true });
        const mesh = scene.addMesh(quad(4, 1));
        const instance = scene.addInstance({ mesh, objectToWorld: IDENTITY });
        scene.addInstance({ mesh, objectToWorld: at(3) });
        expect(scene.topLevelCounters).toMatchObject({ shapesBuilt: 0, refits: 0 });
        frame();
        await scene.whenBuilt();
        frame();
        scene.setTransform(instance, at(-3));
        frame();
        const counters = scene.topLevelCounters!;
        expect(Object.keys(counters).sort()).toEqual(['lastBuildMs', 'lastSnapshotMs', 'latestRelativeCost', 'qualityChecks', 'qualityRebuilds', 'refitGaveUp', 'refitRepairs', 'refits', 'shapesBuilt'].sort());
        expect(counters.shapesBuilt).toBe(1);
        expect(counters.refits).toBeGreaterThanOrEqual(2);
        expect(counters).toMatchObject({ ...gpuTopLevelOf(scene).counters, latestRelativeCost: gpuTopLevelOf(scene).latestRelativeCost });
        // A copy: changing it changes nothing.
        (counters as { shapesBuilt: number }).shapesBuilt = 99;
        expect(scene.topLevelCounters!.shapesBuilt).toBe(1);
        scene.dispose();

        const cpu = await setUp({ topLevel: 'cpu' });
        expect(cpu.scene.topLevelCounters).toBeNull();
        cpu.scene.dispose();
    });
});

describe('SceneTrees: an update whose placement fails still runs the rest', () => {
    /** A scene with a small mesh (an instance), a spare mesh and a deforming one (an instance), all placed; then a big mesh whose triangles pass the device limit. */
    async function stuck() {
        // Triangles can't pass 200 KB: the big mesh needs 240 KB of them.
        const written: SceneTrianglesWrittenEvent[] = [];
        const setup = await setUp({ gpuFirstTrees: false, onTrianglesWritten: (event) => written.push({ ...event, written: [...event.written] }) }, { maxStorageBufferBindingSize: 200 * 1024 });
        const { scene, frame } = setup;
        const small = scene.addMesh(quad(4, 1));
        const moving = scene.addInstance({ mesh: small, objectToWorld: IDENTITY, instanceIndex: 1 });
        const spare = scene.addMesh(quad(2, 1));
        const clothGeometry = quad(3, 1);
        const cloth = scene.addMesh(clothGeometry, { deforming: true });
        scene.addInstance({ mesh: cloth, objectToWorld: at(10), instanceIndex: 2 });
        frame();
        await scene.whenRefined();
        frame();
        const big = scene.addMesh(tessellatedQuad(50, 1));
        scene.addInstance({ mesh: big, objectToWorld: at(20), instanceIndex: 3 });
        frame();
        await scene.whenRefined();
        written.length = 0;
        return { ...setup, small, moving, spare, cloth, clothGeometry, big, written };
    }

    it('a placement past a device limit: moves are gathered, a removed mesh leaves the mesh table, a CPU pose is written and named, then it throws (every update, the trees kept queued)', async () => {
        const { scene, frame, moving, spare, cloth, clothGeometry, big, written } = await stuck();
        const storages = { nodes: scene.buffers.nodes, triangles: scene.buffers.triangles };
        scene.setTransform(moving, at(-3));
        scene.removeMesh(spare);
        scene.setPoseCpu(cloth, clothGeometry.positions.map((value, index) => (index % 3 === 2 ? value + 1 : value)));
        expect(frame).toThrow(/trace triangles buffer needs maxStorageBufferBindingSize/);
        // The move reached the record (world-to-object translation x = +3).
        expect(new Float32Array(recordOf(scene, 1).buffer)[3]).toBe(3);
        // The removed mesh's entry is gone from the mesh table on the GPU: no record enters its freed range.
        const table = new Uint32Array(((gpuTopLevelOf(scene) as unknown as { meshTable: FakeBuffer }).meshTable).bytes.buffer);
        expect(table[spare * 8 + 3]).toBe(TOP_LEVEL_MESH_ABSENT);
        // The CPU pose was written into the cloth's tree, and named for the app's triangle flags.
        expect(scene.deformingCounts.cpuPoses).toBe(1);
        expect(written.flatMap((event) => event.written)).toEqual([expect.objectContaining({ mesh: cloth, reason: 'pose' })]);
        // Nothing of the failed placement: the node and triangle buffers did not grow, and the big mesh still waits.
        expect({ nodes: scene.buffers.nodes, triangles: scene.buffers.triangles }).toEqual(storages);
        expect(scene.meshStatus(big).builtBy).toBeNull();
        // The next update throws again (and runs the rest again).
        scene.setTransform(moving, at(-5));
        expect(frame).toThrow(/trace triangles buffer needs maxStorageBufferBindingSize/);
        expect(new Float32Array(recordOf(scene, 1).buffer)[3]).toBe(5);
        scene.dispose();
    });

    it('a failed tinybvh build: thrown at the end of the update, after the move it brought is gathered', async () => {
        const { scene, frame, moving } = await stuck();
        (scene as unknown as { buildFailure: Error | null }).buildFailure = new Error('a build failed');
        scene.setTransform(moving, at(-4));
        // The placement fails too: the build failure, reported first, is the one thrown.
        expect(frame).toThrow(/a build failed/);
        expect(new Float32Array(recordOf(scene, 1).buffer)[3]).toBe(4);
        expect(frame).toThrow(/maxStorageBufferBindingSize/);
        scene.dispose();
    });
});

describe('SceneTrees.replaceMesh and top-level shapes', () => {
    it("a shape built while the old tree is traced takes the union of the old and new boxes; the refit's box stays the placed tree's", async () => {
        // A still clock: no timed quality check rebuilds the shape behind the test's back.
        vi.spyOn(performance, 'now').mockReturnValue(1000);
        const { scene, frame, hploc } = await setUp({ holdRefinements: true });
        const mesh = scene.addMesh(quad(4, 1));
        scene.addInstance({ mesh, objectToWorld: IDENTITY, instanceIndex: 70 });
        scene.addInstance({ mesh, objectToWorld: at(10), instanceIndex: 71 });
        frame();
        await scene.whenBuilt();
        frame();
        const top = gpuTopLevelOf(scene);
        const shapeBox = () => Array.from((top as unknown as { meshBounds: Float32Array }).meshBounds.subarray(mesh * 6, mesh * 6 + 6));
        const refitBox = () => {
            const floats = new Float32Array((top as unknown as { meshMirror: Uint32Array }).meshMirror.buffer, mesh * 32, 8);
            return [floats[0], floats[1], floats[2], floats[4], floats[5], floats[6]];
        };
        expect(shapeBox()).toEqual([-1, -1, 0, 1, 1, 0]);

        // Wider and higher: [-4, 4]^2 at z = 0.5.
        hploc.manual = true;
        scene.replaceMesh(mesh, quad(3, 4, 0.5));
        expect(shapeBox()).toEqual([-4, -4, 0, 4, 4, 0.5]);
        expect(refitBox()).toEqual([-1, -1, 0, 1, 1, 0]);
        // A shape built now (a new instance asks for one) holds the union for every instance of the mesh.
        scene.addInstance({ mesh, objectToWorld: at(20), instanceIndex: 72 });
        frame();
        await top.whenIdle();
        frame();
        expect(top.instanceCount).toBe(3);
        expect(createCpuTracer(readScene(scene)).closest(down(20, 0.1))?.t).toBeCloseTo(5, 5);

        // The new tree lands: the walk finds it under that shape (the fake GPU runs no refit, so the shape's boxes must cover it).
        await hploc.finishNext();
        frame();
        expect(scene.meshStatus(mesh).placement!.triangleCount).toBe(18);
        expect(refitBox()).toEqual([-4, -4, 0.5, 4, 4, 0.5]);
        expect(shapeBox()).toEqual([-4, -4, 0.5, 4, 4, 0.5]);
        const tracer = createCpuTracer(readScene(scene));
        for (const [x, instanceIndex] of [[3, 70], [13, 71], [23, 72]]) {
            expect(tracer.closest(down(x, 0.1))).toMatchObject({ instanceIndex });
            expect(tracer.closest(down(x, 0.1))!.t).toBeCloseTo(4.5, 5);
        }
        await settle();
        scene.dispose();
    });
});
