/**
 * Merged static instances leaving their groups (moved, hidden, re-masked,
 * re-materialed, reshaped or removed) instead of throwing. Rays must see a
 * leaving instance where it merged, through its group's placed tree, until
 * one update switches: that update places the group's tree without it (and,
 * if its mesh was merged away, the mesh's own tree is in by then), and traces
 * the instance on its own, as it is now. Never twice, never missing.
 *
 * Node and the fake GPU: tinybvh trees only, from a pool whose builds the
 * tests hold, so they choose which tree arrives first. The CPU top level is
 * rebuilt whole at each change, so its walk checks the frames; the GPU top
 * level's gather runs as its CPU stand-in (no refit), so its records are
 * checked word by word instead (the GPU pages walk it).
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu, type FakeBuffer, type FakeGpu } from '../../tests/support/fake-gpu.ts';
import { HeldPool } from '../../tests/support/held-pool.ts';
import { tracedOnce } from '../../tests/support/record-check.ts';
import { HOST_INSTANCE_SOURCE_STAND_IN, HostInstanceTable } from '../../tests/support/host-instance-table.ts';
import { SCENE_KERNELS } from '../../tests/support/scene-stand-ins.ts';
import { gatherMergedRecordsStandIn, gatherStandIn } from '../../tests/support/top-level-gather.ts';
import { INSTANCE_FLAG, INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS, type NodeFormat, type TriangleLeaves } from '../gpu-layout.ts';
import { buildLbvhOnCpu } from '../lbvh-cpu.ts';
import { createCpuTracer, type CpuHit } from '../trace/cpu-traversal.ts';
import { buildMeshBvhAsync } from '../trace/mesh-bvh-build.ts';
import type { MeshGeometry } from '../trace/mesh-bvh.ts';
import { createRandom, randomAffine, randomRays, randomTriangleSoup, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import type { TraceRay } from '../trace/rays.ts';
import { assembleTraceScene, type TraceSceneData } from '../trace/scene-assembly.ts';
import { MERGED_INSTANCE_INDEX } from '../trace/static-merge.ts';
import { buildTopLevel, type Mat4, type TopLevelBvh } from '../trace/top-level.ts';
import type { GpuTopLevel } from '../trace/top-level-gpu.ts';
import { SceneTrees, type SceneTreesOptions, type SceneTreesUpdateOptions } from './scene-trees.ts';

afterEach(() => {
    vi.restoreAllMocks();
});

const GEOMETRIES: readonly MeshGeometry[] = (() => {
    const random = createRandom(61);
    return [tessellatedQuad(4, 1), randomTriangleSoup(random, 50, 1, 0.3), tessellatedQuad(3, 0.7), randomTriangleSoup(random, 40, 0.8, 0.25), tessellatedQuad(5, 0.9)];
})();
const TREES = Promise.all(GEOMETRIES.map((geometry) => buildMeshBvhAsync(geometry)));


interface SceneInstance {
    readonly meshSlot: number;
    readonly instanceIndex: number;
    readonly objectToWorld: Mat4;
    readonly visible?: boolean;
    readonly mask?: number;
    readonly material?: number;
}

/** Meshes 0-3 have one static instance each (they merge into one group); mesh 4 a dynamic one. */
function startingInstances(): SceneInstance[] {
    const random = createRandom(9);
    return GEOMETRIES.map((_, mesh) => ({ meshSlot: mesh, instanceIndex: 400 + mesh, objectToWorld: randomAffine(random, { extent: 4, mirror: mesh === 1 }), material: mesh === 2 ? 5 : undefined }));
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
const RAYS = randomRays(createRandom(4), 1500, [-6, -6, -6, 6, 6, 6], 1);

/**
 * Rays whose closest hit (instance, triangle, side, material; t to rounding,
 * near-ties excepted) or any-hit differ from the scene assembled on the CPU
 * with these instances, every one instanced. An instance seen twice (merged
 * and on its own) or not at all shows up here.
 */
async function disagreements(scene: SceneTrees, instances: readonly SceneInstance[], rays: readonly TraceRay[] = RAYS): Promise<string[]> {
    const reference = assembleTraceScene(
        await TREES,
        instances.map((instance) => ({ ...instance, meshIndex: instance.meshSlot })),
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
    problems.push(...tracedOnce(scene, instances.filter((instance) => instance.visible !== false).map((instance) => instance.instanceIndex)));
    return problems;
}

/**
 * An addInstance scene with the starting instances added and their trees placed (one group, members 0-3). `fresh`:
 * each mesh gets arrays of its own (copies of GEOMETRIES, returned as `geometries`), which a test may overwrite.
 */
async function ownScene(options: Partial<SceneTreesOptions> = {}, flagged = false, fresh = false) {
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherStandIn } });
    const pool = new HeldPool();
    const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: pool, topLevel: 'cpu', weld: false, ...options });
    // `flagged`: every other triangle carries the filter flag (the hits, with no filter, are the same).
    const geometries = GEOMETRIES.map((geometry) => (flagged ? withFlags(geometry) : fresh ? copyOf(geometry) : geometry));
    const meshes = geometries.map((geometry) => scene.addMesh(geometry));
    const instances = startingInstances();
    const handles = instances.map((instance) => scene.addInstance({ ...instance, mesh: meshes[instance.meshSlot], static: instance.meshSlot < 4 }));
    const frame = (options?: SceneTreesUpdateOptions) => {
        const encoder = gpu.createEncoder();
        scene.update(encoder, options);
        gpu.submit(encoder);
    };
    frame();
    await scene.whenBuilt();
    frame();
    expect(scene.counts).toMatchObject({ mergedGroups: 1, mergedInstances: 4 });
    expect(await disagreements(scene, instances)).toEqual([]);
    return { gpu, pool, scene, meshes, instances, handles, frame, geometries };
}

const isGroupGeometry = (geometry: MeshGeometry) => !GEOMETRIES.includes(geometry);
/** The geometry in arrays of its own. */
const copyOf = (geometry: MeshGeometry): MeshGeometry => ({ positions: geometry.positions.slice(), indices: geometry.indices?.slice() ?? null });
/** The caller reuses a merged-away mesh's arrays: garbage positions, every index 0 (in range, so a build from them runs). */
function overwrite(geometry: MeshGeometry): void {
    geometry.positions.fill(1234.5);
    geometry.indices?.fill(0);
}
/** The geometry a mesh keeps while its builds wait (a merged-away mesh's, until its instance leaves). */
const keptGeometry = (scene: SceneTrees, mesh: number) => (scene as unknown as { meshes: Map<number, { geometry: MeshGeometry | null }> }).meshes.get(mesh)!.geometry;
/** The geometry with the filter flag on every other triangle (fresh arrays). */
function withFlags(geometry: MeshGeometry): MeshGeometry {
    const triangles = (geometry.indices?.length ?? geometry.positions.length / 3) / 3;
    return { positions: geometry.positions.slice(), indices: geometry.indices?.slice() ?? null, triangleFlags: Uint32Array.from({ length: triangles }, (_, triangle) => triangle % 2) };
}
/** A waiter that needs no update: it has resolved once the pool has answered every build (one that needs an update nobody makes would not). */
async function resolvesWithoutUpdate(pool: HeldPool, waiter: Promise<void>): Promise<void> {
    let resolved = false;
    void waiter.then(() => {
        resolved = true;
    });
    await pool.answered();
    expect(resolved).toBe(true);
}
const moveOf = (seed: number): Mat4 => randomAffine(createRandom(seed), { extent: 4 });

describe('merged static instances leave their groups', () => {
    it('switches a reshaped mesh and its group in the edit update with both trees supplied', async () => {
        const { scene, instances, handles, frame } = await ownScene();
        scene.replaceMesh(3, GEOMETRIES[1]);
        scene.placeTree(3, buildLbvhOnCpu(GEOMETRIES[1]));
        scene.removeInstance(handles[2]);
        frame({ buildRegroup: (geometry) => buildLbvhOnCpu(geometry) });
        expect(scene.groupStatus(0).sourceInstances).toEqual([400, 401]);
        expect(scene.groupStatus(0).builtBy).toBe('app');
        expect(scene.meshStatus(3).builtBy).toBe('app');
        expect(await disagreements(scene, [instances[0], instances[1], { ...instances[3], meshSlot: 1 }, instances[4]])).toEqual([]);
        scene.dispose();
    });

    it('uses an app tree in the removal update without overwriting its records', async () => {
        const { scene, handles, frame, instances } = await ownScene();
        const builds: { tree: ReturnType<typeof buildLbvhOnCpu>; records: ArrayBuffer }[] = [];
        scene.removeInstance(handles[0]);
        frame({
            buildRegroup(geometry, group) {
                expect(group).toBe(0);
                const tree = buildLbvhOnCpu(geometry);
                builds.push({ tree, records: tree.triangles.slice(0) });
                return tree;
            },
        });
        expect(builds).toHaveLength(1);
        expect(scene.groupStatus(0).builtBy).toBe('app');
        expect(scene.counts.regroups).toBe(1);
        expect(await disagreements(scene, instances.slice(1))).toEqual([]);
        expect(new Uint8Array(builds[0].tree.triangles)).toEqual(new Uint8Array(builds[0].records));
        scene.dispose();
    });

    it('holds the supplied version until the leaving mesh is ready', async () => {
        const { scene, handles, frame, pool, instances } = await ownScene();
        pool.holds = (geometry) => geometry === GEOMETRIES[0];
        scene.setTransform(handles[0], moveOf(70));
        frame({ buildRegroup: (geometry) => buildLbvhOnCpu(geometry) });
        await pool.answered();
        expect(pool.waiting).toBe(1);
        expect(scene.counts.regroups).toBe(0);
        expect(await disagreements(scene, instances)).toEqual([]);
        pool.release();
        await scene.whenBuilt();
        frame();
        expect(scene.groupStatus(0).builtBy).toBe('app');
        expect(await disagreements(scene, [{ ...instances[0], objectToWorld: moveOf(70) }, ...instances.slice(1)])).toEqual([]);
        scene.dispose();
    });

    it('keeps version order when another member leaves during a worker build', async () => {
        const { scene, handles, frame, instances, pool } = await ownScene();
        pool.holds = isGroupGeometry;
        scene.removeInstance(handles[0]);
        frame();
        await pool.answered();
        expect(pool.waiting).toBe(1);
        scene.removeInstance(handles[1]);
        const buildRegroup = vi.fn((geometry: MeshGeometry) => buildLbvhOnCpu(geometry));
        frame({ buildRegroup });
        expect(buildRegroup).not.toHaveBeenCalled();
        expect(await disagreements(scene, instances)).toEqual([]);
        pool.release();
        await scene.whenBuilt();
        frame({ buildRegroup });
        frame({ buildRegroup });
        expect(buildRegroup).toHaveBeenCalledTimes(1);
        expect(scene.groupStatus(0).builtBy).toBe('app');
        expect(scene.groupStatus(0).sourceInstances).toEqual([402, 403]);
        expect(await disagreements(scene, instances.slice(2))).toEqual([]);
        scene.dispose();
    });

    it.each(['decline', 'depth', 'count', 'throw', 'indexed'])('falls back to normal regroup builds (%s)', async (reason) => {
        const warn = vi.fn();
        const { scene, handles, frame, instances } = await ownScene({ warn, triangleLeaves: reason === 'indexed' ? 'indexed' : 'records' });
        scene.removeInstance(handles[0]);
        const buildRegroup = vi.fn((geometry: MeshGeometry) => {
            if (reason === 'decline') return null;
            if (reason === 'throw') throw new Error('builder unavailable');
            const tree = buildLbvhOnCpu(geometry);
            return reason === 'depth' ? { ...tree, maxDepth: 999 } : { ...tree, triangleCount: 1 };
        });
        frame({ buildRegroup });
        expect(buildRegroup).toHaveBeenCalledTimes(reason === 'indexed' ? 0 : 1);
        expect(warn).toHaveBeenCalledTimes(reason === 'indexed' || reason === 'decline' ? 0 : 1);
        expect(scene.counts.regroups).toBe(0);
        await scene.whenBuilt();
        frame();
        expect(scene.counts.regroups).toBe(1);
        expect(await disagreements(scene, instances.slice(1))).toEqual([]);
        scene.dispose();
    });

    const variants: { name: string; nodeFormat: NodeFormat; triangleLeaves: TriangleLeaves }[] = [
        { name: 'f32 nodes, records', nodeFormat: 'f32', triangleLeaves: 'records' },
        { name: 'quantized nodes, records', nodeFormat: 'quantized', triangleLeaves: 'records' },
        { name: 'quantized nodes, indexed', nodeFormat: 'quantized', triangleLeaves: 'indexed' },
    ];
    for (const variant of variants) {
        it(`a moved one (${variant.name}): seen where it merged until the update that has both the group's tree without it and its mesh's own, then where it moved`, async () => {
            const { pool, scene, instances, handles, frame } = await ownScene({ nodeFormat: variant.nodeFormat, triangleLeaves: variant.triangleLeaves });
            const moved = instances.map((instance, index) => (index === 0 ? { ...instance, objectToWorld: moveOf(70) } : instance));
            // Its mesh's own tree (it had none: merged away) is held, so the group's new tree comes first.
            pool.holds = (geometry) => geometry === GEOMETRIES[0];
            scene.setTransform(handles[0], moved[0].objectToWorld);
            expect(scene.instanceStatus(handles[0])).toEqual({ mergedInto: 0, leaving: 'changed' });
            frame();
            expect(await disagreements(scene, instances)).toEqual([]);
            await pool.answered();
            expect(pool.waiting).toBe(1);
            // The group's tree without it has arrived; its mesh's tree is still coming: the group's tree waits.
            frame();
            expect(scene.counts.regroups).toBe(0);
            expect(scene.instanceStatus(handles[0]).leaving).toBe('changed');
            expect(await disagreements(scene, instances)).toEqual([]);
            pool.release();
            await scene.whenBuilt();
            frame();
            // One update switches both: the instance on its own, where it moved; the group without it.
            expect(scene.instanceStatus(handles[0])).toEqual({ mergedInto: null, leaving: null });
            expect(scene.counts).toMatchObject({ mergedGroups: 1, mergedInstances: 3, unmerged: 1, regroups: 1 });
            expect(scene.groupStatus(0).sourceInstances).toEqual([401, 402, 403]);
            expect(await disagreements(scene, moved)).toEqual([]);
            // From now on it is an ordinary instance: it moves at the next update.
            const again = moved.map((instance, index) => (index === 0 ? { ...instance, objectToWorld: moveOf(71) } : instance));
            scene.setTransform(handles[0], again[0].objectToWorld);
            frame();
            expect(await disagreements(scene, again)).toEqual([]);
            scene.dispose();
        });
    }

    it("the other order: its mesh's tree first (unused while it is merged), then the group's tree, and the switch", async () => {
        const { pool, scene, instances, handles, frame } = await ownScene();
        const moved = instances.map((instance, index) => (index === 1 ? { ...instance, objectToWorld: moveOf(72) } : instance));
        pool.holds = isGroupGeometry;
        scene.setTransform(handles[1], moved[1].objectToWorld);
        frame();
        await pool.answered();
        frame();
        expect(scene.meshStatus(1).builtBy).toBe('tinybvh');
        // Its mesh has a tree now, but rays still see it only where it merged.
        expect(await disagreements(scene, instances)).toEqual([]);
        pool.release();
        await scene.whenBuilt();
        frame();
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it('removed, hidden, re-masked and re-materialed ones: each leaves at its group switch, removed ones gone and their handles free from then on', async () => {
        const { pool, scene, instances, handles, frame } = await ownScene();
        // Every member leaves, so the group gets no new version: it goes once the changed ones' own meshes have trees.
        pool.holds = (geometry) => geometry === GEOMETRIES[2];
        scene.removeInstance(handles[0]);
        scene.setInstance(handles[1], { visible: false });
        scene.setInstance(handles[2], { material: 11 });
        scene.setInstance(handles[3], { mask: 0x0f });
        expect(scene.instanceStatus(handles[1]).leaving).toBe('changed');
        expect(scene.instanceStatus(handles[0]).leaving).toBe('removed');
        frame();
        await pool.answered();
        frame();
        // Still merged (mesh 2's tree is held): rays see all four as they merged, the removed one too.
        expect(scene.counts.mergedGroups).toBe(1);
        expect(await disagreements(scene, instances)).toEqual([]);
        pool.release();
        await scene.whenBuilt();
        frame();
        // Every member left: the group goes, in the update that traces them on their own.
        expect(scene.counts).toMatchObject({ mergedGroups: 0, mergedInstances: 0, unmerged: 4 });
        const now = [{ ...instances[2], material: 11 }, { ...instances[3], mask: 0x0f }, instances[4]];
        expect(await disagreements(scene, now)).toEqual([]);
        // Re-masked: the ray masks see it as an ordinary instance of mask 0x0f.
        const masked = RAYS.slice(0, 300).map((ray) => ({ ...ray, mask: 0xf0 }));
        expect(await disagreements(scene, now, masked)).toEqual([]);
        // The removed one's mesh (merged away) keeps no tree and starts no build: the waiters need no other update.
        expect(scene.meshStatus(0)).toMatchObject({ mergedInto: null, builtBy: null });
        await resolvesWithoutUpdate(pool, scene.whenRefined());
        await resolvesWithoutUpdate(pool, scene.whenBuilt());
        // The removed one's handle is free again; its mesh builds when an instance uses it again.
        expect(scene.addInstance({ mesh: 4, objectToWorld: moveOf(73) })).toBe(handles[0]);
        const again = { ...instances[0], objectToWorld: moveOf(78) };
        scene.addInstance({ mesh: 0, objectToWorld: again.objectToWorld, instanceIndex: again.instanceIndex });
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.meshStatus(0).builtBy).toBe('tinybvh');
        scene.dispose();
    });

    it('a stream of changes never starves a group: leaves asked while a version builds go into the next one', async () => {
        const { pool, scene, instances, handles, frame } = await ownScene();
        pool.holds = isGroupGeometry;
        const first = instances.map((instance, index) => (index === 0 ? { ...instance, objectToWorld: moveOf(74) } : instance));
        scene.setTransform(handles[0], first[0].objectToWorld);
        frame();
        // While the version without instance 0 builds, instance 2 moves: it waits for the next version.
        const second = first.map((instance, index) => (index === 2 ? { ...instance, objectToWorld: moveOf(75) } : instance));
        scene.setTransform(handles[2], second[2].objectToWorld);
        frame();
        expect(pool.waiting).toBe(1);
        pool.release();
        // whenBuilt waits for the version building, not for the next (it starts at the update that places this one).
        await scene.whenBuilt();
        frame();
        // Instance 0 has left; instance 2 is still seen where it merged, its group's next version started in that same update.
        expect(scene.counts).toMatchObject({ regroups: 1, unmerged: 1 });
        expect(scene.instanceStatus(handles[2]).leaving).toBe('changed');
        expect(await disagreements(scene, [...first.slice(0, 2), instances[2], ...first.slice(3)])).toEqual([]);
        // So whenBuilt needs no other update to see it through.
        await scene.whenBuilt();
        frame();
        expect(scene.counts).toMatchObject({ regroups: 2, unmerged: 2, mergedInstances: 2 });
        expect(await disagreements(scene, second)).toEqual([]);
        scene.dispose();
    });

    it('a reshaped merged-away mesh: its instance leaves, and is seen with its new shape from the switch', async () => {
        const { scene, instances, frame } = await ownScene();
        scene.replaceMesh(3, GEOMETRIES[1]);
        frame();
        expect(await disagreements(scene, instances)).toEqual([]);
        await scene.whenBuilt();
        frame();
        // Mesh 3 now holds mesh 1's geometry: instance 3 traces it.
        expect(await disagreements(scene, instances.map((instance, index) => (index === 3 ? { ...instance, meshSlot: 1 } : instance)))).toEqual([]);
        scene.dispose();
    });

    it('an indexed scene that welds, with triangle flags, under a pool that moves its inputs: a regroup and a combination slice arrays that never moved', async () => {
        const { scene, instances, handles, frame } = await ownScene({ triangleLeaves: 'indexed', weld: true }, true);
        const moved = instances.map((instance, index) => (index === 1 ? { ...instance, objectToWorld: moveOf(84) } : instance));
        scene.setTransform(handles[1], moved[1].objectToWorld);
        expect(() => frame()).not.toThrow();
        await scene.whenBuilt();
        frame();
        expect(scene.counts).toMatchObject({ regroups: 1, unmerged: 1 });
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it("a regroup that fails to start: the rest of the update still runs (placements, the top level), the failure is thrown at its end, and the next update starts it", async () => {
        const { scene, instances, handles, frame } = await ownScene();
        const moved = instances.map((instance, index) => (index === 2 ? { ...instance, objectToWorld: moveOf(85) } : instance));
        scene.setTransform(handles[2], moved[2].objectToWorld);
        // A new instance of the dynamic mesh in the same update: its record must reach the top level although the regroup fails.
        const extra = { ...instances[4], instanceIndex: 499, objectToWorld: moveOf(86) };
        scene.addInstance({ mesh: 4, objectToWorld: extra.objectToWorld, instanceIndex: 499 });
        const start = vi.spyOn(scene as unknown as { newGroupVersion: (...args: unknown[]) => void }, 'newGroupVersion').mockImplementationOnce(() => {
            throw new Error('the regroup failed to start');
        });
        expect(() => frame()).toThrow(/the regroup failed to start/);
        expect(scene.instanceStatus(handles[2]).leaving).toBe('changed');
        expect(await disagreements(scene, [...instances, extra])).toEqual([]);
        start.mockRestore();
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.counts).toMatchObject({ regroups: 1, unmerged: 1 });
        expect(await disagreements(scene, [...moved, extra])).toEqual([]);
        scene.dispose();
    });

    it('a merged-away mesh that took a new instance and is then reshaped: its merged instance leaves too, and both show the new shape', async () => {
        const { scene, instances, handles, frame } = await ownScene();
        // Mesh 0 gets an instance of its own (it builds a tree again; instance 0 stays merged), then new geometry.
        const extra = { meshSlot: 0, instanceIndex: 498, objectToWorld: moveOf(87) };
        scene.addInstance({ mesh: 0, objectToWorld: extra.objectToWorld, instanceIndex: 498 });
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(handles[0]).mergedInto).toBe(0);
        expect(await disagreements(scene, [...instances, extra])).toEqual([]);
        scene.replaceMesh(0, GEOMETRIES[1]);
        expect(scene.instanceStatus(handles[0]).leaving).toBe('changed');
        frame();
        await scene.whenBuilt();
        frame();
        // Mesh 0 now holds mesh 1's geometry: both instances of it trace that shape.
        const reshaped = [...instances.map((instance, index) => (index === 0 ? { ...instance, meshSlot: 1 } : instance)), { ...extra, meshSlot: 1 }];
        expect(scene.instanceStatus(handles[0]).mergedInto).toBeNull();
        expect(await disagreements(scene, reshaped)).toEqual([]);
        scene.dispose();
    });

    it("a group's next version that gets no tree: retried once, then the group stays on its placed version (seen where it merged, counted); a later leave tries again", async () => {
        const { pool, scene, instances, handles, frame } = await ownScene();
        const warnings: string[] = [];
        (scene as unknown as { warn: (message: string) => void }).warn = (message) => warnings.push(message);
        const tryFrame = () => {
            try {
                frame();
            } catch {
                // A failed tinybvh build is thrown from the next update (the package's rule), after the rest of it ran.
            }
        };
        pool.fails = isGroupGeometry;
        scene.setTransform(handles[1], moveOf(89));
        frame();
        for (let round = 0; round < 4; round++) {
            await pool.answered();
            tryFrame();
        }
        // Both attempts failed: the group keeps its placed tree, and rays see instance 1 where it merged.
        expect(scene.counts.regroupsFailed).toBe(2);
        expect(scene.groupStatus(0).nextVersionFailed).toBe(true);
        expect(scene.instanceStatus(handles[1]).leaving).toBe('changed');
        expect(await disagreements(scene, instances)).toEqual([]);
        expect(warnings.filter((warning) => /merged group 0's next version/.test(warning))).toHaveLength(1);
        await resolvesWithoutUpdate(pool, scene.whenBuilt());
        // Builds work again; instance 2 leaves too: a new attempt, without both.
        pool.fails = () => false;
        const moved = instances.map((instance, index) => (index === 1 ? { ...instance, objectToWorld: moveOf(89) } : index === 2 ? { ...instance, objectToWorld: moveOf(90) } : instance));
        scene.setTransform(handles[2], moved[2].objectToWorld);
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.groupStatus(0).nextVersionFailed).toBe(false);
        expect(scene.counts).toMatchObject({ unmerged: 2, regroups: 1 });
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it("a leaver whose own mesh's build fails: the switch goes ahead and it has no tree, as any instance of a mesh whose builds failed", async () => {
        const { pool, scene, instances, handles, frame } = await ownScene();
        pool.fails = (geometry) => geometry === GEOMETRIES[3];
        scene.setTransform(handles[3], moveOf(91));
        frame();
        await pool.answered();
        expect(() => frame()).toThrow(/tinybvh/);
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(handles[3]).mergedInto).toBeNull();
        expect(scene.meshStatus(3).builtBy).toBeNull();
        expect(await disagreements(scene, instances.slice(0, 3).concat(instances[4]))).toEqual([]);
        scene.dispose();
    });

    it("GPU top level: the leaving instance's record waits in the shape, emptied; the switch writes it and the group's new tree with no new shape", async () => {
        const { pool, scene, instances, handles, frame } = await ownScene({ topLevel: 'auto' });
        const top = (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        const moved = instances.map((instance, index) => (index === 1 ? { ...instance, objectToWorld: moveOf(76) } : instance));
        pool.holds = isGroupGeometry;
        scene.setTransform(handles[1], moved[1].objectToWorld);
        frame();
        await pool.answered();
        frame();
        // Its record is in the shape now, empty (instance index only), and the group's tree is the old one.
        expect(top.inShape(handles[1])).toBe(true);
        expect(recordOf(scene, 401)).toEqual([...new Array(INSTANCE_WORD.instanceIndex).fill(0), 401, 0]);
        const groupRoot = scene.groupStatus(0).placement!.nodeOffset;
        expect(recordOf(scene, MERGED_INSTANCE_INDEX)[INSTANCE_WORD.rootNodeOffset]).toBe(groupRoot);
        const shapes = top.counters.shapesBuilt;
        pool.release();
        await scene.whenBuilt();
        frame();
        // The switch: its record as the CPU top level writes it, at its new transform; the group's record on its new tree.
        const mesh = scene.meshStatus(1).placement!;
        const cpu = buildTopLevel([{ instanceIndex: 401, nodeOffset: mesh.nodeOffset, triangleOffset: mesh.triangleOffset, meshBounds: [0, 0, 0, 0, 0, 0], objectToWorld: moved[1].objectToWorld }]);
        const expected = Array.from(new Uint32Array(cpu.buffer, TOP_LEVEL_HEADER_WORDS * 4, INSTANCE_RECORD_WORDS));
        expect(recordOf(scene, 401)).toEqual(expected);
        expect(recordOf(scene, MERGED_INSTANCE_INDEX)[INSTANCE_WORD.rootNodeOffset]).toBe(scene.groupStatus(0).placement!.nodeOffset);
        expect(scene.groupStatus(0).placement!.triangleCount).toBe(GEOMETRIES.slice(0, 4).reduce((total, geometry, mesh) => total + (mesh === 1 ? 0 : (geometry.indices?.length ?? geometry.positions.length / 3) / 3), 0));
        expect(top.counters.shapesBuilt).toBe(shapes);
        scene.dispose();
    });

    it("GPU top level: the group's new tree waits until the shape rays use holds the leaving instance's record", async () => {
        const { scene, instances, handles, frame } = await ownScene({ topLevel: 'auto' });
        const top = (scene as unknown as { gpuTopLevel: GpuTopLevel }).gpuTopLevel;
        // As if the shape with its record were still building when every tree has come.
        const inShape = vi.spyOn(top, 'inShape').mockReturnValue(false);
        scene.setTransform(handles[3], moveOf(77));
        frame();
        await scene.whenBuilt();
        frame();
        frame();
        expect(scene.instanceStatus(handles[3]).leaving).toBe('changed');
        expect(scene.counts.regroups).toBe(0);
        expect(traced(recordOf(scene, 403)[INSTANCE_WORD.flags])).toBe(false);
        inShape.mockRestore();
        frame();
        expect(scene.counts.regroups).toBe(1);
        expect(traced(recordOf(scene, 403)[INSTANCE_WORD.flags])).toBe(true);
        expect(instances.length).toBe(5);
        scene.dispose();
    });
});

/** The record of an instance index in the scene's top level (the first, if several). */
function recordOf(scene: SceneTrees, instanceIndex: number): number[] {
    const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
    for (let record = 0; record < words[TOP_HEADER_WORD.instanceCount]; record++) {
        const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
        if (words[base + INSTANCE_WORD.instanceIndex] === instanceIndex) return Array.from(words.subarray(base, base + INSTANCE_RECORD_WORDS));
    }
    throw new Error(`no record for ${instanceIndex}`);
}

/** A scene reading a host table, its static slots merged (slots 0-3), trees placed. */
async function sourcedScene(topLevel: 'auto' | 'cpu', options: Partial<SceneTreesOptions> = {}, fresh = false) {
    const gpu: FakeGpu = createFakeGpu({}, { features: ['subgroups'], kernels: { ...SCENE_KERNELS, bvhTopLevelGather: gatherMergedRecordsStandIn(HOST_INSTANCE_SOURCE_STAND_IN) } });
    const host = new HostInstanceTable(gpu.device, 32);
    const source = host.source();
    const snapshot = vi.spyOn(source, 'snapshot');
    const pool = new HeldPool();
    const warnings: string[] = [];
    const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: pool, topLevel, mergeStaticInstances: true, instanceSource: source, warn: (message) => warnings.push(message), ...options });
    const geometries = GEOMETRIES.map((geometry) => (fresh ? copyOf(geometry) : geometry));
    geometries.forEach((geometry, mesh) => scene.addMesh(geometry, { handle: mesh }));
    const instances = startingInstances();
    instances.forEach((instance, slot) => host.write(slot, instance, instance.meshSlot < 4));
    const frame = (changes?: SceneTreesUpdateOptions) => {
        const encoder = gpu.createEncoder();
        scene.update(encoder, changes);
        gpu.submit(encoder);
    };
    frame({ instanceSetChanged: true });
    await scene.whenBuilt();
    frame();
    expect(scene.counts).toMatchObject({ mergedGroups: 1, mergedInstances: 4 });
    expect(await disagreements(scene, instances)).toEqual([]);
    return { gpu, host, snapshot, pool, scene, instances, frame, warnings, geometries };
}

const traced = (flags: number) => (flags & (INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi)) === (INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi);

describe('merged static instances leave their groups, through an instance source', () => {
    it("GPU top level: a slot named in staticChanged stays emptied while its mesh's tree is in, and the switch lets the gather read the host's entry", async () => {
        const { host, snapshot, pool, scene, instances, frame } = await sourcedScene('auto');
        const snapshots = snapshot.mock.calls.length;
        // The host moves slot 0 in its own table, and names it: its mesh's tree comes first, the group's is held.
        const moved = { ...instances[0], objectToWorld: moveOf(80) };
        host.write(0, moved, true);
        pool.holds = isGroupGeometry;
        frame({ instancesChanged: true, staticChanged: [0] });
        expect(scene.instanceStatus(0)).toEqual({ mergedInto: 0, leaving: 'changed' });
        await pool.answered();
        frame();
        expect(scene.meshStatus(0).builtBy).toBe('tinybvh');
        // The slot's mesh has a tree now, and the host's entry is live: the merged bit keeps its record empty (not traced twice).
        expect(traced(recordOf(scene, 400)[INSTANCE_WORD.flags])).toBe(false);
        expect(recordOf(scene, MERGED_INSTANCE_INDEX)[INSTANCE_WORD.rootNodeOffset]).toBe(scene.groupStatus(0).placement!.nodeOffset);
        pool.release();
        await scene.whenBuilt();
        frame();
        const mesh = scene.meshStatus(0).placement!;
        const cpu = buildTopLevel([{ instanceIndex: 400, nodeOffset: mesh.nodeOffset, triangleOffset: mesh.triangleOffset, meshBounds: [0, 0, 0, 0, 0, 0], objectToWorld: moved.objectToWorld }]);
        expect(recordOf(scene, 400)).toEqual(Array.from(new Uint32Array(cpu.buffer, TOP_LEVEL_HEADER_WORDS * 4, INSTANCE_RECORD_WORDS)));
        expect(scene.counts).toMatchObject({ mergedInstances: 3, unmerged: 1, regroups: 1 });
        // The update that first named the merged slot took one snapshot (which mesh the slot uses now); moves took none.
        expect(snapshot.mock.calls.length).toBe(snapshots + 1);
        host.write(0, { ...moved, objectToWorld: moveOf(88) }, true);
        frame({ instancesChanged: true, staticChanged: [0] });
        frame({ instancesChanged: true });
        expect(snapshot.mock.calls.length).toBe(snapshots + 1);
        scene.dispose();
    });

    it('CPU top level: rays see a named slot where it merged until the switch, then where the host moved it', async () => {
        const { host, pool, scene, instances, frame } = await sourcedScene('cpu');
        const moved = instances.map((instance, index) => (index === 2 ? { ...instance, objectToWorld: moveOf(81) } : instance));
        host.write(2, moved[2], true);
        pool.holds = (geometry) => geometry === GEOMETRIES[2];
        frame({ instancesChanged: true, staticChanged: [2] });
        expect(await disagreements(scene, instances)).toEqual([]);
        await pool.answered();
        frame();
        expect(await disagreements(scene, instances)).toEqual([]);
        pool.release();
        await scene.whenBuilt();
        frame();
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it('removals come from the set change\'s snapshot; a changed slot not named is caught there too, with one warning', async () => {
        const { host, scene, instances, frame, warnings } = await sourcedScene('cpu');
        // Slot 1 removed, slot 3 moved without being named.
        host.write(1, null);
        const moved = { ...instances[3], objectToWorld: moveOf(82) };
        host.write(3, moved, true);
        frame({ instanceSetChanged: true, instancesChanged: true });
        expect(scene.instanceStatus(1).leaving).toBe('removed');
        expect(scene.instanceStatus(3).leaving).toBe('changed');
        expect(warnings.filter((warning) => /without staticChanged/.test(warning))).toHaveLength(1);
        // Until the switch, rays see both where they merged (slot 1 removed from the host table included).
        expect(await disagreements(scene, instances)).toEqual([]);
        await scene.whenBuilt();
        frame();
        expect(await disagreements(scene, [instances[0], instances[2], moved, instances[4]])).toEqual([]);
        expect(scene.counts).toMatchObject({ mergedInstances: 2, unmerged: 2 });
        scene.dispose();
    });

    it("a slot named in staticChanged that the host gave another (new) mesh: the switch waits for that mesh's tree, and its old mesh is not built", async () => {
        const { host, pool, scene, instances, frame } = await sourcedScene('cpu');
        // A new mesh (mesh 2's geometry, a copy) under handle 7; the host points slot 0 at it. No set change: the slot stays.
        const copy = { positions: GEOMETRIES[2].positions.slice(), indices: GEOMETRIES[2].indices?.slice() ?? null };
        scene.addMesh(copy, { handle: 7 });
        pool.holds = (geometry) => geometry === copy;
        host.write(0, { ...instances[0], meshSlot: 7 }, true);
        frame({ instancesChanged: true, staticChanged: [0] });
        await pool.answered();
        frame();
        frame();
        // Its new mesh's tree is held: rays still see slot 0 where it merged (not missing), and its old mesh built nothing.
        expect(scene.instanceStatus(0).leaving).toBe('changed');
        expect(await disagreements(scene, instances)).toEqual([]);
        expect(pool.asked.includes(GEOMETRIES[0])).toBe(false);
        pool.release();
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(0).mergedInto).toBeNull();
        // Mesh 7 holds mesh 2's geometry.
        expect(await disagreements(scene, instances.map((instance, index) => (index === 0 ? { ...instance, meshSlot: 2 } : instance)))).toEqual([]);
        scene.dispose();
    });

    it("a slot named in staticChanged that the host pointed at another merged slot's mesh: that mesh gets a tree of its own, and the slot is seen on it", async () => {
        const { host, scene, instances, frame } = await sourcedScene('cpu');
        // Slot 0 now uses slot 1's mesh (merged away): no set change is reported.
        host.write(0, { ...instances[0], meshSlot: 1 }, true);
        frame({ instancesChanged: true, staticChanged: [0] });
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(0).mergedInto).toBeNull();
        expect(scene.instanceStatus(1).mergedInto).not.toBeNull();
        expect(scene.meshStatus(1).builtBy).toBe('tinybvh');
        expect(await disagreements(scene, instances.map((instance, index) => (index === 0 ? { ...instance, meshSlot: 1 } : instance)))).toEqual([]);
        scene.dispose();
    });

    it("a merged-away mesh another slot starts to use gets its own tree; staticChanged without a source throws", async () => {
        const { host, scene, instances, frame } = await sourcedScene('cpu');
        const extra = { meshSlot: 0, instanceIndex: 600, objectToWorld: moveOf(83) };
        host.write(9, extra);
        frame({ instanceSetChanged: true });
        expect(scene.meshStatus(0).mergedInto).toBeNull();
        expect(scene.instanceStatus(0).mergedInto).toBe(0);
        await scene.whenBuilt();
        frame();
        expect(await disagreements(scene, [...instances, extra])).toEqual([]);
        scene.dispose();

        const gpu = createFakeGpu({}, { features: ['subgroups'] });
        const plain = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: { worker: 'never' } });
        expect(() => plain.update(gpu.createEncoder(), { staticChanged: [0] })).toThrow(/instanceSource/);
        plain.update(gpu.createEncoder(), { staticChanged: [] });
        plain.dispose();
    });
});

describe('copyMergedGeometry: a merged-away mesh keeps a copy of its arrays, so the caller may reuse its own', () => {
    for (const triangleLeaves of ['records', 'indexed'] as const) {
        it(`addInstance, load-time group (${triangleLeaves}): arrays overwritten after the merge, the leaver's tree is built from the original geometry`, async () => {
            const { scene, instances, handles, frame, geometries } = await ownScene({ copyMergedGeometry: true, triangleLeaves }, false, true);
            expect(scene.meshStatus(0).mergedInto).toBe(0);
            overwrite(geometries[0]);
            const moved = instances.map((instance, index) => (index === 0 ? { ...instance, objectToWorld: moveOf(95) } : instance));
            scene.setTransform(handles[0], moved[0].objectToWorld);
            frame();
            await scene.whenBuilt();
            frame();
            expect(scene.instanceStatus(handles[0])).toEqual({ mergedInto: null, leaving: null });
            expect(scene.meshStatus(0).builtBy).toBe('tinybvh');
            expect(await disagreements(scene, moved)).toEqual([]);
            scene.dispose();
        });
    }

    it('addInstance, late group: a mesh merged at a later update keeps a copy too', async () => {
        const { scene, instances, frame } = await ownScene({ copyMergedGeometry: true }, false, true);
        // Two new meshes (copies of meshes 2 and 3's geometry), one static instance each: they merge into a new group.
        const late: SceneInstance[] = [2, 3].map((meshSlot, index) => ({ meshSlot, instanceIndex: 500 + index, objectToWorld: moveOf(96 + index) }));
        const arrays = late.map((instance) => copyOf(GEOMETRIES[instance.meshSlot]));
        const meshes = arrays.map((geometry) => scene.addMesh(geometry));
        const handles = late.map((instance, index) => scene.addInstance({ mesh: meshes[index], objectToWorld: instance.objectToWorld, instanceIndex: instance.instanceIndex, static: true }));
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.meshStatus(meshes[0]).mergedInto).not.toBeNull();
        expect(scene.meshStatus(meshes[0]).mergedInto).not.toBe(0);
        const all = [...instances, ...late];
        expect(await disagreements(scene, all)).toEqual([]);
        overwrite(arrays[0]);
        const moved = all.map((instance) => (instance === late[0] ? { ...instance, objectToWorld: moveOf(98) } : instance));
        scene.setTransform(handles[0], moved[instances.length].objectToWorld);
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(handles[0]).mergedInto).toBeNull();
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it('instance source: arrays overwritten after the merge, the slot that leaves gets its tree from the original geometry', async () => {
        const { host, scene, instances, frame, geometries } = await sourcedScene('cpu', { copyMergedGeometry: true }, true);
        overwrite(geometries[1]);
        const moved = instances.map((instance, index) => (index === 1 ? { ...instance, objectToWorld: moveOf(99) } : instance));
        host.write(1, moved[1], true);
        frame({ instancesChanged: true, staticChanged: [1] });
        await scene.whenBuilt();
        frame();
        expect(scene.instanceStatus(1).mergedInto).toBeNull();
        expect(await disagreements(scene, moved)).toEqual([]);
        scene.dispose();
    });

    it("the default keeps the caller's arrays by reference (no copy): the arrays a merged-away mesh keeps are the ones given", async () => {
        const { scene, geometries } = await ownScene({}, false, true);
        expect(scene.meshStatus(0).mergedInto).toBe(0);
        expect(keptGeometry(scene, 0)!.positions).toBe(geometries[0].positions);
        expect(keptGeometry(scene, 0)!.indices).toBe(geometries[0].indices);
        scene.dispose();
        // With the option, the kept arrays are the scene's own, with the same contents.
        const copied = await ownScene({ copyMergedGeometry: true }, false, true);
        const kept = keptGeometry(copied.scene, 0)!;
        expect(kept.positions).not.toBe(copied.geometries[0].positions);
        expect(kept.positions).toEqual(copied.geometries[0].positions);
        expect(kept.indices).not.toBe(copied.geometries[0].indices);
        expect(kept.indices).toEqual(copied.geometries[0].indices);
        copied.scene.dispose();
    });
});
