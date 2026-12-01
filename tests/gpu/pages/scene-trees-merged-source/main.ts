/**
 * SceneTrees with an instance source and merged static instances, on the GPU:
 * the gather of a top level with `mergedRecords` (the host's records beside
 * the groups' own, merged host slots emptied by their bit) and its refit, with
 * gi's options (`refine: false`, `f32` nodes, one GPU batch per update).
 *
 * The host table (tests/support/host-instance-table.ts) holds the instances;
 * its snapshot marks the static ones. The load merges the static slots whose
 * meshes no other slot uses. Then:
 *
 * - **Leaving**: the host moves one merged slot, hides one, re-masks one and
 *   removes one, naming the changed ones in `staticChanged`. The walk must see
 *   them where they merged after that update, and as the host has them after
 *   the update that follows `whenBuilt` (the switch).
 * - **Streaming in**: six rounds each add two meshes with static slots (and a
 *   dynamic one); the meshes take the handles the groups' mesh-table entries
 *   hold, so those entries move. A late static is seen from its group's first
 *   tree on; small groups are combined over the rounds.
 *
 * Every check: the GPU walk (`TraceBatchKernel`) and the CPU walk over the
 * read-back buffers against the CPU walk over the scene assembled on the CPU,
 * every instance instanced (merged triangles agree to rounding; near-ties may
 * pick the other triangle, which `compareWithReference` allows).
 */

import { SceneTrees, type SceneTreesUpdateOptions } from '../../../../src/scene/scene-trees.ts';
import { assembleTraceScene, type TraceSceneInstance } from '../../../../src/trace/scene-assembly.ts';
import { buildMeshBvhWithTinyBvh } from '../../../../src/trace/mesh-bvh-topology.ts';
import { createTinyBvhBuilder } from '../../../../src/tinybvh.ts';
import { createRandom, randomAffine, randomRays, randomTriangleSoup, tessellatedQuad } from '../../../../src/trace/oracle-fixtures.ts';
import { TraceBatchKernel } from '../../../../src/trace/trace-gpu.ts';
import type { MeshGeometry } from '../../../../src/trace/mesh-bvh.ts';
import type { GpuTopLevelInstance } from '../../../../src/trace/top-level-gpu.ts';
import { INSTANCE_FLAG, INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../../../../src/gpu-layout.ts';
import { HostInstanceTable } from '../../../support/host-instance-table.ts';
import { assert, runGpuTest } from '../../client.ts';
import { compareWithReference, readScene, traceOnGpu } from '../../scene-check.ts';

interface HostInstance extends GpuTopLevelInstance {
    readonly static: boolean;
}

await runGpuTest(
    async ({ device, log }) => {
        assert(device.features.has('subgroups'), 'this page tests the GPU top level');
        const random = createRandom(57);
        const tinyBvh = await createTinyBvhBuilder();
        const kernel = await TraceBatchKernel.create(device, { nodeFormat: 'f32' });
        const host = new HostInstanceTable(device, 256);
        const scene = await SceneTrees.create(device, {
            label: 'merged source',
            instanceSource: host.source(),
            mergeStaticInstances: true,
            refine: false,
            nodeFormat: 'f32',
            gpuMaxBatchBytes: Infinity,
        });
        assert(scene.topLevelPath === 'gpu' && scene.gpuFirstTrees.enabled, 'expected the GPU top level and GPU first trees');
        const geometryOf = new Map<number, MeshGeometry>();
        const live = new Map<number, HostInstance>();
        let nextHandle = 0;
        let nextSlot = 0;
        const newGeometry = () => (random() < 0.5 ? randomTriangleSoup(random, 40 + Math.floor(random() * 300), 1.5, 0.4) : tessellatedQuad(2 + Math.floor(random() * 9), 1 + random()));
        const addMesh = (geometry = newGeometry()) => {
            const handle = scene.addMesh(geometry, { handle: nextHandle++ });
            geometryOf.set(handle, geometry);
            return handle;
        };
        const write = (slot: number, instance: HostInstance | null) => {
            host.write(slot, instance, instance?.static ?? false);
            if (instance) live.set(slot, instance);
            else live.delete(slot);
        };
        const place = (meshSlot: number, extra: Partial<HostInstance> = {}) => {
            const slot = nextSlot++;
            write(slot, { meshSlot, instanceIndex: 1000 + slot, objectToWorld: randomAffine(random, { extent: 12, mirror: random() < 0.3 }), static: true, ...extra });
            return slot;
        };
        const frame = (changes?: SceneTreesUpdateOptions) => {
            const encoder = device.createCommandEncoder();
            scene.update(encoder, changes);
            device.queue.submit([encoder.finish()]);
        };
        const rays = randomRays(random, 20000, [-14, -14, -14, 14, 14, 14], 0);
        const failures: string[] = [];
        const results: Record<string, unknown> = {};
        /** Rays can see the slot: through its merged group's placed tree, or its own mesh's. */
        const seen = (slot: number, instance: HostInstance) => {
            const group = scene.instanceStatus(slot).mergedInto;
            return group !== null ? scene.groupStatus(group).builtBy !== null : scene.meshStatus(instance.meshSlot).builtBy !== null;
        };
        const reference = (onlyPlaced: boolean) => {
            const meshes: MeshGeometry[] = [];
            const meshIndex = new Map<MeshGeometry, number>();
            const instances: TraceSceneInstance[] = [];
            for (const [slot, instance] of live) {
                if (onlyPlaced && !seen(slot, instance)) continue;
                const geometry = geometryOf.get(instance.meshSlot)!;
                if (!meshIndex.has(geometry)) {
                    meshIndex.set(geometry, meshes.length);
                    meshes.push(geometry);
                }
                instances.push({ meshIndex: meshIndex.get(geometry)!, instanceIndex: instance.instanceIndex, objectToWorld: instance.objectToWorld, visible: instance.visible, mask: instance.mask, material: instance.material });
            }
            return assembleTraceScene(meshes.map((mesh) => buildMeshBvhWithTinyBvh(mesh, tinyBvh)), instances, {}, { nodeFormat: 'f32' });
        };
        /**
         * The records the GPU gather wrote: a merged slot's own record must never be traced (its triangles are its
         * group's: traced twice otherwise, which the walk alone can't see, the hits being the same), and every other
         * slot rays can see has exactly one traced record.
         */
        const checkRecords = (name: string, topLevel: ArrayBuffer) => {
            const words = new Uint32Array(topLevel);
            const tracedRecords = new Map<number, number>();
            const bits = INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi;
            for (let record = 0; record < words[TOP_HEADER_WORD.instanceCount]; record++) {
                const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
                if ((words[base + INSTANCE_WORD.flags] & bits) !== bits) continue;
                tracedRecords.set(words[base + INSTANCE_WORD.instanceIndex], (tracedRecords.get(words[base + INSTANCE_WORD.instanceIndex]) ?? 0) + 1);
            }
            for (const [slot, instance] of live) {
                const records = tracedRecords.get(instance.instanceIndex) ?? 0;
                const merged = scene.instanceStatus(slot).mergedInto !== null;
                if (merged && records > 0) failures.push(`${name}: merged slot ${slot} has a traced record of its own`);
                if (!merged && instance.visible !== false && scene.meshStatus(instance.meshSlot).builtBy !== null && records !== 1) failures.push(`${name}: slot ${slot} has ${records} traced records`);
            }
        };
        const check = async (name: string, onlyPlaced: boolean) => {
            await device.queue.onSubmittedWorkDone();
            const gpu = await traceOnGpu(device, kernel, scene.traceBuffers, rays);
            const onGpu = await readScene(device, scene.buffers, { nodeFormat: scene.nodeFormat });
            checkRecords(name, onGpu.topLevel.buffer);
            const comparison = compareWithReference(rays, gpu, onGpu, reference(onlyPlaced));
            const masked = await traceOnGpu(device, kernel, scene.traceBuffers, rays.slice(0, 4000), 0x0f);
            const maskedComparison = compareWithReference(rays.slice(0, 4000), masked, await readScene(device, scene.buffers, { nodeFormat: scene.nodeFormat }), reference(onlyPlaced), { mask: 0x0f });
            results[name] = { disagreements: comparison.count + maskedComparison.count, hits: comparison.hits, groups: scene.counts.mergedGroups, merged: scene.counts.mergedInstances, slots: live.size };
            log(`${name}: ${comparison.hits} hits, ${comparison.count} + ${maskedComparison.count} (mask 0x0f) disagreements; ${scene.counts.mergedGroups} groups holding ${scene.counts.mergedInstances} slots`);
            if (comparison.count + maskedComparison.count > 0) failures.push(`${name}: ${comparison.count + maskedComparison.count} disagreements, first ${JSON.stringify([...comparison.disagreements, ...maskedComparison.disagreements].slice(0, 2))}`);
        };

        // The load: 40 static slots on meshes of their own (they merge), 10 static slots on 5 shared meshes (they don't), 5 dynamic.
        for (let index = 0; index < 40; index++) place(addMesh(), { material: index % 3 === 0 ? undefined : index, mask: index % 7 === 0 ? 0x0f : undefined });
        for (let index = 0; index < 5; index++) {
            const mesh = addMesh();
            place(mesh);
            place(mesh);
        }
        for (let index = 0; index < 5; index++) place(addMesh(), { static: false, mask: 0x3 });
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        assert(scene.counts.mergedGroups === 2 && scene.counts.mergedInstances === 40, `expected 40 slots in 2 groups (by mask), got ${scene.counts.mergedInstances} in ${scene.counts.mergedGroups}`);
        await check('load', false);

        // A merged slot's mesh gets a tree: the host adds a second slot on it. The merged slot stays merged, and its own
        // record (its mesh now has a tree, its host entry is live) must stay empty: only the merged bit keeps it so.
        const shared = place(live.get(6)!.meshSlot, { static: false });
        frame({ instanceSetChanged: true });
        await scene.whenBuilt();
        frame();
        if (scene.instanceStatus(6).mergedInto === null || scene.meshStatus(live.get(6)!.meshSlot).builtBy === null) failures.push('the shared merged-away mesh did not get a tree of its own');
        await check(`a merged slot's mesh with a tree (slot ${shared} on it)`, false);

        // Leaving: the host changes four merged slots in its own table and removes a fifth.
        const [moving, hiding, masking, going, materialing] = [1, 2, 3, 4, 5];
        const moved = { ...live.get(moving)!, objectToWorld: randomAffine(random, { extent: 12 }) };
        const hidden = { ...live.get(hiding)!, visible: false };
        const masked = { ...live.get(masking)!, mask: 0x0f };
        const materialed = { ...live.get(materialing)!, material: 77 };
        const before = new Map(live);
        host.write(moving, moved, true);
        host.write(hiding, hidden, true);
        host.write(masking, masked, true);
        host.write(materialing, materialed, true);
        host.write(going, null);
        frame({ instancesChanged: true, instanceSetChanged: true, staticChanged: [moving, hiding, masking, materialing] });
        // Rays see the five where they merged (the host's own entries are live now, but their records stay empty).
        await check('leave, before the switch', false);
        await scene.whenBuilt();
        frame();
        for (const slot of [moving, hiding, masking, materialing, going]) {
            if (scene.instanceStatus(slot).mergedInto !== null) failures.push(`leave: slot ${slot} is still merged at the update after whenBuilt`);
        }
        live.set(moving, moved);
        live.set(hiding, hidden);
        live.set(masking, masked);
        live.set(materialing, materialed);
        live.delete(going);
        await check('leave, switched', true);
        if (before.size !== live.size + 1) failures.push('leave: the bookkeeping lost a slot');

        // Streaming in: meshes take the handles the groups' mesh-table entries hold, so the entries move.
        // Each round's 0xff static is a 32-triangle quad, so its groups share a size tier and four of them are combined.
        for (let round = 1; round <= 6; round++) {
            place(addMesh(tessellatedQuad(4, 0.8 + 0.05 * round)), {});
            if (round % 2 === 0) place(addMesh(), { mask: 0x0f });
            place(addMesh(), { static: false });
            frame({ instanceSetChanged: true });
            await check(`round ${round}, its statics not yet seen`, true);
            await scene.whenBuilt();
            frame();
            await check(`round ${round}, first trees`, true);
        }
        for (let settle = 0; settle < 3; settle++) {
            frame();
            await scene.whenBuilt();
            frame();
        }
        await check('streamed, settled', false);
        const counts = scene.counts;
        if (counts.groupsCombined === 0) failures.push('six rounds of late statics combined no groups');
        scene.dispose();
        kernel.destroy();
        if (failures.length > 0) throw new Error(failures.slice(0, 8).join(' | '));
        return { ...results, mergedGroups: counts.mergedGroups, mergedInstances: counts.mergedInstances, groupsCombined: counts.groupsCombined, unmerged: counts.unmerged, regroups: counts.regroups };
    },
    { requiredFeatures: ['subgroups'] },
);
