/**
 * Merged static instances through an instance source, counted (manual): the
 * load-independent work of rays through `SceneTrees` with gi's options
 * (`instanceSource`, `refine: false`, `f32` nodes), one scene with
 * `mergeStaticInstances: true` and one without, on a bench scene (Sponza by
 * default, `?scene=<manifest id>`), every instance a static slot of a host
 * table (tests/support/host-instance-table.ts).
 *
 * Rays: surface rays as the surface-ray bench makes them (one primary ray per
 * 16x16 tile from the manifest's first camera, then 64 cosine rays from each
 * surface hit), and random rays in the manifest's volume. The production walk,
 * compiled with its counters (`TraceBatchKernel` `counters: true`), reports, per ray, the loop's
 * steps, instances entered, top-level and mesh nodes and triangle tests: counts,
 * not times, so a loaded GPU doesn't change them. The two scenes must agree on
 * hit or miss for all but 0.01% of rays, and name the same closest hit (or one
 * at the same t) on at least 99.5% (merged triangles are world-space, so a
 * near-tie may pick the other triangle; the breakdown is logged).
 *
 * The scenes are built one after the other (Sponza's merged group is one
 * 5.7-million-triangle batch), each disposed before the next.
 */

import { SceneTrees } from '../../../../src/scene/scene-trees.ts';
import { TraceBatchKernel, type TraceSceneBuffers } from '../../../../src/trace/trace-gpu.ts';
import { RAY_FLOATS } from '../../../../src/trace/rays.ts';
import { HIT_RECORD_BYTES } from '../../../../src/trace/wgsl.ts';
import { createRandom } from '../../../../src/trace/oracle-fixtures.ts';
import { HostInstanceTable } from '../../../support/host-instance-table.ts';
import { assert, runGpuTest } from '../../client.ts';
import { readBuffer } from '../../scene-check.ts';
import { RC_HALTON_FIRST_INDEX, RC_RAYS_PER_PROBE, RC_TILE_SIZE, RC_VIEW } from '../trace-bench/config.ts';
import { WALK_COUNTS_BYTES, WALK_COUNTS_WORD as COUNTED_WORD } from '../../../../src/trace/walk-counters.ts';

const COUNTED_WORDS = WALK_COUNTS_BYTES / 4;
import { cosineDirection, hitSurfaces, makePlacementRays, offsetRayOrigin, tangentFrame, tileGrid, writeRay } from '../trace-bench/rc-rays.ts';
import { findManifest, loadBenchScene } from '../trace-bench/scene-source.ts';

type Mode = 'closest' | 'any';

interface Counts {
    readonly meanSteps: number;
    readonly meanInstanceEntries: number;
    readonly meanTopLevelNodes: number;
    readonly meanMeshNodes: number;
    readonly meanTriangleTests: number;
    readonly hitFraction: number;
}

function summarize(counted: ArrayBuffer, rays: number): Counts {
    const words = new Uint32Array(counted);
    const floats = new Float32Array(counted);
    const mean = (word: number) => {
        let total = 0;
        for (let ray = 0; ray < rays; ray++) total += words[ray * COUNTED_WORDS + word];
        return total / rays;
    };
    let hits = 0;
    for (let ray = 0; ray < rays; ray++) if (floats[ray * COUNTED_WORDS + COUNTED_WORD.t] >= 0) hits++;
    return {
        meanSteps: mean(COUNTED_WORD.steps),
        meanInstanceEntries: mean(COUNTED_WORD.instanceEntries),
        meanTopLevelNodes: mean(COUNTED_WORD.topLevelNodes),
        meanMeshNodes: mean(COUNTED_WORD.meshNodes),
        meanTriangleTests: mean(COUNTED_WORD.triangleTests),
        hitFraction: hits / rays,
    };
}

await runGpuTest(
    async ({ device, log }) => {
        assert(device.features.has('subgroups'), 'this page needs the GPU top level');
        const sceneId = new URLSearchParams(location.search).get('scene') ?? 'sponza';
        const bench = await loadBenchScene(sceneId, 'manifest');
        const camera = (await findManifest(sceneId)).cameras?.[0];
        assert(camera, `the manifest of "${sceneId}" has no camera bookmark`);
        log(`${sceneId}: ${bench.meshes.length} meshes, ${bench.instances.length} instances, ${bench.instancedTriangles} triangles`);

        // The production walk with its step counters (`counters: true`): the same nine words per ray as the counted copy.
        const counter = await TraceBatchKernel.create(device, { label: 'counts', nodeFormat: 'f32', counters: true });
        log('counted kernels compiled');
        const count = async (scene: TraceSceneBuffers, mode: Mode, rays: GPUBuffer, rayCount: number): Promise<ArrayBuffer> => {
            const bytes = rayCount * WALK_COUNTS_BYTES;
            const output = device.createBuffer({ label: 'counted output', size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
            const encoder = device.createCommandEncoder({ label: 'counted walk' });
            counter.encode(encoder, scene, { mode, rays, results: output, count: rayCount });
            device.queue.submit([encoder.finish()]);
            const result = await readBuffer(device, output, bytes);
            output.destroy();
            return result;
        };
        const upload = (label: string, rays: Float32Array) => {
            const buffer = device.createBuffer({ label, size: rays.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            device.queue.writeBuffer(buffer, 0, rays as Float32Array<ArrayBuffer>);
            return buffer;
        };

        /** A SceneTrees over the bench scene through a host table, every slot static; settled (every tree placed, the shape in). */
        const makeScene = async (merge: boolean) => {
            const host = new HostInstanceTable(device, bench.instances.length);
            const scene = await SceneTrees.create(device, { label: merge ? 'merged' : 'instanced', instanceSource: host.source(), mergeStaticInstances: merge, refine: false, nodeFormat: 'f32', gpuMaxBatchBytes: Infinity });
            bench.meshes.forEach((mesh, index) => scene.addMesh({ positions: mesh.positions, indices: mesh.indices }, { handle: index }));
            bench.instances.forEach((instance, slot) => host.write(slot, { meshSlot: instance.meshIndex, instanceIndex: slot, objectToWorld: instance.objectToWorld }, true));
            const frame = (setChanged = false) => {
                const encoder = device.createCommandEncoder();
                scene.update(encoder, { instanceSetChanged: setChanged });
                device.queue.submit([encoder.finish()]);
            };
            const started = performance.now();
            frame(true);
            log(`${merge ? 'merged' : 'instanced'}: builds started`);
            await scene.whenBuilt();
            log(`${merge ? 'merged' : 'instanced'}: first trees built (${scene.counts.gpuTreesBuilt} GPU, ${scene.counts.gpuTreesRefused} refused)`);
            frame();
            await scene.whenBuilt();
            frame();
            await device.queue.onSubmittedWorkDone();
            log(`${merge ? 'merged' : 'instanced'}: ${scene.counts.mergedGroups} groups holding ${scene.counts.mergedInstances} slots, ${scene.topLevelInstanceCount} top-level records, settled in ${(performance.now() - started).toFixed(0)} ms (not a timing claim)`);
            return { host, scene };
        };

        // The rays: surface rays from the instanced scene's primary hits, and random rays in the manifest's volume.
        const kernel = await TraceBatchKernel.create(device, { label: 'counts', nodeFormat: 'f32' });
        const instanced = await makeScene(false);
        const view = { width: RC_VIEW.width, height: RC_VIEW.height, tileSize: RC_TILE_SIZE };
        const placement = makePlacementRays({ position: camera.position, target: camera.target, fovYDeg: camera.fovYDeg }, view, RC_HALTON_FIRST_INDEX);
        const placementCount = tileGrid(view).count;
        const placementBuffer = upload('placement', placement);
        const records = device.createBuffer({ label: 'placement hits', size: placementCount * HIT_RECORD_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const encoder = device.createCommandEncoder();
        kernel.encode(encoder, instanced.scene.traceBuffers, { rays: placementBuffer, count: placementCount, results: records, mode: 'closest' });
        device.queue.submit([encoder.finish()]);
        const surfaces = hitSurfaces(placement, await readBuffer(device, records), bench.meshes, bench.instances);
        assert(surfaces.count > 0, 'no primary ray hit the scene');
        const random = createRandom(0x5eed);
        const surface = new Float32Array(surfaces.count * RC_RAYS_PER_PROBE * RAY_FLOATS);
        for (let probe = 0; probe < surfaces.count; probe++) {
            const position = surfaces.positions.subarray(probe * 3, probe * 3 + 3);
            const normal = surfaces.normals.subarray(probe * 3, probe * 3 + 3);
            const origin = offsetRayOrigin(position, normal);
            const frame = tangentFrame(normal);
            for (let ray = 0; ray < RC_RAYS_PER_PROBE; ray++) writeRay(surface, probe * RC_RAYS_PER_PROBE + ray, origin, cosineDirection(normal, frame, random(), random()), 0, 1e30);
        }
        const airCount = 100_000;
        const air = new Float32Array(airCount * RAY_FLOATS);
        const { min, max } = bench.probeBox;
        for (let ray = 0; ray < airCount; ray++) {
            const origin = [0, 1, 2].map((axis) => min[axis] + random() * (max[axis] - min[axis]));
            const z = 2 * random() - 1;
            const angle = 2 * Math.PI * random();
            const r = Math.sqrt(1 - z * z);
            writeRay(air, ray, origin, [r * Math.cos(angle), r * Math.sin(angle), z], 0, 1e30);
        }
        const sets = [
            { name: 'surface', rays: upload('surface rays', surface), count: surface.length / RAY_FLOATS },
            { name: 'air', rays: upload('air rays', air), count: airCount },
        ];
        log(`rays: ${sets.map((set) => `${set.name} ${set.count}`).join(', ')}`);

        const answers = new Map<string, ArrayBuffer>();
        const results: Record<string, Counts> = {};
        const measure = async (tree: 'instanced' | 'merged', scene: SceneTrees) => {
            for (const set of sets) {
                for (const mode of ['closest', 'any'] as const) {
                    const counted = await count(scene.traceBuffers, mode, set.rays, set.count);
                    answers.set(`${tree}/${set.name}/${mode}`, counted);
                    const summary = summarize(counted, set.count);
                    results[`${tree}/${set.name}/${mode}`] = summary;
                    log(
                        `${tree} ${set.name} ${mode}: steps ${summary.meanSteps.toFixed(1)}, instances entered ${summary.meanInstanceEntries.toFixed(2)}, ` +
                            `top-level nodes ${summary.meanTopLevelNodes.toFixed(1)}, mesh nodes ${summary.meanMeshNodes.toFixed(1)}, triangle tests ${summary.meanTriangleTests.toFixed(1)}, hit ${(summary.hitFraction * 100).toFixed(2)}%`,
                    );
                }
            }
        };
        await measure('instanced', instanced.scene);
        instanced.scene.dispose();
        const merged = await makeScene(true);
        assert(merged.scene.counts.mergedInstances > 0, 'nothing merged');
        await measure('merged', merged.scene);
        const mergedRecords = merged.scene.topLevelInstanceCount;
        merged.scene.dispose();
        kernel.destroy();
        counter.destroy();

        // The two scenes must find the same hits (merged triangles are world-space: t agrees to rounding).
        const failures: string[] = [];
        const agreement: Record<string, { exact: number; tie: number; other: number; hitMiss: number }> = {};
        for (const set of sets) {
            const a = answers.get(`instanced/${set.name}/closest`)!;
            const b = answers.get(`merged/${set.name}/closest`)!;
            const [fa, fb, wa, wb] = [new Float32Array(a), new Float32Array(b), new Uint32Array(a), new Uint32Array(b)];
            const tally = { exact: 0, tie: 0, other: 0, hitMiss: 0 };
            for (let ray = 0; ray < set.count; ray++) {
                const base = ray * COUNTED_WORDS;
                const [ta, tb] = [fa[base + COUNTED_WORD.t], fb[base + COUNTED_WORD.t]];
                if (ta < 0 && tb < 0) tally.exact++;
                else if (ta < 0 || tb < 0) tally.hitMiss++;
                else if (wa[base + COUNTED_WORD.instance] === wb[base + COUNTED_WORD.instance] && wa[base + COUNTED_WORD.triangle] === wb[base + COUNTED_WORD.triangle]) tally.exact++;
                else if (Math.abs(ta - tb) <= 1e-5 * Math.max(1, ta)) tally.tie++;
                else tally.other++;
            }
            agreement[set.name] = { exact: tally.exact / set.count, tie: tally.tie / set.count, other: tally.other / set.count, hitMiss: tally.hitMiss / set.count };
            log(`${set.name}: the merged scene's closest hit is the instanced one's on ${((100 * tally.exact) / set.count).toFixed(3)}% of rays, another at the same t on ${tally.tie}, another nearby on ${tally.other} (near-ties: merged triangles are world-space), hit/miss differs on ${tally.hitMiss}`);
            // Missing or doubled geometry shows as hit/miss changes; picks among near-tied triangles don't (docs/scenes/merged-static.mdx, "Hits stay exact").
            if (tally.hitMiss > set.count * 1e-4) failures.push(`${set.name}: hit/miss differs on ${tally.hitMiss} of ${set.count} rays`);
            if (tally.exact + tally.tie < set.count * 0.995) failures.push(`${set.name}: the same closest hit on only ${((100 * (tally.exact + tally.tie)) / set.count).toFixed(3)}% of rays`);
        }
        if (failures.length > 0) throw new Error(failures.join(' | '));
        return { scene: sceneId, mergedTopLevelRecords: mergedRecords, agreement, counts: results };
    },
    // Sponza's nodes (f32) take about 190 MB in one binding: the default 128 MiB doesn't hold them.
    { requiredFeatures: ['subgroups'], requiredLimits: { maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30 } },
);
