// Code samples for docs/scenes/*.mdx (see getting-started.ts for how they are checked).

// #region scene-trees
import { SceneTrees, type MeshGeometry } from '@pmndrs/bvh';

// #endregion

// #region instance-source
import type { GpuTopLevelInstanceSnapshot, GpuTopLevelInstanceSource } from '@pmndrs/bvh';

// #endregion

export async function sceneTrees(device: GPUDevice, chair: MeshGeometry, chairMatrices: readonly Float32Array[]): Promise<SceneTrees> {
    // #region scene-trees
    const trees = await SceneTrees.create(device, {
        onTree: (event) => console.log(`mesh ${event.mesh}: ${event.builtBy} tree after ${event.ms.toFixed(0)} ms`, event.replaced ? '(swap)' : ''),
    });
    const mesh = trees.addMesh(chair); // one tree per mesh, shared by its instances
    for (const objectToWorld of chairMatrices) trees.addInstance({ mesh, objectToWorld }); // column-major 4x4

    // Every frame (or whenever the scene changed):
    const encoder = device.createCommandEncoder();
    trees.update(encoder);
    device.queue.submit([encoder.finish()]);
    // #endregion
    return trees;
}

export function whereThingsAre(trees: SceneTrees): void {
    // #region scene-state
    console.log(trees.gpuFirstTrees); // { enabled, reason }: why GPU first trees are off, if they are
    console.log(trees.counts.onGpuTrees, trees.counts.onTinybvhTrees, trees.counts.swaps);
    console.log(trees.timeline.firstTreesMs, trees.timeline.tinybvhTreesMs);
    console.log((trees.memory.resident / 2 ** 20).toFixed(1), 'MiB resident,', (trees.memory.peak / 2 ** 20).toFixed(1), 'MiB peak');
    // #endregion
}

export async function waitForTrees(trees: SceneTrees, frame: () => void): Promise<void> {
    // #region when-built
    frame(); // an update starts the builds
    await trees.whenBuilt(); // every mesh with instances has a tree (GPU or tinybvh)
    frame(); // the next update places them
    await trees.whenRefined(); // every GPU tree has been replaced by tinybvh's
    frame();
    // #endregion
}

export async function buildEvents(device: GPUDevice): Promise<SceneTrees> {
    // #region build-events
    const trees = await SceneTrees.create(device, {
        // Each mesh's build, per builder: 'requested' (in an update), 'started', 'finished' (with its outcome).
        onBuild: (event) => {
            const who = event.mesh !== null ? `mesh ${event.mesh}` : `merged group ${event.group}`;
            if (event.phase !== 'finished') console.log(who, event.builder, event.phase);
            else console.log(who, event.builder, event.outcome, `${event.ms.toFixed(0)} ms`, event.reason ?? '', event.gpuMs ?? '');
        },
        // Placed: what rays see from the next frame.
        onTree: (event) => console.log(`mesh ${event.mesh}: ${event.builtBy} tree placed`),
    });
    // #endregion
    return trees;
}

/** The app's pass that writes its own flags into a range of triangle records (in a real app, a compute pass). */
declare function encodeMyTriangleFlags(encoder: GPUCommandEncoder, triangles: GPUBuffer, mesh: number, triangleOffset: number, triangleCount: number): void;

export async function trianglesWritten(device: GPUDevice): Promise<SceneTrees> {
    // #region triangles-written
    const trees = await SceneTrees.create(device, {
        // Once per update that wrote triangle records: put the app's flags back on them, in the same encoder.
        onTrianglesWritten: ({ encoder, triangles, written }) => {
            for (const range of written) {
                if (range.mesh === null) continue; // a merged group: its records name their source instance
                encodeMyTriangleFlags(encoder, triangles, range.mesh, range.triangleOffset, range.triangleCount);
            }
        },
    });
    // #endregion
    return trees;
}

export async function timing(device: GPUDevice): Promise<void> {
    // #region timing
    // timestamps: each GPU build batch's pass, summed in counts.gpuBuildTimestampMs (needs timestamp-query).
    const trees = await SceneTrees.create(device, { timestamps: true });
    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    const encoder = device.createCommandEncoder();
    // A timestamp before and after everything the update records (copies, refits, the top level).
    trees.update(encoder, { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    encoder.resolveQuerySet(querySet, 0, 2, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, read, 0, 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const [start, end] = new BigInt64Array(read.getMappedRange());
    console.log(`update: ${Number(end - start) / 1e6} ms on the GPU; builds so far: ${trees.counts.gpuBuildTimestampMs ?? '-'} ms`);
    // #endregion
    read.unmap();
}

export function bindings(trees: SceneTrees, rebind: (buffers: SceneTrees['buffers']) => void): void {
    // #region version
    let boundVersion = -1;
    const afterUpdate = () => {
        if (trees.version !== boundVersion) {
            rebind(trees.buffers); // a buffer grew: make the bind groups again (nothing recompiles)
            boundVersion = trees.version;
        }
    };
    // #endregion
    afterUpdate();
}

export async function instanceSource(
    device: GPUDevice,
    myInstancesLayout: GPUBindGroupLayout,
    myInstancesGroup: GPUBindGroup,
    snapshotMyInstances: () => GpuTopLevelInstanceSnapshot,
): Promise<SceneTrees> {
    // #region instance-source
    // Your instance table, as your own shaders read it, bound in group 1 (group 0 is the gather's).
    const source: GpuTopLevelInstanceSource = {
        wgsl: /* wgsl */ `
            struct MyInstance { objectToWorld: array<vec4f, 3>, worldToObject: array<vec4u, 3>, ids: vec4u } // worldToObject: the f32 rows' bits
            @group(1) @binding(0) var<storage, read> myInstances: array<MyInstance>;

            fn bvhGatherSourceInstance(slot: u32) -> BvhGatherInstance {
                let ids = myInstances[slot].ids; // mesh handle, hit.instance, record flags, alive
                return BvhGatherInstance(ids.x, ids.y, ids.z, ids.w != 0u);
            }
            fn bvhGatherSourceTransform(slot: u32) -> BvhGatherTransform {
                let m = myInstances[slot];
                return BvhGatherTransform(m.objectToWorld[0], m.objectToWorld[1], m.objectToWorld[2], m.worldToObject[0], m.worldToObject[1], m.worldToObject[2]);
            }`,
        bindGroupLayouts: [myInstancesLayout],
        bindGroups: () => [myInstancesGroup], // asked for at each refit: the same group while your buffer stays
        snapshot: snapshotMyInstances, // only when a top-level shape is built or checked, never per move
    };
    const trees = await SceneTrees.create(device, { instanceSource: source });

    // Each frame: you wrote your table yourself; say what changed.
    const encoder = device.createCommandEncoder();
    trees.update(encoder, { instancesChanged: true, instanceSetChanged: false });
    device.queue.submit([encoder.finish()]);
    // #endregion
    return trees;
}

export function runtimeChanges(trees: SceneTrees, lamp: MeshGeometry, matrix: Float32Array, moved: Float32Array): void {
    // #region runtime
    const lampMesh = trees.addMesh(lamp);
    const lampInstance = trees.addInstance({ mesh: lampMesh, objectToWorld: matrix, mask: 0x02, material: 7 });

    trees.setTransform(lampInstance, moved); // the GPU top level is refit at the next update
    trees.setInstance(lampInstance, { visible: false }); // or mask, material, contributesToGi

    trees.removeInstance(lampInstance);
    trees.removeMesh(lampMesh); // a mesh no instance uses; its build is cancelled or ignored
    // #endregion
}

export function replaceMesh(trees: SceneTrees, closedCabinet: MeshGeometry, openCabinet: MeshGeometry, matrix: Float32Array): void {
    // #region replace-mesh
    const cabinet = trees.addMesh(closedCabinet);
    trees.addInstance({ mesh: cabinet, objectToWorld: matrix });

    // Later: new geometry for the same handle. Its instances stay; rays see the closed cabinet
    // until the open one's first tree is placed, at a later update (onTree: reshaped: true).
    trees.replaceMesh(cabinet, openCabinet);
    // #endregion
}

export async function mergedStatic(device: GPUDevice, room: readonly MeshGeometry[], matrices: readonly Float32Array[]): Promise<SceneTrees> {
    // #region merged-static
    const trees = await SceneTrees.create(device); // mergeStaticInstances is on by default
    room.forEach((geometry, index) => {
        const mesh = trees.addMesh(geometry);
        // static: never moves. Merged at the update that starts its mesh's builds, when the mesh has no other instance.
        trees.addInstance({ mesh, objectToWorld: matrices[index], static: true });
    });
    // #endregion
    return trees;
}

export function mergedLeave(trees: SceneTrees, statue: number, moved: Float32Array): void {
    // #region merged-leave
    // A merged (static) instance that moves leaves its group: no throw.
    trees.setTransform(statue, moved);
    console.log(trees.instanceStatus(statue)); // { mergedInto: 0, leaving: 'changed' }
    // Rays see it where it merged until the update that places its group's tree without it;
    // from that update on it is an ordinary instance, where it moved.
    // #endregion
}

export async function mergedSource(device: GPUDevice, source: GpuTopLevelInstanceSource, frame: GPUCommandEncoder, movedStatics: readonly number[]): Promise<SceneTrees> {
    // #region merged-source
    // Your snapshot marks the slots that never move: snapshot().static[i] = 1 (the other arrays as before).
    const trees = await SceneTrees.create(device, { instanceSource: source, mergeStaticInstances: true });
    // An update that reports new slots merges the static ones whose meshes start building in it. Static slots
    // you changed in your table since the last update (moved, hidden, another mesh) leave their groups.
    trees.update(frame, { instanceSetChanged: true, instancesChanged: true, staticChanged: movedStatics });
    // #endregion
    return trees;
}

export function deforming(trees: SceneTrees, character: MeshGeometry, skinnedPositions: GPUBuffer, indexBuffer: GPUBuffer, vertexCount: number): void {
    // #region deforming
    // bounds: a box every pose stays in (object space), kept by the top level. true: the rest pose's box.
    const mesh = trees.addMesh(character, { deforming: { bounds: [-1, 0, -1, 1, 2, 1] } });
    trees.addInstance({ mesh, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });

    // Each frame, after your pass wrote the posed vertices (STORAGE and COPY_SRC usage):
    trees.setPose(mesh, { positionBuffer: skinnedPositions, vertexCount, indexBuffer, indexFormat: 'uint32' });
    // the next trees.update(encoder) refits the tree on the GPU, and rebuilds it if the refit drifted.
    console.log(trees.driftRatio(mesh), trees.deformingCounts);
    // #endregion
}

export function deformingOnCpu(trees: SceneTrees, cloth: MeshGeometry, posedPositions: Float32Array): void {
    // #region deforming-cpu
    const mesh = trees.addMesh(cloth, { deforming: true });
    trees.addInstance({ mesh, objectToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] });

    // x, y, z per vertex, the mesh's own vertices; with or without subgroups.
    trees.setPoseCpu(mesh, posedPositions);
    // the next trees.update(encoder) refits the tree on the CPU, uploads it and moves the top-level box.
    console.log(trees.deformingCounts.cpuPoses);
    // #endregion
}

export function rebuildNow(trees: SceneTrees, mesh: number): void {
    // #region rebuild
    // After a big pose change (a ragdoll, a cut): rebuilt from the latest GPU pose at the next update, drift or not.
    if (!trees.rebuild(mesh)) console.log('nothing to rebuild from: no subgroups, no GPU pose or no tree yet');
    // #endregion
}

export async function placeOwnTree(device: GPUDevice, crate: MeshGeometry, crateLayout: GpuLayoutMeshBvh, matrix: Float32Array): Promise<SceneTrees> {
    // #region place-tree
    const trees = await SceneTrees.create(device);
    const mesh = trees.addMesh(crate);
    // A tree you built (another device, a file, any builder of the GPU layout) from the same geometry:
    // given before the first update, the mesh starts no builds; later, its builds are cancelled or dropped.
    trees.placeTree(mesh, crateLayout);
    trees.addInstance({ mesh, objectToWorld: matrix });
    // The next update places it: trees.meshStatus(mesh).builtBy === 'app'.
    // #endregion
    return trees;
}

export async function gpuOnly(device: GPUDevice): Promise<SceneTrees> {
    // #region gpu-only
    // GPU trees only (the default, spelled out): tinybvh builds just the meshes the GPU refuses (and every mesh without subgroups).
    const trees = await SceneTrees.create(device, { refine: false });
    // #endregion
    return trees;
}

export async function options(device: GPUDevice): Promise<SceneTrees> {
    // #region options
    const trees = await SceneTrees.create(device, {
        gpuFirstTrees: true, // H-PLOC trees first on a device with subgroups (default)
        gpuMaxBatchBytes: 256 * 1024 * 1024, // the build-peak cap (default); Infinity: one batch
        workers: { size: 4 }, // the tinybvh worker pool, or a pool of your own
        topLevel: 'auto', // the GPU top level with subgroups, the CPU one without (default)
        mergeStaticInstances: true, // the default: static instances merge as their meshes start building
        triangleLeaves: 'records', // the default; or 'indexed' (16-byte triangles)
        nodeFormat: 'quantized', // the default; or 'f32' (64-byte nodes)
    });
    // #endregion
    return trees;
}

// #region refit-top
import { GpuBvhRefit, leafSlotsOf, parentSlotsOf, type GpuLayoutMeshBvh } from '@pmndrs/bvh';

// #endregion

export async function refitTop(device: GPUDevice, layout: GpuLayoutMeshBvh, pass: GPUComputePassEncoder, treeBuffer: GPUBuffer, primitiveBoxes: GPUBuffer): Promise<void> {
    // #region refit-top
    const refit = new GpuBvhRefit(device);
    await refit.prepare();

    // Once per tree shape, from a CPU copy of the tree:
    const words = new Uint32Array(layout.nodes);
    refit.setShape({
        nodeWordOffset: 0,
        nodeCount: layout.nodeCount,
        parentSlots: parentSlotsOf(words, 0, layout.nodeCount, layout.parents),
        leafSlots: leafSlotsOf(words, 0, layout.nodeCount),
        generation: 1,
    });

    // Every frame, after a pass wrote one box per primitive (8 floats: min x, y, z, unused,
    // max x, y, z, unused), in the order the tree's leaves index them:
    refit.encode(pass, treeBuffer, primitiveBoxes);
    // #endregion
}

// #region refit-mesh
import { GpuMeshRefit } from '@pmndrs/bvh';

// #endregion

export async function refitMesh(
    device: GPUDevice,
    layout: GpuLayoutMeshBvh,
    nodeBuffer: GPUBuffer,
    triangleBuffer: GPUBuffer,
    skinnedPositions: GPUBuffer,
    indexBuffer: GPUBuffer,
    vertexCount: number,
): Promise<void> {
    // #region refit-mesh
    const meshRefit = new GpuMeshRefit(device, { diagnostics: true });
    await meshRefit.prepare();
    // Once, from a CPU copy of the tree (any builder's), in its own buffers:
    meshRefit.setTree(layout);
    // For a mesh inside a scene's buffers, the placement says where, and in what node format:
    // meshRefit.setTree(layout, meshRefitPlacement(scene, meshIndex));

    // Every frame, after the pass that writes the moved vertices:
    meshRefit.pollStats(); // maps an earlier frame's stats copy, without waiting
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    meshRefit.encode(pass, { nodes: nodeBuffer, triangles: triangleBuffer }, { positionBuffer: skinnedPositions, vertexCount, indexBuffer, indexFormat: 'uint32' });
    pass.end();
    meshRefit.copyStats(encoder); // with diagnostics only
    device.queue.submit([encoder.finish()]);

    // A frame or two late: the refit tree's SAH cost over its root's area. Rebuild when it drifts up.
    const cost = meshRefit.latestStats?.relativeCost;
    // #endregion
    console.log(cost);
}
