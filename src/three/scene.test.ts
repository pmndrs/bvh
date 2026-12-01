/**
 * @pmndrs/bvh/three scenes in Node: three objects to buildTraceScene inputs.
 * The oracle is three itself: the CPU walk over the converted scene must find
 * the hits three's own Raycaster finds (same object, instance, face and
 * distance), on random rays through a scene with every kind of mesh the
 * converter reads. Then the SceneTrees sync, against a recording stand-in.
 */

import {
    BackSide,
    BatchedMesh,
    BoxGeometry,
    BufferAttribute,
    BufferGeometry,
    DoubleSide,
    FrontSide,
    Group,
    InstancedMesh,
    InterleavedBuffer,
    InterleavedBufferAttribute,
    Matrix4,
    Mesh,
    MeshBasicMaterial,
    Object3D,
    Quaternion,
    Raycaster,
    SphereGeometry,
    TorusKnotGeometry,
    Vector3,
    type Intersection,
    type Side,
} from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createFakeGpu } from '../../tests/support/fake-gpu.ts';
import { SceneTrees } from '../scene/scene-trees.ts';
import { NO_MATERIAL, TRIANGLE_FLAG_FILTER } from '../gpu-layout.ts';
import { createTinyBvhBuilder } from '../tinybvh.ts';
import { createCpuTracer } from '../trace/cpu-traversal.ts';
import { buildMeshBvhWithTinyBvh } from '../trace/mesh-bvh-topology.ts';
import type { MeshGeometry } from '../trace/mesh-bvh.ts';
import { createRandom } from '../trace/oracle-fixtures.ts';
import { buildTraceScene } from '../trace/scene-assembly.ts';
import type { Mat4 } from '../trace/top-level.ts';
import type { SceneInstanceChange, SceneInstanceDescriptor } from '../scene/scene-trees.ts';
import { bvhSceneFromObject3D, effectivelyVisible, rayMaskFromLayers, threeFaceIndex, threeGroupOf, threeMaterialOf, threeTriangleRanges, type BvhThreeScene, type BvhThreeSource } from './scene.ts';
import { prepareBoundsTrees } from './raycast.ts';
import { BvhSceneRaycaster } from './scene-raycast.ts';
import { SceneTreesObject3DSync, type SceneTreesTarget } from './scene-trees-sync.ts';

const tinyBvh = await createTinyBvhBuilder();
const build = (geometry: MeshGeometry) => buildMeshBvhWithTinyBvh(geometry, tinyBvh);
const material = () => new MeshBasicMaterial({ side: DoubleSide });

function place(object: Object3D, random: () => number, extent = 6): Object3D {
    object.position.set((random() - 0.5) * extent, (random() - 0.5) * extent, (random() - 0.5) * extent);
    object.quaternion.setFromAxisAngle(new Vector3(random(), random(), random()).normalize(), random() * 6);
    const s = 0.5 + random();
    object.scale.set(s, random() < 0.2 ? -s : s * (0.7 + random() * 0.6), s);
    return object;
}

/** Every kind of mesh the converter reads, in a hierarchy, with hidden and off-layer ones. */
function testScene(seed: number): Group {
    const random = createRandom(seed);
    const root = new Group();
    const parent = place(new Group(), random, 2);
    root.add(parent);
    // Indexed, shared by two meshes.
    const knot = new TorusKnotGeometry(0.8, 0.25, 40, 6);
    parent.add(place(new Mesh(knot, material()), random), place(new Mesh(knot, material()), random));
    // Non-indexed.
    root.add(place(new Mesh(new SphereGeometry(0.7, 10, 8).toNonIndexed(), material()), random));
    // A draw range (indexed, start not a multiple of 3 triangles' worth of groups).
    const ranged = new SphereGeometry(0.9, 12, 10);
    ranged.setDrawRange(30, 300);
    root.add(place(new Mesh(ranged, material()), random));
    // Groups with an array of materials.
    const box = new BoxGeometry(1.2, 0.8, 1, 2, 2, 2);
    const materials = [material(), material(), material(), material(), material(), material()];
    root.add(place(new Mesh(box, materials), random));
    // Interleaved positions.
    const interleaved = new BufferGeometry();
    const source = new SphereGeometry(0.6, 8, 6);
    const data = new Float32Array(source.attributes.position.count * 4);
    for (let i = 0; i < source.attributes.position.count; i++) data.set([source.attributes.position.getX(i), source.attributes.position.getY(i), source.attributes.position.getZ(i), 0], i * 4);
    interleaved.setAttribute('position', new InterleavedBufferAttribute(new InterleavedBuffer(data, 4), 3, 0));
    interleaved.setIndex(new BufferAttribute(Uint16Array.from(source.index!.array), 1));
    root.add(place(new Mesh(interleaved, material()), random));
    // InstancedMesh, count below its capacity.
    const instanced = new InstancedMesh(new BoxGeometry(0.4, 0.4, 0.4), material(), 12);
    const matrix = new Matrix4();
    for (let i = 0; i < 12; i++) {
        const dummy = place(new Object3D(), random, 8);
        dummy.updateMatrix();
        instanced.setMatrixAt(i, dummy.matrix);
    }
    instanced.count = 9;
    root.add(place(instanced, random, 1));
    // BatchedMesh: two geometries, four instances, one hidden.
    const batched = new BatchedMesh(4, 2000, 6000, material());
    const a = batched.addGeometry(new SphereGeometry(0.5, 8, 6));
    const b = batched.addGeometry(new BoxGeometry(0.6, 0.3, 0.9));
    for (const geometryId of [a, b, b, a]) {
        const id = batched.addInstance(geometryId);
        const dummy = place(new Object3D(), random, 7);
        dummy.updateMatrix();
        batched.setMatrixAt(id, matrix.copy(dummy.matrix));
    }
    batched.setVisibleAt(2, false);
    root.add(place(batched, random, 1));
    // Hidden (through its parent) and on layer 1 only.
    const hiddenParent = new Group();
    hiddenParent.visible = false;
    hiddenParent.add(place(new Mesh(new BoxGeometry(2, 2, 2), material()), random));
    root.add(hiddenParent);
    const offLayer = place(new Mesh(new BoxGeometry(1.5, 1.5, 1.5), material()), random);
    offLayer.layers.set(1);
    root.add(offLayer);
    root.updateMatrixWorld(true);
    return root;
}

function triangleCountOf(mesh: MeshGeometry): number {
    return (mesh.indices ? mesh.indices.length : mesh.positions.length / 3) / 3;
}

/** three's first hit on visible objects (its Raycaster ignores `visible`). */
function threeFirstHit(raycaster: Raycaster, root: Object3D): Intersection | null {
    // three reports a triangle that reads past the index at a NaN distance (and its sort is then unordered): dropped.
    const hits = raycaster.intersectObject(root, true).filter((hit) => !Number.isNaN(hit.distance));
    hits.sort((a, b) => a.distance - b.distance);
    for (const hit of hits) if (effectivelyVisible(hit.object)) return hit;
    return null;
}

/**
 * `sided`: every instance's material index is its three material's `side`,
 * and a triangle filter culls as three does (FrontSide lets back faces
 * through, BackSide front faces), on `frontFace`.
 */
async function compareWithThree(scene: BvhThreeScene, root: Object3D, seed: number, rays = 3000, merge = false, sided = false) {
    const meshes = sided ? scene.meshes.map((mesh) => ({ ...mesh, triangleFlags: new Uint32Array(triangleCountOf(mesh)).fill(TRIANGLE_FLAG_FILTER) })) : scene.meshes;
    const trace = await buildTraceScene(meshes, scene.instances, { build, mergeStaticInstances: merge });
    const tracer = createCpuTracer(
        trace,
        sided
            ? {
                  triangleFilter: (candidate) => {
                      // A multi-material mesh's side is its triangle's (its group's material), else the instance's.
                      const instance = scene.instances[candidate.instance];
                      const own = scene.meshes[instance.meshIndex].triangleMaterials?.[candidate.triangle];
                      const side = (own !== undefined && own !== 0xffff ? own : instance.material) as Side;
                      return (side === FrontSide && !candidate.frontFace) || (side === BackSide && candidate.frontFace);
                  },
              }
            : {},
    );
    const random = createRandom(seed);
    const raycaster = new Raycaster();
    const mask = rayMaskFromLayers(raycaster.layers);
    let hits = 0;
    let ties = 0;
    const problems: string[] = [];
    for (let r = 0; r < rays; r++) {
        const origin = new Vector3((random() - 0.5) * 16, (random() - 0.5) * 16, (random() - 0.5) * 16);
        const target = new Vector3((random() - 0.5) * 6, (random() - 0.5) * 6, (random() - 0.5) * 6);
        const direction = target.sub(origin).normalize();
        raycaster.set(origin, direction);
        const expected = threeFirstHit(raycaster, root);
        const ours = tracer.closest({ origin: origin.toArray(), direction: direction.toArray(), tMin: 0, tMax: 1e30 }, { mask });
        if (!expected || !ours) {
            if (expected || ours) problems.push(`ray ${r}: three ${expected ? expected.distance : 'miss'}, ours ${ours ? ours.t : 'miss'}`);
            continue;
        }
        hits++;
        const source = scene.sources[ours.instanceIndex];
        const faceIndex = threeFaceIndex(scene.meshSources[source.mesh], ours.triangleIndex);
        const expectedInstance = expected.instanceId ?? expected.batchId ?? -1;
        const same = source.object === expected.object && source.instanceId === expectedInstance && faceIndex === expected.faceIndex;
        const closeT = Math.abs(ours.t - expected.distance) <= 1e-4 * Math.max(1, expected.distance);
        if (!closeT) problems.push(`ray ${r}: t ${ours.t} vs three ${expected.distance}`);
        else if (!same) ties++; // the same distance on another triangle: an edge or a coincident face
    }
    return { hits, ties, problems };
}

describe('bvhSceneFromObject3D', () => {
    it("finds three's Raycaster hits: indexed, non-indexed, draw ranges, groups, interleaved, InstancedMesh, BatchedMesh, hidden, layers", async () => {
        const root = testScene(7);
        const scene = bvhSceneFromObject3D(root);
        // Two knots share one mesh; the hidden box and the off-layer box are instances too.
        const { hits, ties, problems } = await compareWithThree(scene, root, 11);
        expect(problems).toEqual([]);
        expect(hits).toBeGreaterThan(500);
        expect(ties).toBeLessThan(hits * 0.01);
    });

    it("finds three's hits on draw ranges and groups off a multiple of 3, overlapping groups and partial tails", async () => {
        const random = createRandom(31);
        const root = new Group();
        for (const [start, count] of [[4, 301], [2, 200], [301, 1e9]]) {
            const geometry = new SphereGeometry(0.9, 14, 10);
            geometry.setDrawRange(start, count);
            root.add(place(new Mesh(geometry, material()), random));
        }
        const flat = new TorusKnotGeometry(0.7, 0.25, 30, 6).toNonIndexed();
        flat.setDrawRange(7, 400);
        root.add(place(new Mesh(flat, material()), random));
        const grouped = new TorusKnotGeometry(0.8, 0.3, 32, 6);
        grouped.clearGroups();
        grouped.addGroup(0, 100, 0);
        grouped.addGroup(50, 101, 1);
        grouped.addGroup(151, 200, 2);
        grouped.addGroup(352, 9e9, 0);
        grouped.setDrawRange(1, 600);
        root.add(place(new Mesh(grouped, [material(), material(), material()]), random));
        const instanced = new InstancedMesh(new SphereGeometry(0.5, 10, 8), material(), 6);
        instanced.geometry.setDrawRange(5, 250);
        for (let i = 0; i < 6; i++) {
            const dummy = place(new Object3D(), random, 8);
            dummy.updateMatrix();
            instanced.setMatrixAt(i, dummy.matrix);
        }
        root.add(instanced);
        root.updateMatrixWorld(true);
        const scene = bvhSceneFromObject3D(root);
        expect(scene.meshSources.some((source) => source.start % 3 !== 0)).toBe(true);
        const { hits, ties, problems } = await compareWithThree(scene, root, 32);
        expect(problems).toEqual([]);
        expect(hits).toBeGreaterThan(300);
        expect(ties).toBeLessThan(hits * 0.03);
    });

    it('gives the same hits with every instance static and merged', async () => {
        const root = testScene(8);
        const scene = bvhSceneFromObject3D(root, { static: true });
        expect(scene.instances.every((instance) => instance.static)).toBe(true);
        const { hits, ties, problems } = await compareWithThree(scene, root, 12, 1500, true);
        expect(problems).toEqual([]);
        expect(hits).toBeGreaterThan(200);
        expect(ties).toBeLessThan(hits * 0.01);
    });

    it("culls single-sided materials as three does, mirrored objects and instances included (frontFace)", async () => {
        const random = createRandom(21);
        const root = new Group();
        const sides: Side[] = [FrontSide, BackSide, FrontSide, BackSide, DoubleSide];
        const knot = new TorusKnotGeometry(0.8, 0.25, 40, 6);
        for (let i = 0; i < 10; i++) {
            const mesh = place(new Mesh(i % 2 ? knot : new SphereGeometry(0.8, 10, 8).toNonIndexed(), new MeshBasicMaterial({ side: sides[i % 5] })), random);
            if (i < 4) mesh.scale.x = -Math.abs(mesh.scale.x); // mirrored
            root.add(mesh);
        }
        // An InstancedMesh with FrontSide, half of its instances mirrored.
        const instanced = new InstancedMesh(new BoxGeometry(0.6, 0.4, 0.5, 2, 2, 2), new MeshBasicMaterial({ side: FrontSide }), 12);
        for (let i = 0; i < 12; i++) {
            const dummy = place(new Object3D(), random, 8);
            if (i % 2 === 0) dummy.scale.y = -Math.abs(dummy.scale.y);
            dummy.updateMatrix();
            instanced.setMatrixAt(i, dummy.matrix);
        }
        root.add(instanced);
        // Groups whose materials differ in side.
        root.add(place(new Mesh(new BoxGeometry(1.2, 0.8, 1, 2, 2, 2), [0, 1, 2, 3, 4, 5].map((i) => new MeshBasicMaterial({ side: sides[i % 5] }))), random));
        root.updateMatrixWorld(true);
        const scene = bvhSceneFromObject3D(root, { material: (_mesh, info) => info.threeMaterial!.side });
        const mirrored = scene.instances.filter((instance) => {
            const m = instance.objectToWorld;
            return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]) < 0;
        });
        expect(mirrored.length).toBeGreaterThanOrEqual(10);
        const { hits, ties, problems } = await compareWithThree(scene, root, 22, 3000, false, true);
        expect(problems).toEqual([]);
        expect(hits).toBeGreaterThan(500);
        expect(ties).toBeLessThan(hits * 0.01);
        // Without the filter, rays stop on the culled sides three skips: the conversion alone doesn't cull.
        const unculled = await compareWithThree(scene, root, 22, 3000);
        expect(unculled.problems.length).toBeGreaterThan(0);
    });

    it('shares one compacted position array between the groups of an interleaved geometry', () => {
        const source = new BoxGeometry(1, 1, 1, 2, 2, 2);
        const count = source.attributes.position.count;
        const data = new Float32Array(count * 5);
        for (let i = 0; i < count; i++) data.set([source.attributes.position.getX(i), source.attributes.position.getY(i), source.attributes.position.getZ(i)], i * 5);
        const geometry = new BufferGeometry();
        geometry.setAttribute('position', new InterleavedBufferAttribute(new InterleavedBuffer(data, 5), 3, 0));
        geometry.setIndex(source.index);
        for (const group of source.groups) geometry.addGroup(group.start, group.count, group.materialIndex);
        const mesh = new Mesh(geometry, [0, 1, 2, 3, 4, 5].map(() => material()));
        mesh.updateMatrixWorld();
        const scene = bvhSceneFromObject3D(mesh);
        // One mesh of the six groups.
        expect(scene.meshes).toHaveLength(1);
        expect(scene.meshSources[0].groups).toHaveLength(6);
        expect(scene.meshes[0].positions.length).toBe(count * 3);
        // A second conversion reuses it while the data's version holds, and compacts again after an edit.
        expect(bvhSceneFromObject3D(mesh).meshes[0].positions).toBe(scene.meshes[0].positions);
        geometry.attributes.position.setX(0, 9);
        (geometry.attributes.position as InterleavedBufferAttribute).data.needsUpdate = true;
        const edited = bvhSceneFromObject3D(mesh).meshes[0].positions;
        expect(edited).not.toBe(scene.meshes[0].positions);
        expect(edited[0]).toBe(9);
    });

    it('shares one mesh per geometry and range, and keeps instance order', () => {
        const root = testScene(9);
        const scene = bvhSceneFromObject3D(root);
        const knots = scene.sources.filter((source) => (source.object.geometry as TorusKnotGeometry).type === 'TorusKnotGeometry');
        expect(knots).toHaveLength(2);
        expect(knots[0].mesh).toBe(knots[1].mesh);
        scene.instances.forEach((instance, index) => {
            expect(instance.instanceIndex).toBe(index);
            expect(instance.meshIndex).toBe(scene.sources[index].mesh);
        });
        // 9 of the InstancedMesh's 12, 4 batched instances (one hidden), the box's 6 groups in one mesh and instance.
        expect(scene.sources.filter((source) => (source.object as InstancedMesh).isInstancedMesh)).toHaveLength(9);
        expect(scene.sources.filter((source) => (source.object as BatchedMesh).isBatchedMesh)).toHaveLength(4);
        const grouped = scene.meshSources.filter((source) => source.groups);
        expect(grouped).toHaveLength(1);
        expect(grouped[0].groups!.map((range) => range.materialIndex)).toEqual([0, 1, 2, 3, 4, 5]);
    });

    it('maps visibility, layers and materials', () => {
        const root = new Group();
        const geometry = new BoxGeometry();
        const shown = new Mesh(geometry, material());
        const hidden = new Mesh(geometry, material());
        hidden.visible = false;
        const layered = new Mesh(geometry, material());
        layered.layers.enable(3);
        layered.layers.enable(9);
        const high = new Mesh(geometry, material());
        high.layers.set(12);
        root.add(shown, hidden, layered, high);
        root.updateMatrixWorld(true);
        const scene = bvhSceneFromObject3D(root, { material: (mesh) => root.children.indexOf(mesh) * 10 });
        expect(scene.instances.map((instance) => instance.visible)).toEqual([true, false, true, true]);
        expect(scene.instances.map((instance) => instance.mask)).toEqual([0x01, 0x01, 0x09, 0x00]);
        expect(scene.instances.map((instance) => instance.material)).toEqual([0, 10, 20, 30]);
        expect(bvhSceneFromObject3D(root, { layers: false }).instances.map((instance) => instance.mask)).toEqual([0xff, 0xff, 0xff, 0xff]);
        expect(() => bvhSceneFromObject3D(root, { material: () => 70000 })).toThrow(RangeError);
    });

    it("reads the triangle ranges three's raycast reads", () => {
        const geometry = new BoxGeometry(1, 1, 1, 1, 1, 1); // 6 groups of 6 indices
        expect(threeTriangleRanges(geometry, material()).map((r) => [r.start, r.count])).toEqual([[0, 36]]);
        // three steps 4, 7, ..., 22 (< 24): seven triangles, the last reading indices 22-24.
        geometry.setDrawRange(4, 20);
        expect(threeTriangleRanges(geometry, material()).map((r) => [r.start, r.count])).toEqual([[4, 21]]);
        const materials = [material(), material(), material()];
        // Groups 0-5 use materials 0-5; only 0-2 exist, clipped to [4, 24). Group 0 keeps one triangle, 4-6.
        expect(threeTriangleRanges(geometry, materials).map((r) => [r.start, r.count, r.group])).toEqual([
            [4, 3, 0],
            [6, 6, 1],
            [12, 6, 2],
        ]);
        // A triangle that would read past the index is dropped: 31, 34 read 31-36, but 34 reads 34-36 (36 is past the end).
        geometry.setDrawRange(31, 100);
        expect(threeTriangleRanges(geometry, material()).map((r) => [r.start, r.count])).toEqual([[31, 3]]);
        geometry.setDrawRange(-4, 9); // three starts at 0 (max(0, start)) and steps 0, 3 (< 5)
        expect(threeTriangleRanges(geometry, material()).map((r) => [r.start, r.count])).toEqual([[0, 6]]);
        const noGroups = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(9), 3));
        expect(threeTriangleRanges(noGroups, materials)).toEqual([]);
    });
});

/** Records what the sync asks of SceneTrees. */
class RecordingTrees implements SceneTreesTarget {
    readonly log: string[] = [];
    readonly meshes = new Map<number, MeshGeometry>();
    readonly instances = new Map<number, SceneInstanceDescriptor>();
    private next = 0;
    addMesh(geometry: MeshGeometry): number {
        const handle = this.next++;
        this.meshes.set(handle, geometry);
        this.log.push(`addMesh ${handle}`);
        return handle;
    }
    removeMesh(mesh: number): void {
        this.meshes.delete(mesh);
        this.log.push(`removeMesh ${mesh}`);
    }
    addInstance(descriptor: SceneInstanceDescriptor): number {
        const handle = this.next++;
        this.instances.set(handle, descriptor);
        this.log.push(`addInstance ${handle}`);
        return handle;
    }
    setTransform(instance: number, objectToWorld: Mat4): void {
        this.instances.set(instance, { ...this.instances.get(instance)!, objectToWorld: Array.from(objectToWorld) });
        this.log.push(`setTransform ${instance}`);
    }
    setInstance(instance: number, change: SceneInstanceChange): void {
        this.log.push(`setInstance ${instance} ${JSON.stringify(change)}`);
    }
    removeInstance(instance: number): void {
        this.instances.delete(instance);
        this.log.push(`removeInstance ${instance}`);
    }
}

describe('SceneTreesObject3DSync', () => {
    it('adds the scene, pushes only moved and changed non-static instances, and follows adds and removals', () => {
        const root = new Group();
        const geometry = new BoxGeometry();
        const moving = new Mesh(geometry, material());
        const still = new Mesh(geometry, material());
        const instanced = new InstancedMesh(new SphereGeometry(0.5, 6, 4), material(), 3);
        root.add(moving, still, instanced);
        root.updateMatrixWorld(true);
        const trees = new RecordingTrees();
        const sync = new SceneTreesObject3DSync(trees, root, { static: (object) => object === still });
        expect(trees.meshes.size).toBe(2);
        expect(trees.instances.size).toBe(5);
        expect(sync.sourceOf([...trees.instances.keys()][0])?.object).toBe(moving);

        trees.log.length = 0;
        expect(sync.update()).toMatchObject({ moved: 0, changed: 0 });
        expect(trees.log).toEqual([]);

        moving.position.x = 3;
        still.position.x = 3; // static: never pushed
        instanced.setMatrixAt(1, new Matrix4().compose(new Vector3(0, 2, 0), new Quaternion(), new Vector3(1, 1, 1)));
        instanced.instanceMatrix.needsUpdate = true;
        moving.layers.enable(2);
        root.updateMatrixWorld(true);
        expect(sync.update()).toMatchObject({ moved: 2, changed: 1 });
        expect(trees.log.filter((line) => line.startsWith('setTransform'))).toHaveLength(2);
        expect(trees.log).toContain(`setInstance ${[...trees.instances.keys()][0]} {"mask":5}`);
        const movedDescriptor = trees.instances.get([...trees.instances.keys()][0])!;
        expect(movedDescriptor.objectToWorld[12]).toBe(3);

        trees.log.length = 0;
        moving.visible = false;
        expect(sync.update()).toMatchObject({ moved: 0, changed: 1 });
        expect(trees.log).toEqual([`setInstance ${[...trees.instances.keys()][0]} {"visible":false}`]);

        // A new mesh, a removed one, and the InstancedMesh's count lowered.
        trees.log.length = 0;
        root.remove(still);
        root.add(new Mesh(new SphereGeometry(1, 5, 4), material()));
        instanced.count = 2;
        root.updateMatrixWorld(true);
        expect(sync.sync()).toMatchObject({ added: 1, removed: 2, meshesAdded: 1, meshesRemoved: 0 });
        expect(trees.instances.size).toBe(4);
        root.remove(moving);
        expect(sync.sync()).toMatchObject({ removed: 1, meshesRemoved: 1 });
        expect(trees.meshes.size).toBe(2);

        sync.dispose();
        expect(trees.instances.size).toBe(0);
        expect(trees.meshes.size).toBe(0);
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function mergingTrees() {
        const gpu = createFakeGpu();
        const trees = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, topLevel: 'cpu', mergeStaticInstances: true });
        const frame = async () => {
            let encoder = gpu.createEncoder();
            trees.update(encoder);
            gpu.submit(encoder);
            await trees.whenBuilt();
            encoder = gpu.createEncoder();
            trees.update(encoder);
            gpu.submit(encoder);
        };
        return { trees, frame };
    }

    it('with merged static content (real SceneTrees): new users of a merged-away mesh reuse it, and merged objects are kept with one warning', async () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const { trees, frame } = await mergingTrees();
        const root = new Group();
        const geometry = new BoxGeometry(1, 1, 1, 2, 2, 2);
        const a = new Mesh(geometry, material());
        const changing = new Mesh(new SphereGeometry(0.5, 6, 4), material());
        const grouped = new Mesh(new BoxGeometry(), [0, 1, 2, 3, 4, 5].map(() => material()));
        root.add(a, changing, grouped);
        root.updateMatrixWorld(true);
        const sync = new SceneTreesObject3DSync(trees, root, { static: (object) => !object.userData.moves });
        await frame();
        expect(trees.counts.mergedGroups).toBe(1);
        const aHandle = [...Array(trees.counts.instances).keys()].find((handle) => sync.sourceOf(handle)?.object === a)!;
        expect(trees.meshStatus(sync.sourceOf(aHandle)!.mesh).mergedInto).not.toBeNull();
        expect(trees.instanceStatus(aHandle).mergedInto).not.toBeNull();

        // A dynamic clone on the merged-away geometry, and a late static one.
        const b = a.clone();
        b.userData.moves = true;
        const c = a.clone();
        root.add(b, c);
        root.updateMatrixWorld(true);
        const meshes = trees.counts.meshes;
        const counts = sync.sync();
        // The merged-away mesh is used again (SceneTrees builds it a tree from the geometry it kept): no second mesh of
        // the same geometry (before 2026-12 the sync added one, and the merged-away mesh stayed, holding its geometry).
        expect(counts).toMatchObject({ added: 2, meshesAdded: 0, removed: 0, skipped: 0 });
        expect(trees.counts.meshes).toBe(meshes);
        const bHandle = [...Array(64).keys()].find((handle) => sync.sourceOf(handle)?.object === b)!;
        expect(sync.sourceOf(bHandle)!.mesh).toBe(sync.sourceOf(aHandle)!.mesh);
        expect(trees.meshStatus(sync.sourceOf(bHandle)!.mesh).mergedInto).toBeNull();
        b.position.x = 4;
        root.updateMatrixWorld(true);
        expect(sync.update()).toMatchObject({ moved: 1 });
        await frame();

        // Removing a merged object, or changing a merged object's geometry or groups: skipped, one warning each, no throw.
        root.remove(a);
        changing.geometry = new SphereGeometry(0.7, 6, 4);
        grouped.geometry.clearGroups();
        grouped.geometry.addGroup(0, 36, 1);
        root.updateMatrixWorld(true);
        expect(() => sync.sync()).not.toThrow();
        expect(warn).toHaveBeenCalledTimes(3);
        expect(String(warn.mock.calls[0][0])).toMatch(/merged static content/);
        expect(() => sync.sync()).not.toThrow();
        expect(warn).toHaveBeenCalledTimes(3);
        expect(sync.sourceOf(aHandle)?.object).toBe(a); // rays still hit it

        // Later syncs still work: remove the dynamic clone, add another.
        root.remove(b);
        const d = new Mesh(new SphereGeometry(0.3, 5, 4), material());
        d.userData.moves = true;
        root.add(d);
        root.updateMatrixWorld(true);
        expect(sync.sync()).toMatchObject({ added: 1, removed: 1 });
        await frame();
        expect(() => sync.dispose()).not.toThrow();
        trees.dispose();
    });

    it('keeps its records consistent when SceneTrees throws partway through a sync', () => {
        const trees = new RecordingTrees();
        const root = new Group();
        const geometry = new BoxGeometry();
        root.add(new Mesh(geometry, material()));
        root.updateMatrixWorld(true);
        const sync = new SceneTreesObject3DSync(trees, root);
        const extra = new Mesh(new SphereGeometry(1, 5, 4), material());
        root.add(extra);
        const addInstance = trees.addInstance.bind(trees);
        trees.addInstance = () => {
            throw new Error('out of slots');
        };
        expect(() => sync.sync()).toThrow(/out of slots/);
        trees.addInstance = addInstance;
        expect(sync.sync()).toMatchObject({ added: 1, meshesAdded: 0 });
        root.remove(extra);
        expect(sync.sync()).toMatchObject({ removed: 1, meshesRemoved: 1 });
        expect(trees.meshes.size).toBe(1);
        expect(() => new SceneTreesObject3DSync(trees, root, { material: () => -1 })).toThrow(RangeError);
    });

    it('update() skips unchanged objects, reads materials at sync() only, and sees parent moves and parent visibility', () => {
        const trees = new RecordingTrees();
        const root = new Group();
        const parent = new Group();
        const child = new Mesh(new BoxGeometry(), material());
        const instanced = new InstancedMesh(new SphereGeometry(0.5, 6, 4), material(), 4);
        parent.add(child, instanced);
        root.add(parent);
        root.updateMatrixWorld(true);
        let materialCalls = 0;
        const sync = new SceneTreesObject3DSync(trees, root, {
            material: () => {
                materialCalls++;
                return 1;
            },
        });
        const callsAtSync = materialCalls;
        trees.log.length = 0;
        for (let frame = 0; frame < 3; frame++) expect(sync.update()).toMatchObject({ moved: 0, changed: 0 });
        expect(trees.log).toEqual([]);
        expect(materialCalls).toBe(callsAtSync);

        // An InstancedMesh's matrices read only when instanceMatrix.version moved.
        const array = instanced.instanceMatrix.array as Float32Array;
        const reads = vi.fn();
        const proxy = new Proxy(array, { get: (target, key) => (reads(key), Reflect.get(target, key)) });
        (instanced.instanceMatrix as unknown as { array: Float32Array }).array = proxy as Float32Array;
        sync.update();
        expect(reads).not.toHaveBeenCalled();
        (instanced.instanceMatrix as unknown as { array: Float32Array }).array = array;

        parent.position.y = 2;
        root.updateMatrixWorld(true);
        expect(sync.update()).toMatchObject({ moved: 5, changed: 0 });
        trees.log.length = 0;
        expect(sync.update()).toMatchObject({ moved: 0, changed: 0 });

        parent.visible = false;
        expect(sync.update()).toMatchObject({ moved: 0, changed: 5 });
        expect(trees.log.every((line) => line.endsWith('{"visible":false}'))).toBe(true);
        expect(materialCalls).toBe(callsAtSync);
    });
});

describe('bvhSceneFromObject3D with multi-material meshes', () => {
    it('turns a multi-material mesh into one mesh whose triangles carry their groups\' materials (through the material callback), and maps hits back to the groups', async () => {
        const geometry = new BoxGeometry(1, 1, 1, 2, 2, 2);
        const materials = [0, 1, 2, 3, 4, 5].map(() => material());
        const box = new Mesh(geometry, materials);
        // Another object on the same geometry and materials shares the mesh; a third with other answers gets its own.
        const twin = new Mesh(geometry, materials);
        twin.position.set(3, 0, 0);
        const other = new Mesh(geometry, materials);
        other.position.set(-3, 0, 0);
        const root = new Group();
        root.add(box, twin, other);
        root.updateMatrixWorld(true);
        const scene = bvhSceneFromObject3D(root, {
            // Group 2 (materialIndex 2) has none: its triangles fall back to the instance's (none here).
            material: (mesh, info) => (info.materialIndex === 2 ? undefined : (mesh === other ? 100 : 10) + info.materialIndex),
        });
        expect(scene.instances).toHaveLength(3);
        expect(scene.meshes).toHaveLength(2);
        expect(scene.instances.map((instance) => instance.material)).toEqual([undefined, undefined, undefined]);
        expect(scene.sources.map((source) => [source.mesh, source.group, source.materialIndex])).toEqual([[0, -1, -1], [0, -1, -1], [1, -1, -1]]);
        const source = scene.meshSources[0];
        expect(source.groups!.map((range) => [range.group, range.materialIndex, range.material])).toEqual([[0, 0, 10], [1, 1, 11], [2, 2, undefined], [3, 3, 13], [4, 4, 14], [5, 5, 15]]);
        const perGroup = geometry.groups[0].count / 3;
        expect(Array.from(scene.meshes[0].triangleMaterials!)).toEqual([10, 11, 0xffff, 13, 14, 15].flatMap((value) => new Array<number>(perGroup).fill(value)));
        expect(Array.from(scene.meshes[1].triangleMaterials!).slice(0, perGroup)).toEqual(new Array<number>(perGroup).fill(100));

        // Traced: each hit's material is its group's, and its triangle maps back to three's face and group.
        const trace = await buildTraceScene(scene.meshes, scene.instances, { build });
        const tracer = createCpuTracer(trace);
        const raycaster = new Raycaster();
        const random = createRandom(41);
        let hits = 0;
        for (let r = 0; r < 600; r++) {
            const origin = new Vector3((random() - 0.5) * 12, (random() - 0.5) * 6, (random() - 0.5) * 6);
            const direction = new Vector3((random() - 0.5) * 6, (random() - 0.5) * 2, (random() - 0.5) * 2).sub(origin).normalize();
            raycaster.set(origin, direction);
            const expected = threeFirstHit(raycaster, root);
            const ours = tracer.closest({ origin: origin.toArray(), direction: direction.toArray(), tMin: 0, tMax: 1e30 });
            if (!expected || !ours || Math.abs(ours.t - expected.distance) > 1e-4) continue;
            const hitSource = scene.sources[ours.instanceIndex];
            const meshSource = scene.meshSources[hitSource.mesh];
            if (threeFaceIndex(meshSource, ours.triangleIndex) !== expected.faceIndex) continue; // an edge tie
            hits++;
            const group = threeGroupOf(meshSource, ours.triangleIndex)!;
            expect(group.materialIndex).toBe(expected.face!.materialIndex);
            const want = group.materialIndex === 2 ? NO_MATERIAL : (hitSource.object === other ? 100 : 10) + group.materialIndex;
            expect(ours.material).toBe(want);
        }
        expect(hits).toBeGreaterThan(100);

        // multiMaterial: 'groups' keeps one mesh and instance per group, as the sync does, the group's material on the instance.
        const split = bvhSceneFromObject3D(root, { multiMaterial: 'groups', material: (mesh, info) => (info.materialIndex === 2 ? undefined : (mesh === other ? 100 : 10) + info.materialIndex) });
        expect(split.meshes).toHaveLength(6);
        expect(split.meshes.every((mesh) => !mesh.triangleMaterials)).toBe(true);
        expect(split.instances.slice(0, 6).map((instance) => instance.material)).toEqual([10, 11, undefined, 13, 14, 15]);
        expect(split.sources.slice(0, 6).map((source) => source.group)).toEqual([0, 1, 2, 3, 4, 5]);
    });
});

describe('multi-material meshes: the scene builder, the sync and the scene raycaster fold alike', () => {
    /** A box of six groups (twice, sharing the mesh), an instanced box of six groups, a one-material sphere. */
    function multiScene() {
        const geometry = new BoxGeometry(1, 1, 1, 2, 2, 2);
        const materials = [0, 1, 2, 3, 4, 5].map(() => material());
        const root = new Group();
        const box = new Mesh(geometry, materials);
        const twin = new Mesh(geometry, materials);
        twin.position.set(3, 0, 0);
        const instanced = new InstancedMesh(new BoxGeometry(0.5, 0.5, 0.5), materials, 4);
        for (let i = 0; i < 4; i++) instanced.setMatrixAt(i, new Matrix4().makeTranslation(-3, i, 0));
        const sphere = new Mesh(new SphereGeometry(0.5, 6, 4), material());
        sphere.position.set(0, 3, 0);
        root.add(box, twin, instanced, sphere);
        root.updateMatrixWorld(true);
        return { root, box, instanced, materials };
    }
    const plain = (source: BvhThreeSource | null) => source && [source.object.id, source.instanceId, source.group, source.materialIndex, source.static];
    const byMaterialIndex = (_mesh: Mesh, info: { materialIndex: number }) => (info.materialIndex >= 0 ? 20 + info.materialIndex : undefined);

    for (const multiMaterial of [undefined, 'groups'] as const) {
        it(`instance N is the same source everywhere (multiMaterial: ${multiMaterial ?? "default 'triangles'"})`, async () => {
            await prepareBoundsTrees();
            const { root } = multiScene();
            const options = { material: byMaterialIndex, ...(multiMaterial ? { multiMaterial } : {}) };
            const scene = bvhSceneFromObject3D(root, options);
            const trees = new RecordingTrees();
            const sync = new SceneTreesObject3DSync(trees, root, options);
            const picker = new BvhSceneRaycaster(root, options);
            const handles = [...trees.instances.keys()];
            // Folded: 2 boxes + 4 instances + 1 sphere; split: 6 groups each of 6 objects, + the sphere.
            expect(scene.sources).toHaveLength(multiMaterial ? 37 : 7);
            expect(handles).toHaveLength(scene.sources.length);
            expect(picker.instanceCount).toBe(scene.sources.length);
            expect(sync.meshCount).toBe(scene.meshes.length);
            scene.sources.forEach((source, index) => {
                expect(plain(sync.sourceOf(handles[index]))).toEqual(plain(source));
                expect(plain(picker.sourceOf(index))).toEqual(plain(source));
                expect(sync.meshSourceOf(handles[index])?.groups?.length).toBe(scene.meshSources[source.mesh].groups?.length);
                expect(picker.meshSourceOf(index)?.groups?.length).toBe(scene.meshSources[source.mesh].groups?.length);
                // The same instance materials, and the same per-triangle materials on the meshes.
                expect(trees.instances.get(handles[index])!.material).toBe(scene.instances[index].material);
                expect(trees.meshes.get(sync.sourceOf(handles[index])!.mesh)!.triangleMaterials).toEqual(scene.meshes[source.mesh].triangleMaterials);
            });
            if (!multiMaterial) {
                expect(scene.sources.filter((source) => source.object.material instanceof Array).every((source) => source.group === -1 && source.materialIndex === -1)).toBe(true);
                expect(scene.meshes.filter((mesh) => mesh.triangleMaterials)).toHaveLength(2);
            }
            sync.dispose();
        });
    }

    it("threeMaterialOf and threeGroupOf take a folded hit back to object.material[i]; with the material option returning info.materialIndex, hit.material names it too", async () => {
        const { root, materials } = multiScene();
        const scene = bvhSceneFromObject3D(root, { material: (_mesh, info) => (info.materialIndex >= 0 ? info.materialIndex : undefined) });
        const tracer = createCpuTracer(await buildTraceScene(scene.meshes, scene.instances, { build }));
        const random = createRandom(9);
        let hits = 0;
        for (let r = 0; r < 800; r++) {
            const origin = new Vector3(-3.5 + 7 * random(), -0.6 + 4.2 * random(), 6);
            const hit = tracer.closest({ origin: origin.toArray(), direction: [0, 0, -1], tMin: 0, tMax: 100 });
            if (!hit) continue;
            const source = scene.sources[hit.instanceIndex];
            const meshSource = scene.meshSources[source.mesh];
            const three = threeMaterialOf(source, meshSource, hit.triangleIndex);
            if (Array.isArray(source.object.material)) {
                hits++;
                const group = threeGroupOf(meshSource, hit.triangleIndex)!;
                expect(three).toBe(materials[group.materialIndex]);
                expect(three).toBe(materials[hit.material]);
            } else {
                expect(three).toBe(source.object.material);
                expect(hit.material).toBe(NO_MATERIAL);
            }
        }
        expect(hits).toBeGreaterThan(50);
    });

    it('an InstancedMesh with a material per instance is not folded: one mesh per group, shared by every instance', async () => {
        await prepareBoundsTrees();
        const count = 2000;
        const geometry = new BoxGeometry(0.2, 0.2, 0.2);
        const many = new InstancedMesh(geometry, [0, 1, 2, 3, 4, 5].map(() => material()), count);
        for (let i = 0; i < count; i++) many.setMatrixAt(i, new Matrix4().makeTranslation(i % 50, Math.floor(i / 50), 0));
        const same = new InstancedMesh(geometry, many.material, 100);
        const root = new Group();
        root.add(many, same);
        root.updateMatrixWorld(true);
        // A material per instance on `many`, the same for every instance of `same`.
        const options = { material: (mesh: Mesh, info: { instanceId: number; materialIndex: number }) => (mesh === many ? info.instanceId % 300 : info.materialIndex) };
        const scene = bvhSceneFromObject3D(root, options);
        // many: 6 group meshes (as 'groups'), its instances' materials on the instances; same: one folded mesh.
        expect(scene.meshes).toHaveLength(7);
        expect(scene.instances).toHaveLength(count * 6 + 100);
        expect(scene.instances.slice(0, 6).map((instance) => instance.material)).toEqual([0, 0, 0, 0, 0, 0]);
        expect(scene.instances[6 * 7].material).toBe(7);
        expect(scene.sources[6 * 7 + 2]).toMatchObject({ instanceId: 7, group: 2, materialIndex: 2 });
        expect(scene.sources.at(-1)).toMatchObject({ object: same, instanceId: 99, group: -1, materialIndex: -1 });
        const trees = new RecordingTrees();
        const sync = new SceneTreesObject3DSync(trees, root, options);
        expect(sync.meshCount).toBe(7);
        expect(trees.meshes.size).toBe(7);
        expect(new BvhSceneRaycaster(root, options).instanceCount).toBe(count * 6 + 100);
        sync.dispose();
    });
});
