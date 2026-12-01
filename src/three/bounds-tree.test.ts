/**
 * `geometry.boundsTree` as three-mesh-bvh's `MeshBVH`: the options its
 * callers pass (homefig, drei, three-gpu-pathtracer, upscaler, three-bvh-csg),
 * `raycast` / `raycastFirst` on a three `Ray` against three's own
 * `Mesh.raycast`, `refit`, saving, `getTriangleHitPointInfo` against
 * three-mesh-bvh's, and `GenerateMeshBvhWorker` in Node (the pool's inline
 * fallback).
 */

import { BackSide, BoxGeometry, type BufferGeometry, DoubleSide, FrontSide, type Intersection, Mesh, MeshBasicMaterial, Ray, Raycaster, SphereGeometry, TorusKnotGeometry, Vector3 } from 'three';
import { getTriangleHitPointInfo as tmbGetTriangleHitPointInfo } from 'three-mesh-bvh';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { GPU_LAYOUT_NODE_WORD, GPU_LAYOUT_NODE_WORDS } from '../gpu-layout.ts';
import { CpuMeshBvh } from '../query/cpu-mesh-bvh.ts';
import { createRandom } from '../trace/oracle-fixtures.ts';
import { GenerateMeshBvhWorker } from './generate.ts';
import {
    acceleratedRaycast,
    AVERAGE,
    BvhBoundsTree,
    CENTER,
    computeBoundsTree,
    deserializeBoundsTree,
    getTriangleHitPointInfo,
    prepareBoundsTrees,
    SAH,
    setBoundsTree,
    type BvhBoundsTreeOptions,
} from './raycast.ts';

const threeRaycast = Mesh.prototype.raycast;
beforeAll(async () => {
    await prepareBoundsTrees();
});
afterEach(() => {
    Mesh.prototype.raycast = threeRaycast;
    vi.restoreAllMocks();
});

/** The largest leaf in a tree. */
function largestLeaf(tree: CpuMeshBvh<unknown>): number {
    const words = new Uint32Array(tree.layout.nodes);
    let largest = 0;
    for (let node = 0; node < tree.nodeCount; node++) {
        largest = Math.max(largest, words[node * GPU_LAYOUT_NODE_WORDS + GPU_LAYOUT_NODE_WORD.leftCount], words[node * GPU_LAYOUT_NODE_WORDS + GPU_LAYOUT_NODE_WORD.rightCount]);
    }
    return largest;
}

/** three's own `Mesh.raycast` on an untransformed mesh: the hits a local-space `boundsTree.raycast` must give. */
function threeHits(geometry: BufferGeometry, side: number, ray: Ray, near = 0, far = Infinity): Intersection[] {
    const mesh = new Mesh(geometry, new MeshBasicMaterial({ side: side as 0 | 1 | 2 }));
    mesh.updateMatrixWorld();
    const raycaster = new Raycaster(ray.origin, ray.direction, near, far);
    const hits: Intersection[] = [];
    threeRaycast.call(mesh, raycaster, hits);
    return hits.sort((a, b) => a.distance - b.distance);
}

function randomRay(random: () => number): Ray {
    const origin = new Vector3((random() - 0.5) * 6, (random() - 0.5) * 6, (random() - 0.5) * 6);
    const target = new Vector3((random() - 0.5) * 1.5, (random() - 0.5) * 1.5, (random() - 0.5) * 1.5);
    return new Ray(origin, target.sub(origin).normalize());
}

describe('computeBoundsTree options (three-mesh-bvh names)', () => {
    it("accepts every option the surveyed callers pass, and honours leaf size, progress and setBoundingBox", () => {
        const callers: [string, BvhBoundsTreeOptions, number][] = [
            ['homefig wall/roof', { maxLeafSize: 10 }, 8],
            ['drei useBVH', { strategy: SAH, verbose: false, setBoundingBox: true, maxDepth: 40, maxLeafTris: 10, indirect: false }, 8],
            ['pathtracer', { strategy: SAH, maxLeafTris: 1, indirect: true, onProgress: () => {} }, 1],
            ['upscaler', { strategy: SAH, targetLeafSize: 4 }, 4],
            ['csg Brush', { maxLeafSize: 3, indirect: true, useSharedArrayBuffer: false }, 3],
        ];
        for (const [name, options, leaf] of callers) {
            const geometry = new TorusKnotGeometry(1, 0.3, 64, 8);
            const tree = computeBoundsTree.call(geometry, options);
            expect(largestLeaf(tree), name).toBeLessThanOrEqual(leaf);
            if (leaf === 1) expect(largestLeaf(tree), name).toBe(1);
            expect(geometry.boundingBox !== null, name).toBe(options.setBoundingBox !== false);
        }
        // targetLeafSize wins over the older names; below 1 gives 1.
        expect(largestLeaf(new BvhBoundsTree(new TorusKnotGeometry(1, 0.3, 64, 8), { targetLeafSize: 2, maxLeafSize: 8 }))).toBeLessThanOrEqual(2);
        expect(largestLeaf(new BvhBoundsTree(new TorusKnotGeometry(1, 0.3, 64, 8), { maxLeafSize: 0 }))).toBe(1);
        // Every strategy builds the same tree (tinybvh's SAH builder).
        const bytes = [CENTER, AVERAGE, SAH].map((strategy) => new Uint8Array(new BvhBoundsTree(new SphereGeometry(1, 16, 12), { strategy }).serialize()));
        expect(bytes[0]).toEqual(bytes[1]);
        expect(bytes[0]).toEqual(bytes[2]);
        expect(() => new BvhBoundsTree(new SphereGeometry(), { strategy: 7 })).toThrow(RangeError);
        expect(() => new BvhBoundsTree(new SphereGeometry(), { range: { start: 0, count: 30 } })).toThrow(/range/);
        // onProgress: 0, then 1. setBoundingBox: the tree's box, which three would compute too.
        const progress: number[] = [];
        const geometry = new SphereGeometry(1.5, 12, 8);
        new BvhBoundsTree(geometry, { onProgress: (value) => progress.push(value), setBoundingBox: true });
        expect(progress).toEqual([0, 1]);
        const box = geometry.boundingBox!.clone();
        geometry.computeBoundingBox();
        expect(box.min.distanceTo(geometry.boundingBox!.min)).toBeLessThan(1e-6);
        expect(box.max.distanceTo(geometry.boundingBox!.max)).toBeLessThan(1e-6);
    });
});

describe('BvhBoundsTree (geometry.boundsTree)', () => {
    it("is the core CpuMeshBvh, and its raycast / raycastFirst on a three Ray give three's hits", () => {
        const random = createRandom(61);
        const geometry = new TorusKnotGeometry(1, 0.3, 48, 8);
        const tree = computeBoundsTree.call(geometry);
        expect(tree).toBeInstanceOf(CpuMeshBvh);
        let compared = 0;
        for (let r = 0; r < 600; r++) {
            const ray = randomRay(random);
            const side = [FrontSide, BackSide, DoubleSide][r % 3];
            const near = r % 4 === 0 ? 1 : 0;
            const far = r % 4 === 1 ? 4 : Infinity;
            const expected = threeHits(geometry, side, ray, near, far);
            const ours = tree.raycast(ray, side, near, far);
            const material = new MeshBasicMaterial({ side });
            expect(tree.raycast(ray, material, near, far).map((hit) => hit.faceIndex)).toEqual(ours.map((hit) => hit.faceIndex));
            // Edge hits may differ (watertight test against Möller-Trumbore); compare rays with no hit near an edge.
            const nearEdge = [...expected, ...ours].some((hit) => Math.min(hit.barycoord!.x, hit.barycoord!.y, hit.barycoord!.z) < 1e-4);
            if (nearEdge) continue;
            compared++;
            expect(ours.map((hit) => hit.faceIndex)).toEqual(expected.map((hit) => hit.faceIndex));
            ours.forEach((hit, i) => {
                expect(hit.distance).toBeCloseTo(expected[i].distance, 5);
                expect(hit.point.distanceTo(expected[i].point)).toBeLessThan(1e-5);
                expect(hit.face!.normal.distanceTo(expected[i].face!.normal)).toBeLessThan(1e-5);
                expect([hit.face!.a, hit.face!.b, hit.face!.c]).toEqual([expected[i].face!.a, expected[i].face!.b, expected[i].face!.c]);
                expect(hit.uv!.distanceTo(expected[i].uv!)).toBeLessThan(1e-4);
                expect(hit.normal!.distanceTo(expected[i].normal!)).toBeLessThan(1e-4);
            });
            const first = tree.raycastFirst(ray, side, near, far);
            expect(first?.faceIndex ?? null).toBe(expected[0]?.faceIndex ?? null);
        }
        expect(compared).toBeGreaterThan(400);
        // three-bvh-csg's getHitSide: raycastFirst(ray, DoubleSide).face.normal against the ray.
        const inside = new Ray(new Vector3(0, 0, 0), new Vector3(0, 0, 1));
        const box = new BoxGeometry(2, 2, 2);
        const hit = computeBoundsTree.call(box).raycastFirst(inside, DoubleSide)!;
        expect(inside.direction.dot(hit.face!.normal)).toBeGreaterThan(0);
    });

    it('takes an array of materials, each group with its own side', () => {
        const random = createRandom(62);
        const geometry = new BoxGeometry(2, 2, 2, 2, 2, 2);
        const tree = computeBoundsTree.call(geometry);
        const materials = [0, 1, 2, 3, 4, 5].map((i) => new MeshBasicMaterial({ side: [FrontSide, BackSide, DoubleSide][i % 3] }));
        const mesh = new Mesh(geometry, materials);
        mesh.updateMatrixWorld();
        let hits = 0;
        for (let r = 0; r < 300; r++) {
            const ray = randomRay(random);
            const raycaster = new Raycaster(ray.origin, ray.direction);
            const expected: Intersection[] = [];
            threeRaycast.call(mesh, raycaster, expected);
            expected.sort((a, b) => a.distance - b.distance);
            const ours = tree.raycast(ray, materials);
            if ([...expected, ...ours].some((hit) => Math.min(hit.barycoord!.x, hit.barycoord!.y, hit.barycoord!.z) < 1e-4)) continue;
            expect(ours.map((hit) => [hit.faceIndex, hit.face!.materialIndex])).toEqual(expected.map((hit) => [hit.faceIndex, hit.face!.materialIndex]));
            hits += ours.length;
        }
        expect(hits).toBeGreaterThan(100);
    });

    it("refit() follows moved vertices, and acceleratedRaycast uses the tree again (three's hits)", () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const random = createRandom(63);
        const geometry = new SphereGeometry(1, 16, 12);
        const tree = computeBoundsTree.call(geometry);
        const mesh = new Mesh(geometry, new MeshBasicMaterial({ side: DoubleSide }));
        mesh.updateMatrixWorld();
        const position = geometry.attributes.position;
        for (let i = 0; i < position.count; i++) position.setXYZ(i, position.getX(i) * 2, position.getY(i) * 0.5, position.getZ(i) + Math.sin(position.getX(i) * 3) * 0.3);
        position.needsUpdate = true;
        geometry.computeBoundingSphere();
        expect(tree.current()).toBe(false);
        tree.refit();
        expect(tree.current()).toBe(true);
        const local = vi.spyOn(tree, 'raycastLocal');
        Mesh.prototype.raycast = acceleratedRaycast;
        let hits = 0;
        for (let r = 0; r < 300; r++) {
            const raycaster = new Raycaster();
            const ray = randomRay(random);
            raycaster.set(ray.origin, ray.direction);
            const ours = raycaster.intersectObject(mesh);
            Mesh.prototype.raycast = threeRaycast;
            const expected = raycaster.intersectObject(mesh);
            Mesh.prototype.raycast = acceleratedRaycast;
            if ([...expected, ...ours].some((hit) => Math.min(hit.barycoord!.x, hit.barycoord!.y, hit.barycoord!.z) < 1e-4)) continue;
            expect(ours.map((hit) => hit.faceIndex)).toEqual(expected.map((hit) => hit.faceIndex));
            ours.forEach((hit, i) => expect(hit.distance).toBeCloseTo(expected[i].distance, 5));
            hits += ours.length;
        }
        expect(hits).toBeGreaterThan(100);
        expect(local).toHaveBeenCalled();
        expect(warn).not.toHaveBeenCalled();
        // A replaced index can't be refitted.
        geometry.setIndex(Array.from(geometry.index!.array));
        expect(() => tree.refit()).toThrow(/computeBoundsTree/);
    });

    it('serializes and deserializes for its geometry, and maps tree positions (indirect)', () => {
        const geometry = new TorusKnotGeometry(1, 0.3, 32, 6);
        const tree = computeBoundsTree.call(geometry);
        const loaded = deserializeBoundsTree(tree.serialize(), geometry);
        expect(loaded).toBeInstanceOf(BvhBoundsTree);
        const ray = new Ray(new Vector3(0, 0, 5), new Vector3(0.05, 0.1, -1).normalize());
        expect(loaded.raycast(ray, DoubleSide).map((hit) => hit.faceIndex)).toEqual(tree.raycast(ray, DoubleSide).map((hit) => hit.faceIndex));
        expect(() => deserializeBoundsTree(tree.serialize(), new SphereGeometry())).toThrow(RangeError);
        // The index is never reordered; positions map back to every triangle once.
        const before = Array.from(geometry.index!.array);
        const triangles = Array.from({ length: tree.triangleCount }, (_, position) => tree.resolveTriangleIndex(position)).sort((a, b) => a - b);
        expect(triangles).toEqual(Array.from({ length: tree.triangleCount }, (_, i) => i));
        expect(Array.from(geometry.index!.array)).toEqual(before);
    });

    it("getTriangleHitPointInfo gives three-mesh-bvh's face, uv and barycoord", () => {
        const random = createRandom(64);
        const geometry = new SphereGeometry(1, 12, 8);
        geometry.addGroup(0, 144, 0);
        geometry.addGroup(144, Infinity, 1);
        const tree = computeBoundsTree.call(geometry);
        let checked = 0;
        for (let r = 0; r < 100; r++) {
            const hit = tree.raycastFirst(randomRay(random), DoubleSide);
            if (!hit) continue;
            const ours = getTriangleHitPointInfo(hit.point, geometry, hit.faceIndex!);
            const theirs = tmbGetTriangleHitPointInfo(hit.point, geometry, hit.faceIndex!);
            expect([ours.face.a, ours.face.b, ours.face.c, ours.face.materialIndex]).toEqual([theirs.face.a, theirs.face.b, theirs.face.c, theirs.face.materialIndex]);
            expect(ours.face.normal.distanceTo(theirs.face.normal)).toBeLessThan(1e-6);
            expect(ours.uv!.distanceTo(theirs.uv!)).toBeLessThan(1e-5);
            expect(ours.barycoord.distanceTo(theirs.barycoord)).toBeLessThan(1e-5);
            expect(ours.barycoord.distanceTo(hit.barycoord!)).toBeLessThan(1e-4);
            checked++;
        }
        expect(checked).toBeGreaterThan(40);
    });
});

describe('where a built tree keeps its corners', () => {
    const trianglesBytes = (tree: BvhBoundsTree) => tree.layout.triangles.byteLength / tree.triangleCount;

    it("keeps 32-byte nodes with nodeFormat: 'quantized', built here or in a worker, with the same hits before and after a refit", async () => {
        const make = () => new TorusKnotGeometry(1, 0.3, 48, 8);
        const geometries = [make(), make(), make()];
        const exact = computeBoundsTree.call(geometries[0]);
        const packed = computeBoundsTree.call(geometries[1], { nodeFormat: 'quantized' });
        const worked = await new GenerateMeshBvhWorker().generate(geometries[2], { nodeFormat: 'quantized' });
        for (const tree of [packed, worked]) {
            expect(tree.layout.nodeFormat).toBe('quantized');
            expect(tree.layout.nodes.byteLength).toBe((tree.nodeCount + 1) * 32);
            expect(tree.layout.triangleLeaves).toBe('indexed');
        }
        expect(exact.layout.nodes.byteLength).toBe(exact.nodeCount * 64);
        const same = () => {
            const random = createRandom(8);
            let hits = 0;
            for (let r = 0; r < 200; r++) {
                const ray = randomRay(random);
                const want = exact.raycast(ray, DoubleSide).map((hit) => [hit.distance, hit.faceIndex]);
                expect(packed.raycast(ray, DoubleSide).map((hit) => [hit.distance, hit.faceIndex])).toEqual(want);
                expect(worked.raycast(ray, DoubleSide).map((hit) => [hit.distance, hit.faceIndex])).toEqual(want);
                expect(packed.raycastFirst(ray, DoubleSide)?.distance).toBe(exact.raycastFirst(ray, DoubleSide)?.distance);
                hits += want.length;
            }
            expect(hits).toBeGreaterThan(0);
        };
        same();
        for (const geometry of geometries) {
            const positions = geometry.attributes.position.array as Float32Array;
            for (let i = 0; i < positions.length; i++) positions[i] = positions[i] * 1.7 + Math.sin(i) * 0.05;
        }
        for (const tree of [exact, packed, worked]) tree.refit();
        expect(packed.layout.nodeFormat).toBe('quantized');
        same();
    });

    it("reads the geometry's positions by default (16 bytes per triangle), and copies them with corners: 'records' (48)", async () => {
        for (const make of [() => new TorusKnotGeometry(1, 0.3, 48, 8), () => new TorusKnotGeometry(1, 0.3, 48, 8).toNonIndexed()]) {
            const geometry = make();
            const shared = computeBoundsTree.call(geometry);
            const copied = new BvhBoundsTree(make(), { corners: 'records' });
            expect(shared.layout.triangleLeaves).toBe('indexed');
            expect(trianglesBytes(shared)).toBe(16);
            expect(trianglesBytes(copied)).toBe(48);
            expect(shared.estimateMemoryInBytes()).toBeLessThan(copied.estimateMemoryInBytes() * 0.7);
            // The same tree and the same answers, bit for bit.
            const random = createRandom(5);
            let hits = 0;
            for (let r = 0; r < 200; r++) {
                const ray = randomRay(random);
                const a = shared.raycast(ray, DoubleSide);
                const b = copied.raycast(ray, DoubleSide);
                expect(a.map((hit) => [hit.distance, hit.faceIndex])).toEqual(b.map((hit) => [hit.distance, hit.faceIndex]));
                hits += a.length;
            }
            expect(hits).toBeGreaterThan(0);
            // A worker's tree, and one read from three-mesh-bvh's format, keep them the same way.
            const generator = new GenerateMeshBvhWorker();
            expect(trianglesBytes(await generator.generate(geometry))).toBe(16);
            expect(trianglesBytes(await generator.generate(geometry, { corners: 'records' }))).toBe(48);
            generator.dispose();
            expect(trianglesBytes(BvhBoundsTree.deserialize(BvhBoundsTree.serialize(shared), make()))).toBe(16);
            // Our bytes keep the format they were written in.
            expect(trianglesBytes(deserializeBoundsTree(copied.serialize(), make()))).toBe(48);
            expect(trianglesBytes(deserializeBoundsTree(shared.serialize(), make()))).toBe(16);
            expect(trianglesBytes(deserializeBoundsTree(shared.serialize(), make(), { corners: 'records' }))).toBe(48);
        }
    });

    it('sees edited positions after refit, with either choice', () => {
        for (const corners of ['positions', 'records'] as const) {
            const geometry = new BoxGeometry(1, 1, 1);
            const tree = new BvhBoundsTree(geometry, { corners });
            const ray = { origin: [0.1, 0.2, 5], direction: [0, 0, -1] } as const;
            expect(tree.raycastFirst(ray, DoubleSide)!.distance).toBeCloseTo(4.5, 6);
            const position = geometry.attributes.position;
            for (let i = 0; i < position.count; i++) position.setZ(i, position.getZ(i) * 2);
            position.needsUpdate = true;
            tree.refit();
            expect(tree.raycastFirst(ray, DoubleSide)!.distance).toBeCloseTo(4, 6);
        }
    });
});

describe('GenerateMeshBvhWorker', () => {
    it('generates the same tree as computeBoundsTree in Node (inline), with progress, and several at once', async () => {
        const generator = new GenerateMeshBvhWorker();
        expect(generator.pool.usesWorkers).toBe(false);
        const geometry = new TorusKnotGeometry(1, 0.3, 64, 8);
        const progress: number[] = [];
        const pending = generator.generate(geometry, { strategy: SAH, maxLeafTris: 1, indirect: true, onProgress: (value) => progress.push(value) });
        expect(generator.running).toBe(true);
        const tree = await pending;
        expect(generator.running).toBe(false);
        expect(tree).toBeInstanceOf(BvhBoundsTree);
        expect(progress).toEqual([0, 1]);
        expect(largestLeaf(tree)).toBe(1);
        expect(new Uint8Array(tree.serialize())).toEqual(new Uint8Array(new BvhBoundsTree(geometry, { maxLeafTris: 1 }).serialize()));
        // The geometry's arrays were copied, not moved.
        expect(geometry.attributes.position.array.length).toBeGreaterThan(0);
        const many = await Promise.all([new SphereGeometry(1, 8, 6), new BoxGeometry(1, 1, 1, 3, 3, 3)].map((g) => generator.generate(g)));
        expect(many.map((t) => t.triangleCount)).toEqual([new SphereGeometry(1, 8, 6).index!.count / 3, 108]);
        await expect(generator.generate(geometry, { strategy: 9 })).rejects.toThrow(RangeError);
        generator.dispose();
    });
});

describe('BvhBoundsTree review fixes', () => {
    it('sets geometry.boundingBox by default (false opts out), keeps a box it set current on refit, and warns once about an unhonoured maxDepth', () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const geometry = new SphereGeometry(1, 12, 8);
        const tree = computeBoundsTree.call(geometry);
        expect(geometry.boundingBox).not.toBeNull();
        const optedOut = new SphereGeometry(1, 12, 8);
        computeBoundsTree.call(optedOut, { setBoundingBox: false });
        expect(optedOut.boundingBox).toBeNull();
        // Refit moves the tree's box, and the geometry's box with it.
        const position = geometry.attributes.position;
        for (let i = 0; i < position.count; i++) position.setX(i, position.getX(i) * 3);
        position.needsUpdate = true;
        tree.refit();
        const want = new SphereGeometry(1, 12, 8);
        want.scale(3, 1, 1);
        want.computeBoundingBox();
        expect(geometry.boundingBox!.max.x).toBeCloseTo(want.boundingBox!.max.x, 5);
        expect(geometry.boundingBox!.min.x).toBeCloseTo(want.boundingBox!.min.x, 5);
        // A box the tree didn't set is left alone.
        const own = new SphereGeometry(1, 12, 8);
        own.computeBoundingBox();
        const ownBox = own.boundingBox!.clone();
        const ownTree = computeBoundsTree.call(own);
        own.boundingBox = ownBox.clone();
        own.attributes.position.setX(0, 50);
        own.attributes.position.needsUpdate = true;
        ownTree.refit();
        expect(own.boundingBox.max.x).toBe(ownBox.max.x);
        // maxDepth below the tree's depth: one warning, however many trees.
        expect(warn).not.toHaveBeenCalled();
        const deep = new BvhBoundsTree(new TorusKnotGeometry(1, 0.3, 64, 8), { maxDepth: 2 });
        expect(deep.depth).toBeGreaterThan(2);
        new BvhBoundsTree(new TorusKnotGeometry(1, 0.3, 64, 8), { maxDepth: 2 });
        expect(warn).toHaveBeenCalledTimes(1);
        expect(String(warn.mock.calls[0][0])).toMatch(/maxDepth 2/);
    });

    it('getTriangleHitPointInfo fills a partial target, and keeps target.uv when the geometry has no uv (as three-mesh-bvh)', () => {
        const geometry = new SphereGeometry(1, 12, 8);
        const point = new Vector3();
        const triangle = 20;
        const index = geometry.index!;
        point.fromBufferAttribute(geometry.attributes.position, index.getX(triangle * 3)).multiplyScalar(0.98);
        const full = getTriangleHitPointInfo(point, geometry, triangle);
        const partial = getTriangleHitPointInfo(point, geometry, triangle, {});
        expect(partial.face).toEqual(full.face);
        expect(partial.barycoord.distanceTo(full.barycoord)).toBe(0);
        expect(partial.uv!.distanceTo(full.uv!)).toBe(0);
        const noUv = geometry.clone();
        noUv.deleteAttribute('uv');
        const kept = { uv: full.uv!.clone(), face: { a: 0 } };
        const result = getTriangleHitPointInfo(point, noUv, triangle, kept);
        expect(result.uv).toBe(kept.uv);
        expect(result.face.normal.length()).toBeCloseTo(1, 6);
        expect(tmbGetTriangleHitPointInfo(point, noUv, triangle, { uv: kept.uv } as never).uv).toBe(kept.uv);
        expect(getTriangleHitPointInfo(point, noUv, triangle).uv).toBeNull();
    });

    it('raycasts with an array of materials on an array ray, as on a three Ray', () => {
        const geometry = new BoxGeometry(1, 1, 1);
        const tree = computeBoundsTree.call(geometry);
        const materials = Array.from({ length: 6 }, () => new MeshBasicMaterial({ side: DoubleSide }));
        const three = tree.raycast(new Ray(new Vector3(0.1, 0.2, 5), new Vector3(0, 0, -1)), materials);
        const arrays = tree.raycast({ origin: [0.1, 0.2, 5], direction: [0, 0, -1] }, materials);
        expect(three.length).toBe(2);
        expect(arrays.map((hit) => [hit.distance, hit.faceIndex])).toEqual(three.map((hit) => [hit.distance, hit.faceIndex]));
        expect(tree.raycastFirst({ origin: [0.1, 0.2, 5], direction: [0, 0, -1] }, materials)!.distance).toBeCloseTo(4.5, 6);
    });

    it('culls sides natively: a single-material raycast asks no per-triangle callback, and agrees with three', () => {
        const geometry = new TorusKnotGeometry(1, 0.3, 48, 8);
        const tree = computeBoundsTree.call(geometry);
        const passes = vi.spyOn(tree as unknown as { passes: () => boolean }, 'passes');
        const random = createRandom(71);
        for (const side of [FrontSide, BackSide, DoubleSide]) {
            const mesh = new Mesh(geometry, new MeshBasicMaterial({ side }));
            mesh.raycast = acceleratedRaycast;
            mesh.updateMatrixWorld();
            for (let r = 0; r < 100; r++) {
                const ray = randomRay(random);
                const raycaster = new Raycaster(ray.origin, ray.direction) as Raycaster & { firstHitOnly?: boolean };
                raycaster.firstHitOnly = true;
                const ours = raycaster.intersectObject(mesh)[0];
                const theirs = threeHits(geometry, side, ray)[0];
                expect(ours?.faceIndex, `side ${side} ray ${r}`).toBe(theirs?.faceIndex);
            }
        }
        expect(passes).not.toHaveBeenCalled();
        // Every hit (no firstHitOnly) is collected in the walk's leaf loop too (mesh-ray-walk.ts): the
        // filter is only asked for a ray cast from inside another ray's acceptance test.
        let hits = 0;
        for (let r = 0; r < 20; r++) hits += tree.raycast(randomRay(random), DoubleSide).length;
        expect(hits).toBeGreaterThan(0);
        expect(passes).not.toHaveBeenCalled();
    });

    it('is exported from /three as MeshBVH, so switching from three-mesh-bvh is an import change', async () => {
        const three = await import('./index.ts');
        expect(three.MeshBVH).toBe(BvhBoundsTree);
        const tree = new three.MeshBVH(new SphereGeometry(1, 8, 6));
        expect(tree).toBeInstanceOf(BvhBoundsTree);
    });
});

describe('GenerateMeshBvhWorker review fixes', () => {
    it('marks a tree stale when the positions were edited while it built', async () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const generator = new GenerateMeshBvhWorker();
        const geometry = new SphereGeometry(1, 12, 8);
        const pending = generator.generate(geometry);
        // An edit after the copy was taken, before the build is back.
        const position = geometry.attributes.position;
        for (let i = 0; i < position.count; i++) position.setZ(i, position.getZ(i) + 5);
        position.needsUpdate = true;
        const tree = await pending;
        expect(tree.current()).toBe(false);
        setBoundsTree(geometry, tree);
        const mesh = new Mesh(geometry, new MeshBasicMaterial({ side: DoubleSide }));
        mesh.raycast = acceleratedRaycast;
        mesh.updateMatrixWorld();
        geometry.computeBoundingBox();
        geometry.computeBoundingSphere();
        // three's own raycast (the moved sphere), with the one warning; after refit, the tree again.
        const hits = new Raycaster(new Vector3(0, 0, 10), new Vector3(0, 0, -1)).intersectObject(mesh);
        expect(hits[0].distance).toBeCloseTo(4, 1);
        expect(warn).toHaveBeenCalledTimes(1);
        tree.refit();
        expect(tree.current()).toBe(true);
        expect(new Raycaster(new Vector3(0, 0, 10), new Vector3(0, 0, -1)).intersectObject(mesh)[0].distance).toBeCloseTo(4, 1);
        generator.dispose();
    });

    it('rejects builds in flight on dispose, on its own pool and on a shared one', async () => {
        const generator = new GenerateMeshBvhWorker();
        const builds = [generator.generate(new SphereGeometry(1, 32, 24)), generator.generate(new TorusKnotGeometry(1, 0.3, 64, 8))];
        generator.dispose();
        for (const build of builds) await expect(build).rejects.toThrow();
        const shared = new GenerateMeshBvhWorker().pool;
        const user = new GenerateMeshBvhWorker({ pool: shared });
        const build = user.generate(new SphereGeometry(1, 16, 12));
        user.dispose();
        await expect(build).rejects.toThrow(/cancelled/);
        // The shared pool still builds for others.
        expect((await new GenerateMeshBvhWorker({ pool: shared }).generate(new SphereGeometry(1, 8, 6))).triangleCount).toBeGreaterThan(0);
        shared.dispose();
    });
});
