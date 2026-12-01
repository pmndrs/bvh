/**
 * `CpuMeshBvh` with `nodeFormat: 'quantized'` against the same tree with
 * 64-byte nodes: 32 bytes per node, the same answer from every query (the
 * quantized boxes are looser and always around the exact ones, so only the
 * visits differ), and a refit that is `quantizeNodes` of the `f32` refit bit
 * for bit.
 */

import { beforeAll, describe, expect, it } from 'vitest';
import { GPU_LAYOUT_QUANTIZED_NODE_BYTES } from '../gpu-layout.ts';
import { buildLbvhOnCpu } from '../lbvh-cpu.ts';
import type { MeshInput } from '../mesh-input.ts';
import { quantizeNodes } from '../quantized-nodes.ts';
import { createTinyBvhBuilder, type TinyBvhBuilder } from '../tinybvh.ts';
import { createRandom, randomTriangleSoup, randomUnitVector, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import { CpuMeshBvh, type CpuMeshBvhCorners } from './cpu-mesh-bvh.ts';

let builder: TinyBvhBuilder;
beforeAll(async () => {
    builder = await createTinyBvhBuilder();
});

const CORNERS: readonly CpuMeshBvhCorners[] = ['records', 'positions'];

function meshes(): (readonly [string, MeshInput])[] {
    return [
        ['soup', randomTriangleSoup(createRandom(31), 700, 4, 1.1)],
        ['quad', tessellatedQuad(14, 3)],
        ['one triangle', { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]) }],
        ['far from the origin', { positions: randomTriangleSoup(createRandom(7), 200, 2, 0.5).positions.map((value, i) => value + (i % 3 === 0 ? 5000 : -300)) }],
    ];
}

function pair(mesh: MeshInput, corners: CpuMeshBvhCorners): { exact: CpuMeshBvh; packed: CpuMeshBvh } {
    return { exact: CpuMeshBvh.build(mesh, builder, { corners }), packed: CpuMeshBvh.build(mesh, builder, { corners, nodeFormat: 'quantized' }) };
}

/** Every query of the public surface, with the same arguments on both trees. */
function expectSameAnswers(exact: CpuMeshBvh, packed: CpuMeshBvh, mesh: MeshInput, label: string): void {
    const random = createRandom(99);
    const bounds = exact.getBoundingBox();
    const size = Math.max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2], 1);
    const point = (spread = 1): [number, number, number] => [0, 1, 2].map((axis) => (bounds[axis] + bounds[axis + 3]) / 2 + (random() - 0.5) * size * spread) as [number, number, number];
    let rayHits = 0;
    let touching = 0;
    for (let i = 0; i < 250; i++) {
        const origin = point(i % 2 ? 3 : 1);
        const direction = randomUnitVector(random);
        const all = exact.intersectRay(origin, direction, 0, Infinity, false);
        rayHits += all.length;
        // Closest: one answer. All hits: the same hits, in whichever order each walk met them.
        expect(packed.intersectRay(origin, direction, 0, Infinity, true), `${label}, ray ${i}, closest`).toEqual(exact.intersectRay(origin, direction, 0, Infinity, true));
        const byT = (a: { t: number; triangle: number }, b: { t: number; triangle: number }) => a.t - b.t || a.triangle - b.triangle;
        expect(packed.intersectRay(origin, direction, 0, Infinity, false).sort(byT), `${label}, ray ${i}, all`).toEqual(all.sort(byT));
        expect(packed.raycastFirst({ origin, direction }, 2), `${label}, ray ${i}, raycastFirst`).toEqual(exact.raycastFirst({ origin, direction }, 2));

        const centre = point(1.4);
        const half = size * (0.01 + random() * 0.15);
        const box = { min: { x: centre[0] - half, y: centre[1] - half, z: centre[2] - half }, max: { x: centre[0] + half, y: centre[1] + half, z: centre[2] + half } };
        const boxAnswer = exact.intersectsBox(box);
        if (boxAnswer) touching++;
        expect(packed.intersectsBox(box), `${label}, box ${i}`).toBe(boxAnswer);
        // A turned box takes the oriented test.
        const turn = [Math.cos(0.4), Math.sin(0.4), 0, 0, -Math.sin(0.4), Math.cos(0.4), 0, 0, 0, 0, 1, 0, 0.1, -0.2, 0.05, 1];
        expect(packed.intersectsBox(box, { elements: turn }), `${label}, turned box ${i}`).toBe(exact.intersectsBox(box, { elements: turn }));
        const sphere = { center: { x: centre[0], y: centre[1], z: centre[2] }, radius: half };
        expect(packed.intersectsSphere(sphere), `${label}, sphere ${i}`).toBe(exact.intersectsSphere(sphere));

        const want = exact.closestPointToPoint(centre);
        const got = packed.closestPointToPoint(centre);
        expect(got?.distance, `${label}, closest point ${i}`).toBe(want?.distance);
        const within = exact.closestPointToPoint(centre, {}, 0, half);
        expect(packed.closestPointToPoint(centre, {}, 0, half)?.distance, `${label}, closest point within ${i}`).toBe(within?.distance);

        // A shapecast with user code: the triangles a sphere reaches.
        const reached = (tree: CpuMeshBvh): number[] => {
            const found: number[] = [];
            tree.shapecast({
                intersectsBounds: (bounds) =>
                    Math.max(bounds.min.x - centre[0], 0, centre[0] - bounds.max.x) ** 2 + Math.max(bounds.min.y - centre[1], 0, centre[1] - bounds.max.y) ** 2 + Math.max(bounds.min.z - centre[2], 0, centre[2] - bounds.max.z) ** 2 <=
                    half * half,
                intersectsTriangle: (triangle, index) => {
                    if (triangle.intersectsSphere(sphere)) found.push(index);
                    return false;
                },
            });
            return found.sort((a, b) => a - b);
        };
        expect(reached(packed), `${label}, shapecast ${i}`).toEqual(reached(exact));
    }
    expect(rayHits, label).toBeGreaterThan(5);
    if (mesh.positions.length > 9) expect(touching, label).toBeGreaterThan(0);
    for (let i = 0; i < 20; i++) {
        const at = point();
        expect(packed.isPointInside(at), `${label}, inside ${i}`).toBe(exact.isPointInside(at));
    }
}

describe("CpuMeshBvh with nodeFormat: 'quantized'", () => {
    it('keeps 32 bytes per node and answers every query as the f32 tree does', () => {
        for (const [name, mesh] of meshes()) {
            for (const corners of CORNERS) {
                const { exact, packed } = pair(mesh, corners);
                expect(packed.layout.nodeFormat).toBe('quantized');
                expect(packed.layout.nodes.byteLength).toBe((packed.nodeCount + 1) * GPU_LAYOUT_QUANTIZED_NODE_BYTES);
                expect(exact.estimateMemoryInBytes() - packed.estimateMemoryInBytes()).toBe((exact.nodeCount - 1) * 32);
                expect(packed.depth).toBe(exact.depth);
                expectSameAnswers(exact, packed, mesh, `${name}, ${corners}`);
            }
        }
    });

    it('hands traverse boxes that hold the exact ones, slot for slot, with the same leaves', () => {
        for (const [name, mesh] of meshes()) {
            const { exact, packed } = pair(mesh, 'positions');
            const walk = (tree: CpuMeshBvh): Map<number, { box: number[]; leaf: boolean; offset: number; count: number }> => {
                const seen = new Map<number, { box: number[]; leaf: boolean; offset: number; count: number }>();
                tree.traverse({
                    intersectsBounds: (box, isLeaf, _score, _depth, nodeIndex) => {
                        seen.set(nodeIndex, { box: Array.from(box), leaf: isLeaf, offset: -1, count: 0 });
                        return true;
                    },
                    intersectsRange: (offset, count, _contained, _depth, nodeIndex) => {
                        const entry = seen.get(nodeIndex);
                        if (entry) Object.assign(entry, { offset, count });
                        return false;
                    },
                });
                return seen;
            };
            const want = walk(exact);
            const got = walk(packed);
            expect(got.size, name).toBe(want.size);
            let looser = 0;
            for (const [slot, entry] of want) {
                const other = got.get(slot)!;
                expect([other.leaf, other.offset, other.count], `${name}, slot ${slot}`).toEqual([entry.leaf, entry.offset, entry.count]);
                for (let axis = 0; axis < 3; axis++) {
                    expect(other.box[axis], `${name}, slot ${slot}`).toBeLessThanOrEqual(entry.box[axis]);
                    expect(other.box[axis + 3], `${name}, slot ${slot}`).toBeGreaterThanOrEqual(entry.box[axis + 3]);
                    if (other.box[axis] < entry.box[axis]) looser++;
                }
            }
            if (want.size > 0) expect(looser, name).toBeGreaterThan(0);
            // Node for node as three-mesh-bvh's traverse reports them.
            const nodes = (tree: CpuMeshBvh): string[] => {
                const out: string[] = [];
                tree.traverseNodes((depth, isLeaf, _box, offset, count) => void out.push(`${depth} ${isLeaf} ${isLeaf ? offset : ''} ${count}`));
                return out;
            };
            expect(nodes(packed), name).toEqual(nodes(exact));
        }
    });

    it('bvhcast and intersectsGeometry between quantized trees give the f32 answers', () => {
        const a = randomTriangleSoup(createRandom(5), 300, 3, 0.8);
        const b = randomTriangleSoup(createRandom(6), 250, 3, 0.8);
        const trees = { a: pair(a, 'positions'), b: pair(b, 'records') };
        for (const shift of [0, 1.5, 4, 9]) {
            const matrix = { elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, shift, 0.1, 0, 1] };
            expect(trees.a.packed.intersectsGeometry(trees.b.packed, matrix), `shift ${shift}`).toBe(trees.a.exact.intersectsGeometry(trees.b.exact, matrix));
            expect(trees.a.packed.intersectsGeometry(trees.b.exact, matrix), `shift ${shift}, mixed`).toBe(trees.a.exact.intersectsGeometry(trees.b.exact, matrix));
            const pairs = (one: CpuMeshBvh, other: CpuMeshBvh): string[] => {
                const out: string[] = [];
                one.bvhcast(other, matrix, {
                    intersectsTriangles: (t1, t2, i1, i2) => {
                        if (t1.intersectsTriangle(t2)) out.push(`${one.resolveTriangleIndex(i1)}-${other.resolveTriangleIndex(i2)}`);
                        return false;
                    },
                });
                return out.sort();
            };
            expect(pairs(trees.a.packed, trees.b.packed), `shift ${shift}`).toEqual(pairs(trees.a.exact, trees.b.exact));
        }
        expect(trees.a.exact.intersectsGeometry(trees.b.exact, { elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0.1, 0, 1] })).toBe(true);
        expect(trees.a.exact.intersectsGeometry(trees.b.exact, { elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 9, 0.1, 0, 1] })).toBe(false);
    });

    it("refits to quantizeNodes of the f32 refit, bit for bit, on a grid that follows the mesh", () => {
        for (const [name, mesh] of meshes()) {
            for (const corners of CORNERS) {
                const sources = [0, 1].map((): MeshInput => ({ positions: mesh.positions.slice(), indices: mesh.indices }));
                const exact = CpuMeshBvh.build(sources[0], builder, { corners });
                const packed = CpuMeshBvh.build(sources[1], builder, { corners, nodeFormat: 'quantized' });
                // A small move, then one that leaves the first grid well behind.
                for (const [round, scale, offset] of [[0, 1, 0.2], [1, 40, -700]] as const) {
                    for (const source of sources) for (let i = 0; i < source.positions.length; i++) source.positions[i] = source.positions[i] * scale + Math.sin(i + round) * 0.3 + offset;
                    exact.refit();
                    packed.refit();
                    const label = `${name}, ${corners}, round ${round}`;
                    expect(Array.from(packed.getBoundingBox()), label).toEqual(Array.from(exact.getBoundingBox()));
                    const want = new Uint32Array(quantizeNodes(exact.layout).nodes);
                    const got = new Uint32Array(packed.layout.nodes);
                    expect(got.length, label).toBe(want.length);
                    let different = 0;
                    for (let i = 0; i < want.length; i++) if (got[i] !== want[i]) different++;
                    expect(different, label).toBe(0);
                    expectSameAnswers(exact, packed, sources[0], label);
                }
                // A refit that throws (a vertex that is not finite) leaves the tree as it was.
                const before = new Uint32Array(packed.layout.nodes).slice();
                const used = sources[1].indices ? sources[1].indices[0] : 0;
                const kept = sources[1].positions[used * 3];
                sources[1].positions[used * 3] = NaN;
                expect(() => packed.refit(), name).toThrow();
                expect(new Uint32Array(packed.layout.nodes), name).toEqual(before);
                sources[1].positions[used * 3] = kept;
            }
        }
    });

    it('keeps a quantized layout as it came, and saves and loads its own bytes', () => {
        const mesh = randomTriangleSoup(createRandom(12), 400, 4, 1);
        // An LBVH's leaves are not in tree-position order: the constructor reorders them, on either format.
        for (const [name, layout] of [['tinybvh', CpuMeshBvh.build(mesh, builder).layout], ['LBVH', buildLbvhOnCpu(mesh)]] as const) {
            const exact = new CpuMeshBvh({ ...layout, nodes: layout.nodes.slice(0), triangles: layout.triangles.slice(0), parents: layout.parents.slice() }, { source: mesh });
            const input = quantizeNodes({ ...layout, nodes: layout.nodes.slice(0), triangles: layout.triangles.slice(0), parents: layout.parents.slice() });
            const planes = new Uint32Array(input.nodes).slice();
            const packed = new CpuMeshBvh(input, { source: mesh, nodeFormat: 'quantized' });
            const words = new Uint32Array(packed.layout.nodes);
            // The planes are the input's (decoding and packing again would loosen them); only references may move.
            for (let i = 0; i < words.length; i++) if (i < 8 || i % 4 !== 3) expect(words[i], `${name}, word ${i}`).toBe(planes[i]);
            expectSameAnswers(exact, packed, mesh, name);
            // A quantized input without the option is decoded, as before.
            expect(new CpuMeshBvh(quantizeNodes(layout), { source: mesh }).layout.nodeFormat ?? 'f32').toBe('f32');

            const bytes = packed.serialize();
            const loaded = CpuMeshBvh.deserialize<CpuMeshBvh>(bytes, { source: mesh, nodeFormat: 'quantized' });
            expect(new Uint32Array(loaded.layout.nodes), name).toEqual(words);
            expectSameAnswers(exact, loaded, mesh, `${name}, loaded`);
            expectSameAnswers(exact, CpuMeshBvh.deserialize<CpuMeshBvh>(bytes, { source: mesh }), mesh, `${name}, loaded as f32`);
        }
        expect(() => new CpuMeshBvh(CpuMeshBvh.build(mesh, builder).layout, { nodeFormat: 'bvh4' as never })).toThrow(/nodeFormat/);
    });
});
