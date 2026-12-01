/**
 * `CpuMeshBvh.intersectRay` (the walk in mesh-ray-walk.ts) against
 * `createCpuTracer`, which stays the reference: the same hits, the same bits
 * for `t`, `u` and `v` (signed zeros and NaN included), the same triangle on
 * ties, and every hit in the same walk order. The rays are the ones the two
 * could part on: along the axes with zeros of either sign, through shared
 * edges and vertices, starting on the surface, with `t` windows that end on a
 * hit, and with infinite and NaN parts.
 */

import { beforeAll, describe, expect, it } from 'vitest';
import { GPU_LAYOUT_TRIANGLE_BYTES, GPU_LAYOUT_TRIANGLE_WORD, TRIANGLE_FLAG_FLIP_FRONT_FACE } from '../gpu-layout.ts';
import { buildLbvhOnCpu } from '../lbvh-cpu.ts';
import type { MeshInput } from '../mesh-input.ts';
import { quantizeNodes } from '../quantized-nodes.ts';
import { createTinyBvhBuilder, type TinyBvhBuilder } from '../tinybvh.ts';
import { createCpuTracer, type CpuTracer } from '../trace/cpu-traversal.ts';
import { createRandom, randomTriangleSoup, randomUnitVector, tessellatedQuad } from '../trace/oracle-fixtures.ts';
import { buildTopLevel, IDENTITY_TRANSFORM } from '../trace/top-level.ts';
import { CpuMeshBvh, type BvhRayIntersection, type BvhTriangleAccept } from './cpu-mesh-bvh.ts';
import { createMeshRayWalk } from './mesh-ray-walk.ts';

let builder: TinyBvhBuilder;
beforeAll(async () => {
    builder = await createTinyBvhBuilder();
});

type Vec3 = readonly [number, number, number];

/** What `intersectRay` ran before the walk: `createCpuTracer` over one identity instance. */
function reference(tree: CpuMeshBvh, mesh: MeshInput, positions: boolean, quantizedNodes?: ArrayBuffer) {
    // A quantized tree's root is the slot after its frame.
    const topLevel = buildTopLevel([{ instanceIndex: 0, nodeOffset: quantizedNodes ? 1 : 0, triangleOffset: 0, meshBounds: tree.layout.bounds, objectToWorld: IDENTITY_TRANSFORM }]);
    const nodes = quantizedNodes ? { nodes: quantizedNodes, nodeFormat: 'quantized' as const } : { nodes: tree.layout.nodes };
    const scene = positions
        ? { ...nodes, triangles: tree.layout.triangles, topLevel, triangleLeaves: 'indexed' as const, positions: mesh.positions, positionLayout: 'packed' as const }
        : { ...nodes, triangles: tree.layout.triangles, topLevel };
    let accept: BvhTriangleAccept | null = null;
    let collect: BvhRayIntersection[] | null = null;
    const closest: CpuTracer = createCpuTracer(scene, { indexedWithoutHeaders: positions });
    const filtered: CpuTracer = createCpuTracer(scene, {
        indexedWithoutHeaders: positions,
        filterEveryTriangle: true,
        triangleFilter: (candidate) => {
            if (accept && !accept(candidate.triangle, candidate.frontFace)) return true;
            if (collect) {
                collect.push({ t: candidate.t, triangle: candidate.triangle, u: candidate.barycentrics[0], v: candidate.barycentrics[1], frontFace: candidate.frontFace });
                return true;
            }
            return false;
        },
    });
    return (origin: Vec3, direction: Vec3, tMin: number, tMax: number, firstHitOnly: boolean, acceptTriangle: BvhTriangleAccept | null, side: number): BvhRayIntersection[] => {
        accept = acceptTriangle;
        collect = firstHitOnly ? null : [];
        const hit = (firstHitOnly && !acceptTriangle ? closest : filtered).closest({ origin, direction, tMin, tMax }, { side });
        if (collect) return collect;
        return hit ? [{ t: hit.t, triangle: hit.triangleIndex, u: hit.u, v: hit.v, frontFace: hit.frontFace }] : [];
    };
}

/** Identical, not close: `Object.is` on every number. */
function expectSameHits(got: BvhRayIntersection[], want: BvhRayIntersection[], label: string): void {
    expect(got.length, label).toBe(want.length);
    for (let i = 0; i < want.length; i++) {
        const same =
            Object.is(got[i].t, want[i].t) && Object.is(got[i].u, want[i].u) && Object.is(got[i].v, want[i].v) && got[i].triangle === want[i].triangle && got[i].frontFace === want[i].frontFace;
        if (!same) expect(got[i], `${label}, hit ${i}`).toEqual(want[i]);
        expect(same, `${label}, hit ${i}`).toBe(true);
    }
}

const SIGNED = [0, -0, 1, -1];

/** Rays that test the walk's decisions, around a mesh inside `[-extent, extent]`. */
function rays(mesh: MeshInput, seed: number, extent: number): { origin: Vec3; direction: Vec3 }[] {
    const random = createRandom(seed);
    const out: { origin: Vec3; direction: Vec3 }[] = [];
    const vertexCount = mesh.positions.length / 3;
    const vertex = (): [number, number, number] => {
        const at = Math.floor(random() * vertexCount) * 3;
        return [mesh.positions[at], mesh.positions[at + 1], mesh.positions[at + 2]];
    };
    // Anywhere to anywhere.
    for (let i = 0; i < 300; i++) {
        const origin: Vec3 = [(random() * 2 - 1) * extent * 1.5, (random() * 2 - 1) * extent * 1.5, (random() * 2 - 1) * extent * 1.5];
        out.push({ origin, direction: randomUnitVector(random) });
    }
    // Along the axes, zeros of either sign, from outside and from the origin.
    for (const x of SIGNED) {
        for (const y of SIGNED) {
            for (const z of SIGNED) {
                if (x === 0 && y === 0 && z === 0) continue;
                out.push({ origin: [-x * extent * 2 + 0.01, -y * extent * 2 + 0.02, -z * extent * 2 - 0.01], direction: [x, y, z] });
                out.push({ origin: [0, -0, 0], direction: [x, y, z] });
            }
        }
    }
    // At a vertex (shared edges and corners), and from a vertex outward (the origin on the surface).
    for (let i = 0; i < 150; i++) {
        const target = vertex();
        const direction = i % 3 === 0 ? ([0, 0, -1] as const) : randomUnitVector(random);
        const back = extent * (1 + random());
        out.push({ origin: [target[0] - direction[0] * back, target[1] - direction[1] * back, target[2] - direction[2] * back], direction });
        out.push({ origin: target, direction });
    }
    // Along an edge direction through a vertex: in the plane of its triangles.
    for (let i = 0; i < 60; i++) {
        const a = vertex();
        const b = vertex();
        const direction: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        if (direction[0] === 0 && direction[1] === 0 && direction[2] === 0) continue;
        out.push({ origin: [a[0] - direction[0], a[1] - direction[1], a[2] - direction[2]], direction });
    }
    // Not unit length, tiny and huge.
    for (let i = 0; i < 40; i++) {
        const scale = i % 2 === 0 ? 1e-12 : 1e12;
        const direction = randomUnitVector(random);
        out.push({ origin: [(random() * 2 - 1) * extent, (random() * 2 - 1) * extent, extent * 2], direction: [direction[0] * scale, direction[1] * scale, -Math.abs(direction[2]) * scale] });
    }
    // Not finite, and no direction at all.
    out.push({ origin: [0, 0, 0], direction: [0, 0, 0] });
    out.push({ origin: [0, 0, 0], direction: [0, -0, 0] });
    out.push({ origin: [NaN, 0, 0], direction: [0, 0, 1] });
    out.push({ origin: [0, 0, 5], direction: [0, NaN, -1] });
    out.push({ origin: [Infinity, 0, 0], direction: [-1, 0, 0] });
    out.push({ origin: [0, -Infinity, 0], direction: [0, 1, 0] });
    out.push({ origin: [0, 0, 5], direction: [0, 0, -Infinity] });
    out.push({ origin: [0, 0, 5], direction: [Infinity, 0, -1] });
    return out;
}

/** A copy of a records layout with the flip bit on every third triangle. */
function withFlips(tree: CpuMeshBvh, mesh: MeshInput): CpuMeshBvh {
    const triangles = tree.layout.triangles.slice(0);
    const words = new Uint32Array(triangles);
    const recordWords = GPU_LAYOUT_TRIANGLE_BYTES / 4;
    for (let position = 0; position < tree.triangleCount; position += 3) words[position * recordWords + GPU_LAYOUT_TRIANGLE_WORD.flags] |= TRIANGLE_FLAG_FLIP_FRONT_FACE;
    return new CpuMeshBvh({ ...tree.layout, nodes: tree.layout.nodes.slice(0), triangles, parents: tree.layout.parents.slice() }, { source: mesh });
}

function cases(): (readonly [string, MeshInput, CpuMeshBvh, boolean, number])[] {
    const soup = randomTriangleSoup(createRandom(11), 600, 4, 1.2);
    const quad = tessellatedQuad(12, 3);
    const one: MeshInput = { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]) };
    const two: MeshInput = { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0, -1, -1, 1, 1, -1, 1, 0, 1, 1]) };
    const out: (readonly [string, MeshInput, CpuMeshBvh, boolean, number])[] = [];
    for (const [name, mesh, extent] of [['soup', soup, 4], ['quad', quad, 3], ['one triangle', one, 1], ['two triangles', two, 1]] as const) {
        const records = CpuMeshBvh.build(mesh, builder);
        out.push([`${name}, records`, mesh, records, false, extent]);
        out.push([`${name}, positions`, mesh, CpuMeshBvh.build(mesh, builder, { corners: 'positions' }), true, extent]);
        out.push([`${name}, LBVH`, mesh, new CpuMeshBvh(buildLbvhOnCpu(mesh), { source: mesh }), false, extent]);
        out.push([`${name}, flipped`, mesh, withFlips(records, mesh), false, extent]);
    }
    return out;
}

describe('the mesh ray walk is createCpuTracer bit for bit', () => {
    it('closest and all hits, every side, t windows, acceptance', () => {
        let compared = 0;
        let hits = 0;
        for (const [name, mesh, tree, positions, extent] of cases()) {
            const want = reference(tree, mesh, positions);
            const odd: BvhTriangleAccept = (triangle) => (triangle & 1) === 1;
            const backOnly: BvhTriangleAccept = (_triangle, frontFace) => !frontFace;
            rays(mesh, 5, extent).forEach(({ origin, direction }, index) => {
                const label = `${name}, ray ${index}`;
                const all = want(origin, direction, 0, Infinity, false, null, 2);
                expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, false, null, 2), all, `${label}, all`);
                hits += all.length;
                for (const side of [0, 1, 2, 7]) {
                    expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, true, null, side), want(origin, direction, 0, Infinity, true, null, side), `${label}, closest, side ${side}`);
                    expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, false, null, side), want(origin, direction, 0, Infinity, false, null, side), `${label}, all, side ${side}`);
                }
                for (const accept of [odd, backOnly]) {
                    expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, true, accept, 2), want(origin, direction, 0, Infinity, true, accept, 2), `${label}, closest, accept`);
                    expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, false, accept, 0), want(origin, direction, 0, Infinity, false, accept, 0), `${label}, all, accept`);
                }
                // Windows: ending and starting exactly on a hit, between hits, behind the origin, empty, NaN.
                const ts = all.map((hit) => hit.t).sort((a, b) => a - b);
                const windows: [number, number][] = [[-Infinity, Infinity], [-5, 5], [0.5, 0.5], [2, 1], [NaN, Infinity], [0, NaN], [-0, 0]];
                if (ts.length > 0) windows.push([0, ts[0]], [ts[0], Infinity], [ts[0], ts[0]], [ts[ts.length - 1], Infinity], [0, (ts[0] + ts[ts.length - 1]) / 2]);
                for (const [tMin, tMax] of windows) {
                    expectSameHits(tree.intersectRay(origin, direction, tMin, tMax, true, null, 2), want(origin, direction, tMin, tMax, true, null, 2), `${label}, closest in [${tMin}, ${tMax}]`);
                    expectSameHits(tree.intersectRay(origin, direction, tMin, tMax, false, null, 2), want(origin, direction, tMin, tMax, false, null, 2), `${label}, all in [${tMin}, ${tMax}]`);
                }
                compared++;
            });
        }
        // The cases do hit things.
        expect(compared).toBeGreaterThan(5000);
        expect(hits).toBeGreaterThan(5000);
        // The reference tracer is slow, and slower still beside the other files on a busy machine.
    }, 120_000);

    it('on quantized nodes: the planes the reference decodes, so its hits', () => {
        let hits = 0;
        for (const [name, mesh, tree, positions, extent] of cases()) {
            const nodes = quantizeNodes(tree.layout).nodes;
            const want = reference(tree, mesh, positions, nodes);
            const topLevel = buildTopLevel([{ instanceIndex: 0, nodeOffset: 1, triangleOffset: 0, meshBounds: tree.layout.bounds, objectToWorld: IDENTITY_TRANSFORM }]);
            const walk = createMeshRayWalk({
                nodes,
                quantized: true,
                triangles: tree.layout.triangles,
                indexed: positions,
                cornerFloats: positions ? mesh.positions : new Float32Array(tree.layout.triangles),
                topLevel: topLevel.buffer,
            })!;
            expect(walk, name).not.toBeNull();
            const got = (origin: Vec3, direction: Vec3, tMin: number, tMax: number, firstHitOnly: boolean, accept: BvhTriangleAccept | null, side: number): BvhRayIntersection[] => {
                if (!firstHitOnly) {
                    const all: BvhRayIntersection[] = [];
                    walk.trace(origin[0], origin[1], origin[2], direction[0], direction[1], direction[2], tMin, tMax, side, accept, all);
                    return all;
                }
                const hit = walk.trace(origin[0], origin[1], origin[2], direction[0], direction[1], direction[2], tMin, tMax, side, accept, null);
                return hit ? [{ t: walk.hitT, triangle: walk.hitTriangle, u: walk.hitU, v: walk.hitV, frontFace: walk.hitFrontFace }] : [];
            };
            const odd: BvhTriangleAccept = (triangle) => (triangle & 1) === 1;
            rays(mesh, 5, extent).forEach(({ origin, direction }, index) => {
                const label = `${name}, ray ${index}`;
                const all = want(origin, direction, 0, Infinity, false, null, 2);
                hits += all.length;
                expectSameHits(got(origin, direction, 0, Infinity, false, null, 2), all, `${label}, all`);
                for (const side of [0, 1, 2]) expectSameHits(got(origin, direction, 0, Infinity, true, null, side), want(origin, direction, 0, Infinity, true, null, side), `${label}, closest, side ${side}`);
                expectSameHits(got(origin, direction, 0, Infinity, true, odd, 2), want(origin, direction, 0, Infinity, true, odd, 2), `${label}, closest, accept`);
                const ts = all.map((hit) => hit.t).sort((a, b) => a - b);
                const windows: [number, number][] = [[-5, 5], [NaN, Infinity], [-0, 0]];
                if (ts.length > 0) windows.push([0, ts[0]], [ts[0], Infinity], [ts[0], ts[0]]);
                for (const [tMin, tMax] of windows) {
                    expectSameHits(got(origin, direction, tMin, tMax, true, null, 2), want(origin, direction, tMin, tMax, true, null, 2), `${label}, closest in [${tMin}, ${tMax}]`);
                    expectSameHits(got(origin, direction, tMin, tMax, false, null, 2), want(origin, direction, tMin, tMax, false, null, 2), `${label}, all in [${tMin}, ${tMax}]`);
                }
            });
        }
        expect(hits).toBeGreaterThan(5000);
    }, 120_000);

    it('a ray cast from inside accept gets the same answer, and the outer ray is not disturbed', () => {
        const mesh = randomTriangleSoup(createRandom(3), 400, 4, 1.5);
        for (const positions of [false, true]) {
            const tree = CpuMeshBvh.build(mesh, builder, positions ? { corners: 'positions' } : {});
            const want = reference(tree, mesh, positions);
            const inner: { origin: Vec3; direction: Vec3 } = { origin: [0.3, -6, 0.2], direction: [0.05, 1, -0.02] };
            const innerWant = want(inner.origin, inner.direction, 0, Infinity, false, null, 2);
            expect(innerWant.length).toBeGreaterThan(0);
            let innerCasts = 0;
            const accept: BvhTriangleAccept = (triangle) => {
                innerCasts++;
                expectSameHits(tree.intersectRay(inner.origin, inner.direction, 0, Infinity, false, null, 2), innerWant, 'inner, all');
                expectSameHits(tree.intersectRay(inner.origin, inner.direction, 0, Infinity, true, null, 2), want(inner.origin, inner.direction, 0, Infinity, true, null, 2), 'inner, closest');
                return (triangle & 1) === 0;
            };
            const even: BvhTriangleAccept = (triangle) => (triangle & 1) === 0;
            for (const { origin, direction } of rays(mesh, 9, 4).slice(0, 120)) {
                expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, true, accept, 2), want(origin, direction, 0, Infinity, true, even, 2), 'outer, closest');
                expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, false, accept, 2), want(origin, direction, 0, Infinity, false, even, 2), 'outer, all');
            }
            expect(innerCasts).toBeGreaterThan(100);
            // After an accept that throws, the walk is free again.
            expect(() =>
                tree.intersectRay(inner.origin, inner.direction, 0, Infinity, true, () => {
                    throw new Error('stop');
                }),
            ).toThrow('stop');
            expectSameHits(tree.intersectRay(inner.origin, inner.direction, 0, Infinity, false, null, 2), innerWant, 'after a throw');
        }
    });

    it('follows a refit', () => {
        const mesh = randomTriangleSoup(createRandom(21), 300, 4, 1.5);
        for (const positions of [false, true]) {
            const source: MeshInput = { positions: mesh.positions.slice(), indices: mesh.indices };
            const tree = CpuMeshBvh.build(source, builder, positions ? { corners: 'positions' } : {});
            for (let i = 0; i < source.positions.length; i++) source.positions[i] += Math.sin(i) * 0.3;
            tree.refit();
            const want = reference(tree, source, positions);
            for (const { origin, direction } of rays(source, 2, 4).slice(0, 200)) {
                expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, true, null, 2), want(origin, direction, 0, Infinity, true, null, 2), 'closest');
                expectSameHits(tree.intersectRay(origin, direction, 0, Infinity, false, null, 2), want(origin, direction, 0, Infinity, false, null, 2), 'all');
            }
        }
    });
});
