/// <reference types="node" />
/**
 * Leaf size against closest-hit work per ray (2026-11-30): tinybvh's SAH
 * leaves hold about 1.9 triangles, three-mesh-bvh's about 7. This collapses
 * the tinybvh tree's small subtrees into larger leaves and counts the walk's
 * work on each result, in Node with no GPU.
 *
 *   BVH_ASSETS_DIR=... BVH_MANIFESTS_DIR=... node --experimental-transform-types --no-warnings --import ./compare/node/register.mjs compare/node/leaf-size.ts furnished-room torus-knot sponza [--rays 8192] [--leaf 4,8] [--ci 0.5,0.25] [--tmbvh 10,4]
 *
 * Variants: `built` (the tree as tinybvh wrote it), `leaf N` (every subtree of
 * at most N triangles becomes one leaf) and `ci X` (a subtree of at most 8
 * triangles becomes a leaf when that lowers the SAH cost with a triangle test
 * costing X box-pair visits), and `tmbvh N` (three-mesh-bvh's SAH tree with
 * `targetLeafSize` N, converted to our layout). Per variant: nodes, node bytes per triangle
 * (quantized, 32-byte nodes), triangles per leaf, then per ray set the box
 * tests (two per node visited), triangle tests and the box tests of the slowest
 * of each 32 consecutive rays.
 *
 * The walk is closest-ties.ts's model of the production closest-hit walk
 * (nearer child first, a tie at `tMin` left, a tie further on right): it counts
 * work, it is not the oracle.
 */

import { buildMeshBvhWithTinyBvh, createRandom, createTinyBvhBuilder, GPU_LAYOUT_EMPTY_CHILD, GPU_LAYOUT_NODE_WORD as W, randomUnitVector, type GpuLayoutMeshBvh } from '@pmndrs/bvh';
import { readSceneInstances } from '../../tools/scene-meshes.ts';
import { collapseLeaves } from '../core/collapse-leaves.ts';
import { mergeParts } from '../core/geometry.ts';
import { makeRays } from '../core/rays.ts';
import { buildMeshBvhWithTmbvh } from '../../tests/gpu/pages/trace-bench/tmbvh-convert.ts';
import { loadScene } from './scenes.ts';

const NODE_WORDS = 16;
const MAX_LEAF = 8;

{
    const args = process.argv.slice(2);
    const flag = (name: string): string | undefined => {
        const at = args.indexOf(name);
        return at >= 0 ? args[at + 1] : undefined;
    };
    const rayCount = Number(flag('--rays') ?? 8192);
    const leafSizes = (flag('--leaf') ?? '3,4,6,8').split(',').filter(Boolean).map(Number);
    const tmbvhLeafSizes = (flag('--tmbvh') ?? '10,4').split(',').filter(Boolean).map(Number);
    /** `entry`: the production order (nearer entry first). `axis`: the lower child along the ray, on the axis the children's centres differ most. */
    const order = flag('--order') ?? 'entry';
    const costs = (flag('--ci') ?? '0.5,0.25').split(',').filter(Boolean).map(Number);
    const sceneIds = args.filter((arg, index) => !arg.startsWith('--') && !args[index - 1]?.startsWith('--'));
    if (sceneIds.length === 0) sceneIds.push('furnished-room');

    const load = (id: string) => {
        if (id.startsWith('bistro')) {
            const { meshes, instances } = readSceneInstances(id);
            return mergeParts(id, instances.map((i) => ({ positions: meshes[i.meshIndex].positions, indices: meshes[i.meshIndex].indices, matrix: i.objectToWorld })));
        }
        return loadScene(id);
    };

    const tinyBvh = await createTinyBvhBuilder();
    for (const id of sceneIds) {
        const geometry = load(id);
        const built = buildMeshBvhWithTinyBvh({ positions: geometry.positions, indices: geometry.indices }, tinyBvh);
        let corners = new Float32Array(built.triangles);
        const variants: [string, GpuLayoutMeshBvh][] = [
            ['built', built],
            ...leafSizes.map((maxLeaf): [string, GpuLayoutMeshBvh] => [`leaf ${maxLeaf}`, collapseLeaves(built, { maxLeaf })]),
            ...costs.map((intersectionCost): [string, GpuLayoutMeshBvh] => [`ci ${intersectionCost}`, collapseLeaves(built, { maxLeaf: MAX_LEAF, intersectionCost })]),
            // three-mesh-bvh's SAH tree in our layout (its leaves above 8 triangles cut in half), walked by the same model.
            ...tmbvhLeafSizes.map((size): [string, GpuLayoutMeshBvh] => [`tmbvh ${size}`, buildMeshBvhWithTmbvh({ positions: geometry.positions, indices: geometry.indices }, size).bvh]),
        ];
        console.log(`\n${id}: ${geometry.triangleCount} triangles`);

        const edges = (i: number) => {
            const at = i * 12;
            return {
                at,
                e1: [corners[at + 4] - corners[at], corners[at + 5] - corners[at + 1], corners[at + 6] - corners[at + 2]],
                e2: [corners[at + 8] - corners[at], corners[at + 9] - corners[at + 1], corners[at + 10] - corners[at + 2]],
            };
        };
        const hitTriangle = (i: number, o: number[], d: number[]): number => {
            const { at, e1, e2 } = edges(i);
            const p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
            const det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
            if (det === 0) return Infinity;
            const s = [o[0] - corners[at], o[1] - corners[at + 1], o[2] - corners[at + 2]];
            const u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) / det;
            if (u < 0 || u > 1) return Infinity;
            const q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
            const v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det;
            if (v < 0 || u + v > 1) return Infinity;
            const t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
            return t > 0 ? t : Infinity;
        };
        const walk = (tree: GpuLayoutMeshBvh, o: number[], d: number[]) => {
            const words = new Uint32Array(tree.nodes);
            const F = new Float32Array(tree.nodes);
            const inv = d.map((v) => 1 / v);
            const entry = (at: number, tMax: number): number => {
                let enter = 0;
                let exit = Infinity;
                for (let k = 0; k < 3; k++) {
                    const a = Math.fround((F[at + k] - o[k]) * inv[k]);
                    const c = Math.fround((F[at + 4 + k] - o[k]) * inv[k]);
                    enter = Math.max(enter, Math.min(a, c));
                    exit = Math.min(exit, Math.max(a, c));
                }
                return enter <= Math.min(exit * (1 + 2 ** -22), tMax) ? enter : Infinity;
            };
            let best = Infinity;
            let bestTriangle = -1;
            let nodes = 0;
            let tested = 0;
            const stack: number[] = [];
            let index = 0;
            let count = 0;
            for (;;) {
                if (count === 0) {
                    nodes++;
                    const n = index * NODE_WORDS;
                    const rightIndex = words[n + W.rightIndex];
                    const le = entry(n + W.leftMin, best);
                    const re = rightIndex === GPU_LAYOUT_EMPTY_CHILD ? Infinity : entry(n + W.rightMin, best);
                    let next: number[] | null = null;
                    const left = [words[n + W.leftIndex], words[n + W.leftCount]];
                    const right = [rightIndex, words[n + W.rightCount]];
                    if (le < Infinity && re < Infinity) {
                        let leftFirst = le < re || (le === re && le === 0);
                        if (order === 'axis') {
                            // three-mesh-bvh's order without a stored split axis: the axis the two boxes' centres differ most on.
                            let axis = 0;
                            let widest = -1;
                            for (let k = 0; k < 3; k++) {
                                const apart = Math.abs(F[n + W.leftMin + k] + F[n + W.leftMax + k] - F[n + W.rightMin + k] - F[n + W.rightMax + k]);
                                if (apart > widest) {
                                    widest = apart;
                                    axis = k;
                                }
                            }
                            const leftIsLower = F[n + W.leftMin + axis] + F[n + W.leftMax + axis] <= F[n + W.rightMin + axis] + F[n + W.rightMax + axis];
                            leftFirst = leftIsLower === d[axis] >= 0;
                        }
                        const later = leftFirst ? right : left;
                        stack.push(later[0], later[1]);
                        next = leftFirst ? left : right;
                    } else if (le < Infinity) next = left;
                    else if (re < Infinity) next = right;
                    if (next) {
                        [index, count] = next;
                        continue;
                    }
                } else {
                    for (let i = 0; i < count; i++) {
                        tested++;
                        const t = hitTriangle(index + i, o, d);
                        if (t < best) {
                            best = t;
                            bestTriangle = index + i;
                        }
                    }
                }
                if (stack.length === 0) break;
                count = stack.pop() as number;
                index = stack.pop() as number;
            }
            return { nodes, triangles: tested, t: best, triangle: bestTriangle };
        };

        const sets: Record<string, { o: number[]; d: number[] }[]> = {};
        for (const set of ['outside', 'inside'] as const) sets[set] = makeRays(geometry, set, rayCount, 3).map((ray) => ({ o: ray.origin.map(Math.fround), d: ray.direction.map(Math.fround) }));
        const random = createRandom(99);
        sets.secondary = [];
        for (const ray of sets.inside) {
            const hit = walk(built, ray.o, ray.d);
            if (hit.triangle < 0) continue;
            const { e1, e2 } = edges(hit.triangle);
            let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            const length = Math.hypot(n[0], n[1], n[2]) || 1;
            n = n.map((v) => v / length);
            if (n[0] * ray.d[0] + n[1] * ray.d[1] + n[2] * ray.d[2] > 0) n = n.map((v) => -v);
            const point = ray.o.map((v, k) => v + ray.d[k] * hit.t);
            const nudge = Math.max(1e-4, ...point.map(Math.abs)) * 1e-4;
            const sample = randomUnitVector(random);
            const sign = sample[0] * n[0] + sample[1] * n[1] + sample[2] * n[2] < 0 ? -1 : 1;
            sets.secondary.push({ o: point.map((v, k) => Math.fround(v + n[k] * nudge)), d: sample.map((v) => Math.fround(v * sign)) });
        }

        console.log(`  ${'variant'.padEnd(9)} ${'nodes'.padStart(9)} ${'B/tri'.padStart(6)} ${'tri/leaf'.padStart(8)} depth   ${Object.keys(sets).map((set) => `${set}: box tests / triangles / slowest of 32`.padEnd(48)).join('')}`);
        for (const [name, tree] of variants) {
            corners = new Float32Array(tree.triangles);
            const cells: string[] = [];
            for (const rays of Object.values(sets)) {
                let nodes = 0;
                let tested = 0;
                let slowest = 0;
                let groupMax = 0;
                rays.forEach((ray, i) => {
                    const work = walk(tree, ray.o, ray.d);
                    nodes += work.nodes;
                    tested += work.triangles;
                    groupMax = Math.max(groupMax, work.nodes);
                    if (i % 32 === 31 || i === rays.length - 1) {
                        slowest += groupMax;
                        groupMax = 0;
                    }
                });
                cells.push(`${((2 * nodes) / rays.length).toFixed(2)} / ${(tested / rays.length).toFixed(2)} / ${((2 * slowest) / Math.ceil(rays.length / 32)).toFixed(1)}`.padEnd(48));
            }
            const bytesPerTriangle = (tree.nodeCount * 32) / tree.triangleCount;
            console.log(`  ${name.padEnd(9)} ${String(tree.nodeCount).padStart(9)} ${bytesPerTriangle.toFixed(1).padStart(6)} ${(tree.triangleCount / tree.leafCount).toFixed(2).padStart(8)} ${String(tree.maxDepth).padStart(5)}   ${cells.join('')}`);
        }
    }
}
