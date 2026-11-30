/**
 * Larger leaves for a built tree (compare/node/leaf-size.ts, compare/gpu
 * `?leaf=N`): an experiment, not part of the package.
 */

import { GPU_LAYOUT_EMPTY_CHILD, GPU_LAYOUT_NODE_WORD as W, type GpuLayoutMeshBvh } from '@pmndrs/bvh';

const NODE_WORDS = 16;

export interface CollapseRule {
    /** Largest leaf made, 1 to 8. */
    readonly maxLeaf: number;
    /**
     * Collapse only where it lowers the SAH cost, a triangle test costing this
     * many node visits. Omitted: every subtree of at most `maxLeaf` triangles.
     */
    readonly intersectionCost?: number;
}

/**
 * `tree` with small subtrees made into leaves: the same triangles in the same
 * order and the same boxes, fewer nodes. A subtree is collapsed only when its
 * triangles are one run of tree positions. `f32` nodes only.
 */
export function collapseLeaves(tree: GpuLayoutMeshBvh, rule: CollapseRule): GpuLayoutMeshBvh {
    if (tree.nodeFormat === 'quantized') throw new RangeError('collapseLeaves: f32 nodes only');
    const words = new Uint32Array(tree.nodes, 0, tree.nodeCount * NODE_WORDS);
    const floats = new Float32Array(tree.nodes, 0, tree.nodeCount * NODE_WORDS);
    const count = tree.nodeCount;
    const triangles = new Uint32Array(count);
    const first = new Uint32Array(count);
    const end = new Uint32Array(count);
    const cost = new Float64Array(count);
    const area = new Float64Array(count);
    const collapse = new Uint8Array(count);
    const halfArea = (at: number): number => {
        const x = floats[at + 4] - floats[at];
        const y = floats[at + 5] - floats[at + 1];
        const z = floats[at + 6] - floats[at + 2];
        return x * y + y * z + z * x;
    };
    const b = tree.bounds;
    area[0] = (b[3] - b[0]) * (b[4] - b[1]) + (b[4] - b[1]) * (b[5] - b[2]) + (b[5] - b[2]) * (b[3] - b[0]);
    const intersectionCost = rule.intersectionCost;
    const sides = [
        { index: W.leftIndex, count: W.leftCount, min: W.leftMin },
        { index: W.rightIndex, count: W.rightCount, min: W.rightMin },
    ];
    // Post-order: each node after its children.
    const order: number[] = [];
    const visit = [0];
    while (visit.length > 0) {
        const node = visit.pop() as number;
        order.push(node);
        for (const side of sides) {
            const index = words[node * NODE_WORDS + side.index];
            if (index === GPU_LAYOUT_EMPTY_CHILD || words[node * NODE_WORDS + side.count] > 0) continue;
            area[index] = halfArea(node * NODE_WORDS + side.min);
            visit.push(index);
        }
    }
    for (let i = order.length - 1; i >= 0; i--) {
        const node = order[i];
        let total = 0;
        let low = 0xffffffff;
        let high = 0;
        let below = 0;
        for (const side of sides) {
            const index = words[node * NODE_WORDS + side.index];
            if (index === GPU_LAYOUT_EMPTY_CHILD) continue;
            const leafCount = words[node * NODE_WORDS + side.count];
            if (leafCount > 0) {
                total += leafCount;
                low = Math.min(low, index);
                high = Math.max(high, index + leafCount);
                below += leafCount * (intersectionCost ?? 1) * halfArea(node * NODE_WORDS + side.min);
            } else {
                total += triangles[index];
                low = Math.min(low, first[index]);
                high = Math.max(high, end[index]);
                below += cost[index];
            }
        }
        triangles[node] = total;
        first[node] = low;
        end[node] = high;
        const isRun = high - low === total && total <= rule.maxLeaf;
        const asNode = area[node] + below;
        const asLeaf = total * (intersectionCost ?? 1) * area[node];
        collapse[node] = isRun && (intersectionCost === undefined || asLeaf <= asNode) ? 1 : 0;
        cost[node] = collapse[node] ? asLeaf : asNode;
    }

    const outWords = new Uint32Array(count * NODE_WORDS);
    const parents = new Uint32Array(count);
    let nodeCount = 1;
    let leafCount = 0;
    let maxDepth = 1;
    parents[0] = 0xffffffff;
    // Old node, new node, depth; right pushed first so the left subtree is numbered first.
    const pending: number[] = [0, 0, 1];
    while (pending.length > 0) {
        const depth = pending.pop() as number;
        const to = pending.pop() as number;
        const from = pending.pop() as number;
        maxDepth = Math.max(maxDepth, depth);
        outWords.set(words.subarray(from * NODE_WORDS, (from + 1) * NODE_WORDS), to * NODE_WORDS);
        const queued: number[] = [];
        for (const side of sides) {
            const index = words[from * NODE_WORDS + side.index];
            if (index === GPU_LAYOUT_EMPTY_CHILD) continue;
            if (words[from * NODE_WORDS + side.count] > 0) {
                leafCount++;
            } else if (collapse[index]) {
                outWords[to * NODE_WORDS + side.index] = first[index];
                outWords[to * NODE_WORDS + side.count] = triangles[index];
                leafCount++;
            } else {
                const child = nodeCount++;
                parents[child] = to;
                outWords[to * NODE_WORDS + side.index] = child;
                queued.push(index, child, depth + 1);
            }
        }
        // Left's entry on top.
        for (let i = queued.length - 3; i >= 0; i -= 3) pending.push(queued[i], queued[i + 1], queued[i + 2]);
    }
    return {
        ...tree,
        nodes: outWords.buffer.slice(0, nodeCount * NODE_WORDS * 4),
        parents: parents.slice(0, nodeCount),
        nodeCount,
        leafCount,
        maxDepth,
    };
}
