/**
 * The examples' stats overlay (examples/shared/stats.ts) over a SceneTrees whose
 * merged group numbers have gaps: numbers are never reused, so once a group goes
 * (here: its only member moves, so it dissolves) the live numbers are not 0 to
 * `counts.mergedGroups - 1`. The overlay must walk `SceneTrees.mergedGroups`.
 */

import { describe, expect, it } from 'vitest';
import { SceneTreesLog } from '../examples/shared/stats.ts';
import { SceneTrees } from '../src/scene/scene-trees.ts';
import { tessellatedQuad } from '../src/trace/oracle-fixtures.ts';
import { createFakeGpu } from './support/fake-gpu.ts';
import { HeldPool } from './support/held-pool.ts';
import { SCENE_KERNELS } from './support/scene-stand-ins.ts';

const at = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];

describe("the examples' stats overlay", () => {
    it('counts every live merged group when the group numbers have gaps', async () => {
        const gpu = createFakeGpu({}, { kernels: SCENE_KERNELS });
        const scene = await SceneTrees.create(gpu.device, { gpuFirstTrees: false, workers: new HeldPool() });
        const frame = () => {
            const encoder = gpu.createEncoder();
            scene.update(encoder);
            gpu.submit(encoder);
        };
        // Two masks, so two groups: 0 (one member) and 1 (two members).
        const lonely = scene.addInstance({ mesh: scene.addMesh(tessellatedQuad(2, 1)), objectToWorld: at(0), mask: 0x0f, static: true });
        scene.addInstance({ mesh: scene.addMesh(tessellatedQuad(3, 1)), objectToWorld: at(3), static: true });
        scene.addInstance({ mesh: scene.addMesh(tessellatedQuad(4, 1)), objectToWorld: at(6), static: true });
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.mergedGroups).toEqual([0, 1]);
        // Group 0's only member moves: the group dissolves, and group 1 is the only one left.
        scene.setTransform(lonely, at(9));
        frame();
        await scene.whenBuilt();
        frame();
        expect(scene.mergedGroups).toEqual([1]);
        const tree = new SceneTreesLog().tree(scene, [0]);
        expect(tree.triangles).toBe(scene.groupStatus(1).placement!.triangleCount + scene.meshStatus(0).placement!.triangleCount);
        scene.dispose();
    });
});
