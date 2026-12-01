/**
 * How many times rays can find each object in a SceneTrees' top level, read
 * from its records: once for each traced record of its own, and once for each
 * traced merged group's record whose placed version holds it. A ray test
 * can't see an object traced twice at the same place (the hits tie), so the
 * merged-statics tests check this too: every live object exactly once.
 * Test-only (the fake GPU's buffers).
 */

import type { SceneTrees } from '../../src/scene/scene-trees.ts';
import { INSTANCE_FLAG, INSTANCE_RECORD_WORDS, INSTANCE_WORD, TOP_HEADER_WORD, TOP_LEVEL_HEADER_WORDS } from '../../src/gpu-layout.ts';
import { MERGED_INSTANCE_INDEX } from '../../src/trace/static-merge.ts';
import type { FakeBuffer } from './fake-gpu.ts';

const TRACED = INSTANCE_FLAG.visible | INSTANCE_FLAG.contributesToGi;

/** Instance index to the number of ways rays reach it (records of its own, and placed groups that hold it). */
export function tracedObjects(scene: SceneTrees): Map<number, number> {
    const words = new Uint32Array((scene.buffers.topLevel as unknown as FakeBuffer).bytes.buffer);
    const groupByRoot = new Map<number, readonly number[]>();
    for (const group of scene.mergedGroups) {
        const status = scene.groupStatus(group);
        if (status.placement) groupByRoot.set(status.placement.nodeOffset, status.sourceInstances);
    }
    const counts = new Map<number, number>();
    const add = (instanceIndex: number) => counts.set(instanceIndex, (counts.get(instanceIndex) ?? 0) + 1);
    for (let record = 0; record < words[TOP_HEADER_WORD.instanceCount]; record++) {
        const base = TOP_LEVEL_HEADER_WORDS + record * INSTANCE_RECORD_WORDS;
        if ((words[base + INSTANCE_WORD.flags] & TRACED) !== TRACED) continue;
        const instanceIndex = words[base + INSTANCE_WORD.instanceIndex];
        if (instanceIndex !== MERGED_INSTANCE_INDEX) {
            add(instanceIndex);
            continue;
        }
        const sources = groupByRoot.get(words[base + INSTANCE_WORD.rootNodeOffset]);
        if (!sources) throw new Error(`a traced merged record whose root ${words[base + INSTANCE_WORD.rootNodeOffset]} is no live group's tree`);
        for (const source of sources) add(source);
    }
    return counts;
}

/** Problems unless exactly `live` objects are traced, each once (the ones a test expects rays to see now). */
export function tracedOnce(scene: SceneTrees, live: Iterable<number>): string[] {
    const counts = tracedObjects(scene);
    const problems: string[] = [];
    const expected = new Set(live);
    for (const instanceIndex of expected) if (counts.get(instanceIndex) !== 1) problems.push(`instance ${instanceIndex} traced ${counts.get(instanceIndex) ?? 0} times`);
    for (const [instanceIndex, times] of counts) if (!expected.has(instanceIndex)) problems.push(`instance ${instanceIndex} traced ${times} times, expected none`);
    return problems;
}
