/**
 * How the scene's node and triangle buffers could grow (pmndrs/gi#21).
 * `GrowableStorage.grow`'s rule today is `double`: twice the old size, or what
 * must fit. Two others for comparison, neither in the package:
 *
 * - `fraction`: room for twice the addition, at least a quarter of the old
 *   size and at most double it (an addition of half the size or more still
 *   doubles).
 * - `fraction-when-settled`: `fraction` only when the buffer's last growth was
 *   at least {@link SETTLED_UPDATES} updates ago, `double` otherwise, so a
 *   scene that streams in keeps doubling.
 *
 * Arithmetic only, no GPU: each scenario adds meshes one update at a time to
 * an append-only buffer and counts what each rule allocates, copies and holds.
 *
 * Run with: node --experimental-transform-types --no-warnings bench/storage-growth.ts
 *
 * Units are 48-byte triangle records (the layout gi uses); MiB = 2^20 bytes.
 * "Peak" is the most the buffer holds in one update: the old buffer stays
 * alive until the next update, so a growth holds both.
 */

import { createRandom } from '../src/trace/oracle-fixtures.ts';

const RECORD_BYTES = 48;
/** SceneTrees' first triangle buffer (scene-trees.ts, INITIAL_TRIANGLES). */
const INITIAL_UNITS = 2048;
/** Sponza's triangle records in pmndrs/gi's X3 example once loaded: 262 MiB. */
const SPONZA_UNITS = Math.round((262 * 2 ** 20) / RECORD_BYTES);
/** three's `SphereGeometry()` with its default 32 by 16 segments: 960 triangles. */
const BALL_UNITS = 960;

/** Updates without a growth after which `fraction-when-settled` takes a quarter (about a second at 60 Hz). */
const SETTLED_UPDATES = 60;

/** `updatesSinceGrowth`: updates since this buffer last grew (Infinity before its first growth). */
type Rule = (capacity: number, minimum: number, extra: number, updatesSinceGrowth: number) => number;

const double: Rule = (capacity, minimum) => Math.max(minimum, capacity * 2);
const fraction: Rule = (capacity, minimum, extra) => Math.max(minimum, capacity + Math.min(capacity, Math.max(Math.ceil(capacity / 4), 2 * extra)));

const RULES: Record<string, Rule> = {
    double,
    fraction,
    'fraction-when-settled': (capacity, minimum, extra, updatesSinceGrowth) => (updatesSinceGrowth >= SETTLED_UPDATES ? fraction : double)(capacity, minimum, extra, updatesSinceGrowth),
};

interface Outcome {
    capacity: number;
    used: number;
    growths: number;
    copiedUnits: number;
    peakUnits: number;
}

/** Adds `meshes` (units each) one update at a time, starting from a buffer of `initial` with `used` of it full. */
function run(rule: Rule, initial: number, used: number, meshes: readonly number[]): Outcome {
    let capacity = initial;
    let growths = 0;
    let copiedUnits = 0;
    let peakUnits = capacity;
    let lastGrowth = -Infinity;
    for (const [update, units] of meshes.entries()) {
        if (used + units > capacity) {
            const grown = rule(capacity, used + units, units, update - lastGrowth);
            lastGrowth = update;
            growths++;
            copiedUnits += used;
            peakUnits = Math.max(peakUnits, capacity + grown);
            capacity = grown;
        }
        used += units;
        peakUnits = Math.max(peakUnits, capacity);
    }
    return { capacity, used, growths, copiedUnits, peakUnits };
}

const mib = (units: number) => ((units * RECORD_BYTES) / 2 ** 20).toFixed(1);

function report(name: string, initial: number, used: number, meshes: readonly number[]): void {
    for (const [ruleName, rule] of Object.entries(RULES)) {
        const outcome = run(rule, initial, used, meshes);
        const spare = outcome.capacity - outcome.used;
        console.log(
            `| ${name} | ${ruleName} | ${mib(outcome.used)} | ${mib(outcome.capacity)} | ${mib(spare)} (${((100 * spare) / outcome.capacity).toFixed(0)}%) | ${outcome.growths} | ${mib(outcome.copiedUnits)} | ${mib(outcome.peakUnits)} |`,
        );
    }
}

console.log('| Scenario | Rule | In use, MiB | Buffer, MiB | Spare, MiB | Growths | Copied by growths, MiB | Peak in one update, MiB |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- |');

// Sponza loaded in one update lands at its size (pmndrs/gi PR #197); then balls arrive, one per update.
for (const balls of [1, 10, 100, 1000]) report(`Sponza loaded, then ${balls} ball${balls === 1 ? '' : 's'}`, SPONZA_UNITS, SPONZA_UNITS, new Array(balls).fill(BALL_UNITS));

// A scene that streams in: Sponza's records in equal meshes, one per update, from the first buffer.
for (const pieces of [10, 100, 1000]) report(`Sponza streamed as ${pieces} equal meshes`, INITIAL_UNITS, 0, new Array(pieces).fill(Math.round(SPONZA_UNITS / pieces)));

// Uneven meshes: 400 log-normal sizes (a few big, many small), scaled to Sponza's total, in a shuffled order.
const random = createRandom(7);
const raw = Array.from({ length: 400 }, () => Math.exp(2.5 * Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())));
const scale = SPONZA_UNITS / raw.reduce((total, size) => total + size, 0);
report('Sponza streamed as 400 log-normal meshes', INITIAL_UNITS, 0, raw.map((size) => Math.max(1, Math.round(size * scale))));
