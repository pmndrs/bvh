/**
 * Section 10 of the surface-ray pages (opt-in, `?stack=1`): the walks' own stack
 * as a function-scope array (WGSL zero-fills it at every call) against one
 * module-private array per query (`stackStorage: 'private'`, zero-filled once per
 * invocation). P1.11 of pmndrs/pathtracer#50; ThreeRT reported 0.36-1.5 ms per
 * frame from avoiding the fill.
 *
 * The same scene buffers go through two kernels per format (`f32`, `quantized`,
 * `bvh4`, `bvh4-single`, `cwbvh8`). Hits first: the private kernel's answers must
 * equal the function kernel's bit for bit (the stack's storage cannot change a
 * visit order, so not even a tie may differ). Then paired timing: a case's two
 * kernels back to back, the order reversed every other round, the ratio taken
 * within each round, `stack_private_over_function/<format>/<tree>/<set>/<mode>`
 * (above 1: the private stack is faster).
 */

import { buildTraceScene, type MeshBvh, type MeshGeometry, type TraceSceneData, type TraceSceneInstance } from '../../../../src/trace/index.ts';
import { TraceBatchKernel, uploadTraceScene, type TraceSceneBuffers } from '../../../../src/trace/trace-gpu.ts';
import { measureDispatches, type DispatchTimer } from './dispatch-timer.ts';
import { timeLoaded } from './loaded-timing.ts';
import { readBuffer, yieldToBrowser } from './ours-bench.ts';
import { ratioOfRounds, type PairedRatio, type Tree } from './paired-ratio.ts';

/** The formats timed; `bvh4-single` is bvh4's scene through the single-loop kernel. */
export type StackFormat = 'f32' | 'quantized' | 'bvh4' | 'bvh4-single' | 'cwbvh8';
export const STACK_FORMATS: readonly StackFormat[] = ['f32', 'quantized', 'bvh4', 'bvh4-single', 'cwbvh8'];

export interface StackRaySet {
    readonly name: string;
    readonly buffer: GPUBuffer;
    readonly count: number;
}

export interface StackStorageContext {
    readonly device: GPUDevice;
    readonly sceneId: string;
    readonly geometries: readonly MeshGeometry[];
    readonly instances: readonly TraceSceneInstance[];
    readonly build: (geometry: MeshGeometry) => Promise<MeshBvh>;
    readonly sets: readonly StackRaySet[];
    readonly timer: DispatchTimer;
    readonly profile: { readonly rounds: number; readonly warmups: number; readonly timed: number; readonly loadedMs: number };
    readonly progress: (line: string) => void;
    readonly sceneBuffers: TraceSceneBuffers[];
    readonly extraKernels: TraceBatchKernel[];
    readonly gpuBuffers: GPUBuffer[];
    /** `?stackFormats=f32,bvh4` limits the formats (all by default). */
    readonly formats: readonly StackFormat[];
}

export interface StackStorageResult {
    rounds: number;
    formats: readonly StackFormat[];
    /** Mrays per second (loaded) per round, per case and storage. */
    entries: { format: StackFormat; tree: Tree; set: string; mode: 'closest' | 'any'; storage: 'function' | 'private'; mraysPerRound: number[] }[];
    ratios: PairedRatio[];
    /** Rays whose private answer differs from the function answer in any word (must be 0). */
    agreement: { format: StackFormat; tree: Tree; set: string; mode: 'closest' | 'any'; rays: number; different: number }[];
}

const MODES = ['closest', 'any'] as const;
const STORAGES = ['function', 'private'] as const;

async function traceOnce(device: GPUDevice, kernel: TraceBatchKernel, scene: TraceSceneBuffers, mode: 'closest' | 'any', rays: GPUBuffer, count: number): Promise<Uint32Array> {
    const bytes = count * (mode === 'closest' ? 40 : 4);
    const results = device.createBuffer({ label: `stack ${mode} answers`, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        const encoder = device.createCommandEncoder({ label: `stack ${mode}` });
        kernel.encode(encoder, scene, { mode, rays, results, count });
        device.queue.submit([encoder.finish()]);
        return new Uint32Array(await readBuffer(device, results, bytes));
    } finally {
        results.destroy();
    }
}

const FORMAT_OPTIONS: Record<StackFormat, { nodeFormat: 'f32' | 'quantized' | 'bvh4' | 'cwbvh8'; wideWalk?: 'single' }> = {
    f32: { nodeFormat: 'f32' },
    quantized: { nodeFormat: 'quantized' },
    bvh4: { nodeFormat: 'bvh4' },
    'bvh4-single': { nodeFormat: 'bvh4', wideWalk: 'single' },
    cwbvh8: { nodeFormat: 'cwbvh8' },
};

export async function runStackStorageSection(context: StackStorageContext): Promise<StackStorageResult> {
    const { device, sceneId, progress, profile, formats } = context;
    const sceneOf: Partial<Record<StackFormat, Record<Tree, TraceSceneBuffers>>> = {};
    const sceneKind = (format: StackFormat) => (format === 'bvh4-single' ? 'bvh4' : format);
    for (const format of formats) {
        const kind = sceneKind(format);
        if (sceneOf[kind as StackFormat]) {
            sceneOf[format] = sceneOf[kind as StackFormat];
            continue;
        }
        const scenes = {} as Record<Tree, TraceSceneBuffers>;
        for (const tree of ['instanced', 'merged'] as const) {
            const data: TraceSceneData = await buildTraceScene(context.geometries, context.instances, { build: context.build, mergeStaticInstances: tree === 'merged', nodeFormat: FORMAT_OPTIONS[format].nodeFormat });
            const buffers = uploadTraceScene(device, data, `stack ${format} ${tree}`);
            context.sceneBuffers.push(buffers);
            scenes[tree] = buffers;
            await yieldToBrowser();
        }
        sceneOf[format] = scenes;
    }
    const kernels = new Map<string, TraceBatchKernel>();
    for (const format of formats) {
        for (const storage of STORAGES) {
            const kernel = await TraceBatchKernel.create(device, { label: `stack ${format} ${storage}`, ...FORMAT_OPTIONS[format], stackStorage: storage });
            context.extraKernels.push(kernel);
            kernels.set(`${format}/${storage}`, kernel);
        }
    }
    const cases = formats.flatMap((format) => (['instanced', 'merged'] as const).flatMap((tree) => context.sets.flatMap((set) => MODES.map((mode) => ({ format, tree, set: set.name, mode })))));
    type Case = (typeof cases)[number];
    const setOf = (name: string): StackRaySet => context.sets.find((set) => set.name === name)!;

    // Hits first: private against function, word for word.
    const agreement: StackStorageResult['agreement'] = [];
    for (const entry of cases) {
        const set = setOf(entry.set);
        const scene = sceneOf[entry.format]![entry.tree];
        const expected = await traceOnce(device, kernels.get(`${entry.format}/function`)!, scene, entry.mode, set.buffer, set.count);
        const actual = await traceOnce(device, kernels.get(`${entry.format}/private`)!, scene, entry.mode, set.buffer, set.count);
        const words = expected.length / set.count;
        let different = 0;
        for (let ray = 0; ray < set.count; ray++) {
            for (let word = 0; word < words; word++) {
                if (expected[ray * words + word] !== actual[ray * words + word]) {
                    different++;
                    break;
                }
            }
        }
        agreement.push({ format: entry.format, tree: entry.tree, set: entry.set, mode: entry.mode, rays: set.count, different });
        progress(`${sceneId}: stack ${entry.format} ${entry.tree} ${entry.set} ${entry.mode}: private differs from function on ${different} of ${set.count} rays`);
        await yieldToBrowser();
    }

    const results = new Map<string, GPUBuffer>();
    for (const set of context.sets) {
        for (const mode of MODES) {
            const buffer = device.createBuffer({ label: `stack ${set.name} ${mode} results`, size: set.count * (mode === 'closest' ? 40 : 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
            context.gpuBuffers.push(buffer);
            results.set(`${set.name}/${mode}`, buffer);
        }
    }
    const entries: StackStorageResult['entries'] = cases.flatMap((entry) => STORAGES.map((storage) => ({ ...entry, storage, mraysPerRound: [] as number[] })));
    const entryOf = (entry: Case, storage: 'function' | 'private') => entries.find((candidate) => candidate.format === entry.format && candidate.tree === entry.tree && candidate.set === entry.set && candidate.mode === entry.mode && candidate.storage === storage)!;
    const timeOne = async (entry: Case, storage: 'function' | 'private'): Promise<number> => {
        const set = setOf(entry.set);
        const out = results.get(`${set.name}/${entry.mode}`)!;
        const kernel = kernels.get(`${entry.format}/${storage}`)!;
        const scene = sceneOf[entry.format]![entry.tree];
        const encode = (encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void => kernel.encode(encoder, scene, { mode: entry.mode, rays: set.buffer, results: out, count: set.count, timestampWrites });
        const single = await measureDispatches(() => context.timer.time((encoder, timestampWrites) => encode(encoder, timestampWrites)), profile.warmups, profile.timed);
        const loaded = await timeLoaded(device, encode, set.count, single.medianMs, profile.loadedMs);
        await yieldToBrowser();
        return loaded.mraysPerSecond;
    };
    progress(`${sceneId}: stack storage, ${profile.rounds} rounds of ${cases.length} cases x 2 kernels, the order reversed every other round`);
    for (let round = 0; round < profile.rounds; round++) {
        const reversed = round % 2 === 1;
        const ordered = reversed ? [...cases].reverse() : cases;
        const order = reversed ? (['private', 'function'] as const) : STORAGES;
        for (const entry of ordered) for (const storage of order) entryOf(entry, storage).mraysPerRound.push(await timeOne(entry, storage));
        progress(`${sceneId}: stack round ${round + 1} of ${profile.rounds} done`);
    }
    const ratios: PairedRatio[] = cases.map((entry) => ratioOfRounds(`stack_private_over_function/${entry.format}/${entry.tree}/${entry.set}/${entry.mode}`, entryOf(entry, 'private').mraysPerRound, entryOf(entry, 'function').mraysPerRound));
    for (const ratio of ratios) progress(`${sceneId}: ${ratio.name}: median ${ratio.median.toFixed(3)} (${ratio.min.toFixed(3)}-${ratio.max.toFixed(3)} over ${profile.rounds} rounds)`);
    return { rounds: profile.rounds, formats, entries, ratios, agreement };
}
