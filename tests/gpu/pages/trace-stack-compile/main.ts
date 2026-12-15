/**
 * `stackStorage` (pmndrs/pathtracer#50 P1.11): every batch kernel compiles with the walks' stack as a
 * function-scope array and as a module-private one. Reports WGSL bytes and pipeline compile time per
 * kernel (one at a time; the second compile of equal text is a cache hit, so only the first of a
 * pair is a compile time). The page exists to feed Dawn's `dump_shaders` toggle (see test.json).
 */

import { batchKernelWgsl } from '../../../../src/trace/wgsl.ts';
import { runGpuTest } from '../../client.ts';

const FORMATS = [
    { name: 'f32', nodeFormat: 'f32' },
    { name: 'quantized', nodeFormat: 'quantized' },
    { name: 'bvh4', nodeFormat: 'bvh4' },
    { name: 'bvh4-single', nodeFormat: 'bvh4', wideWalk: 'single' },
    { name: 'cwbvh8', nodeFormat: 'cwbvh8' },
] as const;

await runGpuTest(async ({ device, log }) => {
    const rows: Record<string, { bytes: number; ms: number }> = {};
    const only = new URLSearchParams(location.search).get('formats')?.split(',');
    for (const format of FORMATS) {
        if (only && !only.includes(format.name)) continue;
        for (const mode of ['closest', 'any'] as const) {
            for (const stackStorage of ['function', 'private'] as const) {
                const options = { nodeFormat: format.nodeFormat, wideWalk: 'wideWalk' in format ? format.wideWalk : undefined, stackStorage };
                const code = batchKernelWgsl(mode, options);
                const started = performance.now();
                const module = device.createShaderModule({ label: `${format.name} ${mode} ${stackStorage}`, code });
                await device.createComputePipelineAsync({ label: `${format.name} ${mode} ${stackStorage}`, layout: 'auto', compute: { module, entryPoint: 'bvhBatch' } });
                const ms = performance.now() - started;
                const name = `${format.name}/${mode}/${stackStorage}`;
                rows[name] = { bytes: code.length, ms };
                log(`${name}: ${code.length} bytes of WGSL, ${ms.toFixed(1)} ms`);
            }
        }
    }
    return { rows };
});
