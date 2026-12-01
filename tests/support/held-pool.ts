/**
 * A tinybvh worker pool for SceneTrees tests whose builds the test can hold:
 * tinybvh on the calling thread (later turns), but a build whose geometry
 * `holds` accepts answers only once {@link HeldPool.release} lets it. So a
 * test chooses which tree arrives first. Test-only.
 */

import type { MeshBvh, MeshBvhBuildOptions, MeshGeometry } from '../../src/trace/mesh-bvh.ts';
import { createBvhWorkerPool, type BvhBuildRequest, type BvhWorkerPool, type BvhWorkerPoolStats } from '../../src/worker/pool.ts';

export class HeldPool implements BvhWorkerPool {
    private readonly inner = createBvhWorkerPool({ worker: 'never' });
    /** Which builds wait for {@link release}. Default: none. */
    holds: (geometry: MeshGeometry) => boolean = () => false;
    /** Every geometry asked for, in order (a merged group's is the scene's own world-space geometry). */
    readonly asked: MeshGeometry[] = [];
    private readonly held: { readonly geometry: MeshGeometry; readonly release: () => void }[] = [];

    get usesWorkers(): boolean {
        return false;
    }
    get inlineReason(): string | null {
        return this.inner.inlineReason;
    }
    get size(): number {
        return 1;
    }
    get stats(): BvhWorkerPoolStats {
        return this.inner.stats;
    }
    /** Builds held now. */
    get waiting(): number {
        return this.held.length;
    }

    build(geometry: MeshGeometry, options?: MeshBvhBuildOptions, request?: BvhBuildRequest): Promise<MeshBvh> {
        this.asked.push(geometry);
        const result = this.inner.build(geometry, options, { ...request, transferInput: false });
        if (!this.holds(geometry)) return result;
        return new Promise<void>((release) => this.held.push({ geometry, release })).then(() => result);
    }

    /** Lets every held build answer, and holds none from now on. */
    release(): void {
        this.holds = () => false;
        for (const build of this.held.splice(0)) build.release();
    }

    dispose(): void {
        this.inner.dispose();
    }
}

/** Lets builds on the calling thread (later turns) answer. */
export const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 30));
