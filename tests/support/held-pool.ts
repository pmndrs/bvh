/**
 * A tinybvh worker pool for SceneTrees tests whose builds the test can hold:
 * tinybvh on the calling thread (later turns), but a build whose geometry
 * `holds` accepts answers only once {@link HeldPool.release} lets it. So a
 * test chooses which tree arrives first. Test-only.
 *
 * It moves the input arrays as the real pool's workers do (`postable` in
 * src/worker/pool.ts): with `transferInput`, every array that views its whole
 * `ArrayBuffer` (positions, indices, triangle flags; never materials) is
 * detached from the caller, and a view of part of a buffer is copied. The
 * inline pool builds in place and detaches nothing, which hides bugs where the
 * scene keeps reading an array it gave away. `transfers: false` builds in place.
 *
 * {@link HeldPool.answered} waits until every build not held has answered and
 * the scene has taken its answer: tests order trees by what the pool holds,
 * never by how long a build takes.
 */

import type { MeshBvh, MeshBvhBuildOptions, MeshGeometry } from '../../src/trace/mesh-bvh.ts';
import { createBvhWorkerPool, type BvhBuildRequest, type BvhWorkerPool, type BvhWorkerPoolStats } from '../../src/worker/pool.ts';

/** What a worker gets, and what the caller is left with (`postable`'s rules). */
function postLikeAWorker<T extends Float32Array | Uint16Array | Uint32Array>(view: T, transferInput: boolean): T {
    const buffer = view.buffer;
    if (!(buffer instanceof ArrayBuffer) || (buffer as { detached?: boolean }).detached || buffer.byteLength === 0) return view;
    if (view.byteOffset !== 0 || view.byteLength !== buffer.byteLength) return view.slice() as T;
    // structuredClone with the buffer in `transfer` detaches the caller's copy, as postMessage does.
    return transferInput ? structuredClone(view, { transfer: [buffer] }) : (view.slice() as T);
}

export class HeldPool implements BvhWorkerPool {
    private readonly inner = createBvhWorkerPool({ worker: 'never' });
    /** Which builds wait for {@link release}. Default: none. */
    holds: (geometry: MeshGeometry) => boolean = () => false;
    /** Which builds fail (reject, as a worker's tinybvh error does). Default: none. */
    fails: (geometry: MeshGeometry) => boolean = () => false;
    /** Every geometry asked for, in order (a merged group's is the scene's own world-space geometry). */
    readonly asked: MeshGeometry[] = [];
    private readonly held: { readonly geometry: MeshGeometry; readonly release: () => void }[] = [];
    /** Builds asked and not yet answered, each with whether it is still held. */
    private readonly pending = new Map<Promise<MeshBvh>, { held: boolean }>();

    /** `transfers`: move input arrays as the real pool's workers do (the default). */
    constructor(private readonly transfers = true) {}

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
        const transfer = this.transfers && request?.transferInput === true;
        const posted: MeshGeometry = this.transfers
            ? {
                  positions: postLikeAWorker(geometry.positions, transfer),
                  indices: geometry.indices ? postLikeAWorker(geometry.indices, transfer) : geometry.indices,
                  triangleFlags: geometry.triangleFlags ? postLikeAWorker(geometry.triangleFlags, transfer) : geometry.triangleFlags,
                  ...(geometry.triangleMaterials ? { triangleMaterials: geometry.triangleMaterials } : {}),
              }
            : geometry;
        const failing = this.fails(geometry);
        const result = failing ? Promise.reject(new Error('tinybvh failed (a test pool)')) : this.inner.build(posted, options, { ...request, transferInput: false });
        if (failing) result.catch(() => {});
        const state = { held: this.holds(geometry) };
        const answer = state.held
            ? new Promise<void>((release) =>
                  this.held.push({
                      geometry,
                      release: () => {
                          state.held = false;
                          release();
                      },
                  }),
              ).then(() => result)
            : result;
        this.pending.set(answer, state);
        const done = () => void this.pending.delete(answer);
        answer.then(done, done);
        return answer;
    }

    /**
     * Resolves once every build not held (asked so far, or asked by what those
     * answers start) has answered, and the scene has run its handlers for them.
     * The scene's handler on a build's promise was attached when it asked, so it
     * runs before this one; a turn of the event loop then lets any promise chain
     * it started finish. No timer: the order comes from the pool alone.
     */
    async answered(): Promise<void> {
        for (;;) {
            const answering = [...this.pending].filter(([, state]) => !state.held).map(([answer]) => answer);
            await Promise.allSettled(answering);
            await new Promise<void>((resolve) => setImmediate(resolve));
            if (![...this.pending.values()].some((state) => !state.held)) return;
        }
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
