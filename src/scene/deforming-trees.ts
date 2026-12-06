/**
 * Deforming meshes' trees for `SceneTrees` (ported from ddgi-core's
 * `platform/trace/deforming-trees.ts`, T3.3): every pose refits the mesh's
 * tree on the GPU, and a tree whose refit has drifted for about a second is
 * rebuilt with H-PLOC from the current pose.
 *
 * **The refit.** A deforming mesh keeps the shape of the tree its builder
 * made (H-PLOC's or tinybvh's). Each update after the app gives it a pose
 * ({@link DeformingTrees.posed}: the moved vertices on the GPU),
 * `GpuMeshRefit` rewrites the corners of its triangle records and refits its
 * boxes bottom-up, in the update's encoder: no submit, no CPU work per vertex.
 * A tree placed (or replaced) is refit at once from the latest pose, so a
 * tree built from an older pose never shows. The refit leaves each record's
 * flags word as it was. Where the tree sits comes from `meshRefitPlacement`,
 * which refuses a merged mesh (merged ranges are world space and must never be
 * refit); deforming meshes never merge.
 *
 * **The top level** keeps the mesh's deform box (the box every pose stays in),
 * not the refit root's, so a pose never needs a readback or a new top-level
 * shape (ddgi DECISIONS 2026-11-09).
 *
 * **Held drift.** A refit tree's quality depends only on how far the pose is
 * from the one it was built in. The refit's stats (its relative SAH cost) are
 * copied out at most once every {@link STATS_EVERY_FRAMES} updates per posed
 * mesh, and read back a few frames later (a few words). When every sample
 * since the first drifted one stayed above {@link DRIFT_THRESHOLD} times the
 * built tree's own cost, and that first sample is {@link DRIFT_HOLD_FRAMES}
 * updates old, the mesh is rebuilt with H-PLOC from the current pose and
 * this refit takes the new tree's shape. A sway rarely holds long enough; a
 * bend that stays does.
 *
 * **Wide scenes** (`nodeFormat: 'bvh4'` or `'cwbvh8'`; docs/internals/design/wide-nodes.md,
 * section 2): the refit runs on an `f32` copy of the binary tree the wide one
 * was collapsed from, then packs the wide nodes from it through the tree's
 * refit map (the GPU collapse's, or `wideRefitMap` of tinybvh's). The drift
 * rule reads the binary tree's cost, as everywhere else.
 *
 * Needs subgroups (the refit). Without them a GPU pose is skipped (`SceneTrees`
 * counts the poses it skipped and warns once); `SceneTrees.setPoseCpu` refits
 * on the CPU instead, with or without subgroups.
 */

import { BVH_NODE_WORDS, type GpuLayoutMeshBvh } from '../gpu-layout.ts';
import { GpuMeshRefit, GpuMeshRefitKernels, GpuRefitBoxPool, type MeshRefitVertices } from '../gpu-mesh-refit.ts';
import type { GpuMeshBuffers } from '../mesh-input.ts';
import { relativeSahCost } from '../refit-cpu.ts';
import { dequantizeNodes } from '../quantized-nodes.ts';
import type { WideNodeFormat, WideRefitMap } from '../wide-nodes.ts';

/** Refit cost over the built tree's above which a pose counts as drifted (within 10% of a fresh build is the BVH's done-when). */
export const DRIFT_THRESHOLD = 1.1;
/** Updates the drift must hold, about a second at 60 Hz, before a rebuild. */
export const DRIFT_HOLD_FRAMES = 60;
/** A posed mesh's refit stats are copied out for reading back at most once in this many updates. */
export const STATS_EVERY_FRAMES = 15;

/** Where a placed tree's words start in the scene's buffers (from `meshRefitPlacement`). */
export interface DeformingTreePlacement {
    readonly nodeWordOffset: number;
    /** The scene's node format (quantized and wide trees are refit on an f32 copy, then packed). */
    readonly nodeFormat: 'f32' | 'quantized' | WideNodeFormat;
    readonly triangleWordOffset: number;
    /** Indexed scenes: the mesh's first vertex in the positions buffer, and the buffer's layout. */
    readonly vertexBase?: number;
    readonly positionLayout?: 'vec4' | 'packed';
}

export interface DeformingTreeCounts {
    /** Deforming meshes whose tree is refit from their poses now. */
    readonly refitting: number;
    /** Mesh refits recorded. */
    readonly refits: number;
    /** Trees rebuilt because their refit had drifted. */
    readonly driftRebuilds: number;
}

interface DeformingMesh {
    readonly slot: number;
    readonly refit: GpuMeshRefit;
    readonly triangleCount: number;
    /** The box every pose stays in: the top level's box for the mesh. */
    readonly deformBox: Float32Array;
    /** The latest pose, or null while the mesh is in the pose its geometry gave. */
    vertices: MeshRefitVertices | null;
    /** The flags words its records hold (filter bit, material bits 16-31), for a drift rebuild; null when all are 0. */
    readonly flags: Uint32Array | null;
    /** {@link flags} on the GPU, made at the first drift rebuild. */
    flagsBuffer: GPUBuffer | null;
    placement: DeformingTreePlacement | null;
    builtCost: number;
    shapeGeneration: number;
    refitDue: boolean;
    driftSince: number;
    nextStatsFrame: number;
    sampleFrame: number;
    judgedStats: object | null;
    rebuilding: boolean;
    /** The app asked for a rebuild now (`SceneTrees.rebuild`): due at the next update, drift or not. */
    rebuildAsked: boolean;
}

export class DeformingTrees {
    static isSupported(device: GPUDevice): boolean {
        return GpuMeshRefit.isSupported(device);
    }

    private readonly device: GPUDevice;
    private readonly label: string;
    private readonly kernels: GpuMeshRefitKernels;
    /** `refitBoxes: 'shared'`: one primitive-box buffer for every refit, sized for the largest mesh; null: one per mesh. */
    private readonly boxPool: GpuRefitBoxPool | null;
    private readonly meshes = new Map<number, DeformingMesh>();
    private nextShapeGeneration = 1;
    private refits = 0;
    private driftRebuilds = 0;

    /** `wideFormat`: the scene's wide node format, whose pack the refits need. */
    constructor(device: GPUDevice, options: { readonly label?: string; readonly refitBoxes?: 'per-mesh' | 'shared'; readonly wideFormat?: WideNodeFormat | null } = {}) {
        this.device = device;
        this.label = `${options.label ?? 'bvh'} mesh refit`;
        this.kernels = new GpuMeshRefitKernels(device, this.label, options.wideFormat ?? null);
        // Every refit is recorded one after another in one pass (encode), so they can take turns with one box buffer.
        this.boxPool = options.refitBoxes === 'shared' ? new GpuRefitBoxPool(device, `${this.label} boxes`) : null;
    }

    prepare(): Promise<void> {
        return this.kernels.prepare();
    }

    get counts(): DeformingTreeCounts {
        let refitting = 0;
        for (const mesh of this.meshes.values()) if (mesh.placement) refitting++;
        return { refitting, refits: this.refits, driftRebuilds: this.driftRebuilds };
    }

    /** GPU bytes of the refits' own buffers, and of the shared box buffer (the trees are in the scene's). */
    get memoryBytes(): number {
        let bytes = this.boxPool?.memoryBytes ?? 0;
        for (const mesh of this.meshes.values()) bytes += mesh.refit.memoryBytes;
        return bytes;
    }

    has(slot: number): boolean {
        return this.meshes.has(slot);
    }

    deformBox(slot: number): Float32Array | null {
        return this.meshes.get(slot)?.deformBox ?? null;
    }

    /** A deforming mesh's new deform box (`SceneTrees.setDeformBounds`); false for a mesh it doesn't know. */
    setDeformBox(slot: number, box: ArrayLike<number>): boolean {
        const mesh = this.meshes.get(slot);
        if (!mesh) return false;
        for (let k = 0; k < 6; k++) mesh.deformBox[k] = box[k];
        return true;
    }

    /** A deforming mesh was added; `flags` are its records' flags words (input flags and materials), or null when all are 0. */
    meshAdded(slot: number, triangleCount: number, deformBox: ArrayLike<number>, flags: Uint32Array | null = null): void {
        this.meshes.set(slot, {
            flags,
            flagsBuffer: null,
            slot,
            refit: new GpuMeshRefit(this.device, { label: `${this.label} ${slot}`, diagnostics: true, kernels: this.kernels, ...(this.boxPool ? { boxes: this.boxPool } : {}) }),
            triangleCount,
            deformBox: Float32Array.from(deformBox),
            vertices: null,
            placement: null,
            builtCost: 0,
            shapeGeneration: 0,
            refitDue: false,
            driftSince: -1,
            nextStatsFrame: 0,
            sampleFrame: 0,
            judgedStats: null,
            rebuilding: false,
            rebuildAsked: false,
        });
    }

    meshRemoved(slot: number): void {
        const mesh = this.meshes.get(slot);
        if (!mesh) return;
        mesh.refit.dispose();
        mesh.flagsBuffer?.destroy();
        this.meshes.delete(slot);
    }

    /** The mesh's pose came from the CPU (`SceneTrees.setPoseCpu`): forget the GPU one, so it is not refit again. */
    unposed(slot: number): void {
        const mesh = this.meshes.get(slot);
        if (!mesh) return;
        mesh.vertices = null;
        mesh.refitDue = false;
        mesh.driftSince = -1;
    }

    /** A new pose: the tree follows it at the next update. */
    posed(slot: number, vertices: MeshRefitVertices): void {
        const mesh = this.meshes.get(slot);
        if (!mesh) return;
        mesh.vertices = vertices;
        mesh.refitDue = true;
    }

    /**
     * A tree of the mesh was placed. With its layout on the CPU (tinybvh's
     * always; a GPU build's when read back) the refit takes its shape and
     * refits it at once from the latest pose; without one the mesh keeps the
     * pose the tree was built in until a tree with a layout arrives. Wide
     * scenes: `layout` is the binary tree, and `wide` the wide tree's refit
     * map (without one the mesh keeps its pose too).
     */
    treePlaced(slot: number, placement: DeformingTreePlacement, layout: GpuLayoutMeshBvh | null, wide: WideRefitMap | null = null): void {
        const mesh = this.meshes.get(slot);
        if (!mesh) return;
        mesh.rebuilding = false;
        mesh.driftSince = -1;
        mesh.nextStatsFrame = 0;
        if (!layout || (this.kernels.wide && !wide)) {
            mesh.placement = null;
            return;
        }
        mesh.shapeGeneration = this.nextShapeGeneration++;
        mesh.refit.setTree(layout, { ...placement, generation: mesh.shapeGeneration, ...(wide ? { wide } : {}) });
        // The built tree's cost on f32 boxes (a quantized layout is decoded; SceneTrees hands deforming meshes f32 trees).
        const f32Nodes = dequantizeNodes(layout).nodes;
        const words = new Uint32Array(f32Nodes, 0, layout.nodeCount * BVH_NODE_WORDS);
        const floats = new Float32Array(f32Nodes, 0, layout.nodeCount * BVH_NODE_WORDS);
        mesh.builtCost = relativeSahCost(floats, words, 0, layout.nodeCount);
        mesh.placement = placement;
        mesh.refitDue = mesh.vertices !== null;
    }

    /**
     * The mesh's placed tree moved in the node buffer (`SceneTrees.trim`) or
     * the triangle buffer (`SceneTrees.trimTriangles`): the refit follows it,
     * keeping its shape and drift. Only what moved is told (a quantized
     * refit's move drops its quantize job, which the next refit makes again).
     */
    treeMoved(slot: number, placement: DeformingTreePlacement): void {
        const mesh = this.meshes.get(slot);
        if (!mesh?.placement) return;
        if (placement.nodeWordOffset !== mesh.placement.nodeWordOffset) mesh.refit.moveTree(placement.nodeWordOffset);
        if (placement.triangleWordOffset !== mesh.placement.triangleWordOffset) mesh.refit.moveTriangles(placement.triangleWordOffset);
        mesh.placement = placement;
    }

    /**
     * Wide scenes: packs the mesh's placed wide nodes from binary `f32` nodes
     * refit on the CPU (`SceneTrees.setPoseCpu` on a tree whose wide nodes are
     * only on the GPU, as the GPU collapse's). Returns false for a mesh with no
     * placed tree to pack. Records its own pass in `encoder`.
     */
    encodePackFrom(encoder: GPUCommandEncoder, nodes: GPUBuffer, slot: number, binaryNodes: ArrayBuffer): boolean {
        const mesh = this.meshes.get(slot);
        if (!mesh?.placement || !this.kernels.ready || !this.kernels.wide) return false;
        const pass = encoder.beginComputePass({ label: `${this.label} cpu pose pack` });
        mesh.refit.encodePackFrom(pass, { nodes }, binaryNodes);
        pass.end();
        return true;
    }

    treeReleased(slot: number): void {
        const mesh = this.meshes.get(slot);
        if (mesh) mesh.placement = null;
    }

    /** Starts reading back stats copied in earlier updates (never waits); at an update's start, so the shared box buffer's old ones can go. */
    pollStats(): void {
        this.boxPool?.releaseRetired();
        for (const mesh of this.meshes.values()) mesh.refit.pollStats();
    }

    /**
     * Records every due refit into one compute pass in `encoder` (timed with `timestampWrites` when given), then the stats
     * copies whose turn it is. Returns whether it recorded a refit (it writes the node buffer).
     */
    encode(encoder: GPUCommandEncoder, buffers: { readonly nodes: GPUBuffer; readonly triangles: GPUBuffer; readonly positions?: GPUBuffer | null }, frame: number, timestampWrites?: GPUComputePassTimestampWrites): boolean {
        if (!this.kernels.ready) return false;
        const due: DeformingMesh[] = [];
        for (const mesh of this.meshes.values()) if (mesh.refitDue && mesh.placement && mesh.vertices) due.push(mesh);
        if (due.length === 0) return false;
        const pass = encoder.beginComputePass({ label: this.label, ...(timestampWrites ? { timestampWrites } : {}) });
        for (const mesh of due) {
            mesh.refit.encode(pass, buffers, mesh.vertices!);
            mesh.refitDue = false;
            this.refits++;
        }
        pass.end();
        for (const mesh of due) {
            if (frame < mesh.nextStatsFrame) continue;
            mesh.refit.copyStats(encoder);
            mesh.sampleFrame = frame;
            mesh.nextStatsFrame = frame + STATS_EVERY_FRAMES;
        }
        return true;
    }

    /**
     * Asks for the mesh's rebuild at the next update, whatever its drift
     * (`SceneTrees.rebuild`). False when there is nothing to rebuild from: no
     * GPU pose, or no tree placed yet.
     */
    requestRebuild(slot: number): boolean {
        const mesh = this.meshes.get(slot);
        if (!mesh?.vertices || !mesh.placement) return false;
        mesh.rebuildAsked = true;
        return true;
    }

    /** The mesh to rebuild this update, if any: one the app asked for, else the one drifted longest, once held for {@link DRIFT_HOLD_FRAMES}. */
    rebuildDue(frame: number): number | null {
        let chosen: DeformingMesh | null = null;
        for (const mesh of this.meshes.values()) {
            this.readDrift(mesh);
            if (mesh.rebuilding || !mesh.placement || !mesh.vertices) continue;
            if (mesh.rebuildAsked) return mesh.slot;
            if (mesh.driftSince < 0) continue;
            if (frame - mesh.driftSince < DRIFT_HOLD_FRAMES) continue;
            if (!chosen || mesh.driftSince < chosen.driftSince) chosen = mesh;
        }
        return chosen?.slot ?? null;
    }

    /** The latest pose as a GPU builder reads it (the drift rebuild). The vertex buffers need `COPY_SRC`. */
    rebuildGeometry(slot: number): GpuMeshBuffers | null {
        const mesh = this.meshes.get(slot);
        if (!mesh?.vertices) return null;
        if (mesh.flags && !mesh.flagsBuffer) {
            // The rebuilt tree keeps the flags and materials the first one had: COPY_SRC for the batch's copy.
            mesh.flagsBuffer = this.device.createBuffer({ label: `${this.label} ${slot} flags`, size: mesh.flags.byteLength, usage: 0x80 | 0x8 | 0x4 });
            this.device.queue.writeBuffer(mesh.flagsBuffer, 0, mesh.flags.buffer as ArrayBuffer, mesh.flags.byteOffset, mesh.flags.byteLength);
        }
        return { ...mesh.vertices, triangleCount: mesh.triangleCount, ...(mesh.flagsBuffer ? { triangleFlagsBuffer: mesh.flagsBuffer } : {}) };
    }

    rebuildStarted(slot: number, started: boolean): void {
        const mesh = this.meshes.get(slot);
        if (!mesh) return;
        mesh.driftSince = -1;
        mesh.rebuildAsked = false;
        if (!started) return;
        mesh.rebuilding = true;
        this.driftRebuilds++;
    }

    rebuildRefused(slot: number): void {
        const mesh = this.meshes.get(slot);
        if (mesh) mesh.rebuilding = false;
    }

    /** The latest judged relative cost over the built cost, for tools (NaN before a sample). */
    driftRatio(slot: number): number {
        const mesh = this.meshes.get(slot);
        const stats = mesh?.refit.latestStats;
        if (!mesh || !stats || stats.generation !== mesh.shapeGeneration || !(mesh.builtCost > 0)) return NaN;
        return stats.relativeCost / mesh.builtCost;
    }

    dispose(): void {
        for (const mesh of this.meshes.values()) {
            mesh.refit.dispose();
            mesh.flagsBuffer?.destroy();
        }
        this.meshes.clear();
        this.boxPool?.dispose();
    }

    private readDrift(mesh: DeformingMesh): void {
        const stats = mesh.refit.latestStats;
        if (!stats || stats === mesh.judgedStats) return;
        mesh.judgedStats = stats;
        if (stats.generation !== mesh.shapeGeneration || !(mesh.builtCost > 0)) return;
        const drifted = stats.relativeCost > DRIFT_THRESHOLD * mesh.builtCost;
        if (!drifted) mesh.driftSince = -1;
        else if (mesh.driftSince < 0) mesh.driftSince = mesh.sampleFrame;
    }
}
