/**
 * The walk inside three's node system: our trace buffers as three storage
 * nodes, the WGSL walk (`traceModuleWgsl`) as one code node, and TSL helpers
 * that call it. It stands in for three-mesh-bvh's `BVHComputeData` (whose
 * `fns.raycastFirstHit` / `raycastAnyHit` are WGSL functions compiled into
 * three's shaders), over this package's layout and buffers.
 *
 * Two ways to use it (docs/internals/three.md):
 *
 * - **WGSL**, as three-mesh-bvh's users write it: include {@link BvhTraceNodes.module}
 *   in a three `wgslFn`, then call the walk by name:
 *
 *   ```ts
 *   const shade = wgslFn(`fn shade(o: vec3f, d: vec3f) -> f32 {
 *       let hit = bvhTraceClosest(BvhRay(o, 0.0, d, 1e30));
 *       return select(0.0, hit.t, hit.t >= 0.0);
 *   }`, [bvh.module]);
 *   ```
 *
 * - **TSL**: `bvh.traceClosest(origin, direction, tMin, tMax)` returns a
 *   `BvhTraceHit` struct node (`.get('t')`, `'instance'`, `'triangle'`,
 *   `'barycentrics'`, `'frontFace'`, `'material'`, `'normal'`; `t < 0` on a
 *   miss), `bvh.traceAny(...)` a bool; the `*Masked` forms take a ray mask.
 *   With `queries: true`, `bvh.closestPoint(point, maxDistance)` returns a
 *   `BvhClosestPointHit` struct node (`'distance'`, negative when nothing is
 *   nearer, `'instance'`, `'triangle'`, `'material'`, `'barycentrics'`,
 *   `'point'`, `'normal'`), and the WGSL module has the spatial queries
 *   (`bvhClosestPoint`, `bvhIntersectsSphere`, `bvhIntersectsBox`,
 *   `bvhIntersectsOrientedBox`; docs/tracing/gpu-queries.mdx).
 *
 * **Buffers.** Three storage nodes (`bvhTraceNodes`, `bvhTraceTriangles`,
 * `bvhTraceTopLevel`, read-only) bound to the source's `GPUBuffer`s, which must
 * live on the renderer's device (`deviceFromRenderer`). three doesn't create
 * them: each node's `StorageBufferAttribute` is a stand-in whose backend
 * buffer is set to ours before three first sees it, so no copy is made and
 * three never writes it.
 *
 * **Rebinding.** Call {@link BvhTraceNodes.update} once per frame, after
 * `SceneTrees.update` and before three renders or computes. When the
 * source's `version` changed (SceneTrees grew a buffer), each storage node
 * gets a new stand-in attribute bound to the new buffer, and three makes new
 * bind groups at its next use. Nothing recompiles: the WGSL doesn't change.
 * Skipping it after a growth leaves three binding the old, destroyed buffer.
 *
 * **Disposal.** three tracks the stand-ins like its own attributes, so
 * `renderer.dispose()` or a stand-in's `dispose()` would destroy the
 * source's buffers. The renderer's `backend.destroyAttribute` is wrapped
 * (once per backend) so that, for a stand-in, a throwaway buffer takes our
 * buffer's place before three destroys it.
 *
 * **Compile cost.** The walk is emitted once per shader as plain WGSL
 * functions (one loop, no unrolling), and every TSL helper is one small
 * `wgslFn`; the names are fixed, so the shader text is the same on every load
 * (three's and Chrome's shader caches hit).
 *
 * This file reaches into three's WebGPU backend, which is not public API:
 * it is written against three 0.187 (the peer range), and every internal it
 * uses is in {@link threeInternals}.
 */

import { CodeNode, REVISION, StorageBufferAttribute, StructTypeNode, type Node, type NodeBuilder } from 'three/webgpu';
import { expression, float, storage, uint, wgslFn } from 'three/tsl';
import { traceModuleWgsl, type AnyHitOrder } from '../trace/wgsl.ts';
import { shapecastWalkWgsl } from '../trace/query-wgsl.ts';
import { traceSourceFormats, type TraceSceneBuffers } from '../trace/trace-gpu.ts';
import { updateSceneTreesAsync, type SceneTreesAsyncTarget, type UpdateSceneTreesAsyncOptions } from './update-async.ts';

/** The buffers a source binds. `positions`: an indexed scene's fourth buffer (docs/internals/design/indexed-leaves.md); null or absent for records. */
export interface BvhTraceBuffers {
    readonly nodes: GPUBuffer;
    readonly triangles: GPUBuffer;
    readonly topLevel: GPUBuffer;
    readonly positions?: GPUBuffer | null;
}

/**
 * Where the trace buffers come from, and what format they are in. Data says
 * what it is: the formats are never guessed.
 *
 * - A `SceneTrees` (buffers, version and its formats), or any object of that
 *   shape that names `nodeFormat`, `triangleLeaves` and `positionLayout`.
 * - `{ buffers: uploadTraceScene(device, scene) }`: the uploaded buffers carry
 *   their own formats.
 */
export type BvhTraceBufferSource =
    | {
          readonly buffers: BvhTraceBuffers;
          /** Changes whenever a buffer is replaced. Fixed buffers may omit it. */
          readonly version?: number;
          /** The source's triangle format (`SceneTrees.triangleLeaves`). */
          readonly triangleLeaves: 'records' | 'indexed';
          /** The position layout (read for indexed sources). */
          readonly positionLayout: 'vec4' | 'packed';
          /** The source's node format (`SceneTrees.nodeFormat`). The wide formats are experimental (docs/internals/design/wide-nodes.md). */
          readonly nodeFormat: 'f32' | 'quantized' | 'bvh4' | 'cwbvh8';
      }
    | {
          /** Uploaded buffers (`uploadTraceScene`), which name their formats. */
          readonly buffers: TraceSceneBuffers;
          readonly version?: number;
      };

/** The source's formats: its own, else its buffers' (an upload); a RangeError when neither names them. */
function sourceFormats(source: BvhTraceBufferSource): ReturnType<typeof traceSourceFormats> {
    const own = source as { nodeFormat?: unknown; triangleLeaves?: unknown; positionLayout?: unknown };
    const named = own.nodeFormat !== undefined || own.triangleLeaves !== undefined ? own : (source.buffers as Partial<TraceSceneBuffers>);
    return traceSourceFormats(named, '@pmndrs/bvh/three: BvhTraceNodes');
}

export interface BvhTraceNodesOptions {
    /** The WGSL `fn bvhTrianglePasses(candidate: BvhCandidate) -> bool`; default: every triangle blocks (see `traceModuleWgsl`). */
    readonly triangleFilter?: string;
    /** As `traceModuleWgsl`'s `rayMasks`. Default true: the `*Masked` helpers exist. */
    readonly rayMasks?: boolean;
    /** As `traceModuleWgsl`'s `anyHitOrder`: the any-hit walk's child order. Default `defaultAnyHitOrder`: `'larger'` for binary nodes; `'far'` for shadow rays from surfaces through a merged tree. */
    readonly anyHitOrder?: AnyHitOrder;
    /**
     * As `traceModuleWgsl`'s `queries`: the module also has the spatial queries,
     * and {@link BvhTraceNodes.closestPoint} works. Default false (the walk alone).
     */
    readonly queries?: boolean;
    /** As `traceModuleWgsl`'s `shapecast`: the caller's WGSL hooks, compiled into a `bvhShapecast()` in the module. Default none. */
    readonly shapecast?: string;
}

/** The parts of three's `WebGPURenderer` this file uses (see {@link threeInternals}). */
interface RendererLike {
    readonly backend: BackendLike;
    readonly _attributes?: { has(attribute: object): boolean };
}

interface BackendLike {
    readonly isWebGPUBackend?: boolean;
    readonly device: GPUDevice | null;
    get(object: object): Record<string, unknown> & { buffer?: GPUBuffer };
    destroyAttribute?(attribute: object): void;
}

const unsupported = (what: string) =>
    new Error(
        `@pmndrs/bvh/three: three r${REVISION} ${what}. BvhTraceNodes binds its buffers through three's WebGPU backend internals, written against three r187 (peer range >=0.187.0 <0.188.0); this three version is unsupported`,
    );

/** Stand-ins per backend whose buffer is ours: `destroyAttribute` swaps in a throwaway for them. */
const guarded = new WeakMap<BackendLike, WeakSet<object>>();

/**
 * Every three internal BvhTraceNodes relies on, checked against three 0.187's source:
 *
 * 1. `backend.get(attribute).buffer` is a storage attribute's `GPUBuffer`.
 *    `WebGPUAttributeUtils.createAttribute` makes one only when it is
 *    undefined, and `WebGPUBindingUtils.createBindGroup` binds it for a
 *    storage binding (`backend.get(binding.attribute).buffer`).
 * 2. `backend.destroyAttribute(attribute)` destroys that buffer. Three's
 *    `Attributes.delete` calls it on the attribute's `dispose` event and for
 *    every tracked attribute in `renderer.dispose()` (`Attributes.dispose`).
 * 3. `renderer._attributes.has(attribute)` is true once three used the attribute.
 *
 * The constructor checks 2 and 3 exist; `update()` checks 1 for every
 * stand-in three used (its buffer is still ours, and three made no other).
 */
const threeInternals = {
    check(renderer: RendererLike): void {
        if (typeof renderer.backend.destroyAttribute !== 'function') throw unsupported('has no backend.destroyAttribute');
        if (typeof renderer._attributes?.has !== 'function') throw unsupported('has no renderer._attributes');
    },
    bufferOf(backend: BackendLike, attribute: object): GPUBuffer | undefined {
        return backend.get(attribute).buffer;
    },
    bind(backend: BackendLike, attribute: object, buffer: GPUBuffer): void {
        backend.get(attribute).buffer = buffer;
    },
    usedByThree(renderer: RendererLike, attribute: object): boolean {
        return renderer._attributes!.has(attribute);
    },
    /** A GPUBuffer in the backend's record other than `ours` (three made its own). */
    otherBuffer(backend: BackendLike, attribute: object, ours: GPUBuffer): boolean {
        return Object.values(backend.get(attribute)).some((value) => value !== ours && typeof (value as GPUBuffer | null)?.getMappedRange === 'function');
    },
    /** Makes `backend.destroyAttribute` spare `attribute`'s buffer: a throwaway takes its place first. */
    guardDestroy(backend: BackendLike, attribute: object): void {
        let set = guarded.get(backend);
        if (!set) {
            const ours = (set = new WeakSet());
            guarded.set(backend, ours);
            const destroy = backend.destroyAttribute!;
            backend.destroyAttribute = function (this: BackendLike, target: object) {
                if (ours.has(target)) {
                    ours.delete(target);
                    backend.get(target).buffer = backend.device!.createBuffer({ label: '@pmndrs/bvh/three retired stand-in', size: 16, usage: 0x80 /* STORAGE */ });
                }
                return destroy.call(this, target);
            };
        }
        set.add(attribute);
    },
};

/**
 * A `StorageBufferAttribute` three binds to `buffer` (ours, on the renderer's
 * device), as {@link BvhTraceNodes} binds its buffers: three never creates,
 * writes from the CPU or destroys it. For the pose pass (`deform.ts`), which
 * writes posed vertices into a buffer SceneTrees reads.
 */
export function storageStandIn(renderer: unknown, buffer: GPUBuffer, itemSize = 4): StorageBufferAttribute {
    const target = renderer as RendererLike;
    if (!target?.backend?.isWebGPUBackend || !target.backend.device) throw new Error('@pmndrs/bvh/three: needs an initialized WebGPURenderer on its WebGPU backend (await renderer.init())');
    threeInternals.check(target);
    const attribute = new StorageBufferAttribute(new Float32Array(itemSize), itemSize);
    attribute.name = buffer.label;
    threeInternals.bind(target.backend, attribute, buffer);
    threeInternals.guardDestroy(target.backend, attribute);
    return attribute;
}

/** Throws unless three, having used `attribute` ({@link storageStandIn}), still binds `buffer` and made none of its own. */
export function checkStandIn(renderer: unknown, attribute: object, buffer: GPUBuffer, what: string): void {
    const target = renderer as RendererLike;
    if (!threeInternals.usedByThree(target, attribute)) return;
    if (threeInternals.bufferOf(target.backend, attribute) !== buffer || threeInternals.otherBuffer(target.backend, attribute, buffer)) {
        throw unsupported(`did not bind the ${what} buffer @pmndrs/bvh set (backend.get(attribute).buffer)`);
    }
}

/** A three storage buffer node, as far as this file uses one. */
type StorageNode = Node & { value: unknown; setName(name: string): unknown };
type NodeInput = BvhTslNode | number;

/**
 * A TSL node, loosely typed: three's TSL types cannot follow a struct returned
 * through a `wgslFn`, so the helpers take and return this (as three-mesh-bvh's do).
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type BvhTslNode = any;

/** The struct the TSL helpers return. Its members are `BvhHit`'s. */
export const bvhTraceHitStruct = new StructTypeNode(
    {
        t: 'float',
        instance: 'uint',
        triangle: 'uint',
        barycentrics: 'vec2',
        frontFace: 'bool',
        material: 'uint',
        normal: 'vec3',
    },
    'BvhTraceHit',
);

/** The struct {@link BvhTraceNodes.closestPoint} returns. Its members are `BvhClosestHit`'s. */
export const bvhClosestPointHitStruct = new StructTypeNode(
    {
        distance: 'float',
        instance: 'uint',
        triangle: 'uint',
        material: 'uint',
        barycentrics: 'vec2',
        point: 'vec3',
        normal: 'vec3',
    },
    'BvhClosestPointHit',
);

type BufferKey = 'nodes' | 'triangles' | 'topLevel' | 'positions';
type BufferName = 'bvhTraceNodes' | 'bvhTraceTriangles' | 'bvhTraceTopLevel' | 'bvhTracePositions';
interface BufferSpec {
    readonly name: BufferName;
    readonly key: BufferKey;
    readonly type: 'vec4' | 'uvec4' | 'float';
    readonly itemSize: number;
    readonly array: () => Float32Array | Uint32Array;
}

/**
 * The storage nodes of a format: three, or with indexed leaves four (the
 * triangles read as `vec4u`, then the positions). Quantized and wide nodes are read as `vec4u`.
 */
function buffersOf(triangleLeaves: 'records' | 'indexed', positionLayout: 'vec4' | 'packed', nodeFormat: 'f32' | 'quantized' | 'bvh4' | 'cwbvh8'): readonly BufferSpec[] {
    const indexed = triangleLeaves === 'indexed';
    return [
        nodeFormat !== 'f32'
            ? { name: 'bvhTraceNodes', key: 'nodes', type: 'uvec4', itemSize: 4, array: () => new Uint32Array(4) }
            : { name: 'bvhTraceNodes', key: 'nodes', type: 'vec4', itemSize: 4, array: () => new Float32Array(4) },
        indexed
            ? { name: 'bvhTraceTriangles', key: 'triangles', type: 'uvec4', itemSize: 4, array: () => new Uint32Array(4) }
            : { name: 'bvhTraceTriangles', key: 'triangles', type: 'vec4', itemSize: 4, array: () => new Float32Array(4) },
        { name: 'bvhTraceTopLevel', key: 'topLevel', type: 'uvec4', itemSize: 4, array: () => new Uint32Array(4) },
        ...(indexed
            ? [
                  positionLayout === 'packed'
                      ? { name: 'bvhTracePositions' as const, key: 'positions' as const, type: 'float' as const, itemSize: 1, array: () => new Float32Array(4) }
                      : { name: 'bvhTracePositions' as const, key: 'positions' as const, type: 'vec4' as const, itemSize: 4, array: () => new Float32Array(4) },
              ]
            : []),
    ];
}

/** The walk's text without its binding declarations: three declares the storage nodes instead. */
function moduleWithoutBindings(options: BvhTraceNodesOptions, triangleLeaves: 'records' | 'indexed', positionLayout: 'vec4' | 'packed', nodeFormat: 'f32' | 'quantized' | 'bvh4' | 'cwbvh8'): string {
    const text = traceModuleWgsl({ triangleFilter: options.triangleFilter, rayMasks: options.rayMasks, anyHitOrder: options.anyHitOrder, queries: options.queries, shapecast: options.shapecast, triangleLeaves, positionLayout, nodeFormat });
    let removed = 0;
    const stripped = text.replace(/^@group\(\d+\) @binding\(\d+\) var<storage, read> bvhTrace(?:Nodes|Triangles|TopLevel|Positions): array<(?:vec4[fu]|f32)>;$/gm, () => {
        removed++;
        return '';
    });
    const expected = triangleLeaves === 'indexed' ? 4 : 3;
    if (removed !== expected) throw new Error(`@pmndrs/bvh/three: expected the walk's ${expected} bindings, found ${removed}`);
    return stripped;
}

/** The walk as a three code node: its buffer names become the storage nodes' references in each shader. */
class BvhTraceModuleNode extends CodeNode {
    // Node-valued properties: three sets them up and analyzes them as this node's children.
    bvhTraceNodes: StorageNode;
    bvhTraceTriangles: StorageNode;
    bvhTraceTopLevel: StorageNode;
    /** Indexed leaves only. */
    bvhTracePositions: StorageNode | null;

    constructor(
        protected readonly text: string,
        storages: Readonly<Partial<Record<BufferName, StorageNode>>>,
    ) {
        super('', [], 'wgsl');
        this.bvhTraceNodes = storages.bvhTraceNodes!;
        this.bvhTraceTriangles = storages.bvhTraceTriangles!;
        this.bvhTraceTopLevel = storages.bvhTraceTopLevel!;
        this.bvhTracePositions = storages.bvhTracePositions ?? null;
    }

    /** The text to emit, before the buffer names are replaced (a subclass fills in more). */
    protected textFor(_builder: NodeBuilder): string {
        return this.text;
    }

    generate(builder: NodeBuilder): string {
        const names: Record<string, string> = {
            bvhTraceNodes: this.bvhTraceNodes.build(builder, 'property') as string,
            bvhTraceTriangles: this.bvhTraceTriangles.build(builder, 'property') as string,
            bvhTraceTopLevel: this.bvhTraceTopLevel.build(builder, 'property') as string,
            ...(this.bvhTracePositions ? { bvhTracePositions: this.bvhTracePositions.build(builder, 'property') as string } : {}),
        };
        const code = this.textFor(builder).replace(/\bbvhTrace(?:Nodes|Triangles|TopLevel|Positions)\b/g, (name) => names[name]);
        const nodeCode = (builder as unknown as { getCodeFromNode(node: Node, type: string): { code: string } }).getCodeFromNode(this, this.getNodeType(builder));
        nodeCode.code = code;
        return code;
    }
}

/** A shapecast hook: a three `wgslFn`, or a TSL `Fn` with `setLayout` (so it is a function of its own in the shader). */
export type BvhShapecastHook = BvhTslNode;

/**
 * Options of {@link BvhTraceNodes.getShapecastFn}: three-mesh-bvh's
 * `getShapecastFn` hooks as three function nodes, compiled into one
 * shapecast walk (`shapecastWalkWgsl`, the walk `traceModuleWgsl({ shapecast })`
 * stamps for WGSL hooks). Each hook takes `shape` first when a `shape`
 * type is given, then its own arguments.
 */
export interface BvhShapecastFnOptions {
    /** The WGSL name of the function (its walk, private state and adapters are `<name>_bvh*`; a hook may not use those names). Default `bvhThreeShapecast<n>`, numbered in creation order. */
    readonly name?: string;
    /**
     * The TSL type of the value the cast is called with and every hook gets
     * first (`'vec4'`, `'mat4'`, a `StructTypeNode`, ...): the query's shape.
     * Default none: the hooks get no shape and the call takes none.
     */
    readonly shape?: string | StructTypeNode;
    /** `(shape?, boxMin: vec3, boxMax: vec3) -> float`: a world box's score; negative skips it, the lower of two siblings is entered first. */
    readonly intersectsBounds: BvhShapecastHook;
    /**
     * `(shape?, a: vec3, b: vec3, c: vec3, instance: uint, triangle: uint,
     * material: uint, normal: vec3) -> bool`, or any leading part of those
     * arguments (only what it declares is computed): a triangle in world space,
     * its instance (`BvhHit.instance`), original triangle, material and the
     * world normal of its authored front side. True stops the cast.
     */
    readonly intersectsTriangle: BvhShapecastHook;
    /** `(shape?, score: float) -> bool`: asked when a pushed box comes off the stack with the score it was pushed with; false skips it. Default: keep every box. */
    readonly keep?: BvhShapecastHook;
}

/** WGSL names of the TSL types a shape may have. */
const WGSL_TYPES: Record<string, string> = {
    float: 'f32',
    int: 'i32',
    uint: 'u32',
    bool: 'bool',
    vec2: 'vec2f',
    vec3: 'vec3f',
    vec4: 'vec4f',
    ivec2: 'vec2i',
    ivec3: 'vec3i',
    ivec4: 'vec4i',
    uvec2: 'vec2u',
    uvec3: 'vec3u',
    uvec4: 'vec4u',
    mat2: 'mat2x2f',
    mat3: 'mat3x3f',
    mat4: 'mat4x4f',
};

/** The arguments the triangle hook may take, in order: WGSL snippet over the walk's `triangle` and TSL type. */
const TRIANGLE_ARGUMENTS: readonly (readonly [string, string])[] = [
    ['triangle.a', 'vec3'],
    ['triangle.b', 'vec3'],
    ['triangle.c', 'vec3'],
    ['triangle.instance', 'uint'],
    ['triangle.triangle', 'uint'],
    ['bvhShapecastMaterial(triangle)', 'uint'],
    ['bvhShapecastNormal(triangle)', 'vec3'],
];

let shapecastFnCount = 0;

/** A hook's parameter count: a TSL `Fn`'s layout, or a `wgslFn`'s code as three parses it. */
function hookInputCount(hook: BvhShapecastHook, builder: NodeBuilder, what: string): number {
    const layout = hook?.shaderNode?.layout as { inputs: unknown[] } | null | undefined;
    if (layout) return layout.inputs.length;
    if (hook?.shaderNode) throw new Error(`@pmndrs/bvh/three: the shapecast's ${what} is a TSL Fn without setLayout; give it a layout so it is a function of its own`);
    if (typeof hook?.code === 'string') return (builder as unknown as { parser: { parseFunction(code: string): { inputs: unknown[] } } }).parser.parseFunction(hook.code).inputs.length;
    throw new Error(`@pmndrs/bvh/three: the shapecast's ${what} must be a wgslFn or a TSL Fn with setLayout`);
}

/**
 * One caller's shapecast walk in three's node system: the trace module's
 * shapecast walk stamped for this cast's adapters, which call the caller's
 * hooks. The hooks are built when this node generates, so three emits them
 * as functions of their own (renamed if a name is taken) and the adapters
 * call them by the name three gave them.
 */
class BvhShapecastWalkNode extends BvhTraceModuleNode {
    constructor(
        text: string,
        storages: Readonly<Partial<Record<BufferName, StorageNode>>>,
        private readonly castName: string,
        private readonly shapeType: string | null,
        private readonly hooks: { readonly bounds: BvhShapecastHook; readonly keep: BvhShapecastHook | null; readonly triangle: BvhShapecastHook },
    ) {
        super(text, storages);
    }

    protected override textFor(builder: NodeBuilder): string {
        const { castName: name, shapeType, hooks } = this;
        const shape: [string, string][] = shapeType ? [[`${name}_bvhShape`, shapeType]] : [];
        const call = (hook: BvhShapecastHook, what: string, args: readonly (readonly [string, string])[], type: string, leading = false): string => {
            const declared = hookInputCount(hook, builder, what) - shape.length;
            if (declared < 0 || (leading ? declared > args.length : declared !== args.length)) {
                throw new RangeError(`@pmndrs/bvh/three: the shapecast's ${what} takes ${declared + shape.length} arguments; expected ${shape.length ? 'the shape, then ' : ''}${leading ? `up to ${args.length}` : args.length}`);
            }
            const nodes = [...shape, ...args.slice(0, declared)].map(([snippet, nodeType]) => expression(snippet, nodeType));
            const snippet = (hook(...nodes) as Node).build(builder, type) as string;
            // The cast declares its own name and `<name>_bvh*`: a hook by one of those names would be declared twice.
            const called = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(snippet)?.[1];
            if (called !== undefined && (called === name || called.startsWith(`${name}_bvh`))) {
                throw new RangeError(`@pmndrs/bvh/three: the shapecast's ${what} is named ${called}, as the cast "${name}" names its own functions; rename the hook or the cast`);
            }
            return snippet;
        };
        return this.text
            .replace('__BVH_SHAPECAST_BOUNDS__', () => call(hooks.bounds, 'intersectsBounds', [['bounds.min', 'vec3'], ['bounds.max', 'vec3']], 'float'))
            .replace('__BVH_SHAPECAST_KEEP__', () => (hooks.keep ? call(hooks.keep, 'keep', [['score', 'float']], 'bool') : 'true'))
            .replace('__BVH_SHAPECAST_TRIANGLE__', () => call(hooks.triangle, 'intersectsTriangle', TRIANGLE_ARGUMENTS, 'bool', true));
    }
}

const closestWgsl = (name: string, masked: boolean) => /* wgsl */ `
fn ${name}(origin: vec3f, direction: vec3f, tMin: f32, tMax: f32${masked ? ', mask: u32' : ''}) -> BvhTraceHit {
    let hit = ${masked ? 'bvhTraceClosestMasked' : 'bvhTraceClosest'}(BvhRay(origin, tMin, direction, tMax)${masked ? ', mask' : ''});
    return BvhTraceHit(hit.t, hit.instance, hit.triangle, hit.barycentrics, hit.frontFace, hit.material, hit.normal);
}`;

const anyWgsl = (name: string, masked: boolean) => /* wgsl */ `
fn ${name}(origin: vec3f, direction: vec3f, tMin: f32, tMax: f32${masked ? ', mask: u32' : ''}) -> bool {
    return ${masked ? 'bvhTraceAnyMasked' : 'bvhTraceAny'}(BvhRay(origin, tMin, direction, tMax)${masked ? ', mask' : ''});
}`;

const closestPointWgsl = (name: string, masked: boolean) => /* wgsl */ `
fn ${name}(point: vec3f, maxDistance: f32${masked ? ', mask: u32' : ''}) -> BvhClosestPointHit {
    let hit = ${masked ? 'bvhClosestPointMasked' : 'bvhClosestPoint'}(point, maxDistance${masked ? ', mask' : ''});
    return BvhClosestPointHit(hit.distance, hit.instance, hit.triangle, hit.material, hit.barycentrics, hit.point, hit.normal);
}`;

/** The closest-point helper as a `wgslFn`, with a TSL-friendly call (default `maxDistance` 1e30). */
function pointHelper(code: string, includes: Node[]) {
    const fn = wgslFn(code, includes as never) as unknown as (...args: unknown[]) => BvhTslNode;
    return (point: BvhTslNode, maxDistance: NodeInput = 1e30, ...mask: BvhTslNode[]): BvhTslNode => fn(point, typeof maxDistance === 'number' ? float(maxDistance) : maxDistance, ...mask);
}

/** One `wgslFn` per helper, with a TSL-friendly call (default `tMin` 0, `tMax` 1e30). */
function helper(code: string, includes: Node[]) {
    const fn = wgslFn(code, includes as never) as unknown as (...args: unknown[]) => BvhTslNode;
    return (origin: BvhTslNode, direction: BvhTslNode, tMin: NodeInput = 0, tMax: NodeInput = 1e30, ...mask: BvhTslNode[]): BvhTslNode =>
        fn(origin, direction, typeof tMin === 'number' ? float(tMin) : tMin, typeof tMax === 'number' ? float(tMax) : tMax, ...mask);
}

/**
 * Our trace buffers in three's node system; see the file comment.
 *
 *   const bvh = new BvhTraceNodes(renderer, sceneTrees);
 *   // each frame: sync.update(); sceneTrees.update(encoder); submit; bvh.update(); renderer.compute(...)
 */
export class BvhTraceNodes {
    /** The storage nodes, for reading the layout directly (`positions` only for indexed leaves). */
    readonly storage: { readonly nodes: StorageNode; readonly triangles: StorageNode; readonly topLevel: StorageNode; readonly positions: StorageNode | null };
    /** The source's triangle format, compiled into the walk. */
    readonly triangleLeaves: 'records' | 'indexed';
    readonly positionLayout: 'vec4' | 'packed';
    /** The source's node format, compiled into the walk. */
    readonly nodeFormat: 'f32' | 'quantized' | 'bvh4' | 'cwbvh8';
    private readonly specs: readonly BufferSpec[];
    /** The walk (`bvhTraceClosest`, `bvhTraceAny`, `BvhRay`, `BvhHit`, ...): include it in a `wgslFn` to call it from WGSL. */
    readonly module: Node;
    readonly rayMasks: boolean;
    /** `(origin, direction, tMin = 0, tMax = 1e30) => BvhTraceHit` struct node. */
    readonly traceClosest: (origin: BvhTslNode, direction: BvhTslNode, tMin?: NodeInput, tMax?: NodeInput) => BvhTslNode;
    /** `(origin, direction, tMin = 0, tMax = 1e30) => bool` node: anything in `[tMin, tMax]`. */
    readonly traceAny: (origin: BvhTslNode, direction: BvhTslNode, tMin?: NodeInput, tMax?: NodeInput) => BvhTslNode;
    /** As {@link traceClosest} with a `u32` ray mask; throws with `rayMasks: false`. */
    readonly traceClosestMasked: (origin: BvhTslNode, direction: BvhTslNode, tMin: NodeInput, tMax: NodeInput, mask: BvhTslNode) => BvhTslNode;
    /** As {@link traceAny} with a `u32` ray mask; throws with `rayMasks: false`. */
    readonly traceAnyMasked: (origin: BvhTslNode, direction: BvhTslNode, tMin: NodeInput, tMax: NodeInput, mask: BvhTslNode) => BvhTslNode;
    /** Whether the module has the spatial queries (`queries: true`). */
    readonly queries: boolean;
    /**
     * `(point, maxDistance = 1e30) => BvhClosestPointHit` struct node: the
     * scene's triangle point nearest to a world-space point (`bvhClosestPoint`).
     * Throws unless made with `queries: true`.
     */
    readonly closestPoint: (point: BvhTslNode, maxDistance?: NodeInput) => BvhTslNode;
    /** As {@link closestPoint} with a `u32` instance mask; throws with `rayMasks: false` or without `queries`. */
    readonly closestPointMasked: (point: BvhTslNode, maxDistance: NodeInput, mask: BvhTslNode) => BvhTslNode;

    private readonly renderer: RendererLike;
    private readonly storageNodes: Readonly<Partial<Record<BufferName, StorageNode>>>;
    private boundVersion: number | undefined;
    private bound: BvhTraceBufferSource['buffers'];
    private disposed = false;
    private readonly verified = new WeakSet<object>();

    constructor(
        renderer: unknown,
        readonly source: BvhTraceBufferSource,
        options: BvhTraceNodesOptions = {},
    ) {
        this.renderer = renderer as RendererLike;
        if (!this.renderer.backend?.isWebGPUBackend || !this.renderer.backend.device) {
            throw new Error('@pmndrs/bvh/three: BvhTraceNodes needs an initialized WebGPURenderer on its WebGPU backend (await renderer.init())');
        }
        threeInternals.check(this.renderer);
        this.rayMasks = options.rayMasks ?? true;
        const formats = sourceFormats(source);
        this.triangleLeaves = formats.triangleLeaves;
        this.positionLayout = formats.positionLayout;
        this.nodeFormat = formats.nodeFormat;
        this.specs = buffersOf(this.triangleLeaves, this.positionLayout, this.nodeFormat);
        this.bound = source.buffers;
        this.boundVersion = source.version;
        const storages: Partial<Record<BufferName, StorageNode>> = {};
        for (const { name, key, type, itemSize, array } of this.specs) {
            const node = storage(this.standIn(this.bufferOf(this.bound, key), array(), itemSize), type, 0).toReadOnly() as unknown as StorageNode;
            node.setName(name);
            storages[name] = node;
        }
        this.storage = { nodes: storages.bvhTraceNodes!, triangles: storages.bvhTraceTriangles!, topLevel: storages.bvhTraceTopLevel!, positions: storages.bvhTracePositions ?? null };
        this.storageNodes = storages;
        this.module = new BvhTraceModuleNode(moduleWithoutBindings(options, this.triangleLeaves, this.positionLayout, this.nodeFormat), storages);
        const includes = [bvhTraceHitStruct, this.module];
        this.traceClosest = helper(closestWgsl('bvhThreeTraceClosest', false), includes);
        this.traceAny = helper(anyWgsl('bvhThreeTraceAny', false), includes);
        const unmasked = () => {
            throw new Error('@pmndrs/bvh/three: this BvhTraceNodes was made with rayMasks: false');
        };
        this.traceClosestMasked = this.rayMasks ? helper(closestWgsl('bvhThreeTraceClosestMasked', true), includes) : unmasked;
        this.traceAnyMasked = this.rayMasks ? helper(anyWgsl('bvhThreeTraceAnyMasked', true), includes) : unmasked;
        this.queries = options.queries ?? false;
        const noQueries = () => {
            throw new Error('@pmndrs/bvh/three: this BvhTraceNodes was made without queries: true');
        };
        const pointIncludes = [bvhClosestPointHitStruct, this.module];
        this.closestPoint = this.queries ? pointHelper(closestPointWgsl('bvhThreeClosestPoint', false), pointIncludes) : noQueries;
        this.closestPointMasked = !this.queries ? noQueries : this.rayMasks ? pointHelper(closestPointWgsl('bvhThreeClosestPointMasked', true), pointIncludes) : unmasked;
    }

    /** The version bound now (the source's at the last {@link update}). */
    get version(): number | undefined {
        return this.boundVersion;
    }

    /**
     * Rebinds the storage nodes when the source's buffers were replaced
     * (`version` changed, or a buffer object differs). Returns true when it rebound.
     * Throws when three bound something other than our buffers to a stand-in
     * it used (a three version whose internals differ; see {@link threeInternals}).
     */
    update(): boolean {
        if (this.disposed) throw new Error('@pmndrs/bvh/three: this BvhTraceNodes was disposed');
        this.checkBindings();
        const buffers = this.source.buffers;
        const changed =
            this.source.version !== this.boundVersion ||
            buffers.nodes !== this.bound.nodes ||
            buffers.triangles !== this.bound.triangles ||
            buffers.topLevel !== this.bound.topLevel ||
            (buffers.positions ?? null) !== (this.bound.positions ?? null);
        if (!changed) return false;
        for (const { key, itemSize, array } of this.specs) {
            const node = this.storage[key]!;
            const old = node.value as StorageBufferAttribute;
            node.value = this.standIn(this.bufferOf(buffers, key), array(), itemSize);
            this.retire(old);
        }
        this.bound = buffers;
        this.boundVersion = this.source.version;
        return true;
    }

    /**
     * three-mesh-bvh's `getShapecastFn` (PARITY 8.6): a scene shapecast whose
     * box and triangle tests are three function nodes ({@link BvhShapecastFnOptions}:
     * `wgslFn`s, or TSL `Fn`s with `setLayout`), compiled into the trace
     * module's shapecast walk (the one `traceModuleWgsl({ shapecast })` stamps
     * for WGSL hooks: world space, every instance, node and triangle format).
     * Returns a TSL function `(shape?, mask?) => bool`, true when the triangle
     * hook stopped the cast; `mask` (a `u32`, default every instance) only
     * with `rayMasks`. Needs `queries: true` (the walk's types and helpers).
     *
     * The hooks are functions of their own in the shader. A TSL `Fn` with a
     * layout is cached across shaders by three, so its body must depend only
     * on its arguments: pass per-call data as the `shape`. State a hook keeps
     * between calls (a best distance, a count) needs a `wgslFn` writing its own
     * `var<private>` or a storage buffer. The triangle hook may call the
     * module's other walks (`bvhTraceAny`, `bvhClosestPoint`, ...); the bounds
     * and keep hooks must not.
     */
    getShapecastFn(options: BvhShapecastFnOptions): (...args: BvhTslNode[]) => BvhTslNode {
        if (!this.queries) throw new Error('@pmndrs/bvh/three: getShapecastFn needs a BvhTraceNodes made with queries: true');
        const name = options.name ?? `bvhThreeShapecast${shapecastFnCount++}`;
        if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(name)) throw new RangeError(`@pmndrs/bvh/three: shapecast name "${name}" is not a WGSL identifier`);
        const shape = options.shape ?? null;
        const shapeType = shape === null ? null : typeof shape === 'string' ? shape : shape.name;
        const shapeWgsl = shape === null ? null : typeof shape === 'string' ? WGSL_TYPES[shape] : shape.name;
        if (shape !== null && !shapeWgsl) throw new RangeError(`@pmndrs/bvh/three: shapecast shape type "${String(shape)}" is not one of ${Object.keys(WGSL_TYPES).join(', ')} or a StructTypeNode`);
        const masks = this.rayMasks;
        const walkText = /* wgsl */ `
// ---- The caller's shapecast ${name} (BvhTraceNodes.getShapecastFn) ----
${shapeWgsl ? `var<private> ${name}_bvhShape: ${shapeWgsl};` : ''}
fn ${name}_bvhBounds(bounds: BvhShapecastBounds) -> f32 {
    return f32(__BVH_SHAPECAST_BOUNDS__);
}
fn ${name}_bvhKeep(score: f32) -> bool {
    return __BVH_SHAPECAST_KEEP__;
}
fn ${name}_bvhTriangle(triangle: BvhShapecastTriangle) -> bool {
    return __BVH_SHAPECAST_TRIANGLE__;
}
${shapecastWalkWgsl(`${name}_bvhWalk`, { bounds: `${name}_bvhBounds`, keep: `${name}_bvhKeep`, triangle: `${name}_bvhTriangle` }, masks, true)}`;
        const walk = new BvhShapecastWalkNode(walkText, this.storageNodes, name, shapeType, { bounds: options.intersectsBounds, keep: options.keep ?? null, triangle: options.intersectsTriangle });
        const parameters = [shapeWgsl ? `shape: ${shapeWgsl}` : '', masks ? 'mask: u32' : ''].filter(Boolean).join(', ');
        const entry = wgslFn(
            /* wgsl */ `
fn ${name}(${parameters}) -> bool {
    ${shapeWgsl ? `${name}_bvhShape = shape;` : ''}
    return ${name}_bvhWalk(${masks ? 'mask' : ''});
}`,
            [...(shape !== null && typeof shape !== 'string' ? [shape] : []), walk, this.module] as never,
        ) as unknown as (...args: unknown[]) => BvhTslNode;
        return (...args: BvhTslNode[]): BvhTslNode => {
            const call = [...args];
            if (shapeWgsl && call.length < 1) throw new Error(`@pmndrs/bvh/three: shapecast ${name} takes its shape first`);
            const expected = (shapeWgsl ? 1 : 0) + (masks ? 1 : 0);
            if (masks && call.length === expected - 1) call.push(uint(0xffffffff));
            if (call.length !== expected) throw new RangeError(`@pmndrs/bvh/three: shapecast ${name} takes ${shapeWgsl ? 'its shape' : 'nothing'}${masks ? ' and an optional u32 mask' : ''}; got ${args.length} arguments`);
            return entry(...call);
        };
    }

    /**
     * three-mesh-bvh's `await bvh.updateAsync()` (PARITY 8.4): with a
     * `SceneTrees` source, {@link updateSceneTreesAsync} (the sync walked,
     * every build started and waited for, the trees placed) and then
     * {@link update}; with fixed buffers (an upload), just {@link update}.
     */
    async updateAsync(options: Omit<UpdateSceneTreesAsyncOptions, 'nodes'> = {}): Promise<void> {
        const trees = this.source as Partial<SceneTreesAsyncTarget>;
        if (typeof trees.whenBuilt === 'function' && typeof trees.whenRefined === 'function' && typeof trees.update === 'function' && trees.device) {
            await updateSceneTreesAsync(trees as SceneTreesAsyncTarget, { ...options, nodes: this });
            return;
        }
        if (options.sync) throw new Error('@pmndrs/bvh/three: BvhTraceNodes.updateAsync with a sync needs a SceneTrees source');
        this.update();
    }

    /** Each stand-in three used still has our buffer, and three made none of its own. */
    private checkBindings(): void {
        const backend = this.renderer.backend;
        for (const { key } of this.specs) {
            const attribute = this.storage[key]!.value as StorageBufferAttribute;
            if (this.verified.has(attribute) || !threeInternals.usedByThree(this.renderer, attribute)) continue;
            const ours = this.bufferOf(this.bound, key);
            if (threeInternals.bufferOf(backend, attribute) !== ours || threeInternals.otherBuffer(backend, attribute, ours)) {
                throw unsupported(`did not bind the ${key} buffer BvhTraceNodes set (backend.get(attribute).buffer)`);
            }
            this.verified.add(attribute);
        }
    }

    /** Releases the stand-in attributes. The source's buffers are not destroyed (they are the source's). */
    dispose(): void {
        if (this.disposed) return;
        for (const { key } of this.specs) this.retire(this.storage[key]!.value as StorageBufferAttribute);
        this.disposed = true;
    }

    /** A `StorageBufferAttribute` whose GPU buffer is `buffer`: three takes the backend's buffer as made, never creates one, and never destroys it. */
    private standIn(buffer: GPUBuffer, array: Float32Array | Uint32Array, itemSize = 4): StorageBufferAttribute {
        const attribute = new StorageBufferAttribute(array, itemSize);
        attribute.name = buffer.label;
        threeInternals.bind(this.renderer.backend, attribute, buffer);
        threeInternals.guardDestroy(this.renderer.backend, attribute);
        return attribute;
    }

    /** One of the source's buffers; an indexed source must have its positions. */
    private bufferOf(buffers: BvhTraceBufferSource['buffers'], key: BufferKey): GPUBuffer {
        const buffer = buffers[key];
        if (!buffer) throw new Error(`@pmndrs/bvh/three: an indexed trace source needs its ${key} buffer`);
        return buffer;
    }

    /** Lets three forget an attribute: the destroy guard swaps a throwaway in for our buffer, which three then destroys. */
    private retire(attribute: StorageBufferAttribute): void {
        attribute.dispose();
    }
}
