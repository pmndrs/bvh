<!-- Windows pass 2026-12-07 (issue #25). Run 1: pnpm compare:node --no-scene, at 077efc5. Run 2: pnpm compare:node --scenes torus-knot --no-memory, at a70746c (main); another session's work had the CPU at about 50% during run 2. -->

# compare:node, 2026-12-06, 077efc5, 11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz, Node v24.13.1 (indicative)

## torus-knot: 100,000 triangles, 51,051 vertices

### Build, refit and memory

| Library | build | refit | memory | heap | heap-wasm | refit-agreement |
| --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 42.9 ms | 7.17 ms | 8.0 MiB | 8.1 MiB | 0.0 KiB |  |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 41.3 ms (0.96x ours) | 6.07 ms (0.85x ours) | 4.9 MiB (0.62x ours) | 5.1 MiB (0.63x ours) | 0.0 KiB | 0, 512/512 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 50.6 ms (1.18x ours) | 7.56 ms (1.06x ours) | 3.3 MiB (0.42x ours) | 3.5 MiB (0.43x ours) | 0.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (CENTER, default) | 24.9 ms (0.58x ours) | 4.63 ms (0.65x ours) | 873.6 KiB (0.11x ours) | 935.5 KiB (0.11x ours) | 0.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (SAH) | 112 ms (2.62x ours) | 3.90 ms (0.54x ours) | 873.3 KiB (0.11x ours) | 936.6 KiB (0.11x ours) | 0.0 KiB | 0, 512/512 agree |
| bvh-tree | 115 ms (2.69x ours) | n/a (not available) | 12.2 MiB (1.53x ours) | 19.6 MiB (2.40x ours) | 0.0 KiB |  |
| Babylon.js picking (submesh octree) | 6.20 ms (0.14x ours) | 1.56 ms (0.22x ours) | n/a | 6.6 MiB (0.81x ours) | 0.0 KiB | 0, 512/512 agree |
| Babylon.js picking (brute force) | 4.42 ms (0.10x ours) | 0.31 ms (0.04x ours) | n/a | 6.1 MiB (0.74x ours) | 0.0 KiB | 0, 512/512 agree |
| Rapier (trimesh collider) | 47.0 ms (1.09x ours) | n/a (a trimesh is rebuilt (setShape), not refitted) | n/a | 20.3 MiB (2.50x ours) | 20.3 MiB |  |
| three Mesh.raycast (no BVH) | 1.27 ms (0.03x ours) | n/a (not available) | 0.0 KiB (0.00x ours) | 43.3 KiB (0.01x ours) | 0.0 KiB |  |
| @pmndrs/bvh H-PLOC (CPU twin) | 269 ms (6.26x ours) |  | 7.9 MiB (0.99x ours) |  |  |  |
| @pmndrs/bvh LBVH (CPU twin) | 158 ms (3.68x ours) |  | 8.2 MiB (1.03x ours) |  |  |  |

### Tree quality

| Library | sah | depth | nodes | leaves |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 58.5 | 20 | 104,763 | 52,382 |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 58.5 (1.00x ours) | 20 | 104,763 | 52,382 |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 58.6 (1.00x ours) | 20 | 104,763 | 52,382 |
| three-mesh-bvh (CENTER, default) | 83.0 (1.42x ours) | 18 | 27,955 | 13,978 |
| three-mesh-bvh (SAH) | 76.0 (1.30x ours) | 16 | 27,947 | 13,974 |
| bvh-tree | 83.6 (1.43x ours) | 18 | 27,959 | 13,980 |
| @pmndrs/bvh H-PLOC (CPU twin) | 59.3 (1.01x ours) | 22 | 103,187 | 51,594 |
| @pmndrs/bvh LBVH (CPU twin) | 64.4 (1.10x ours) | 25 | 111,995 | 55,998 |

### CPU raycasts (rays/s)

| Library | first/outside | first/inside | all/outside | all/inside |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 431.0 k/s, 4096/4096 agree | 425.2 k/s, 4096/4096 agree | 191.0 k/s, 4096/4096 agree | 245.3 k/s, 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 428.4 k/s (0.99x ours), 4096/4096 agree | 428.0 k/s (1.01x ours), 4096/4096 agree | 187.1 k/s (0.98x ours), 4096/4096 agree | 264.0 k/s (1.08x ours), 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 423.7 k/s (0.98x ours), 4096/4096 agree | 417.7 k/s (0.98x ours), 4096/4096 agree | 186.9 k/s (0.98x ours), 4096/4096 agree | 263.4 k/s (1.07x ours), 4096/4096 agree |
| three-mesh-bvh (CENTER, default) | 323.8 k/s (0.75x ours), 4096/4096 agree | 300.5 k/s (0.71x ours), 4096/4096 agree | 151.2 k/s (0.79x ours), 4096/4096 agree | 221.8 k/s (0.90x ours), 4096/4096 agree |
| three-mesh-bvh (SAH) | 332.8 k/s (0.77x ours), 4096/4096 agree | 330.0 k/s (0.78x ours), 4096/4096 agree | 162.8 k/s (0.85x ours), 4096/4096 agree | 233.5 k/s (0.95x ours), 4096/4096 agree |
| bvh-tree | 129.9 k/s (0.30x ours), 4096/4096 agree | 188.2 k/s (0.44x ours), 4096/4096 agree | 133.3 k/s (0.70x ours), 4096/4096 agree | 196.9 k/s (0.80x ours), 4096/4096 agree |
| Babylon.js picking (submesh octree) | 6.0 k/s (0.01x ours), 4096/4096 agree, 11 ties | 8.0 k/s (0.02x ours), 4096/4096 agree, 9 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Babylon.js picking (brute force) | 408/s (0.00x ours), 604/604 agree, 1 ties | 402/s (0.00x ours), 602/602 agree, 1 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Rapier (trimesh collider) | 282.3 k/s (0.66x ours), 4096/4096 agree, 2929 ties | 265.2 k/s (0.62x ours), 4096/4096 agree, 2739 ties | n/a (intersectionsWithRay gives one hit per collider, not per triangle) | n/a (intersectionsWithRay gives one hit per collider, not per triangle) |
| three Mesh.raycast (no BVH) | 284/s (0.00x ours), 441/441 agree | 267/s (0.00x ours), 419/419 agree | 284/s (0.00x ours), 446/446 agree | 270/s (0.00x ours), 432/432 agree |

### Queries (queries/s)

| Library | box | sphere | closest-point |
| --- | --- | --- | --- |
| bvh-tree | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (submesh octree) | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (brute force) | n/a (not available) | n/a (not available) | n/a (not available) |
| three Mesh.raycast (no BVH) | n/a (not available) | n/a (not available) | n/a (not available) |
| @pmndrs/bvh (tinybvh) | 700.8 k/s, 2048/2048 agree | 1.07 M/s, 2048/2048 agree | 99.7 k/s, 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 685.8 k/s (0.98x ours), 2048/2048 agree | 993.2 k/s (0.93x ours), 2048/2048 agree | 99.8 k/s (1.00x ours), 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 705.9 k/s (1.01x ours), 2048/2048 agree | 1.04 M/s (0.97x ours), 2048/2048 agree | 95.0 k/s (0.95x ours), 2048/2048 agree, 6 ties |
| three-mesh-bvh (CENTER, default) | 293.2 k/s (0.42x ours), 2048/2048 agree | 526.0 k/s (0.49x ours), 2048/2048 agree | 65.0 k/s (0.65x ours), 2048/2048 agree, 468 ties |
| three-mesh-bvh (SAH) | 300.0 k/s (0.43x ours), 2048/2048 agree | 563.5 k/s (0.53x ours), 2048/2048 agree | 67.4 k/s (0.68x ours), 2048/2048 agree, 503 ties |
| Rapier (trimesh collider) | 511.4 k/s (0.73x ours), 2048/2048 agree | 112.5 k/s (0.11x ours), 2048/2048 agree | 115.6 k/s (1.16x ours), 2048/2048 agree, 2048 ties |

## furnished-room: 269,764 triangles, 160,380 vertices

### Build, refit and memory

| Library | build | refit | memory | heap | heap-wasm | refit-agreement |
| --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 140 ms | 22.6 ms | 20.1 MiB | 20.2 MiB | 0.0 KiB |  |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 128 ms (0.92x ours) | 18.3 ms (0.81x ours) | 11.8 MiB (0.59x ours) | 12.0 MiB (0.59x ours) | 0.0 KiB | 0, 512/512 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 132 ms (0.95x ours) | 21.3 ms (0.94x ours) | 8.2 MiB (0.41x ours) | 8.4 MiB (0.41x ours) | 0.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (CENTER, default) | 80.5 ms (0.58x ours) | 10.7 ms (0.47x ours) | 2.4 MiB (0.12x ours) | 2.4 MiB (0.12x ours) | 0.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (SAH) | 356 ms (2.55x ours) | 10.5 ms (0.47x ours) | 2.3 MiB (0.11x ours) | 2.3 MiB (0.11x ours) | 0.0 KiB | 0, 512/512 agree |
| bvh-tree | 413 ms (2.95x ours) | n/a (not available) | 32.9 MiB (1.64x ours) | 54.9 MiB (2.72x ours) | 0.0 KiB |  |
| Babylon.js picking (submesh octree) | 16.1 ms (0.11x ours) | 3.69 ms (0.16x ours) | n/a | 18.9 MiB (0.94x ours) | 0.0 KiB | 0, 512/512 agree, 1 ties |
| Babylon.js picking (brute force) | 16.6 ms (0.12x ours) | 0.61 ms (0.03x ours) | n/a | 17.6 MiB (0.87x ours) | 0.0 KiB | 0, 512/512 agree, 1 ties |
| Rapier (trimesh collider) | 158 ms (1.13x ours) | n/a (a trimesh is rebuilt (setShape), not refitted) | n/a | 54.5 MiB (2.69x ours) | 54.4 MiB |  |
| three Mesh.raycast (no BVH) | 4.29 ms (0.03x ours) | n/a (not available) | 0.0 KiB (0.00x ours) | 7.8 KiB (0.00x ours) | 0.0 KiB |  |
| @pmndrs/bvh H-PLOC (CPU twin) | 761 ms (5.45x ours) |  | 20.2 MiB (1.00x ours) |  |  |  |
| @pmndrs/bvh LBVH (CPU twin) | 459 ms (3.28x ours) |  | 20.9 MiB (1.04x ours) |  |  |  |

### Tree quality

| Library | sah | depth | nodes | leaves |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 40.2 | 29 | 238,383 | 119,192 |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 40.2 (1.00x ours) | 29 | 238,383 | 119,192 |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 40.3 (1.00x ours) | 29 | 238,383 | 119,192 |
| three-mesh-bvh (CENTER, default) | 62.2 (1.55x ours) | 30 | 79,077 | 39,539 |
| three-mesh-bvh (SAH) | 52.3 (1.30x ours) | 25 | 74,759 | 37,380 |
| bvh-tree | 64.3 (1.60x ours) | 42 | 84,509 | 42,255 |
| @pmndrs/bvh H-PLOC (CPU twin) | 39.3 (0.98x ours) | 37 | 241,251 | 120,626 |
| @pmndrs/bvh LBVH (CPU twin) | 48.5 (1.20x ours) | 37 | 264,817 | 132,409 |

### CPU raycasts (rays/s)

| Library | first/outside | first/inside | all/outside | all/inside |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 1.12 M/s, 4096/4096 agree | 933.1 k/s, 4096/4096 agree | 396.2 k/s, 4096/4096 agree | 599.5 k/s, 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 1.10 M/s (0.98x ours), 4096/4096 agree | 930.5 k/s (1.00x ours), 4096/4096 agree | 381.6 k/s (0.96x ours), 4096/4096 agree | 590.4 k/s (0.98x ours), 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 1.02 M/s (0.91x ours), 4096/4096 agree | 898.2 k/s (0.96x ours), 4096/4096 agree | 380.8 k/s (0.96x ours), 4096/4096 agree | 566.8 k/s (0.95x ours), 4096/4096 agree |
| three-mesh-bvh (CENTER, default) | 284.8 k/s (0.25x ours), 4096/4096 agree | 336.7 k/s (0.36x ours), 4096/4096 agree, 1 ties | 223.9 k/s (0.57x ours), 4096/4096 agree, 79 ties | 323.5 k/s (0.54x ours), 4096/4096 agree, 46 ties |
| three-mesh-bvh (SAH) | 428.3 k/s (0.38x ours), 4096/4096 agree | 446.0 k/s (0.48x ours), 4096/4096 agree, 2 ties | 264.9 k/s (0.67x ours), 4096/4096 agree, 73 ties | 389.7 k/s (0.65x ours), 4096/4096 agree, 35 ties |
| bvh-tree | 225.1 k/s (0.20x ours), 4096/4096 agree | 363.9 k/s (0.39x ours), 4096/4096 agree, 1 ties | 239.1 k/s (0.60x ours), 4096/4096 agree, 82 ties | 367.9 k/s (0.61x ours), 4096/4096 agree, 38 ties |
| Babylon.js picking (submesh octree) | 5.5 k/s, **13/4096 disagree** | 7.8 k/s, **2/4096 disagree** | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Babylon.js picking (brute force) | 116/s, **1/175 disagree** | 118/s (0.00x ours), 178/178 agree, 1 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Rapier (trimesh collider) | 439.9 k/s (0.39x ours), 4096/4096 agree, 4096 ties | 403.8 k/s (0.43x ours), 4096/4096 agree, 4010 ties | n/a (intersectionsWithRay gives one hit per collider, not per triangle) | n/a (intersectionsWithRay gives one hit per collider, not per triangle) |
| three Mesh.raycast (no BVH) | 94/s (0.00x ours), 153/153 agree | 95/s (0.00x ours), 140/140 agree | 95/s (0.00x ours), 141/141 agree, 2 ties | 95/s (0.00x ours), 140/140 agree, 1 ties |

### Queries (queries/s)

| Library | box | sphere | closest-point |
| --- | --- | --- | --- |
| bvh-tree | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (submesh octree) | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (brute force) | n/a (not available) | n/a (not available) | n/a (not available) |
| three Mesh.raycast (no BVH) | n/a (not available) | n/a (not available) | n/a (not available) |
| @pmndrs/bvh (tinybvh) | 934.3 k/s, 2048/2048 agree | 2.31 M/s, 2048/2048 agree | 356.5 k/s, 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 918.5 k/s (0.98x ours), 2048/2048 agree | 2.30 M/s (1.00x ours), 2048/2048 agree | 371.3 k/s (1.04x ours), 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 968.7 k/s (1.04x ours), 2048/2048 agree | 2.50 M/s (1.08x ours), 2048/2048 agree | 295.6 k/s (0.83x ours), 2048/2048 agree, 23 ties |
| three-mesh-bvh (CENTER, default) | 263.8 k/s (0.28x ours), 2048/2048 agree | 543.1 k/s (0.24x ours), 2048/2048 agree | 120.8 k/s (0.34x ours), 2048/2048 agree, 211 ties |
| three-mesh-bvh (SAH) | 348.2 k/s (0.37x ours), 2048/2048 agree | 653.7 k/s (0.28x ours), 2048/2048 agree | 226.7 k/s (0.64x ours), 2048/2048 agree, 213 ties |
| Rapier (trimesh collider) | 615.8 k/s (0.66x ours), 2048/2048 agree | 242.1 k/s (0.10x ours), 2048/2048 agree | 286.7 k/s (0.80x ours), 2048/2048 agree, 2048 ties |

Disagreements (first examples):
- Babylon.js picking (submesh octree) first/outside: ray 70: ours t=4.23747 (tri 256), theirs t=4.23186 (tri 253); ray 370: ours t=4.51405 (tri 288), theirs t=4.50751 (tri 290); ray 1469: ours t=5.17079 (tri 235), theirs t=5.16983 (tri 279)
- Babylon.js picking (brute force) first/outside: ray 70: ours t=4.23747 (tri 256), theirs t=4.23186 (tri 253)
- Babylon.js picking (submesh octree) first/inside: ray 2049: ours t=0.491506 (tri 201434), theirs t=0.490868 (tri 201399); ray 3297: ours t=0.294537 (tri 201177), theirs t=0.294499 (tri 201116)

## sponza: 5,744,384 triangles, 3,108,999 vertices

### Build, refit and memory

| Library | build | refit | memory | heap | heap-wasm | refit-agreement |
| --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 3248 ms | 639 ms | 459.7 MiB | 395.4 MiB | -65536.0 KiB |  |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 3127 ms (0.96x ours) | 505 ms (0.79x ours) | 284.4 MiB (0.62x ours) | 220.1 MiB (0.56x ours) | -65536.0 KiB | 0, 512/512 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 3363 ms (1.04x ours) | 578 ms (0.90x ours) | 191.8 MiB (0.42x ours) | 127.6 MiB (0.32x ours) | -65536.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (CENTER, default) | 2112 ms (0.65x ours) | 258 ms (0.40x ours) | 51.5 MiB (0.11x ours) | 47.1 MiB (0.12x ours) | 0.0 KiB | 0, 512/512 agree |
| three-mesh-bvh (SAH) | 8735 ms (2.69x ours) | 253 ms (0.40x ours) | 50.6 MiB (0.11x ours) | 46.1 MiB (0.12x ours) | 0.0 KiB | 0, 512/512 agree |
| bvh-tree | 14637 ms (4.51x ours) | n/a (not available) | 701.2 MiB (1.53x ours) | 1156.0 MiB (2.92x ours) | 0.0 KiB |  |
| Babylon.js picking (submesh octree) | 575 ms (0.18x ours) | 132 ms (0.21x ours) | n/a | 363.2 MiB (0.92x ours) | 0.0 KiB | 1, **1/512 disagree** |
| Babylon.js picking (brute force) | 566 ms (0.17x ours) | 9.85 ms (0.02x ours) | n/a | 338.2 MiB (0.86x ours) | 0.0 KiB | 1, **1/512 disagree** |
| Rapier (trimesh collider) | 3715 ms (1.14x ours) | n/a (a trimesh is rebuilt (setShape), not refitted) | n/a | 1140.8 MiB (2.89x ours) | 1145.2 MiB |  |
| three Mesh.raycast (no BVH) | 49.3 ms (0.02x ours) | n/a (not available) | 0.0 KiB (0.00x ours) | -7.0 KiB (-0.00x ours) | 0.0 KiB |  |
| @pmndrs/bvh H-PLOC (CPU twin) | 18272 ms (5.62x ours) |  | 458.8 MiB (1.00x ours) |  |  |  |
| @pmndrs/bvh LBVH (CPU twin) | 17875 ms (5.50x ours) |  | 494.3 MiB (1.08x ours) |  |  |  |

### Tree quality

| Library | sah | depth | nodes | leaves |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 90.2 | 35 | 6,067,561 | 3,033,781 |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 90.2 (1.00x ours) | 35 | 6,067,561 | 3,033,781 |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 90.8 (1.01x ours) | 35 | 6,067,561 | 3,033,781 |
| three-mesh-bvh (CENTER, default) | 140.6 (1.56x ours) | 35 | 1,687,521 | 843,761 |
| three-mesh-bvh (SAH) | 121.6 (1.35x ours) | 30 | 1,656,493 | 828,247 |
| bvh-tree | 204.6 (2.27x ours) | 48 | 1,752,923 | 876,462 |
| @pmndrs/bvh H-PLOC (CPU twin) | 88.4 (0.98x ours) | 46 | 6,040,519 | 3,020,260 |
| @pmndrs/bvh LBVH (CPU twin) | 112.6 (1.25x ours) | 38 | 7,133,901 | 3,566,951 |

### CPU raycasts (rays/s)

| Library | first/outside | first/inside | all/outside | all/inside |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 510.7 k/s, 4096/4096 agree | 307.4 k/s, 4096/4096 agree | 85.0 k/s, 4096/4096 agree | 138.4 k/s, 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 503.3 k/s (0.99x ours), 4096/4096 agree | 293.2 k/s (0.95x ours), 4096/4096 agree | 86.8 k/s (1.02x ours), 4096/4096 agree | 127.9 k/s (0.92x ours), 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 470.7 k/s (0.92x ours), 4096/4096 agree | 298.9 k/s (0.97x ours), 4096/4096 agree | 85.5 k/s (1.01x ours), 4096/4096 agree | 136.4 k/s (0.99x ours), 4096/4096 agree |
| three-mesh-bvh (CENTER, default) | 200.9 k/s (0.39x ours), 4096/4096 agree | 124.8 k/s (0.41x ours), 4096/4096 agree | 56.2 k/s (0.66x ours), 4096/4096 agree, 3 ties | 97.5 k/s (0.70x ours), 4096/4096 agree |
| three-mesh-bvh (SAH) | 262.8 k/s (0.51x ours), 4096/4096 agree | 146.1 k/s (0.48x ours), 4096/4096 agree | 63.3 k/s (0.74x ours), 4096/4096 agree, 3 ties | 114.8 k/s (0.83x ours), 4096/4096 agree |
| bvh-tree | 39.6 k/s (0.08x ours), 4096/4096 agree | 46.5 k/s (0.15x ours), 4096/4096 agree | 33.7 k/s (0.40x ours), 4096/4096 agree, 3 ties | 63.3 k/s (0.46x ours), 4096/4096 agree |
| Babylon.js picking (submesh octree) | 587/s (0.00x ours), 863/863 agree, 4 ties | 736/s (0.00x ours), 724/724 agree, 1 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Babylon.js picking (brute force) | 6/s (0.00x ours), 16/16 agree | 5/s (0.00x ours), 16/16 agree | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Rapier (trimesh collider) | 243.0 k/s (0.48x ours), 4096/4096 agree, 3844 ties | 195.5 k/s (0.64x ours), 4096/4096 agree, 3820 ties | n/a (intersectionsWithRay gives one hit per collider, not per triangle) | n/a (intersectionsWithRay gives one hit per collider, not per triangle) |
| three Mesh.raycast (no BVH) | 4/s (0.00x ours), 16/16 agree | 4/s (0.00x ours), 16/16 agree | 4/s (0.00x ours), 16/16 agree | 4/s (0.00x ours), 16/16 agree |

### Queries (queries/s)

| Library | box | sphere | closest-point |
| --- | --- | --- | --- |
| bvh-tree | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (submesh octree) | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (brute force) | n/a (not available) | n/a (not available) | n/a (not available) |
| three Mesh.raycast (no BVH) | n/a (not available) | n/a (not available) | n/a (not available) |
| @pmndrs/bvh (tinybvh) | 595.2 k/s, 2048/2048 agree | 941.6 k/s, 2048/2048 agree | 170.4 k/s, 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 580.0 k/s (0.97x ours), 2048/2048 agree | 932.0 k/s (0.99x ours), 2048/2048 agree | 163.5 k/s (0.96x ours), 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 599.8 k/s (1.01x ours), 2048/2048 agree | 1.03 M/s (1.09x ours), 2048/2048 agree | 164.1 k/s (0.96x ours), 2048/2048 agree, 11 ties |
| three-mesh-bvh (CENTER, default) | 188.4 k/s (0.32x ours), 2048/2048 agree | 387.7 k/s (0.41x ours), 2048/2048 agree | 73.0 k/s (0.43x ours), 2048/2048 agree, 237 ties |
| three-mesh-bvh (SAH) | 231.8 k/s (0.39x ours), 2048/2048 agree | 476.1 k/s (0.51x ours), 2048/2048 agree | 98.5 k/s (0.58x ours), 2048/2048 agree, 245 ties |
| Rapier (trimesh collider) | 467.0 k/s (0.78x ours), 2048/2048 agree | 124.0 k/s (0.13x ours), 2048/2048 agree | 122.9 k/s (0.72x ours), 2048/2048 agree, 2048 ties |

Disagreements (first examples):
- Babylon.js picking (submesh octree) refit-agreement: ray 114: ours t=44.2180 (tri 3662609), theirs t=44.1347 (tri 3746695)
- Babylon.js picking (brute force) refit-agreement: ray 114: ours t=44.2180 (tri 3662609), theirs t=44.1347 (tri 3746695)


# compare:node, 2026-12-07, a70746c, 11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz, Node v24.13.1 (indicative)

## torus-knot: 100,000 triangles, 51,051 vertices

### Build, refit and memory

| Library | build | refit | memory | heap | heap-wasm | refit-agreement |
| --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 54.0 ms | 7.82 ms | 8.0 MiB |  |  |  |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 71.3 ms (1.32x ours) | 7.08 ms (0.91x ours) | 4.9 MiB (0.62x ours) |  |  | 0, 512/512 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 80.6 ms (1.49x ours) | 7.42 ms (0.95x ours) | 3.3 MiB (0.42x ours) |  |  | 0, 512/512 agree |
| three-mesh-bvh (CENTER, default) | 31.1 ms (0.58x ours) | 4.86 ms (0.62x ours) | 873.6 KiB (0.11x ours) |  |  | 0, 512/512 agree |
| three-mesh-bvh (SAH) | 128 ms (2.36x ours) | 3.99 ms (0.51x ours) | 873.3 KiB (0.11x ours) |  |  | 0, 512/512 agree |
| bvh-tree | 136 ms (2.53x ours) | n/a (not available) | 12.2 MiB (1.53x ours) |  |  |  |
| Babylon.js picking (submesh octree) | 7.05 ms (0.13x ours) | 1.78 ms (0.23x ours) | n/a |  |  | 0, 512/512 agree |
| Babylon.js picking (brute force) | 4.93 ms (0.09x ours) | 0.38 ms (0.05x ours) | n/a |  |  | 0, 512/512 agree |
| Rapier (trimesh collider) | 61.2 ms (1.13x ours) | n/a (a trimesh is rebuilt (setShape), not refitted) | n/a |  |  |  |
| three Mesh.raycast (no BVH) | 1.19 ms (0.02x ours) | n/a (not available) | 0.0 KiB (0.00x ours) |  |  |  |
| @pmndrs/bvh H-PLOC (CPU twin) | 271 ms (5.01x ours) |  | 7.9 MiB (0.99x ours) |  |  |  |
| @pmndrs/bvh LBVH (CPU twin) | 180 ms (3.32x ours) |  | 8.2 MiB (1.03x ours) |  |  |  |

### Tree quality

| Library | sah | depth | nodes | leaves |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 58.5 | 20 | 104,763 | 52,382 |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 58.5 (1.00x ours) | 20 | 104,763 | 52,382 |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 58.6 (1.00x ours) | 20 | 104,763 | 52,382 |
| three-mesh-bvh (CENTER, default) | 83.0 (1.42x ours) | 18 | 27,955 | 13,978 |
| three-mesh-bvh (SAH) | 76.0 (1.30x ours) | 16 | 27,947 | 13,974 |
| bvh-tree | 83.6 (1.43x ours) | 18 | 27,959 | 13,980 |
| @pmndrs/bvh H-PLOC (CPU twin) | 59.3 (1.01x ours) | 22 | 103,187 | 51,594 |
| @pmndrs/bvh LBVH (CPU twin) | 64.4 (1.10x ours) | 25 | 111,995 | 55,998 |

### CPU raycasts (rays/s)

| Library | first/outside | first/inside | all/outside | all/inside |
| --- | --- | --- | --- | --- |
| @pmndrs/bvh (tinybvh) | 360.1 k/s, 4096/4096 agree | 397.7 k/s, 4096/4096 agree | 154.5 k/s, 4096/4096 agree | 221.9 k/s, 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 398.3 k/s (1.11x ours), 4096/4096 agree | 381.6 k/s (0.96x ours), 4096/4096 agree | 150.0 k/s (0.97x ours), 4096/4096 agree | 184.1 k/s (0.83x ours), 4096/4096 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 369.2 k/s (1.03x ours), 4096/4096 agree | 389.8 k/s (0.98x ours), 4096/4096 agree | 160.7 k/s (1.04x ours), 4096/4096 agree | 196.8 k/s (0.89x ours), 4096/4096 agree |
| three-mesh-bvh (CENTER, default) | 221.8 k/s (0.62x ours), 4096/4096 agree | 298.1 k/s (0.75x ours), 4096/4096 agree | 125.2 k/s (0.81x ours), 4096/4096 agree | 184.8 k/s (0.83x ours), 4096/4096 agree |
| three-mesh-bvh (SAH) | 204.3 k/s (0.57x ours), 4096/4096 agree | 310.3 k/s (0.78x ours), 4096/4096 agree | 126.7 k/s (0.82x ours), 4096/4096 agree | 189.7 k/s (0.86x ours), 4096/4096 agree |
| bvh-tree | 62.1 k/s (0.17x ours), 4096/4096 agree | 166.8 k/s (0.42x ours), 4096/4096 agree | 76.3 k/s (0.49x ours), 4096/4096 agree | 141.3 k/s (0.64x ours), 4096/4096 agree |
| Babylon.js picking (submesh octree) | 4.5 k/s (0.01x ours), 4096/4096 agree, 11 ties | 7.8 k/s (0.02x ours), 4096/4096 agree, 9 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Babylon.js picking (brute force) | 299/s (0.00x ours), 433/433 agree | 370/s (0.00x ours), 578/578 agree, 1 ties | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) | n/a (one hit per mesh (multiPickWithRay); no all-hits pick on a mesh) |
| Rapier (trimesh collider) | 249.1 k/s (0.69x ours), 4096/4096 agree, 2929 ties | 247.7 k/s (0.62x ours), 4096/4096 agree, 2739 ties | n/a (intersectionsWithRay gives one hit per collider, not per triangle) | n/a (intersectionsWithRay gives one hit per collider, not per triangle) |
| three Mesh.raycast (no BVH) | 243/s (0.00x ours), 390/390 agree | 265/s (0.00x ours), 373/373 agree | 259/s (0.00x ours), 375/375 agree | 247/s (0.00x ours), 321/321 agree |

### Queries (queries/s)

| Library | box | sphere | closest-point |
| --- | --- | --- | --- |
| bvh-tree | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (submesh octree) | n/a (not available) | n/a (not available) | n/a (not available) |
| Babylon.js picking (brute force) | n/a (not available) | n/a (not available) | n/a (not available) |
| three Mesh.raycast (no BVH) | n/a (not available) | n/a (not available) | n/a (not available) |
| @pmndrs/bvh (tinybvh) | 453.8 k/s, 2048/2048 agree | 878.7 k/s, 2048/2048 agree | 97.8 k/s, 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions') | 569.0 k/s (1.25x ours), 2048/2048 agree | 900.7 k/s (1.02x ours), 2048/2048 agree | 91.5 k/s (0.94x ours), 2048/2048 agree |
| @pmndrs/bvh (tinybvh, corners: 'positions', nodeFormat: 'quantized') | 506.7 k/s (1.12x ours), 2048/2048 agree | 923.0 k/s (1.05x ours), 2048/2048 agree | 87.2 k/s (0.89x ours), 2048/2048 agree, 6 ties |
| three-mesh-bvh (CENTER, default) | 236.2 k/s (0.52x ours), 2048/2048 agree | 420.7 k/s (0.48x ours), 2048/2048 agree | 58.4 k/s (0.60x ours), 2048/2048 agree, 468 ties |
| three-mesh-bvh (SAH) | 250.8 k/s (0.55x ours), 2048/2048 agree | 502.8 k/s (0.57x ours), 2048/2048 agree | 59.3 k/s (0.61x ours), 2048/2048 agree, 503 ties |
| Rapier (trimesh collider) | 305.3 k/s (0.67x ours), 2048/2048 agree | 94.4 k/s (0.11x ours), 2048/2048 agree | 94.5 k/s (0.97x ours), 2048/2048 agree, 2048 ties |

## Scene-level trees: 10,000 objects (one 1k-triangle mesh each)

| Library | build | memory | update | frustum | box | raycast | frustum-after-motion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (CpuSceneBvh) | 34.8 ms | 1.3 MiB | 33.3 ms | 8.9 k/s, 1024/1024 agree | 261.7 k/s, 1024/1024 agree | 137.4 k/s, 1024/1024 agree | 0, 1024/1024 agree |
| @pmndrs/bvh (CpuSceneBvh, refitInstances) | 34.8 ms (1.00x ours) | 1.3 MiB (1.00x ours) | 7.02 ms (0.21x ours) | 9.0 k/s (1.01x ours), 1024/1024 agree | 247.0 k/s (0.94x ours), 1024/1024 agree | 129.0 k/s (0.94x ours), 1024/1024 agree | 0, 1024/1024 agree |
| bvh.js (HybridBuilder) | 9.74 ms (0.28x ours) | n/a | 36.1 ms (1.08x ours) | 8.5 k/s, **1/1024 disagree** | 103.1 k/s (0.39x ours), 1024/1024 agree | n/a (rays meet boxes (rayIntersections), not triangles: an app tests the triangles itself) | 2, **2/1024 disagree** |
| three-mesh-bvh ObjectBVH | 60.0 ms (1.72x ours) | 672.9 KiB (0.50x ours) | 14.7 ms (0.44x ours) | 4.0 k/s (0.44x ours), 1024/1024 agree, 1 ties | 120.0 k/s (0.46x ours), 1024/1024 agree | 80.5 k/s (0.59x ours), 1024/1024 agree | 0, 1024/1024 agree, 2 ties |

## Scene-level trees: 100,000 objects (one 1k-triangle mesh each)

| Library | build | memory | update | frustum | box | raycast | frustum-after-motion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| @pmndrs/bvh (CpuSceneBvh) | 408 ms | 12.3 MiB | 562 ms | 898/s, 1024/1024 agree | 28.0 k/s, 1024/1024 agree | 54.7 k/s, 1024/1024 agree | 0, 1024/1024 agree |
| @pmndrs/bvh (CpuSceneBvh, refitInstances) | 423 ms (1.03x ours) | 12.3 MiB (1.00x ours) | 148 ms (0.26x ours) | 699/s (0.78x ours), 1024/1024 agree | 20.9 k/s (0.75x ours), 1024/1024 agree | 61.2 k/s (1.12x ours), 1024/1024 agree | 0, 1024/1024 agree |
| bvh.js (HybridBuilder) | 169 ms (0.41x ours) | n/a | 1379 ms (2.46x ours) | 288/s, **6/595 disagree** | 7.8 k/s (0.28x ours), 1024/1024 agree | n/a (rays meet boxes (rayIntersections), not triangles: an app tests the triangles itself) | 8, **8/1024 disagree** |
| three-mesh-bvh ObjectBVH | 511 ms (1.25x ours) | 6.5 MiB (0.53x ours) | 217 ms (0.39x ours) | 178/s (0.20x ours), 329/329 agree, 10 ties | 5.5 k/s (0.20x ours), 1024/1024 agree | 36.6 k/s (0.67x ours), 1024/1024 agree | 0, 1024/1024 agree, 23 ties |
