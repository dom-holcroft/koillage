import { blurFloatGrid, clamp, oklabDistanceSq } from "./math";

const BILATERAL_PASSES = 2;
const BILATERAL_SPATIAL_WEIGHTS = [0.66, 0.90, 1.0, 0.90, 0.66] as const;
const BILATERAL_RADIUS = 2;
// Observed in 7-image tests: 0.105 smooths texture without merging subtle skin or suit edges.
const BILATERAL_COLOR_SIGMA = 0.105;

const LUMA_SEED_RATIO = 0.55;
const MIN_LUMA_SEEDS = 4;
const KMEANS_ITERATIONS = 10;

// Observed in tests: keeps high-contrast 4-10 cell subjects while removing noisy specks.
const SMALL_REGION_MAX_CELLS = 11;
const NOISE_SPECK_MIN_CELLS = 4;
const LOW_CONTRAST_MERGE_DIST_SQ = 0.032;

const TENSOR_CHROMA_WEIGHT = 2.2;
// Observed in 7-image tests: 8 blur passes smooth sky/water flow without washing out strong contours.
const TENSOR_BLUR_PASSES = 8;
const TENSOR_ENERGY_GAIN = 45.0;

export interface OklabChannels {
    L: Float32Array;
    A: Float32Array;
    B: Float32Array;
}

export interface ColorRegionSegmentation {
    labels: Int32Array;
    regionCount: number;
}

export interface StructureFlow {
    etfX: Float32Array;
    etfY: Float32Array;
    etfCoherency: Float32Array;
}

function bilateralPass1D(
    src: OklabChannels,
    dst: OklabChannels,
    cols: number,
    rows: number,
    horizontal: boolean,
    invTwoSigmaSq: number
): void {
    for (let r = 0; r < rows; r++) {
        const rowOff = r * cols;
        for (let c = 0; c < cols; c++) {
            const idx = rowOff + c;
            const l0 = src.L[idx];
            const a0 = src.A[idx];
            const b0 = src.B[idx];
            let sumL = 0;
            let sumA = 0;
            let sumB = 0;
            let sumW = 0;

            for (let d = -BILATERAL_RADIUS; d <= BILATERAL_RADIUS; d++) {
                const nIdx = horizontal
                    ? rowOff + clamp(c + d, 0, cols - 1)
                    : clamp(r + d, 0, rows - 1) * cols + c;
                const distSq = oklabDistanceSq(src.L[nIdx], src.A[nIdx], src.B[nIdx], l0, a0, b0);
                const weight = BILATERAL_SPATIAL_WEIGHTS[d + BILATERAL_RADIUS] * Math.exp(-distSq * invTwoSigmaSq);
                sumL += src.L[nIdx] * weight;
                sumA += src.A[nIdx] * weight;
                sumB += src.B[nIdx] * weight;
                sumW += weight;
            }

            dst.L[idx] = sumL / sumW;
            dst.A[idx] = sumA / sumW;
            dst.B[idx] = sumB / sumW;
        }
    }
}

/**
 * Smooths flat color noise in OKLab space while keeping sharp edges intact.
 */
function bilateralFilterOklab(
    okL: Float32Array,
    okA: Float32Array,
    okB: Float32Array,
    cols: number,
    rows: number,
    passes: number
): OklabChannels {
    const current: OklabChannels = {
        L: new Float32Array(okL),
        A: new Float32Array(okA),
        B: new Float32Array(okB)
    };
    const scratch: OklabChannels = {
        L: new Float32Array(okL.length),
        A: new Float32Array(okA.length),
        B: new Float32Array(okB.length)
    };
    const invTwoSigmaSq = 1.0 / (2.0 * BILATERAL_COLOR_SIGMA * BILATERAL_COLOR_SIGMA);

    for (let pass = 0; pass < passes; pass++) {
        bilateralPass1D(current, scratch, cols, rows, true, invTwoSigmaSq);
        bilateralPass1D(scratch, current, cols, rows, false, invTwoSigmaSq);
    }

    return current;
}

/**
 * Seeds initial cluster centers across lightness quantiles and farthest chroma outliers.
 */
function seedColorCentroids(
    filtered: OklabChannels,
    alphaMask: Uint8Array,
    opaqueIndices: number[],
    colorFamilies: number
): OklabChannels {
    const cellCount = alphaMask.length;
    const centroids: OklabChannels = {
        L: new Float32Array(colorFamilies),
        A: new Float32Array(colorFamilies),
        B: new Float32Array(colorFamilies)
    };
    const minDistSq = new Float32Array(cellCount).fill(Infinity);

    opaqueIndices.sort((a, b) => filtered.L[a] - filtered.L[b]);
    const lumaSeedCount = Math.min(colorFamilies, Math.max(MIN_LUMA_SEEDS, Math.floor(colorFamilies * LUMA_SEED_RATIO)));

    for (let k = 0; k < lumaSeedCount; k++) {
        const pick = opaqueIndices[Math.floor(((k + 0.5) / lumaSeedCount) * opaqueIndices.length)];
        centroids.L[k] = filtered.L[pick];
        centroids.A[k] = filtered.A[pick];
        centroids.B[k] = filtered.B[pick];
    }

    for (let i = 0; i < cellCount; i++) {
        if (alphaMask[i] === 0) continue;
        let best = Infinity;
        for (let k = 0; k < lumaSeedCount; k++) {
            const distSq = oklabDistanceSq(
                filtered.L[i], filtered.A[i], filtered.B[i],
                centroids.L[k], centroids.A[k], centroids.B[k]
            );
            if (distSq < best) best = distSq;
        }
        minDistSq[i] = best;
    }

    for (let k = lumaSeedCount; k < colorFamilies; k++) {
        let bestIdx = opaqueIndices[0];
        let bestDist = -1;
        for (let i = 0; i < cellCount; i++) {
            if (alphaMask[i] === 0 || minDistSq[i] <= bestDist) continue;
            bestDist = minDistSq[i];
            bestIdx = i;
        }

        const nl = filtered.L[bestIdx];
        const na = filtered.A[bestIdx];
        const nb = filtered.B[bestIdx];
        centroids.L[k] = nl;
        centroids.A[k] = na;
        centroids.B[k] = nb;

        for (let i = 0; i < cellCount; i++) {
            if (alphaMask[i] === 0) continue;
            const distSq = oklabDistanceSq(filtered.L[i], filtered.A[i], filtered.B[i], nl, na, nb);
            if (distSq < minDistSq[i]) minDistSq[i] = distSq;
        }
    }

    return centroids;
}

/**
 * Assigns each opaque cell to its closest color cluster via K-Means iterations.
 */
function clusterOklabColors(
    filtered: OklabChannels,
    alphaMask: Uint8Array,
    centroids: OklabChannels,
    colorFamilies: number
): Int32Array {
    const cellCount = alphaMask.length;
    const quantized = new Int32Array(cellCount).fill(-1);
    const sumL = new Float64Array(colorFamilies);
    const sumA = new Float64Array(colorFamilies);
    const sumB = new Float64Array(colorFamilies);
    const counts = new Int32Array(colorFamilies);

    for (let iter = 0; iter < KMEANS_ITERATIONS; iter++) {
        sumL.fill(0);
        sumA.fill(0);
        sumB.fill(0);
        counts.fill(0);

        for (let i = 0; i < cellCount; i++) {
            if (alphaMask[i] === 0) continue;
            const l = filtered.L[i];
            const a = filtered.A[i];
            const b = filtered.B[i];
            let bestK = 0;
            let bestDist = Infinity;

            for (let k = 0; k < colorFamilies; k++) {
                const distSq = oklabDistanceSq(l, a, b, centroids.L[k], centroids.A[k], centroids.B[k]);
                if (distSq < bestDist) {
                    bestDist = distSq;
                    bestK = k;
                }
            }

            quantized[i] = bestK;
            sumL[bestK] += l;
            sumA[bestK] += a;
            sumB[bestK] += b;
            counts[bestK]++;
        }

        for (let k = 0; k < colorFamilies; k++) {
            if (counts[k] === 0) continue;
            centroids.L[k] = sumL[k] / counts[k];
            centroids.A[k] = sumA[k] / counts[k];
            centroids.B[k] = sumB[k] / counts[k];
        }
    }

    return quantized;
}

function floodFillColorClass(
    start: number,
    regionLabel: number,
    quantized: Int32Array,
    alphaMask: Uint8Array,
    labels: Int32Array,
    queue: Int32Array,
    cols: number,
    rows: number
): { size: number; adjacent: Set<number> } {
    const colorClass = quantized[start];
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    labels[start] = regionLabel;
    const adjacent = new Set<number>();

    while (head < tail) {
        const idx = queue[head++];
        const r = Math.floor(idx / cols);
        const c = idx - r * cols;
        const neighbors = [
            c > 0 ? idx - 1 : -1,
            c < cols - 1 ? idx + 1 : -1,
            r > 0 ? idx - cols : -1,
            r < rows - 1 ? idx + cols : -1
        ];

        for (const nIdx of neighbors) {
            if (nIdx === -1 || alphaMask[nIdx] === 0) continue;
            if (labels[nIdx] === -1) {
                if (quantized[nIdx] === colorClass) {
                    labels[nIdx] = regionLabel;
                    queue[tail++] = nIdx;
                }
            } else if (labels[nIdx] !== regionLabel) {
                adjacent.add(labels[nIdx]);
            }
        }
    }

    return { size: tail, adjacent };
}

function findClosestAdjacentRegion(
    l0: number,
    a0: number,
    b0: number,
    adjacent: Set<number>,
    regionL: number[],
    regionA: number[],
    regionB: number[]
): { neighbor: number; distSq: number } {
    let neighbor = -1;
    let distSq = Infinity;

    for (const nr of adjacent) {
        const d = oklabDistanceSq(l0, a0, b0, regionL[nr], regionA[nr], regionB[nr]);
        if (d < distSq) {
            distSq = d;
            neighbor = nr;
        }
    }

    return { neighbor, distSq };
}

/**
 * Segments an OKLab image grid into connected color regions and merges noisy specks.
 */
export function segmentColorRegions(
    okL: Float32Array,
    okA: Float32Array,
    okB: Float32Array,
    alphaMask: Uint8Array,
    cols: number,
    rows: number,
    colorFamilies = 16
): ColorRegionSegmentation {
    const cellCount = cols * rows;
    const filtered = bilateralFilterOklab(okL, okA, okB, cols, rows, BILATERAL_PASSES);

    const opaqueIndices: number[] = [];
    for (let i = 0; i < cellCount; i++) {
        if (alphaMask[i] === 1) opaqueIndices.push(i);
    }
    if (opaqueIndices.length === 0) {
        return { labels: new Int32Array(cellCount).fill(-1), regionCount: 0 };
    }

    const centroids = seedColorCentroids(filtered, alphaMask, opaqueIndices, colorFamilies);
    const quantized = clusterOklabColors(filtered, alphaMask, centroids, colorFamilies);

    const labels = new Int32Array(cellCount).fill(-1);
    const queue = new Int32Array(cellCount);
    const regionL: number[] = [];
    const regionA: number[] = [];
    const regionB: number[] = [];
    let nextRegion = 0;

    for (let start = 0; start < cellCount; start++) {
        if (alphaMask[start] === 0 || labels[start] !== -1) continue;
        const colorClass = quantized[start];
        const { size, adjacent } = floodFillColorClass(
            start, nextRegion, quantized, alphaMask, labels, queue, cols, rows
        );

        const l0 = centroids.L[colorClass];
        const a0 = centroids.A[colorClass];
        const b0 = centroids.B[colorClass];

        if (size < SMALL_REGION_MAX_CELLS && adjacent.size > 0) {
            const { neighbor, distSq } = findClosestAdjacentRegion(l0, a0, b0, adjacent, regionL, regionA, regionB);
            if (size < NOISE_SPECK_MIN_CELLS || distSq < LOW_CONTRAST_MERGE_DIST_SQ) {
                for (let i = 0; i < size; i++) {
                    labels[queue[i]] = neighbor;
                }
                continue;
            }
        }

        regionL.push(l0);
        regionA.push(a0);
        regionB.push(b0);
        nextRegion++;
    }

    return { labels, regionCount: nextRegion };
}

/**
 * Computes the edge-tangent flow direction and local coherency across an OKLab grid.
 */
export function computeStructureTensorFlow(
    okL: Float32Array,
    okA: Float32Array,
    okB: Float32Array,
    cols: number,
    rows: number
): StructureFlow {
    const cellCount = cols * rows;
    const jxx = new Float32Array(cellCount);
    const jyy = new Float32Array(cellCount);
    const jxy = new Float32Array(cellCount);

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const idx = r * cols + c;
            const left = r * cols + Math.max(0, c - 1);
            const right = r * cols + Math.min(cols - 1, c + 1);
            const top = Math.max(0, r - 1) * cols + c;
            const bottom = Math.min(rows - 1, r + 1) * cols + c;

            const dLx = okL[right] - okL[left];
            const dLy = okL[bottom] - okL[top];
            const dAx = okA[right] - okA[left];
            const dAy = okA[bottom] - okA[top];
            const dBx = okB[right] - okB[left];
            const dBy = okB[bottom] - okB[top];

            jxx[idx] = dLx * dLx + TENSOR_CHROMA_WEIGHT * (dAx * dAx + dBx * dBx);
            jyy[idx] = dLy * dLy + TENSOR_CHROMA_WEIGHT * (dAy * dAy + dBy * dBy);
            jxy[idx] = dLx * dLy + TENSOR_CHROMA_WEIGHT * (dAx * dAy + dBx * dBy);
        }
    }

    blurFloatGrid(jxx, cols, rows, TENSOR_BLUR_PASSES);
    blurFloatGrid(jyy, cols, rows, TENSOR_BLUR_PASSES);
    blurFloatGrid(jxy, cols, rows, TENSOR_BLUR_PASSES);

    const etfX = new Float32Array(cellCount);
    const etfY = new Float32Array(cellCount);
    const etfCoherency = new Float32Array(cellCount);

    for (let i = 0; i < cellCount; i++) {
        const xx = jxx[i];
        const yy = jyy[i];
        const xy = jxy[i];
        const diff = xx - yy;
        const disc = Math.sqrt(diff * diff + 4 * xy * xy);
        const trace = xx + yy;
        const theta = 0.5 * Math.atan2(2 * xy, diff) + Math.PI * 0.5;
        etfX[i] = Math.cos(theta);
        etfY[i] = Math.sin(theta);
        const energyGate = clamp(trace * TENSOR_ENERGY_GAIN, 0, 1);
        etfCoherency[i] = trace > 1e-6 ? (disc / trace) * energyGate : 0;
    }

    return { etfX, etfY, etfCoherency };
}
