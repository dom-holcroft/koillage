import { blurFloatGrid, clamp } from "./math";

export interface ClosedTour {
    pointsX: Float32Array;
    pointsY: Float32Array;
    cumulativeLengths: Float32Array;
    totalLength: number;
    count: number;
}

export interface ColorRegionSegmentation {
    labels: Int32Array;
    regionCount: number;
}

function distanceTransform1D(
    values: Float32Array,
    length: number,
    out: Float32Array,
    v: Int32Array,
    z: Float32Array
): void {
    let k = 0;
    v[0] = 0;
    z[0] = -Infinity;
    z[1] = Infinity;

    for (let q = 1; q < length; q++) {
        let s = ((values[q] + q * q) - (values[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        while (s <= z[k]) {
            k--;
            s = ((values[q] + q * q) - (values[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = Infinity;
    }

    k = 0;
    for (let q = 0; q < length; q++) {
        while (z[k + 1] < q) k++;
        const delta = q - v[k];
        out[q] = delta * delta + values[v[k]];
    }
}

function computeRegionEdt(
    labels: Int32Array,
    cols: number,
    rows: number,
    targetLabel: number,
    cellStep: number
): { edt: Float32Array; maxDist: number } {
    const inf = 1e9;
    const padCols = cols + 2;
    const padRows = rows + 2;
    const maxDim = Math.max(padCols, padRows);

    const grid = new Float32Array(padCols * padRows);
    const scratchIn = new Float32Array(maxDim);
    const scratchOut = new Float32Array(maxDim);
    const v = new Int32Array(maxDim);
    const z = new Float32Array(maxDim + 1);

    for (let r = 0; r < rows; r++) {
        const srcRow = r * cols;
        const dstRow = (r + 1) * padCols + 1;
        for (let c = 0; c < cols; c++) {
            if (labels[srcRow + c] === targetLabel) {
                grid[dstRow + c] = inf;
            }
        }
    }

    for (let c = 0; c < padCols; c++) {
        for (let r = 0; r < padRows; r++) {
            scratchIn[r] = grid[r * padCols + c];
        }
        distanceTransform1D(scratchIn, padRows, scratchOut, v, z);
        for (let r = 0; r < padRows; r++) {
            grid[r * padCols + c] = scratchOut[r];
        }
    }

    const edt = new Float32Array(cols * rows);
    let maxDist = 0;

    for (let r = 0; r < rows; r++) {
        const padRow = (r + 1) * padCols;
        for (let c = 0; c < padCols; c++) {
            scratchIn[c] = grid[padRow + c];
        }
        distanceTransform1D(scratchIn, padCols, scratchOut, v, z);
        const outRow = r * cols;
        for (let c = 0; c < cols; c++) {
            if (labels[outRow + c] !== targetLabel) continue;
            const dist = Math.sqrt(scratchOut[c + 1]) * cellStep;
            edt[outRow + c] = dist;
            if (dist > maxDist) maxDist = dist;
        }
    }

    return { edt, maxDist };
}

function traceMaskBoundaryLoops(
    isInside: (c: number, r: number) => boolean,
    isRegionInside: (c: number, r: number) => boolean,
    cols: number,
    rows: number,
    virtualWidth: number,
    virtualHeight: number,
    insetDistance: number
): ClosedTour[] {
    const dx = [1, 0, -1, 0];
    const dy = [0, 1, 0, -1];
    const vCols = cols + 1;
    const vRows = rows + 1;
    const visitedEdges = new Uint8Array(vCols * vRows * 4);

    const edgeHasInteriorOnRight = (vx: number, vy: number, dir: number): boolean => {
        if (dir === 0) return isInside(vx, vy) && !isInside(vx, vy - 1);
        if (dir === 1) return isInside(vx - 1, vy) && !isInside(vx, vy);
        if (dir === 2) return isInside(vx - 1, vy - 1) && !isInside(vx - 1, vy);
        return isInside(vx, vy - 1) && !isInside(vx - 1, vy - 1);
    };

    const cellW = virtualWidth / cols;
    const cellH = virtualHeight / rows;
    const cellStep = Math.min(cellW, cellH);
    const maxSteps = cols * rows * 4;
    const tours: ClosedTour[] = [];

    for (let vy0 = 0; vy0 < vRows; vy0++) {
        for (let vx0 = 0; vx0 < vCols; vx0++) {
            for (let dir0 = 0; dir0 < 4; dir0++) {
                const startKey = (vy0 * vCols + vx0) * 4 + dir0;
                if (visitedEdges[startKey] === 1) continue;
                if (!edgeHasInteriorOnRight(vx0, vy0, dir0)) continue;

                let vx = vx0;
                let vy = vy0;
                let dir = dir0;
                const cornerX: number[] = [];
                const cornerY: number[] = [];

                for (let step = 0; step < maxSteps; step++) {
                    const edgeKey = (vy * vCols + vx) * 4 + dir;
                    if (visitedEdges[edgeKey] === 1) break;
                    visitedEdges[edgeKey] = 1;

                    cornerX.push(vx);
                    cornerY.push(vy);

                    vx += dx[dir];
                    vy += dy[dir];

                    const rightDir = (dir + 1) & 3;
                    const leftDir = (dir + 3) & 3;
                    const backDir = (dir + 2) & 3;

                    if (edgeHasInteriorOnRight(vx, vy, rightDir)) {
                        dir = rightDir;
                    } else if (edgeHasInteriorOnRight(vx, vy, dir)) {
                        dir = dir;
                    } else if (edgeHasInteriorOnRight(vx, vy, leftDir)) {
                        dir = leftDir;
                    } else {
                        dir = backDir;
                    }

                    if (vx === vx0 && vy === vy0 && dir === dir0) break;
                }

                const rawLen = cornerX.length;
                if (rawLen < 6) continue;

                const targetPoints = clamp(Math.round(rawLen / 2.5), 16, 280);
                const stepStride = Math.max(1, rawLen / targetPoints);
                const outCount = Math.max(6, Math.floor(rawLen / stepStride));

                const pointsX = new Float32Array(outCount);
                const pointsY = new Float32Array(outCount);
                for (let i = 0; i < outCount; i++) {
                    const srcIdx = Math.min(rawLen - 1, Math.floor(i * stepStride));
                    pointsX[i] = cornerX[srcIdx] * cellW;
                    pointsY[i] = cornerY[srcIdx] * cellH;
                }

                let signedArea = 0;
                for (let i = 0; i < outCount; i++) {
                    const next = (i + 1) % outCount;
                    signedArea += pointsX[i] * pointsY[next] - pointsX[next] * pointsY[i];
                }

                if (insetDistance > 0) {
                    const nudgedX = new Float32Array(outCount);
                    const nudgedY = new Float32Array(outCount);
                    for (let i = 0; i < outCount; i++) {
                        const prev = (i - 1 + outCount) % outCount;
                        const next = (i + 1) % outCount;
                        const tx = pointsX[next] - pointsX[prev];
                        const ty = pointsY[next] - pointsY[prev];
                        const mag = Math.hypot(tx, ty);
                        if (mag <= 1e-4) {
                            nudgedX[i] = pointsX[i];
                            nudgedY[i] = pointsY[i];
                            continue;
                        }
                        const inX = -ty / mag;
                        const inY = tx / mag;
                        let chosen = 0;
                        for (const frac of [1.0, 0.6, 0.3]) {
                            const candX = pointsX[i] + inX * insetDistance * frac;
                            const candY = pointsY[i] + inY * insetDistance * frac;
                            const c = clamp(Math.floor((candX / virtualWidth) * cols), 0, cols - 1);
                            const r = clamp(Math.floor((candY / virtualHeight) * rows), 0, rows - 1);
                            if (isRegionInside(c, r)) {
                                chosen = insetDistance * frac;
                                break;
                            }
                        }
                        nudgedX[i] = pointsX[i] + inX * chosen;
                        nudgedY[i] = pointsY[i] + inY * chosen;
                    }
                    pointsX.set(nudgedX);
                    pointsY.set(nudgedY);
                }

                const smoothX = new Float32Array(outCount);
                const smoothY = new Float32Array(outCount);
                for (let pass = 0; pass < 4; pass++) {
                    for (let i = 0; i < outCount; i++) {
                        const prev = (i - 1 + outCount) % outCount;
                        const next = (i + 1) % outCount;
                        const candX = pointsX[prev] * 0.22 + pointsX[i] * 0.56 + pointsX[next] * 0.22;
                        const candY = pointsY[prev] * 0.22 + pointsY[i] * 0.56 + pointsY[next] * 0.22;
                        const c = clamp(Math.floor((candX / virtualWidth) * cols), 0, cols - 1);
                        const r = clamp(Math.floor((candY / virtualHeight) * rows), 0, rows - 1);
                        if (isRegionInside(c, r)) {
                            smoothX[i] = candX;
                            smoothY[i] = candY;
                        } else {
                            smoothX[i] = pointsX[i];
                            smoothY[i] = pointsY[i];
                        }
                    }
                    pointsX.set(smoothX);
                    pointsY.set(smoothY);
                }

                if (signedArea < 0) {
                    pointsX.reverse();
                    pointsY.reverse();
                }

                const cumulativeLengths = new Float32Array(outCount + 1);
                let total = 0;
                for (let i = 0; i < outCount; i++) {
                    const next = (i + 1) % outCount;
                    cumulativeLengths[i] = total;
                    total += Math.hypot(pointsX[next] - pointsX[i], pointsY[next] - pointsY[i]);
                }
                cumulativeLengths[outCount] = total;

                if (total >= cellStep * 4) {
                    tours.push({ pointsX, pointsY, cumulativeLengths, totalLength: total, count: outCount });
                }
            }
        }
    }

    return tours;
}

function bilateralFilterOklab(
    okL: Float32Array,
    okA: Float32Array,
    okB: Float32Array,
    cols: number,
    rows: number,
    passes: number
): { L: Float32Array; A: Float32Array; B: Float32Array } {
    let curL = new Float32Array(okL);
    let curA = new Float32Array(okA);
    let curB = new Float32Array(okB);
    let tmpL = new Float32Array(okL.length);
    let tmpA = new Float32Array(okA.length);
    let tmpB = new Float32Array(okB.length);

    const spatialWeights = [0.66, 0.90, 1.0, 0.90, 0.66];
    const invTwoSigC2 = 1.0 / (2.0 * 0.105 * 0.105);

    for (let pass = 0; pass < passes; pass++) {
        for (let r = 0; r < rows; r++) {
            const rowOff = r * cols;
            for (let c = 0; c < cols; c++) {
                const idx = rowOff + c;
                const l0 = curL[idx];
                const a0 = curA[idx];
                const b0 = curB[idx];
                let sumL = 0;
                let sumA = 0;
                let sumB = 0;
                let sumW = 0;

                for (let dc = -2; dc <= 2; dc++) {
                    const nIdx = rowOff + clamp(c + dc, 0, cols - 1);
                    const dL = curL[nIdx] - l0;
                    const dA = curA[nIdx] - a0;
                    const dB = curB[nIdx] - b0;
                    const colorSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
                    const w = spatialWeights[dc + 2] * Math.exp(-colorSq * invTwoSigC2);
                    sumL += curL[nIdx] * w;
                    sumA += curA[nIdx] * w;
                    sumB += curB[nIdx] * w;
                    sumW += w;
                }
                tmpL[idx] = sumL / sumW;
                tmpA[idx] = sumA / sumW;
                tmpB[idx] = sumB / sumW;
            }
        }

        for (let r = 0; r < rows; r++) {
            const rowOff = r * cols;
            for (let c = 0; c < cols; c++) {
                const idx = rowOff + c;
                const l0 = tmpL[idx];
                const a0 = tmpA[idx];
                const b0 = tmpB[idx];
                let sumL = 0;
                let sumA = 0;
                let sumB = 0;
                let sumW = 0;

                for (let dr = -2; dr <= 2; dr++) {
                    const nIdx = clamp(r + dr, 0, rows - 1) * cols + c;
                    const dL = tmpL[nIdx] - l0;
                    const dA = tmpA[nIdx] - a0;
                    const dB = tmpB[nIdx] - b0;
                    const colorSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
                    const w = spatialWeights[dr + 2] * Math.exp(-colorSq * invTwoSigC2);
                    sumL += tmpL[nIdx] * w;
                    sumA += tmpA[nIdx] * w;
                    sumB += tmpB[nIdx] * w;
                    sumW += w;
                }
                curL[idx] = sumL / sumW;
                curA[idx] = sumA / sumW;
                curB[idx] = sumB / sumW;
            }
        }
    }

    return { L: curL, A: curA, B: curB };
}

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
    const filtered = bilateralFilterOklab(okL, okA, okB, cols, rows, 2);

    const opaqueIndices: number[] = [];
    for (let i = 0; i < cellCount; i++) {
        if (alphaMask[i] === 1) opaqueIndices.push(i);
    }
    if (opaqueIndices.length === 0) {
        return { labels: new Int32Array(cellCount).fill(-1), regionCount: 0 };
    }

    opaqueIndices.sort((a, b) => filtered.L[a] - filtered.L[b]);

    const centroidL = new Float32Array(colorFamilies);
    const centroidA = new Float32Array(colorFamilies);
    const centroidB = new Float32Array(colorFamilies);
    const minDistSq = new Float32Array(cellCount).fill(Infinity);

    const lumaSeeds = Math.min(colorFamilies, Math.max(4, Math.floor(colorFamilies * 0.55)));
    for (let k = 0; k < lumaSeeds; k++) {
        const pick = opaqueIndices[Math.floor(((k + 0.5) / lumaSeeds) * opaqueIndices.length)];
        centroidL[k] = filtered.L[pick];
        centroidA[k] = filtered.A[pick];
        centroidB[k] = filtered.B[pick];
    }

    for (let i = 0; i < cellCount; i++) {
        if (alphaMask[i] === 0) continue;
        let best = Infinity;
        for (let k = 0; k < lumaSeeds; k++) {
            const dL = filtered.L[i] - centroidL[k];
            const dA = filtered.A[i] - centroidA[k];
            const dB = filtered.B[i] - centroidB[k];
            const distSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
            if (distSq < best) best = distSq;
        }
        minDistSq[i] = best;
    }

    for (let k = lumaSeeds; k < colorFamilies; k++) {
        let bestIdx = opaqueIndices[0];
        let bestDist = -1;
        for (let i = 0; i < cellCount; i++) {
            if (alphaMask[i] === 0) continue;
            if (minDistSq[i] > bestDist) {
                bestDist = minDistSq[i];
                bestIdx = i;
            }
        }
        const nl = filtered.L[bestIdx];
        const na = filtered.A[bestIdx];
        const nb = filtered.B[bestIdx];
        centroidL[k] = nl;
        centroidA[k] = na;
        centroidB[k] = nb;

        for (let i = 0; i < cellCount; i++) {
            if (alphaMask[i] === 0) continue;
            const dL = filtered.L[i] - nl;
            const dA = filtered.A[i] - na;
            const dB = filtered.B[i] - nb;
            const distSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
            if (distSq < minDistSq[i]) minDistSq[i] = distSq;
        }
    }

    const quantized = new Int32Array(cellCount).fill(-1);
    const sumL = new Float64Array(colorFamilies);
    const sumA = new Float64Array(colorFamilies);
    const sumB = new Float64Array(colorFamilies);
    const counts = new Int32Array(colorFamilies);

    for (let iter = 0; iter < 10; iter++) {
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
                const dL = l - centroidL[k];
                const dA = a - centroidA[k];
                const dB = b - centroidB[k];
                const distSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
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
            centroidL[k] = sumL[k] / counts[k];
            centroidA[k] = sumA[k] / counts[k];
            centroidB[k] = sumB[k] / counts[k];
        }
    }

    const labels = new Int32Array(cellCount).fill(-1);
    const queue = new Int32Array(cellCount);
    const regionL: number[] = [];
    const regionA: number[] = [];
    const regionB: number[] = [];
    let nextRegion = 0;

    for (let start = 0; start < cellCount; start++) {
        if (alphaMask[start] === 0 || labels[start] !== -1) continue;
        const colorClass = quantized[start];
        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        labels[start] = nextRegion;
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
                        labels[nIdx] = nextRegion;
                        queue[tail++] = nIdx;
                    }
                } else if (labels[nIdx] !== nextRegion) {
                    adjacent.add(labels[nIdx]);
                }
            }
        }

        let merged = false;
        if (tail < 11 && adjacent.size > 0) {
            let bestNeighbor = -1;
            let bestDist = Infinity;
            const l0 = centroidL[colorClass];
            const a0 = centroidA[colorClass];
            const b0 = centroidB[colorClass];
            for (const nr of adjacent) {
                const dL = l0 - regionL[nr];
                const dA = a0 - regionA[nr];
                const dB = b0 - regionB[nr];
                const distSq = 1.6 * dL * dL + 1.8 * (dA * dA + dB * dB);
                if (distSq < bestDist) {
                    bestDist = distSq;
                    bestNeighbor = nr;
                }
            }
            if (tail < 4 || bestDist < 0.032) {
                for (let i = 0; i < tail; i++) {
                    labels[queue[i]] = bestNeighbor;
                }
                merged = true;
            }
        }
        if (!merged) {
            regionL.push(centroidL[colorClass]);
            regionA.push(centroidA[colorClass]);
            regionB.push(centroidB[colorClass]);
            nextRegion++;
        }
    }

    return { labels, regionCount: nextRegion };
}

export interface StructureFlow {
    etfX: Float32Array;
    etfY: Float32Array;
    etfCoherency: Float32Array;
}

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

            jxx[idx] = dLx * dLx + 2.2 * (dAx * dAx + dBx * dBx);
            jyy[idx] = dLy * dLy + 2.2 * (dAy * dAy + dBy * dBy);
            jxy[idx] = dLx * dLy + 2.2 * (dAx * dAy + dBx * dBy);
        }
    }

    blurFloatGrid(jxx, cols, rows, 5);
    blurFloatGrid(jyy, cols, rows, 5);
    blurFloatGrid(jxy, cols, rows, 5);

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
        const energyGate = clamp(trace * 45.0, 0, 1);
        etfCoherency[i] = trace > 1e-6 ? (disc / trace) * energyGate : 0;
    }

    return { etfX, etfY, etfCoherency };
}

export interface RegionTourResult {
    tours: ClosedTour[];
    maxDist: number;
    isWideInterior: boolean;
}

export function buildRegionConcentricTours(
    labels: Int32Array,
    cols: number,
    rows: number,
    targetLabel: number,
    virtualWidth: number,
    virtualHeight: number,
    minRingStep = 13,
    maxRingStep = 18,
    wideInteriorThreshold = Infinity,
    outSharedEdt?: Float32Array
): RegionTourResult {
    const isRegionInside = (c: number, r: number): boolean => {
        if (c < 0 || c >= cols || r < 0 || r >= rows) return false;
        return labels[r * cols + c] === targetLabel;
    };

    const cellStep = Math.min(virtualWidth / cols, virtualHeight / rows);
    const { edt, maxDist } = computeRegionEdt(labels, cols, rows, targetLabel, cellStep);

    if (outSharedEdt) {
        for (let i = 0; i < edt.length; i++) {
            if (labels[i] === targetLabel) outSharedEdt[i] = edt[i];
        }
    }

    const outerInset = Math.min(cellStep * 1.35, maxDist * 0.35);
    const allTours = traceMaskBoundaryLoops(
        isRegionInside,
        isRegionInside,
        cols,
        rows,
        virtualWidth,
        virtualHeight,
        outerInset
    );

    const isWideInterior = maxDist >= wideInteriorThreshold;
    if (!isWideInterior) {
        const ringStep = clamp(maxDist * 0.36, minRingStep, maxRingStep);
        const firstInnerDepth = Math.max(outerInset + ringStep * 0.72, minRingStep + 3);

        for (let depth = firstInnerDepth; depth < maxDist - cellStep * 0.15; depth += ringStep) {
            const isErodedInside = (c: number, r: number): boolean => {
                if (c < 0 || c >= cols || r < 0 || r >= rows) return false;
                return edt[r * cols + c] >= depth;
            };
            const innerTours = traceMaskBoundaryLoops(
                isErodedInside,
                isRegionInside,
                cols,
                rows,
                virtualWidth,
                virtualHeight,
                0
            );
            allTours.push(...innerTours);
        }
    }

    if (allTours.length === 0) {
        return {
            tours: [{
                pointsX: new Float32Array([virtualWidth * 0.5]),
                pointsY: new Float32Array([virtualHeight * 0.5]),
                cumulativeLengths: new Float32Array([0]),
                totalLength: 0,
                count: 1
            }],
            maxDist,
            isWideInterior: false
        };
    }

    return { tours: allTours, maxDist, isWideInterior };
}

export function sampleClosedTour(
    tour: ClosedTour,
    distance: number,
    out: [number, number],
    outNormal?: [number, number],
    hintSeg = -1
): number {
    const n = tour.count;
    if (n <= 1 || tour.totalLength <= 1e-4) {
        out[0] = tour.pointsX[0];
        out[1] = tour.pointsY[0];
        if (outNormal) {
            outNormal[0] = 0;
            outNormal[1] = 1;
        }
        return 0;
    }

    let wrapped = distance % tour.totalLength;
    if (wrapped < 0) wrapped += tour.totalLength;

    const cum = tour.cumulativeLengths;
    let low: number;

    if (hintSeg >= 0 && hintSeg < n && cum[hintSeg] <= wrapped && wrapped < cum[hintSeg + 1]) {
        low = hintSeg;
    } else if (hintSeg >= 0 && hintSeg + 1 < n && cum[hintSeg + 1] <= wrapped && wrapped < cum[hintSeg + 2]) {
        low = hintSeg + 1;
    } else {
        low = 0;
        let high = n - 1;
        while (low < high) {
            const mid = (low + high + 1) >> 1;
            if (cum[mid] <= wrapped) low = mid;
            else high = mid - 1;
        }
    }

    const segStart = cum[low];
    const segEnd = cum[low + 1];
    const segLen = Math.max(1e-5, segEnd - segStart);
    const t = clamp((wrapped - segStart) / segLen, 0, 1);

    const i0 = low === 0 ? n - 1 : low - 1;
    const i1 = low;
    const i2 = low + 1 === n ? 0 : low + 1;
    const i3 = i2 + 1 === n ? 0 : i2 + 1;

    const t2 = t * t;
    const t3 = t2 * t;

    const p0x = tour.pointsX[i0], p0y = tour.pointsY[i0];
    const p1x = tour.pointsX[i1], p1y = tour.pointsY[i1];
    const p2x = tour.pointsX[i2], p2y = tour.pointsY[i2];
    const p3x = tour.pointsX[i3], p3y = tour.pointsY[i3];

    out[0] = 0.5 * (
        2 * p1x +
        (-p0x + p2x) * t +
        (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t2 +
        (-p0x + 3 * p1x - 3 * p2x + p3x) * t3
    );
    out[1] = 0.5 * (
        2 * p1y +
        (-p0y + p2y) * t +
        (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t2 +
        (-p0y + 3 * p1y - 3 * p2y + p3y) * t3
    );

    if (outNormal) {
        const tx = 0.5 * (
            (-p0x + p2x) +
            2 * (2 * p0x - 5 * p1x + 4 * p2x - p3x) * t +
            3 * (-p0x + 3 * p1x - 3 * p2x + p3x) * t2
        );
        const ty = 0.5 * (
            (-p0y + p2y) +
            2 * (2 * p0y - 5 * p1y + 4 * p2y - p3y) * t +
            3 * (-p0y + 3 * p1y - 3 * p2y + p3y) * t2
        );
        const mag = Math.hypot(tx, ty);
        if (mag > 1e-4) {
            outNormal[0] = -ty / mag;
            outNormal[1] = tx / mag;
        } else {
            outNormal[0] = 0;
            outNormal[1] = 1;
        }
    }

    return low;
}
