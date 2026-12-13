import {
    COLOR_MIP_BLUR_PASSES,
    DEFAULT_IMAGE_URL,
    DEFAULT_VIRTUAL_HEIGHT,
    DEFAULT_VIRTUAL_WIDTH,
    DETAIL_SCALE_LARGE_MULTIPLIER,
    DETAIL_SCALE_SMALL_MULTIPLIER,
    FIELD_GRID_RESOLUTION,
    MAX_IMAGE_RESOLUTION,
    TEXT_SDF_RESOLUTION
} from "./constants";
import { blurFloatGrid, clamp, hexToRgbNormalized, lerp, rgbChroma, rgbNormalizedToOklab } from "./math";
import {
    buildRegionConcentricTours,
    computeStructureTensorFlow,
    sampleClosedTour,
    segmentColorRegions,
    type ClosedTour
} from "./tours";
import type { AnalysisResult, FishSeed, RegionField, SpawnSettings } from "./types";

const IMAGE_COLOR_FAMILIES = 14;
const WIDE_INTERIOR_THRESHOLD_PX = 34;

interface TilePalette {
    primary: [number, number, number];
    secondary: [number, number, number];
    spotCoverage: number;
}

function loadImageWithCorsFallback(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.crossOrigin = "anonymous";
        image.src = url;
        image.onload = () => resolve(image);
        image.onerror = () => {
            const fallback = new Image();
            fallback.crossOrigin = "anonymous";
            fallback.src = `https://api.allorigins.win/raw?url=${encodeURIComponent(url)}`;
            fallback.onload = () => resolve(fallback);
            fallback.onerror = (error) => reject(new Error(`Failed to load image: ${error}`));
        };
    });
}

function labelConnectedRegions(mask: Uint8Array, cols: number, rows: number): { labels: Int32Array; count: number } {
    const total = cols * rows;
    const labels = new Int32Array(total);
    const queue = new Int32Array(total);
    let nextLabel = 1;

    for (let start = 0; start < total; start++) {
        if (mask[start] !== 1 || labels[start] !== 0) continue;

        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        labels[start] = nextLabel;

        while (head < tail) {
            const idx = queue[head++];
            const r = Math.floor(idx / cols);
            const c = idx - r * cols;

            if (c > 0 && mask[idx - 1] === 1 && labels[idx - 1] === 0) {
                labels[idx - 1] = nextLabel;
                queue[tail++] = idx - 1;
            }
            if (c < cols - 1 && mask[idx + 1] === 1 && labels[idx + 1] === 0) {
                labels[idx + 1] = nextLabel;
                queue[tail++] = idx + 1;
            }
            if (r > 0 && mask[idx - cols] === 1 && labels[idx - cols] === 0) {
                labels[idx - cols] = nextLabel;
                queue[tail++] = idx - cols;
            }
            if (r < rows - 1 && mask[idx + cols] === 1 && labels[idx + cols] === 0) {
                labels[idx + cols] = nextLabel;
                queue[tail++] = idx + cols;
            }
        }
        nextLabel++;
    }

    return { labels, count: nextLabel - 1 };
}

function downsampleCanvas(source: HTMLCanvasElement, width: number, height: number): Uint8ClampedArray {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true })!;
    context.drawImage(source, 0, 0, source.width, source.height, 0, 0, width, height);
    return context.getImageData(0, 0, width, height).data;
}

function renderBackgroundCanvas(image: HTMLImageElement, width: number, height: number): HTMLCanvasElement {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true })!;
    context.drawImage(image, 0, 0, width, height);
    return canvas;
}

function renderTextCanvas(settings: SpawnSettings, width: number, height: number): HTMLCanvasElement {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true })!;

    context.clearRect(0, 0, width, height);
    context.fillStyle = "#ffffff";

    const textString = settings.textValue || "KOI";
    const lines = textString.split("\\n");

    const refSize = 100;
    context.font = `bold ${refSize}px sans-serif, monospace`;
    let maxMeasuredWidth = 1;
    for (const line of lines) {
        const measured = context.measureText(line).width;
        if (measured > maxMeasuredWidth) maxMeasuredWidth = measured;
    }

    const fitWidthFont = (width * 0.78) / (maxMeasuredWidth / refSize);
    const fitHeightFont = (height * 0.70) / (lines.length * 1.18);
    const maxSafeWidthFont = (width * 0.90) / (maxMeasuredWidth / refSize);
    const maxSafeHeightFont = (height * 0.86) / (lines.length * 1.12);
    const fontSize = Math.min(
        Math.min(fitWidthFont, fitHeightFont) * settings.textSizeMultiplier,
        maxSafeWidthFont,
        maxSafeHeightFont
    );

    context.font = `bold ${fontSize}px sans-serif, monospace`;
    context.textAlign = "center";
    context.textBaseline = "middle";

    const lineHeight = fontSize * 1.2;
    const startY = height * 0.5 - ((lines.length - 1) * lineHeight) * 0.5;
    for (let i = 0; i < lines.length; i++) {
        context.fillText(lines[i], width * 0.5, startY + i * lineHeight);
    }

    return canvas;
}

function extractRegionPalette(
    pixels: Uint8ClampedArray,
    imageWidth: number,
    imageHeight: number,
    centerX: number,
    centerY: number,
    radius: number
): TilePalette {
    const x0 = clamp(Math.floor(centerX - radius), 0, imageWidth - 1);
    const y0 = clamp(Math.floor(centerY - radius), 0, imageHeight - 1);
    const x1 = clamp(Math.ceil(centerX + radius), x0 + 1, imageWidth);
    const y1 = clamp(Math.ceil(centerY + radius), y0 + 1, imageHeight);

    const stepX = Math.max(1, Math.floor((x1 - x0) / 5));
    const stepY = Math.max(1, Math.floor((y1 - y0) / 5));

    let meanR = 0, meanG = 0, meanB = 0, meanWeight = 0, meanLuma = 0, count = 0;

    for (let y = y0; y < y1; y += stepY) {
        for (let x = x0; x < x1; x += stepX) {
            const offset = (y * imageWidth + x) * 4;
            if (pixels[offset + 3] < 50) continue;

            const r = pixels[offset];
            const g = pixels[offset + 1];
            const b = pixels[offset + 2];
            const weight = 1.0 + rgbChroma(r, g, b) * 0.015;

            meanR += r * weight;
            meanG += g * weight;
            meanB += b * weight;
            meanWeight += weight;
            meanLuma += 0.299 * r + 0.587 * g + 0.114 * b;
            count++;
        }
    }

    if (count === 0 || meanWeight === 0) {
        return { primary: [0.5, 0.5, 0.5], secondary: [0.3, 0.3, 0.3], spotCoverage: 0.6 };
    }

    const avgLuma = meanLuma / count;
    let highR = 0, highG = 0, highB = 0, highCount = 0;
    let lowR = 0, lowG = 0, lowB = 0, lowCount = 0;

    for (let y = y0; y < y1; y += stepY) {
        for (let x = x0; x < x1; x += stepX) {
            const offset = (y * imageWidth + x) * 4;
            if (pixels[offset + 3] < 50) continue;

            const r = pixels[offset];
            const g = pixels[offset + 1];
            const b = pixels[offset + 2];
            const luma = 0.299 * r + 0.587 * g + 0.114 * b;

            if (luma >= avgLuma) {
                highR += r; highG += g; highB += b; highCount++;
            } else {
                lowR += r; lowG += g; lowB += b; lowCount++;
            }
        }
    }

    const dominant: [number, number, number] = [
        meanR / (meanWeight * 255),
        meanG / (meanWeight * 255),
        meanB / (meanWeight * 255)
    ];

    if (highCount === 0 || lowCount === 0) {
        return {
            primary: dominant,
            secondary: [dominant[0] * 0.72, dominant[1] * 0.72, dominant[2] * 0.72],
            spotCoverage: 0.65
        };
    }

    const highColor: [number, number, number] = [highR / (highCount * 255), highG / (highCount * 255), highB / (highCount * 255)];
    const lowColor: [number, number, number] = [lowR / (lowCount * 255), lowG / (lowCount * 255), lowB / (lowCount * 255)];

    const highIsPrimary = highCount >= lowCount;
    const primary = highIsPrimary ? highColor : lowColor;
    const rawSecondary = highIsPrimary ? lowColor : highColor;
    const secondary: [number, number, number] = [
        lerp(rawSecondary[0], primary[0], 0.45),
        lerp(rawSecondary[1], primary[1], 0.45),
        lerp(rawSecondary[2], primary[2], 0.45)
    ];

    return {
        primary,
        secondary,
        spotCoverage: clamp((highIsPrimary ? highCount : lowCount) / (highCount + lowCount), 0.5, 0.8)
    };
}

function allocateFishCounts(weights: number[], totalFish: number): number[] {
    const counts = new Array<number>(weights.length).fill(0);
    let weightSum = 0;
    for (const w of weights) weightSum += w;
    if (weightSum <= 0 || totalFish <= 0) return counts;

    let assigned = 0;
    const remainders: { index: number; frac: number }[] = [];

    for (let i = 0; i < weights.length; i++) {
        if (weights[i] <= 0) continue;
        const exact = (weights[i] / weightSum) * totalFish;
        const floor = Math.max(1, Math.floor(exact));
        counts[i] = floor;
        assigned += floor;
        remainders.push({ index: i, frac: exact - Math.floor(exact) });
    }

    remainders.sort((a, b) => b.frac - a.frac);
    let cursor = 0;
    while (assigned < totalFish && remainders.length > 0) {
        counts[remainders[cursor % remainders.length].index]++;
        assigned++;
        cursor++;
    }

    while (assigned > totalFish) {
        let maxIdx = -1;
        let maxVal = 1;
        for (let i = 0; i < counts.length; i++) {
            if (counts[i] > maxVal) {
                maxVal = counts[i];
                maxIdx = i;
            }
        }
        if (maxIdx === -1) break;
        counts[maxIdx]--;
        assigned--;
    }

    return counts;
}

function buildImageSeedsAndTours(
    bgCanvas: HTMLCanvasElement,
    bgPixels: Uint8ClampedArray,
    virtualWidth: number,
    virtualHeight: number,
    settings: SpawnSettings,
    tours: ClosedTour[]
): { seeds: FishSeed[]; regionField: RegionField } {
    const aspect = virtualHeight / Math.max(1, virtualWidth);
    const cols = FIELD_GRID_RESOLUTION;
    const rows = Math.max(32, Math.round(FIELD_GRID_RESOLUTION * aspect));
    const cellCount = cols * rows;

    const lowRes = downsampleCanvas(bgCanvas, cols, rows);
    const okL = new Float32Array(cellCount);
    const okA = new Float32Array(cellCount);
    const okB = new Float32Array(cellCount);

    for (let i = 0; i < cellCount; i++) {
        const offset = i * 4;
        const [l, a, b] = rgbNormalizedToOklab(lowRes[offset] / 255, lowRes[offset + 1] / 255, lowRes[offset + 2] / 255);
        okL[i] = l;
        okA[i] = a;
        okB[i] = b;
    }

    const blurL = new Float32Array(okL);
    const blurA = new Float32Array(okA);
    const blurB = new Float32Array(okB);
    blurFloatGrid(blurL, cols, rows, COLOR_MIP_BLUR_PASSES);
    blurFloatGrid(blurA, cols, rows, COLOR_MIP_BLUR_PASSES);
    blurFloatGrid(blurB, cols, rows, COLOR_MIP_BLUR_PASSES);

    const detailMap = new Float32Array(cellCount);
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

            const edge = Math.sqrt(dLx * dLx + dLy * dLy + (dAx * dAx + dAy * dAy + dBx * dBx + dBy * dBy) * 2.2);
            const diffL = okL[idx] - blurL[idx];
            const diffA = okA[idx] - blurA[idx];
            const diffB = okB[idx] - blurB[idx];
            const variance = Math.sqrt(diffL * diffL + (diffA * diffA + diffB * diffB) * 2.5);
            detailMap[idx] = edge * 0.65 + variance * 1.1;
        }
    }

    blurFloatGrid(detailMap, cols, rows, 2);
    const sortedDetail = Float32Array.from(detailMap).sort();
    const p95Detail = Math.max(1e-4, sortedDetail[Math.floor(cellCount * 0.95)]);
    for (let i = 0; i < cellCount; i++) {
        detailMap[i] = clamp(Math.pow(clamp(detailMap[i] / p95Detail, 0, 1), 0.78), 0, 1);
    }

    const alphaMask = new Uint8Array(cellCount);
    for (let i = 0; i < cellCount; i++) {
        alphaMask[i] = lowRes[i * 4 + 3] >= 50 ? 1 : 0;
    }

    const { labels, regionCount } = segmentColorRegions(
        okL,
        okA,
        okB,
        alphaMask,
        cols,
        rows,
        IMAGE_COLOR_FAMILIES
    );
    const { etfX, etfY, etfCoherency } = computeStructureTensorFlow(okL, okA, okB, cols, rows);
    const sharedEdt = new Float32Array(cellCount);

    const regionArea = new Int32Array(regionCount);
    const regionDetailSum = new Float64Array(regionCount);
    const regionSumR = new Float64Array(regionCount);
    const regionSumG = new Float64Array(regionCount);
    const regionSumB = new Float64Array(regionCount);
    const regionLumaSum = new Float64Array(regionCount);
    const regionCells: number[][] = Array.from({ length: regionCount }, () => []);

    for (let i = 0; i < cellCount; i++) {
        const reg = labels[i];
        if (reg < 0) continue;
        regionArea[reg]++;
        regionDetailSum[reg] += detailMap[i];
        regionCells[reg].push(i);
        const r = lowRes[i * 4];
        const g = lowRes[i * 4 + 1];
        const b = lowRes[i * 4 + 2];
        regionSumR[reg] += r;
        regionSumG[reg] += g;
        regionSumB[reg] += b;
        regionLumaSum[reg] += 0.299 * r + 0.587 * g + 0.114 * b;
    }

    const regionLoR = new Float64Array(regionCount);
    const regionLoG = new Float64Array(regionCount);
    const regionLoB = new Float64Array(regionCount);
    const regionLoCount = new Int32Array(regionCount);

    for (let i = 0; i < cellCount; i++) {
        const reg = labels[i];
        if (reg < 0 || regionArea[reg] === 0) continue;
        const avgLuma = regionLumaSum[reg] / regionArea[reg];
        const r = lowRes[i * 4];
        const g = lowRes[i * 4 + 1];
        const b = lowRes[i * 4 + 2];
        if (0.299 * r + 0.587 * g + 0.114 * b < avgLuma) {
            regionLoR[reg] += r;
            regionLoG[reg] += g;
            regionLoB[reg] += b;
            regionLoCount[reg]++;
        }
    }

    const regionToursList: ClosedTour[][] = new Array(regionCount);
    const regionIsWide = new Uint8Array(regionCount);
    const regionScaleMult = new Float32Array(regionCount);
    const regionWeights = new Array<number>(regionCount).fill(0);

    for (let reg = 0; reg < regionCount; reg++) {
        const area = regionArea[reg];
        if (area === 0) continue;

        const { tours: regionTours, maxDist, isWideInterior } = buildRegionConcentricTours(
            labels,
            cols,
            rows,
            reg,
            virtualWidth,
            virtualHeight,
            18,
            26,
            WIDE_INTERIOR_THRESHOLD_PX,
            sharedEdt
        );
        regionToursList[reg] = regionTours;
        regionIsWide[reg] = isWideInterior ? 1 : 0;

        if (settings.adaptiveSizing) {
            const avgDetail = regionDetailSum[reg] / area;
            const widthFactor = clamp((maxDist - 10) / 56, 0, 1);
            const openness = widthFactor * 0.60 + (1.0 - avgDetail) * 0.40;
            const scaleMult = lerp(DETAIL_SCALE_SMALL_MULTIPLIER, DETAIL_SCALE_LARGE_MULTIPLIER, openness);
            regionScaleMult[reg] = scaleMult;
            regionWeights[reg] = area / Math.pow(scaleMult, 1.85);
        } else {
            regionScaleMult[reg] = 1.0;
            regionWeights[reg] = area;
        }
    }

    const fishPerRegion = allocateFishCounts(regionWeights, settings.backgroundCount);

    if (settings.adaptiveSizing) {
        let weightedSqSum = 0;
        let allocatedSum = 0;
        for (let reg = 0; reg < regionCount; reg++) {
            const fc = fishPerRegion[reg];
            if (fc <= 0) continue;
            const sm = regionScaleMult[reg];
            weightedSqSum += fc * sm * sm;
            allocatedSum += fc;
        }
        const rmsScale = Math.sqrt(weightedSqSum / Math.max(1, allocatedSum));
        const normFactor = clamp(1.08 / Math.max(0.45, rmsScale), 1.0, 1.32);
        for (let reg = 0; reg < regionCount; reg++) {
            regionScaleMult[reg] *= normFactor;
        }
    }
    const seeds: FishSeed[] = [];
    const pt: [number, number] = [0, 0];
    const cellW = virtualWidth / cols;
    const cellH = virtualHeight / rows;

    for (let reg = 0; reg < regionCount; reg++) {
        const fishCount = fishPerRegion[reg];
        const area = regionArea[reg];
        if (fishCount <= 0 || area === 0) continue;

        const regionTours = regionToursList[reg];
        const isWideInterior = regionIsWide[reg] === 1;
        const baseScale = settings.backgroundScale * regionScaleMult[reg];

        const meanColor: [number, number, number] = [
            regionSumR[reg] / (area * 255),
            regionSumG[reg] / (area * 255),
            regionSumB[reg] / (area * 255)
        ];
        const loColor: [number, number, number] = regionLoCount[reg] > 0
            ? [
                regionLoR[reg] / (regionLoCount[reg] * 255),
                regionLoG[reg] / (regionLoCount[reg] * 255),
                regionLoB[reg] / (regionLoCount[reg] * 255)
            ]
            : [meanColor[0] * 0.72, meanColor[1] * 0.72, meanColor[2] * 0.72];

        const rimFishCount = isWideInterior
            ? Math.max(1, Math.min(fishCount, Math.round(fishCount * 0.38)))
            : fishCount;
        const freeFishCount = fishCount - rimFishCount;

        const fishPerLoop = allocateFishCounts(
            regionTours.map((t) => Math.max(1, t.totalLength)),
            rimFishCount
        );

        const rimScaleFactor = settings.adaptiveSizing && isWideInterior ? 0.84 : 1.0;
        const interiorScaleFactor = settings.adaptiveSizing && isWideInterior ? 1.10 : 1.0;

        for (let lIdx = 0; lIdx < regionTours.length; lIdx++) {
            const loopFish = fishPerLoop[lIdx];
            if (loopFish <= 0) continue;

            const tour = regionTours[lIdx];
            const tourIndex = tours.length;
            tours.push(tour);

            for (let i = 0; i < loopFish; i++) {
                const tourOffset = ((i + 0.5) / loopFish) * tour.totalLength;
                sampleClosedTour(tour, tourOffset, pt);

                const jitter = settings.adaptiveSizing ? (0.90 + Math.random() * 0.20) : 1.0;
                const scale = clamp(baseScale * rimScaleFactor * jitter, 0.14, 1.35);
                const sampleRadius = Math.max(7, 16 * scale);

                const localPalette = extractRegionPalette(
                    bgPixels,
                    virtualWidth,
                    virtualHeight,
                    pt[0],
                    pt[1],
                    sampleRadius
                );

                const bodyColor: [number, number, number] = [
                    lerp(meanColor[0], localPalette.primary[0], 0.60),
                    lerp(meanColor[1], localPalette.primary[1], 0.60),
                    lerp(meanColor[2], localPalette.primary[2], 0.60)
                ];
                const finColor: [number, number, number] = [
                    lerp(loColor[0], localPalette.secondary[0], 0.60),
                    lerp(loColor[1], localPalette.secondary[1], 0.60),
                    lerp(loColor[2], localPalette.secondary[2], 0.60)
                ];

                seeds.push({
                    homeX: pt[0],
                    homeY: pt[1],
                    bodyColor,
                    finColor,
                    spotCoverage: localPalette.spotCoverage,
                    scale,
                    tourIndex,
                    tourOffset,
                    tourDirection: 1,
                    regionId: reg,
                    isForeground: false
                });
            }
        }

        if (freeFishCount > 0) {
            const cells = regionCells[reg];
            const interiorCells = cells.filter((idx) => sharedEdt[idx] >= 18);
            const pool = interiorCells.length > 0 ? interiorCells : cells;

            for (let i = 0; i < freeFishCount; i++) {
                const pick = pool[Math.floor(((i + 0.5) / freeFishCount) * pool.length)];
                const r = Math.floor(pick / cols);
                const c = pick - r * cols;
                const x = (c + 0.2 + Math.random() * 0.6) * cellW;
                const y = (r + 0.2 + Math.random() * 0.6) * cellH;

                const jitter = settings.adaptiveSizing ? (0.88 + Math.random() * 0.24) : 1.0;
                const scale = clamp(baseScale * interiorScaleFactor * jitter, 0.16, 1.45);
                const sampleRadius = Math.max(8, 18 * scale);

                const localPalette = extractRegionPalette(
                    bgPixels,
                    virtualWidth,
                    virtualHeight,
                    x,
                    y,
                    sampleRadius
                );

                const bodyColor: [number, number, number] = [
                    lerp(meanColor[0], localPalette.primary[0], 0.60),
                    lerp(meanColor[1], localPalette.primary[1], 0.60),
                    lerp(meanColor[2], localPalette.primary[2], 0.60)
                ];
                const finColor: [number, number, number] = [
                    lerp(loColor[0], localPalette.secondary[0], 0.60),
                    lerp(loColor[1], localPalette.secondary[1], 0.60),
                    lerp(loColor[2], localPalette.secondary[2], 0.60)
                ];

                seeds.push({
                    homeX: x,
                    homeY: y,
                    bodyColor,
                    finColor,
                    spotCoverage: localPalette.spotCoverage,
                    scale,
                    tourIndex: -1,
                    tourOffset: 0,
                    tourDirection: 1,
                    regionId: reg,
                    isForeground: false
                });
            }
        }
    }

    seeds.sort((a, b) => b.scale - a.scale);
    return {
        seeds,
        regionField: { cols, rows, labels, edt: sharedEdt, etfX, etfY, etfCoherency }
    };
}

function buildTextSeedsAndTours(
    textCanvas: HTMLCanvasElement,
    virtualWidth: number,
    virtualHeight: number,
    settings: SpawnSettings,
    tours: ClosedTour[]
): FishSeed[] {
    const aspect = virtualHeight / Math.max(1, virtualWidth);
    const cols = TEXT_SDF_RESOLUTION;
    const rows = Math.max(32, Math.round(TEXT_SDF_RESOLUTION * aspect));
    const cellCount = cols * rows;

    const pixels = downsampleCanvas(textCanvas, cols, rows);
    const mask = new Uint8Array(cellCount);
    for (let i = 0; i < cellCount; i++) {
        mask[i] = pixels[i * 4 + 3] > 100 ? 1 : 0;
    }

    const { labels, count: regionCount } = labelConnectedRegions(mask, cols, rows);
    if (regionCount === 0) return [];

    const cellW = virtualWidth / cols;
    const cellH = virtualHeight / rows;

    const regionCellsX: number[][] = Array.from({ length: regionCount }, () => []);
    const regionCellsY: number[][] = Array.from({ length: regionCount }, () => []);

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const label = labels[r * cols + c];
            if (label <= 0) continue;
            regionCellsX[label - 1].push((c + 0.5) * cellW);
            regionCellsY[label - 1].push((r + 0.5) * cellH);
        }
    }

    const regionWeights = regionCellsX.map((arr) => Math.pow(arr.length, 0.82));
    const fishPerRegion = allocateFishCounts(regionWeights, settings.foregroundCount);

    const gradientStart = hexToRgbNormalized(settings.gradientStart);
    const gradientEnd = hexToRgbNormalized(settings.gradientEnd);
    const seeds: FishSeed[] = [];
    const pt: [number, number] = [0, 0];

    for (let rIdx = 0; rIdx < regionCount; rIdx++) {
        const fishCount = fishPerRegion[rIdx];
        const sampleCount = regionCellsX[rIdx].length;
        if (fishCount <= 0 || sampleCount === 0) continue;

        const targetLabel = rIdx + 1;
        const { tours: glyphTours } = buildRegionConcentricTours(labels, cols, rows, targetLabel, virtualWidth, virtualHeight);
        const loopWeights = glyphTours.map((t) => Math.max(1, t.totalLength));
        const fishPerLoop = allocateFishCounts(loopWeights, fishCount);
        const tourDirection = rIdx % 2 === 0 ? 1 : -1;

        for (let lIdx = 0; lIdx < glyphTours.length; lIdx++) {
            const loopFish = fishPerLoop[lIdx];
            if (loopFish <= 0) continue;

            const tour = glyphTours[lIdx];
            const tourIndex = tours.length;
            tours.push(tour);

            for (let i = 0; i < loopFish; i++) {
                const tourOffset = ((i + 0.5) / loopFish) * tour.totalLength;
                sampleClosedTour(tour, tourOffset, pt);

                let bodyColor: [number, number, number] = [1.0, 0.42, 0.05];
                let finColor: [number, number, number] = [0.95, 0.82, 0.11];

                if (settings.textColorMode === "gradient") {
                    const t = clamp(pt[0] / virtualWidth, 0, 1);
                    const inverseT = 1.0 - t;
                    bodyColor = [
                        lerp(gradientStart[0], gradientEnd[0], t),
                        lerp(gradientStart[1], gradientEnd[1], t),
                        lerp(gradientStart[2], gradientEnd[2], t)
                    ];
                    finColor = [
                        lerp(gradientStart[0], gradientEnd[0], inverseT),
                        lerp(gradientStart[1], gradientEnd[1], inverseT),
                        lerp(gradientStart[2], gradientEnd[2], inverseT)
                    ];
                }

                const jitter = settings.adaptiveSizing ? (0.90 + Math.random() * 0.20) : 1.0;
                seeds.push({
                    homeX: pt[0],
                    homeY: pt[1],
                    bodyColor,
                    finColor,
                    spotCoverage: 0.55,
                    scale: clamp(settings.foregroundScale * jitter, 0.12, 1.35),
                    tourIndex,
                    tourOffset,
                    tourDirection,
                    regionId: -1,
                    isForeground: true
                });
            }
        }
    }

    return seeds;
}

export async function analyzeScene(settings: SpawnSettings): Promise<AnalysisResult> {
    const hasBackgroundImage = settings.mode === "image" || settings.mode === "composite";
    const hasForegroundText = settings.mode === "text" || settings.mode === "composite";

    let virtualWidth = DEFAULT_VIRTUAL_WIDTH;
    let virtualHeight = DEFAULT_VIRTUAL_HEIGHT;
    const tours: ClosedTour[] = [];
    const seeds: FishSeed[] = [];
    let regionField: RegionField | undefined;

    if (hasBackgroundImage) {
        const imageUrl = settings.imageUrl.startsWith("http") ? settings.imageUrl : DEFAULT_IMAGE_URL;
        const loadedImage = await loadImageWithCorsFallback(imageUrl);
        virtualWidth = loadedImage.naturalWidth;
        virtualHeight = loadedImage.naturalHeight;

        if (virtualWidth > MAX_IMAGE_RESOLUTION || virtualHeight > MAX_IMAGE_RESOLUTION) {
            const downscale = MAX_IMAGE_RESOLUTION / Math.max(virtualWidth, virtualHeight);
            virtualWidth = Math.round(virtualWidth * downscale);
            virtualHeight = Math.round(virtualHeight * downscale);
        }

        const bgCanvas = renderBackgroundCanvas(loadedImage, virtualWidth, virtualHeight);
        const bgPixels = bgCanvas.getContext("2d")!.getImageData(0, 0, virtualWidth, virtualHeight).data;
        const bgResult = buildImageSeedsAndTours(bgCanvas, bgPixels, virtualWidth, virtualHeight, settings, tours);
        seeds.push(...bgResult.seeds);
        regionField = bgResult.regionField;
    }

    if (hasForegroundText) {
        const textCanvas = renderTextCanvas(settings, virtualWidth, virtualHeight);
        seeds.push(...buildTextSeedsAndTours(textCanvas, virtualWidth, virtualHeight, settings, tours));
    }

    return {
        seeds,
        fieldGrid: { tours, virtualWidth, virtualHeight, regionField }
    };
}
