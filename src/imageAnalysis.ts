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
import {
    blurFloatGrid,
    clamp,
    hexToRgbNormalized,
    lerp,
    rgbChroma,
    rgbNormalizedToOklab,
    rgbToLuma
} from "./math";
import { computeStructureTensorFlow, segmentColorRegions, type OklabChannels } from "./segmentation";
import { buildRegionConcentricTours, sampleClosedTour, type ClosedTour } from "./tours";
import type { AnalysisResult, FishSeed, RegionField, SpawnSettings } from "./types";

const IMAGE_COLOR_FAMILIES = 14;
// Observed in 7-image tests: 24px + min 65 cells lets wind/sky ribbons flow freely while keeping stars and small subjects crisp.
const WIDE_INTERIOR_THRESHOLD_PX = 24;
const WIDE_INTERIOR_MIN_CELLS = 65;
const OPAQUE_ALPHA_THRESHOLD = 50;
const TEXT_ALPHA_THRESHOLD = 100;
const MIN_GRID_ROWS = 32;

const IMAGE_MIN_RING_STEP = 18;
const IMAGE_MAX_RING_STEP = 26;
const WIDE_RIM_FISH_RATIO = 0.36;
const WIDE_RIM_SCALE_FACTOR = 0.84;
const WIDE_INTERIOR_SCALE_FACTOR = 1.10;
const INTERIOR_MIN_EDT_PX = 14;
const LOCAL_COLOR_BLEND = 0.60;

const DETAIL_WIDTH_OFFSET_PX = 10;
const DETAIL_WIDTH_RANGE_PX = 56;
const DETAIL_WIDTH_WEIGHT = 0.60;
const DETAIL_FLATNESS_WEIGHT = 0.40;
const AREA_CONSERVATION_EXPONENT = 1.85;
const TARGET_RMS_SCALE = 1.08;
const MIN_RMS_NORM_FACTOR = 1.0;
const MAX_RMS_NORM_FACTOR = 1.32;

type RgbColor = [number, number, number];

interface TilePalette {
    primary: RgbColor;
    secondary: RgbColor;
    spotCoverage: number;
}

interface RegionSummary {
    area: Int32Array;
    detailSum: Float64Array;
    meanColors: RgbColor[];
    darkColors: RgbColor[];
    cells: number[][];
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

/**
 * Renders multi-line text centered on a canvas, scaled to stay inside safe margins.
 */
function renderTextCanvas(settings: SpawnSettings, width: number, height: number): HTMLCanvasElement {
    const referenceFontPx = 100;
    const fitWidthRatio = 0.78;
    const fitHeightRatio = 0.70;
    const maxSafeWidthRatio = 0.90;
    const maxSafeHeightRatio = 0.86;
    const lineHeightRatio = 1.2;

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true })!;

    context.clearRect(0, 0, width, height);
    context.fillStyle = "#ffffff";

    const textString = settings.textValue || "KOI";
    const lines = textString.split("\\n");

    context.font = `bold ${referenceFontPx}px sans-serif, monospace`;
    let maxMeasuredWidth = 1;
    for (const line of lines) {
        const measured = context.measureText(line).width;
        if (measured > maxMeasuredWidth) maxMeasuredWidth = measured;
    }

    const widthPerPx = maxMeasuredWidth / referenceFontPx;
    const fitWidthFont = (width * fitWidthRatio) / widthPerPx;
    const fitHeightFont = (height * fitHeightRatio) / (lines.length * 1.18);
    const maxSafeWidthFont = (width * maxSafeWidthRatio) / widthPerPx;
    const maxSafeHeightFont = (height * maxSafeHeightRatio) / (lines.length * 1.12);
    const fontSize = Math.min(
        Math.min(fitWidthFont, fitHeightFont) * settings.textSizeMultiplier,
        maxSafeWidthFont,
        maxSafeHeightFont
    );

    context.font = `bold ${fontSize}px sans-serif, monospace`;
    context.textAlign = "center";
    context.textBaseline = "middle";

    const lineHeight = fontSize * lineHeightRatio;
    const startY = height * 0.5 - ((lines.length - 1) * lineHeight) * 0.5;
    for (let i = 0; i < lines.length; i++) {
        context.fillText(lines[i], width * 0.5, startY + i * lineHeight);
    }

    return canvas;
}

/**
 * Samples a local pixel patch to extract a two-tone body and spot palette for one koi.
 */
function extractRegionPalette(
    pixels: Uint8ClampedArray,
    imageWidth: number,
    imageHeight: number,
    centerX: number,
    centerY: number,
    radius: number
): TilePalette {
    const sampleGridDivs = 5;
    const chromaWeightScale = 0.015;
    const fallbackDarkScale = 0.72;
    const secondaryBlendToPrimary = 0.45;
    const minSpotCoverage = 0.5;
    const maxSpotCoverage = 0.8;

    const x0 = clamp(Math.floor(centerX - radius), 0, imageWidth - 1);
    const y0 = clamp(Math.floor(centerY - radius), 0, imageHeight - 1);
    const x1 = clamp(Math.ceil(centerX + radius), x0 + 1, imageWidth);
    const y1 = clamp(Math.ceil(centerY + radius), y0 + 1, imageHeight);

    const stepX = Math.max(1, Math.floor((x1 - x0) / sampleGridDivs));
    const stepY = Math.max(1, Math.floor((y1 - y0) / sampleGridDivs));

    let meanR = 0, meanG = 0, meanB = 0, meanWeight = 0, meanLuma = 0, count = 0;

    for (let y = y0; y < y1; y += stepY) {
        for (let x = x0; x < x1; x += stepX) {
            const offset = (y * imageWidth + x) * 4;
            if (pixels[offset + 3] < OPAQUE_ALPHA_THRESHOLD) continue;

            const r = pixels[offset];
            const g = pixels[offset + 1];
            const b = pixels[offset + 2];
            const weight = 1.0 + rgbChroma(r, g, b) * chromaWeightScale;

            meanR += r * weight;
            meanG += g * weight;
            meanB += b * weight;
            meanWeight += weight;
            meanLuma += rgbToLuma(r, g, b);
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
            if (pixels[offset + 3] < OPAQUE_ALPHA_THRESHOLD) continue;

            const r = pixels[offset];
            const g = pixels[offset + 1];
            const b = pixels[offset + 2];

            if (rgbToLuma(r, g, b) >= avgLuma) {
                highR += r; highG += g; highB += b; highCount++;
            } else {
                lowR += r; lowG += g; lowB += b; lowCount++;
            }
        }
    }

    const dominant: RgbColor = [
        meanR / (meanWeight * 255),
        meanG / (meanWeight * 255),
        meanB / (meanWeight * 255)
    ];

    if (highCount === 0 || lowCount === 0) {
        return {
            primary: dominant,
            secondary: [
                dominant[0] * fallbackDarkScale,
                dominant[1] * fallbackDarkScale,
                dominant[2] * fallbackDarkScale
            ],
            spotCoverage: 0.65
        };
    }

    const highColor: RgbColor = [highR / (highCount * 255), highG / (highCount * 255), highB / (highCount * 255)];
    const lowColor: RgbColor = [lowR / (lowCount * 255), lowG / (lowCount * 255), lowB / (lowCount * 255)];

    const highIsPrimary = highCount >= lowCount;
    const primary = highIsPrimary ? highColor : lowColor;
    const rawSecondary = highIsPrimary ? lowColor : highColor;
    const secondary: RgbColor = [
        lerp(rawSecondary[0], primary[0], secondaryBlendToPrimary),
        lerp(rawSecondary[1], primary[1], secondaryBlendToPrimary),
        lerp(rawSecondary[2], primary[2], secondaryBlendToPrimary)
    ];

    return {
        primary,
        secondary,
        spotCoverage: clamp((highIsPrimary ? highCount : lowCount) / (highCount + lowCount), minSpotCoverage, maxSpotCoverage)
    };
}

/**
 * Distributes an integer fish budget proportionally across weighted buckets.
 */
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

function buildOklabGrid(lowRes: Uint8ClampedArray, cellCount: number): { oklab: OklabChannels; alphaMask: Uint8Array } {
    const L = new Float32Array(cellCount);
    const A = new Float32Array(cellCount);
    const B = new Float32Array(cellCount);
    const alphaMask = new Uint8Array(cellCount);

    for (let i = 0; i < cellCount; i++) {
        const offset = i * 4;
        const [l, a, b] = rgbNormalizedToOklab(lowRes[offset] / 255, lowRes[offset + 1] / 255, lowRes[offset + 2] / 255);
        L[i] = l;
        A[i] = a;
        B[i] = b;
        alphaMask[i] = lowRes[offset + 3] >= OPAQUE_ALPHA_THRESHOLD ? 1 : 0;
    }

    return { oklab: { L, A, B }, alphaMask };
}

/**
 * Estimates normalized local visual detail (0 = flat, 1 = high-frequency detail) per grid cell.
 */
function computeDetailMap(oklab: OklabChannels, cols: number, rows: number): Float32Array {
    const edgeChromaWeight = 2.2;
    const varianceChromaWeight = 2.5;
    const edgeMix = 0.65;
    const varianceMix = 1.1;
    const detailBlurPasses = 2;
    const p95Quantile = 0.95;
    const responseGamma = 0.78;

    const cellCount = cols * rows;
    const blurL = new Float32Array(oklab.L);
    const blurA = new Float32Array(oklab.A);
    const blurB = new Float32Array(oklab.B);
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

            const dLx = oklab.L[right] - oklab.L[left];
            const dLy = oklab.L[bottom] - oklab.L[top];
            const dAx = oklab.A[right] - oklab.A[left];
            const dAy = oklab.A[bottom] - oklab.A[top];
            const dBx = oklab.B[right] - oklab.B[left];
            const dBy = oklab.B[bottom] - oklab.B[top];

            const edge = Math.sqrt(
                dLx * dLx + dLy * dLy + (dAx * dAx + dAy * dAy + dBx * dBx + dBy * dBy) * edgeChromaWeight
            );
            const diffL = oklab.L[idx] - blurL[idx];
            const diffA = oklab.A[idx] - blurA[idx];
            const diffB = oklab.B[idx] - blurB[idx];
            const variance = Math.sqrt(diffL * diffL + (diffA * diffA + diffB * diffB) * varianceChromaWeight);
            detailMap[idx] = edge * edgeMix + variance * varianceMix;
        }
    }

    blurFloatGrid(detailMap, cols, rows, detailBlurPasses);
    const sortedDetail = Float32Array.from(detailMap).sort();
    const p95Detail = Math.max(1e-4, sortedDetail[Math.floor(cellCount * p95Quantile)]);
    for (let i = 0; i < cellCount; i++) {
        detailMap[i] = clamp(Math.pow(clamp(detailMap[i] / p95Detail, 0, 1), responseGamma), 0, 1);
    }

    return detailMap;
}

function summarizeRegions(
    labels: Int32Array,
    regionCount: number,
    lowRes: Uint8ClampedArray,
    detailMap: Float32Array
): RegionSummary {
    const fallbackDarkScale = 0.72;
    const area = new Int32Array(regionCount);
    const detailSum = new Float64Array(regionCount);
    const sumR = new Float64Array(regionCount);
    const sumG = new Float64Array(regionCount);
    const sumB = new Float64Array(regionCount);
    const lumaSum = new Float64Array(regionCount);
    const cells: number[][] = Array.from({ length: regionCount }, () => []);

    for (let i = 0; i < labels.length; i++) {
        const reg = labels[i];
        if (reg < 0) continue;
        area[reg]++;
        detailSum[reg] += detailMap[i];
        cells[reg].push(i);
        const r = lowRes[i * 4];
        const g = lowRes[i * 4 + 1];
        const b = lowRes[i * 4 + 2];
        sumR[reg] += r;
        sumG[reg] += g;
        sumB[reg] += b;
        lumaSum[reg] += rgbToLuma(r, g, b);
    }

    const loR = new Float64Array(regionCount);
    const loG = new Float64Array(regionCount);
    const loB = new Float64Array(regionCount);
    const loCount = new Int32Array(regionCount);

    for (let i = 0; i < labels.length; i++) {
        const reg = labels[i];
        if (reg < 0 || area[reg] === 0) continue;
        const avgLuma = lumaSum[reg] / area[reg];
        const r = lowRes[i * 4];
        const g = lowRes[i * 4 + 1];
        const b = lowRes[i * 4 + 2];
        if (rgbToLuma(r, g, b) < avgLuma) {
            loR[reg] += r;
            loG[reg] += g;
            loB[reg] += b;
            loCount[reg]++;
        }
    }

    const meanColors: RgbColor[] = new Array(regionCount);
    const darkColors: RgbColor[] = new Array(regionCount);
    for (let reg = 0; reg < regionCount; reg++) {
        if (area[reg] === 0) {
            meanColors[reg] = [0.5, 0.5, 0.5];
            darkColors[reg] = [0.36, 0.36, 0.36];
            continue;
        }
        const invArea = 1 / (area[reg] * 255);
        const mean: RgbColor = [sumR[reg] * invArea, sumG[reg] * invArea, sumB[reg] * invArea];
        meanColors[reg] = mean;
        darkColors[reg] = loCount[reg] > 0
            ? [loR[reg] / (loCount[reg] * 255), loG[reg] / (loCount[reg] * 255), loB[reg] / (loCount[reg] * 255)]
            : [mean[0] * fallbackDarkScale, mean[1] * fallbackDarkScale, mean[2] * fallbackDarkScale];
    }

    return { area, detailSum, meanColors, darkColors, cells };
}

/**
 * Normalizes per-region scale multipliers so busy images keep full canvas coverage.
 */
function normalizeRegionScales(regionScaleMult: Float32Array, fishPerRegion: number[]): void {
    let weightedSqSum = 0;
    let allocatedSum = 0;

    for (let reg = 0; reg < regionScaleMult.length; reg++) {
        const fc = fishPerRegion[reg];
        if (fc <= 0) continue;
        const sm = regionScaleMult[reg];
        weightedSqSum += fc * sm * sm;
        allocatedSum += fc;
    }

    const rmsScale = Math.sqrt(weightedSqSum / Math.max(1, allocatedSum));
    const normFactor = clamp(TARGET_RMS_SCALE / Math.max(0.45, rmsScale), MIN_RMS_NORM_FACTOR, MAX_RMS_NORM_FACTOR);
    for (let reg = 0; reg < regionScaleMult.length; reg++) {
        regionScaleMult[reg] *= normFactor;
    }
}

function createImageFishSeed(
    bgPixels: Uint8ClampedArray,
    virtualWidth: number,
    virtualHeight: number,
    x: number,
    y: number,
    scale: number,
    sampleRadius: number,
    regionMean: RgbColor,
    regionDark: RgbColor,
    regionId: number,
    tourIndex: number,
    tourOffset: number
): FishSeed {
    const localPalette = extractRegionPalette(bgPixels, virtualWidth, virtualHeight, x, y, sampleRadius);
    const bodyColor: RgbColor = [
        lerp(regionMean[0], localPalette.primary[0], LOCAL_COLOR_BLEND),
        lerp(regionMean[1], localPalette.primary[1], LOCAL_COLOR_BLEND),
        lerp(regionMean[2], localPalette.primary[2], LOCAL_COLOR_BLEND)
    ];
    const finColor: RgbColor = [
        lerp(regionDark[0], localPalette.secondary[0], LOCAL_COLOR_BLEND),
        lerp(regionDark[1], localPalette.secondary[1], LOCAL_COLOR_BLEND),
        lerp(regionDark[2], localPalette.secondary[2], LOCAL_COLOR_BLEND)
    ];

    return {
        homeX: x,
        homeY: y,
        bodyColor,
        finColor,
        spotCoverage: localPalette.spotCoverage,
        scale,
        tourIndex,
        tourOffset,
        tourDirection: 1,
        regionId,
        isForeground: false
    };
}

/**
 * Segments a background image into color regions, builds tours, and generates koi seeds.
 */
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
    const rows = Math.max(MIN_GRID_ROWS, Math.round(FIELD_GRID_RESOLUTION * aspect));
    const cellCount = cols * rows;

    const lowRes = downsampleCanvas(bgCanvas, cols, rows);
    const { oklab, alphaMask } = buildOklabGrid(lowRes, cellCount);
    const detailMap = computeDetailMap(oklab, cols, rows);
    const { labels, regionCount } = segmentColorRegions(
        oklab.L, oklab.A, oklab.B, alphaMask, cols, rows, IMAGE_COLOR_FAMILIES
    );
    const { etfX, etfY, etfCoherency } = computeStructureTensorFlow(oklab.L, oklab.A, oklab.B, cols, rows);
    const sharedEdt = new Float32Array(cellCount);
    const summary = summarizeRegions(labels, regionCount, lowRes, detailMap);

    const regionToursList: ClosedTour[][] = new Array(regionCount);
    const regionIsWide = new Uint8Array(regionCount);
    const regionScaleMult = new Float32Array(regionCount);
    const regionWeights = new Array<number>(regionCount).fill(0);

    for (let reg = 0; reg < regionCount; reg++) {
        const area = summary.area[reg];
        if (area === 0) continue;

        const wideThresh = area >= WIDE_INTERIOR_MIN_CELLS ? WIDE_INTERIOR_THRESHOLD_PX : Infinity;
        const { tours: regionTours, maxDist, isWideInterior } = buildRegionConcentricTours(
            labels,
            cols,
            rows,
            reg,
            virtualWidth,
            virtualHeight,
            IMAGE_MIN_RING_STEP,
            IMAGE_MAX_RING_STEP,
            wideThresh,
            sharedEdt
        );
        regionToursList[reg] = regionTours;
        regionIsWide[reg] = isWideInterior ? 1 : 0;

        if (settings.adaptiveSizing) {
            const avgDetail = summary.detailSum[reg] / area;
            const widthFactor = clamp((maxDist - DETAIL_WIDTH_OFFSET_PX) / DETAIL_WIDTH_RANGE_PX, 0, 1);
            const openness = widthFactor * DETAIL_WIDTH_WEIGHT + (1.0 - avgDetail) * DETAIL_FLATNESS_WEIGHT;
            const scaleMult = lerp(DETAIL_SCALE_SMALL_MULTIPLIER, DETAIL_SCALE_LARGE_MULTIPLIER, openness);
            regionScaleMult[reg] = scaleMult;
            regionWeights[reg] = area / Math.pow(scaleMult, AREA_CONSERVATION_EXPONENT);
        } else {
            regionScaleMult[reg] = 1.0;
            regionWeights[reg] = area;
        }
    }

    const fishPerRegion = allocateFishCounts(regionWeights, settings.backgroundCount);
    if (settings.adaptiveSizing) {
        normalizeRegionScales(regionScaleMult, fishPerRegion);
    }

    const seeds: FishSeed[] = [];
    const pt: [number, number] = [0, 0];
    const cellW = virtualWidth / cols;
    const cellH = virtualHeight / rows;

    for (let reg = 0; reg < regionCount; reg++) {
        const fishCount = fishPerRegion[reg];
        if (fishCount <= 0 || summary.area[reg] === 0) continue;

        const regionTours = regionToursList[reg];
        const isWide = regionIsWide[reg] === 1;
        const baseScale = settings.backgroundScale * regionScaleMult[reg];
        const rimFishCount = isWide ? Math.max(1, Math.min(fishCount, Math.round(fishCount * WIDE_RIM_FISH_RATIO))) : fishCount;
        const freeFishCount = fishCount - rimFishCount;

        const fishPerLoop = allocateFishCounts(regionTours.map((t) => Math.max(1, t.totalLength)), rimFishCount);
        const rimScaleFactor = settings.adaptiveSizing && isWide ? WIDE_RIM_SCALE_FACTOR : 1.0;
        const interiorScaleFactor = settings.adaptiveSizing && isWide ? WIDE_INTERIOR_SCALE_FACTOR : 1.0;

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
                seeds.push(createImageFishSeed(
                    bgPixels, virtualWidth, virtualHeight,
                    pt[0], pt[1], scale, Math.max(7, 16 * scale),
                    summary.meanColors[reg], summary.darkColors[reg],
                    reg, tourIndex, tourOffset
                ));
            }
        }

        if (freeFishCount > 0) {
            const cells = summary.cells[reg];
            const interiorCells = cells.filter((idx) => sharedEdt[idx] >= INTERIOR_MIN_EDT_PX);
            const pool = interiorCells.length > 0 ? interiorCells : cells;

            for (let i = 0; i < freeFishCount; i++) {
                const pick = pool[Math.floor(((i + 0.5) / freeFishCount) * pool.length)];
                const r = Math.floor(pick / cols);
                const c = pick - r * cols;
                const x = (c + 0.2 + Math.random() * 0.6) * cellW;
                const y = (r + 0.2 + Math.random() * 0.6) * cellH;
                const jitter = settings.adaptiveSizing ? (0.88 + Math.random() * 0.24) : 1.0;
                const scale = clamp(baseScale * interiorScaleFactor * jitter, 0.16, 1.45);
                seeds.push(createImageFishSeed(
                    bgPixels, virtualWidth, virtualHeight,
                    x, y, scale, Math.max(8, 18 * scale),
                    summary.meanColors[reg], summary.darkColors[reg],
                    reg, -1, 0
                ));
            }
        }
    }

    // Draw large background regions first so small focal features (stars, eyes, subjects) stay visible on top.
    seeds.sort((a, b) => {
        const areaA = a.regionId >= 0 ? summary.area[a.regionId] : 0;
        const areaB = b.regionId >= 0 ? summary.area[b.regionId] : 0;
        if (areaA !== areaB) return areaB - areaA;
        return b.scale - a.scale;
    });
    return {
        seeds,
        regionField: { cols, rows, labels, edt: sharedEdt, etfX, etfY, etfCoherency }
    };
}

/**
 * Extracts glyph silhouettes from rendered text and generates concentric foreground koi seeds.
 */
function buildTextSeedsAndTours(
    textCanvas: HTMLCanvasElement,
    virtualWidth: number,
    virtualHeight: number,
    settings: SpawnSettings,
    tours: ClosedTour[]
): FishSeed[] {
    const defaultKoiBody: RgbColor = [1.0, 0.42, 0.05];
    const defaultKoiFin: RgbColor = [0.95, 0.82, 0.11];
    const glyphWeightExponent = 0.82;

    const aspect = virtualHeight / Math.max(1, virtualWidth);
    const cols = TEXT_SDF_RESOLUTION;
    const rows = Math.max(MIN_GRID_ROWS, Math.round(TEXT_SDF_RESOLUTION * aspect));
    const cellCount = cols * rows;

    const pixels = downsampleCanvas(textCanvas, cols, rows);
    const mask = new Uint8Array(cellCount);
    for (let i = 0; i < cellCount; i++) {
        mask[i] = pixels[i * 4 + 3] > TEXT_ALPHA_THRESHOLD ? 1 : 0;
    }

    const { labels, count: regionCount } = labelConnectedRegions(mask, cols, rows);
    if (regionCount === 0) return [];

    const regionCellCounts = new Int32Array(regionCount);
    for (let i = 0; i < cellCount; i++) {
        const label = labels[i];
        if (label > 0) regionCellCounts[label - 1]++;
    }

    const regionWeights = Array.from(regionCellCounts, (n) => Math.pow(n, glyphWeightExponent));
    const fishPerRegion = allocateFishCounts(regionWeights, settings.foregroundCount);

    const gradientStart = hexToRgbNormalized(settings.gradientStart);
    const gradientEnd = hexToRgbNormalized(settings.gradientEnd);
    const seeds: FishSeed[] = [];
    const pt: [number, number] = [0, 0];

    for (let rIdx = 0; rIdx < regionCount; rIdx++) {
        const fishCount = fishPerRegion[rIdx];
        if (fishCount <= 0 || regionCellCounts[rIdx] === 0) continue;

        const targetLabel = rIdx + 1;
        const { tours: glyphTours } = buildRegionConcentricTours(labels, cols, rows, targetLabel, virtualWidth, virtualHeight);
        const fishPerLoop = allocateFishCounts(glyphTours.map((t) => Math.max(1, t.totalLength)), fishCount);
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

                let bodyColor: RgbColor = defaultKoiBody;
                let finColor: RgbColor = defaultKoiFin;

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

/**
 * Loads the active image and text layers, returning koi seeds and navigation fields.
 */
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
