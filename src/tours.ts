import { computeRegionEdt } from "./distanceTransform";
import { clamp } from "./math";

const DIR_DX = [1, 0, -1, 0] as const;
const DIR_DY = [0, 1, 0, -1] as const;

const MIN_RAW_LOOP_CORNERS = 6;
const MIN_TOUR_POINTS = 16;
const MAX_TOUR_POINTS = 280;
const RESAMPLE_CORNERS_PER_POINT = 2.5;
const INSET_RETRY_FRACTIONS = [1.0, 0.6, 0.3] as const;
const SMOOTH_PASSES = 4;
const SMOOTH_NEIGHBOR_WEIGHT = 0.22;
const SMOOTH_CENTER_WEIGHT = 0.56;
const MIN_TOUR_LENGTH_CELLS = 4;
// Observed in 7-image tests: skips pinched inner puddles shorter than ~14 cells that trap fish in tight eddies.
const MIN_INNER_TOUR_LENGTH_CELLS = 14;

export interface ClosedTour {
    pointsX: Float32Array;
    pointsY: Float32Array;
    cumulativeLengths: Float32Array;
    totalLength: number;
    count: number;
}

export interface RegionTourResult {
    tours: ClosedTour[];
    maxDist: number;
    isWideInterior: boolean;
}

type CellPredicate = (col: number, row: number) => boolean;

function edgeHasInteriorOnRight(isInside: CellPredicate, vx: number, vy: number, dir: number): boolean {
    if (dir === 0) return isInside(vx, vy) && !isInside(vx, vy - 1);
    if (dir === 1) return isInside(vx - 1, vy) && !isInside(vx, vy);
    if (dir === 2) return isInside(vx - 1, vy - 1) && !isInside(vx - 1, vy);
    return isInside(vx, vy - 1) && !isInside(vx - 1, vy - 1);
}

/**
 * Walks one closed boundary contour along grid edges, keeping interior cells on the right.
 */
function walkBoundaryCorners(
    isInside: CellPredicate,
    visitedEdges: Uint8Array,
    vCols: number,
    vx0: number,
    vy0: number,
    dir0: number,
    maxSteps: number
): { cornerX: number[]; cornerY: number[] } {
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

        vx += DIR_DX[dir];
        vy += DIR_DY[dir];

        const rightDir = (dir + 1) & 3;
        const leftDir = (dir + 3) & 3;
        const backDir = (dir + 2) & 3;

        if (edgeHasInteriorOnRight(isInside, vx, vy, rightDir)) {
            dir = rightDir;
        } else if (edgeHasInteriorOnRight(isInside, vx, vy, dir)) {
            dir = dir;
        } else if (edgeHasInteriorOnRight(isInside, vx, vy, leftDir)) {
            dir = leftDir;
        } else {
            dir = backDir;
        }

        if (vx === vx0 && vy === vy0 && dir === dir0) break;
    }

    return { cornerX, cornerY };
}

function resamplePolygon(
    cornerX: number[],
    cornerY: number[],
    cellW: number,
    cellH: number
): { pointsX: Float32Array; pointsY: Float32Array } {
    const rawLen = cornerX.length;
    const targetPoints = clamp(Math.round(rawLen / RESAMPLE_CORNERS_PER_POINT), MIN_TOUR_POINTS, MAX_TOUR_POINTS);
    const stride = Math.max(1, rawLen / targetPoints);
    const outCount = Math.max(MIN_RAW_LOOP_CORNERS, Math.floor(rawLen / stride));

    const pointsX = new Float32Array(outCount);
    const pointsY = new Float32Array(outCount);
    for (let i = 0; i < outCount; i++) {
        const srcIdx = Math.min(rawLen - 1, Math.floor(i * stride));
        pointsX[i] = cornerX[srcIdx] * cellW;
        pointsY[i] = cornerY[srcIdx] * cellH;
    }

    return { pointsX, pointsY };
}

function polygonSignedArea(pointsX: Float32Array, pointsY: Float32Array): number {
    const count = pointsX.length;
    let area = 0;
    for (let i = 0; i < count; i++) {
        const next = (i + 1) % count;
        area += pointsX[i] * pointsY[next] - pointsX[next] * pointsY[i];
    }
    return area;
}

/**
 * Nudges boundary vertices inward along local normals while keeping them inside the mask.
 */
function insetPolygon(
    pointsX: Float32Array,
    pointsY: Float32Array,
    insetDistance: number,
    isRegionInside: CellPredicate,
    cols: number,
    rows: number,
    virtualWidth: number,
    virtualHeight: number
): void {
    const count = pointsX.length;
    const nudgedX = new Float32Array(count);
    const nudgedY = new Float32Array(count);

    for (let i = 0; i < count; i++) {
        const prev = (i - 1 + count) % count;
        const next = (i + 1) % count;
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
        for (const frac of INSET_RETRY_FRACTIONS) {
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

/**
 * Smooths polygon corners without letting any vertex leave the region mask.
 */
function smoothPolygonInsideMask(
    pointsX: Float32Array,
    pointsY: Float32Array,
    isRegionInside: CellPredicate,
    cols: number,
    rows: number,
    virtualWidth: number,
    virtualHeight: number
): void {
    const count = pointsX.length;
    const smoothX = new Float32Array(count);
    const smoothY = new Float32Array(count);

    for (let pass = 0; pass < SMOOTH_PASSES; pass++) {
        for (let i = 0; i < count; i++) {
            const prev = (i - 1 + count) % count;
            const next = (i + 1) % count;
            const candX = pointsX[prev] * SMOOTH_NEIGHBOR_WEIGHT
                + pointsX[i] * SMOOTH_CENTER_WEIGHT
                + pointsX[next] * SMOOTH_NEIGHBOR_WEIGHT;
            const candY = pointsY[prev] * SMOOTH_NEIGHBOR_WEIGHT
                + pointsY[i] * SMOOTH_CENTER_WEIGHT
                + pointsY[next] * SMOOTH_NEIGHBOR_WEIGHT;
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
}

function buildClosedTour(pointsX: Float32Array, pointsY: Float32Array): ClosedTour {
    const count = pointsX.length;
    const cumulativeLengths = new Float32Array(count + 1);
    let totalLength = 0;

    for (let i = 0; i < count; i++) {
        const next = (i + 1) % count;
        cumulativeLengths[i] = totalLength;
        totalLength += Math.hypot(pointsX[next] - pointsX[i], pointsY[next] - pointsY[i]);
    }
    cumulativeLengths[count] = totalLength;

    return { pointsX, pointsY, cumulativeLengths, totalLength, count };
}

/**
 * Extracts all smoothed closed boundary tours from a binary grid mask.
 */
function traceMaskBoundaryLoops(
    isInside: CellPredicate,
    isRegionInside: CellPredicate,
    cols: number,
    rows: number,
    virtualWidth: number,
    virtualHeight: number,
    insetDistance: number
): ClosedTour[] {
    const vCols = cols + 1;
    const vRows = rows + 1;
    const visitedEdges = new Uint8Array(vCols * vRows * 4);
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
                if (!edgeHasInteriorOnRight(isInside, vx0, vy0, dir0)) continue;

                const { cornerX, cornerY } = walkBoundaryCorners(
                    isInside, visitedEdges, vCols, vx0, vy0, dir0, maxSteps
                );
                if (cornerX.length < MIN_RAW_LOOP_CORNERS) continue;

                const { pointsX, pointsY } = resamplePolygon(cornerX, cornerY, cellW, cellH);
                const signedArea = polygonSignedArea(pointsX, pointsY);

                if (insetDistance > 0) {
                    insetPolygon(pointsX, pointsY, insetDistance, isRegionInside, cols, rows, virtualWidth, virtualHeight);
                }
                smoothPolygonInsideMask(pointsX, pointsY, isRegionInside, cols, rows, virtualWidth, virtualHeight);

                if (signedArea < 0) {
                    pointsX.reverse();
                    pointsY.reverse();
                }

                const tour = buildClosedTour(pointsX, pointsY);
                if (tour.totalLength >= cellStep * MIN_TOUR_LENGTH_CELLS) {
                    tours.push(tour);
                }
            }
        }
    }

    return tours;
}

/**
 * Builds outer and optional inner concentric swim tours for one labeled region.
 */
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
    const outerInsetCells = 1.35;
    const outerInsetMaxFrac = 0.35;
    const ringStepMaxDistRatio = 0.36;
    const firstInnerStepRatio = 0.72;
    const firstInnerPadPx = 3;
    const innerEdgeMarginCells = 0.15;

    const isRegionInside: CellPredicate = (c, r) => {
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

    const outerInset = Math.min(cellStep * outerInsetCells, maxDist * outerInsetMaxFrac);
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
        const ringStep = clamp(maxDist * ringStepMaxDistRatio, minRingStep, maxRingStep);
        const firstInnerDepth = Math.max(outerInset + ringStep * firstInnerStepRatio, minRingStep + firstInnerPadPx);

        for (let depth = firstInnerDepth; depth < maxDist - cellStep * innerEdgeMarginCells; depth += ringStep) {
            const isErodedInside: CellPredicate = (c, r) => {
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
            const minInnerLen = cellStep * MIN_INNER_TOUR_LENGTH_CELLS;
            for (const tour of innerTours) {
                if (tour.totalLength >= minInnerLen) {
                    allTours.push(tour);
                }
            }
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

function locateTourSegment(cum: Float32Array, count: number, wrapped: number, hintSeg: number): number {
    if (hintSeg >= 0 && hintSeg < count && cum[hintSeg] <= wrapped && wrapped < cum[hintSeg + 1]) {
        return hintSeg;
    }
    if (hintSeg >= 0 && hintSeg + 1 < count && cum[hintSeg + 1] <= wrapped && wrapped < cum[hintSeg + 2]) {
        return hintSeg + 1;
    }

    let low = 0;
    let high = count - 1;
    while (low < high) {
        const mid = (low + high + 1) >> 1;
        if (cum[mid] <= wrapped) low = mid;
        else high = mid - 1;
    }
    return low;
}

/**
 * Evaluates a point and optional unit normal at an arc-length distance along a closed tour.
 */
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
    const seg = locateTourSegment(cum, n, wrapped, hintSeg);

    const segStart = cum[seg];
    const segLen = Math.max(1e-5, cum[seg + 1] - segStart);
    const t = clamp((wrapped - segStart) / segLen, 0, 1);

    const i0 = seg === 0 ? n - 1 : seg - 1;
    const i1 = seg;
    const i2 = seg + 1 === n ? 0 : seg + 1;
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

    return seg;
}
