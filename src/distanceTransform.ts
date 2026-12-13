const INFINITE_DISTANCE_SQ = 1e9;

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

/**
 * Measures each region cell's exact Euclidean distance to the nearest boundary.
 */
export function computeRegionEdt(
    labels: Int32Array,
    cols: number,
    rows: number,
    targetLabel: number,
    cellStep: number
): { edt: Float32Array; maxDist: number } {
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
                grid[dstRow + c] = INFINITE_DISTANCE_SQ;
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
