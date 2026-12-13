export const LUMA_WEIGHT_R = 0.299;
export const LUMA_WEIGHT_G = 0.587;
export const LUMA_WEIGHT_B = 0.114;

export const OKLAB_LUMA_WEIGHT = 1.6;
export const OKLAB_CHROMA_WEIGHT = 1.8;

export function clamp(value: number, min: number, max: number): number {
    if (value < min) return min;
    if (value > max) return max;
    return value;
}

export function lerp(start: number, end: number, t: number): number {
    return start + (end - start) * t;
}

export function wrapAngle(angle: number): number {
    const twoPi = Math.PI * 2;
    while (angle > Math.PI) angle -= twoPi;
    while (angle < -Math.PI) angle += twoPi;
    return angle;
}

export function formatCompactNumber(value: number, maxDecimals = 3): string {
    return Number(value.toFixed(maxDecimals)).toString();
}

export function rgbToLuma(r: number, g: number, b: number): number {
    return LUMA_WEIGHT_R * r + LUMA_WEIGHT_G * g + LUMA_WEIGHT_B * b;
}

export function hexToRgbNormalized(hex: string): [number, number, number] {
    const cleaned = hex.replace(/^#/, "");
    const value = parseInt(cleaned, 16);
    if (Number.isNaN(value)) return [1, 1, 1];
    return [
        ((value >> 16) & 255) / 255,
        ((value >> 8) & 255) / 255,
        (value & 255) / 255
    ];
}

export function rgbChroma(r: number, g: number, b: number): number {
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const lightness = (max + min) * 0.5;
    const minChromaLuma = 15;
    const maxChromaLuma = 240;
    if (lightness > maxChromaLuma || lightness < minChromaLuma) return 0;
    return max - min;
}

function srgbToLinear(channel: number): number {
    return channel <= 0.04045 ? channel / 12.92 : Math.pow((channel + 0.055) / 1.055, 2.4);
}

export function rgbNormalizedToOklab(r: number, g: number, b: number): [number, number, number] {
    const lr = srgbToLinear(r);
    const lg = srgbToLinear(g);
    const lb = srgbToLinear(b);

    const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);

    return [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    ];
}

/**
 * Computes weighted squared color distance in OKLab space.
 * Higher lightness weight helped preserve low-contrast subjects in testing.
 */
export function oklabDistanceSq(
    l0: number,
    a0: number,
    b0: number,
    l1: number,
    a1: number,
    b1: number
): number {
    const dL = l0 - l1;
    const dA = a0 - a1;
    const dB = b0 - b1;
    return OKLAB_LUMA_WEIGHT * dL * dL + OKLAB_CHROMA_WEIGHT * (dA * dA + dB * dB);
}

/**
 * Applies a separable 5-tap binomial blur to a 2D float grid in place.
 */
export function blurFloatGrid(grid: Float32Array, cols: number, rows: number, passes: number): void {
    const temp = new Float32Array(grid.length);
    const invWeightSum = 1 / 16;

    for (let pass = 0; pass < passes; pass++) {
        for (let r = 0; r < rows; r++) {
            const row = r * cols;
            for (let c = 0; c < cols; c++) {
                temp[row + c] = (
                    grid[row + Math.max(0, c - 2)] +
                    4 * grid[row + Math.max(0, c - 1)] +
                    6 * grid[row + c] +
                    4 * grid[row + Math.min(cols - 1, c + 1)] +
                    grid[row + Math.min(cols - 1, c + 2)]
                ) * invWeightSum;
            }
        }
        for (let r = 0; r < rows; r++) {
            const r0 = Math.max(0, r - 2) * cols;
            const r1 = Math.max(0, r - 1) * cols;
            const r2 = r * cols;
            const r3 = Math.min(rows - 1, r + 1) * cols;
            const r4 = Math.min(rows - 1, r + 2) * cols;
            for (let c = 0; c < cols; c++) {
                grid[r2 + c] = (
                    temp[r0 + c] +
                    4 * temp[r1 + c] +
                    6 * temp[r2 + c] +
                    4 * temp[r3 + c] +
                    temp[r4 + c]
                ) * invWeightSum;
            }
        }
    }
}
