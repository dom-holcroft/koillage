export function clamp(value: number, min: number, max: number): number {
    if (value < min) return min;
    if (value > max) return max;
    return value;
}

export function lerp(start: number, end: number, t: number): number {
    return start + (end - start) * t;
}

export function wrapAngle(angle: number): number {
    while (angle > Math.PI) angle -= Math.PI * 2;
    while (angle < -Math.PI) angle += Math.PI * 2;
    return angle;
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
    if (lightness > 240 || lightness < 15) return 0;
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

export function blurFloatGrid(grid: Float32Array, cols: number, rows: number, passes: number): void {
    const temp = new Float32Array(grid.length);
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
                ) / 16;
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
                ) / 16;
            }
        }
    }
}
