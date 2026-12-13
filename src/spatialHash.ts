import { clamp } from "./math";

/**
 * Uniform spatial hash grid that sorts fish indices by cell in O(N) time without allocations.
 */
export class SpatialHash {
    public cellSize = 32;
    public cols = 1;
    public rows = 1;
    public cellCounts = new Int32Array(0);
    public cellOffsets = new Int32Array(0);
    public sortedIndices = new Int32Array(0);

    private cellCursors = new Int32Array(0);

    public resizeForFishCount(count: number): void {
        if (this.sortedIndices.length < count) {
            this.sortedIndices = new Int32Array(count);
        }
    }

    public rebuild(
        jointX: Float32Array,
        jointY: Float32Array,
        jointStride: number,
        fishCount: number,
        cellSize: number,
        virtualWidth: number,
        virtualHeight: number
    ): void {
        this.cellSize = cellSize;
        this.cols = Math.ceil(virtualWidth / cellSize);
        this.rows = Math.ceil(virtualHeight / cellSize);
        const totalCells = this.cols * this.rows;

        if (this.cellCounts.length < totalCells) {
            this.cellCounts = new Int32Array(totalCells);
            this.cellOffsets = new Int32Array(totalCells);
            this.cellCursors = new Int32Array(totalCells);
        } else {
            this.cellCounts.fill(0, 0, totalCells);
        }

        const invCellSize = 1.0 / cellSize;
        const maxCol = this.cols - 1;
        const maxRow = this.rows - 1;

        for (let i = 0; i < fishCount; i++) {
            const baseJoint = i * jointStride;
            const cx = clamp((jointX[baseJoint] * invCellSize) | 0, 0, maxCol);
            const cy = clamp((jointY[baseJoint] * invCellSize) | 0, 0, maxRow);
            this.cellCounts[cy * this.cols + cx]++;
        }

        let runningOffset = 0;
        for (let cell = 0; cell < totalCells; cell++) {
            this.cellOffsets[cell] = runningOffset;
            this.cellCursors[cell] = runningOffset;
            runningOffset += this.cellCounts[cell];
        }

        for (let i = 0; i < fishCount; i++) {
            const baseJoint = i * jointStride;
            const cx = clamp((jointX[baseJoint] * invCellSize) | 0, 0, maxCol);
            const cy = clamp((jointY[baseJoint] * invCellSize) | 0, 0, maxRow);
            const cellIndex = cy * this.cols + cx;
            this.sortedIndices[this.cellCursors[cellIndex]++] = i;
        }
    }
}
